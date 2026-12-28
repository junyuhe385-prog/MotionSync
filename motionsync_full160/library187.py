"""Portable character copies. Only private, generated library IDs are writable."""
import json
import math
import os
import re
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from bpy.props import (StringProperty, BoolProperty, EnumProperty, FloatProperty,
                       CollectionProperty)
from mathutils import Matrix, Quaternion, Vector
from . import mapping180 as maps, cd29


def directory():
    return Path(os.getenv("MS187_LIBRARY") or Path.home()/".motionsync/custom_characters").absolute()


def folder(key):
    if not re.fullmatch(r'LIB_[0-9a-f]{32}', key):
        raise ValueError('请先选择自定义角色')
    p = directory()/key
    if p.resolve().parent != directory().resolve() or p.resolve().name != key:
        raise ValueError('角色目录异常')
    return p


def metadata(key):
    p = folder(key)
    if not (p/'asset.blend').is_file():
        raise ValueError('未找到角色副本，请刷新角色库')
    data = json.loads((p/'meta.json').read_text('utf8'))
    if data['id'] != key or not isinstance(data['name'], str) or not 3 <= data['number'] < 2**31:
        raise ValueError('角色索引损坏')
    return data


# RNA retains C string pointers. Keep superseded tuples alive across refreshes too.
_ENUM_CACHE = []
_RETAINED = {}
_PATH = None


def refresh():
    global _PATH
    entries = [(*item, i) for i, item in enumerate(cd29.MODELS)]
    used = {0,1,2}
    for p in sorted(directory().glob('LIB_*')):
        try:
            d = metadata(p.name)
            if d['number'] in used:
                raise ValueError('枚举索引冲突')
            used.add(d['number'])
            entries.append((p.name,'自定义 · '+d['name'],d['name'],d['number']))
        except (ValueError, OSError, KeyError, TypeError) as e:
            print('MotionSync 角色库', p.name, e)
    _ENUM_CACHE[:] = [_RETAINED.setdefault(x,x) for x in entries]
    _PATH = directory()


def items():
    if _PATH != directory():
        refresh()
    return _ENUM_CACHE


def store(d):
    p = folder(d['id'])
    tmp = p/(uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),'utf8')
        os.replace(tmp,p/'meta.json')
    finally:
        tmp.unlink(missing_ok=True)
    refresh()


def clean_name(name):
    name = name.strip()
    if not name:raise ValueError('请填写角色名称')
    return name[:48]


def skin(objects, rig):
    return [o for o in objects if o.type=='MESH' and any(
        m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]


def load(path, col, names=None):
    with bpy.data.libraries.load(str(path),link=False) as (source, data):
        data.objects = list(source.objects) if names is None else names
    if not all(data.objects):
        raise ValueError('角色副本缺少对象')
    for obj in data.objects:
        col.objects.link(obj)
    return data.objects


def strip_clip(obj):
    ad = obj.animation_data
    if ad:
        ad.action = None
        for track in list(ad.nla_tracks):
            ad.nla_tracks.remove(track)


def release(obj, parent=None):
    world = obj.matrix_world.copy()
    strip_clip(obj)
    obj.parent = parent
    obj.parent_type = 'OBJECT'
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_world = world
    obj.hide_select = obj.hide_viewport = False
    obj.hide_set(False)


def instance(col,key):
    meta = metadata(key)
    rig,*meshes = load(folder(key)/'asset.blend',col,meta['objects'])
    if rig.type!='ARMATURE' or not meshes or len(skin(meshes,rig))!=len(meshes):
        raise ValueError('未找到有效的蒙皮网格')
    rig.name = 'MS · '+meta['name']
    rig['ms_custom187'] = key
    rig['ms_map180'] = json.dumps(meta['mapping'])
    maps.validate(rig,maps.mapping(rig))
    bpy.context.view_layer.update()
    return rig,meshes


def auto_bind(c, col, meshes, height, turn, pose='AUTO'):
    # Fit the standard ARP core to the normalized geometry at rest.
    from . import autobind187
    from . import retarget180 as rt
    path = Path(bpy.path.abspath(c.window_manager.msfull160_engine)).parent/'rig/MotionSync_R15.blend'
    if not path.is_file():raise ValueError('请在完整引擎中指定含标准 ARP 骨架的安装目录')
    with bpy.data.libraries.load(str(path),link=False) as (_,data):
        data.objects = ['rig']
    bones = data.objects[0].data.bones
    rot = Matrix.Rotation(math.radians(int(turn)),4,'Z')
    lo=[math.inf]*3
    hi=[-math.inf]*3
    for mesh in meshes:
        mat = rot@mesh.matrix_world
        for v in mesh.data.vertices:
            for j,x in enumerate(mat@v.co):
                lo[j]=min(lo[j],x)
                hi[j]=max(hi[j],x)
    if not all(math.isfinite(x) for x in lo+hi) or min(b-a for a,b in zip(lo,hi))<1e-6:
        raise ValueError('请检查模型尺寸与正面，使用直立的 A 或 T 形站姿')
    scale = height/(hi[2]-lo[2])
    center = Vector(((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]))
    norm = Matrix.Scale(scale,4)@Matrix.Translation(-center)@rot
    # Compute weights in the anatomical plane even for a quarter-turned preview.
    side_view = (hi[0]-lo[0]) < .48*(hi[2]-lo[2]) <= (hi[1]-lo[1])
    if side_view:
        align = Matrix.Rotation(-math.pi/2 if int(turn)%360 != 270 else math.pi/2,4,'Z')
        norm = align @ norm
    for mesh in meshes:
        mesh.data = mesh.data.copy()
        mesh.data.transform(norm@mesh.matrix_world,shape_keys=True)
        mesh.matrix_world=Matrix.Identity(4)
        mesh.vertex_groups.clear()
        for mod in list(mesh.modifiers):
            if mod.type=='ARMATURE':mesh.modifiers.remove(mod)
    arm = bpy.data.armatures.new('ARP · 变形骨架')
    rig = bpy.data.objects.new('ARP · 自动绑定',arm)
    col.objects.link(rig)
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    c.view_layer.objects.active=rig
    mapping = dict(rt.SRC,hips='root.x',neck='neck.x')
    size = height/bones['head.x'].tail_local.z
    positions = {k:bones[v].head_local*size for k,v in mapping.items()}
    parents = dict(spine='hips',chest='spine',neck='chest',head='neck')
    tips, mode, angle, crotch = autobind187.fit(meshes, height, positions, pose)
    rig['ms_bind_pose187'] = mode
    rig['ms_bind_slope187'] = angle
    rig['ms_bind_crotch187'] = crotch
    for s in 'lr':
        for chain in [('chest','upper_arm','forearm','hand'),('hips','thigh','shin','foot')]:
            prev=chain[0]
            for part in chain[1:]:
                k=part+'_'+s
                parents[k]=prev
                prev=k
    nxt = dict(rt.NEXT,spine='chest',chest='neck',neck='head')
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        edit={}
        for k,name in mapping.items():
            b=edit[k]=arm.edit_bones.new(name)
            b.head=positions[k]
            if k in nxt:b.tail=positions[nxt[k]]
            elif k.startswith('hand_'):b.tail=tips[k[-1]]
            else:b.tail=b.head+(bones[name].tail_local-bones[name].head_local)*size
        for k,p in parents.items():edit[k].parent=edit[p]
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    # Work on a watertight duplicate. Heat diffusion on intersecting, disconnected
    # garment/body shells often leaves whole components unweighted. Transfer only
    # the resulting weights, never the remeshed geometry, to the archived meshes.
    import bmesh
    tmp=bpy.data.meshes.new('MS · 热力计算')
    bm=bmesh.new()
    for mesh in meshes:bm.from_mesh(mesh.data)
    bm.to_mesh(tmp)
    bm.free()
    proxy=bpy.data.objects.new(tmp.name,tmp)
    col.objects.link(proxy)
    try:
        c.view_layer.objects.active=proxy
        proxy.select_set(True)
        tmp.remesh_voxel_size=height/156
        bpy.ops.object.voxel_remesh()
        c.view_layer.objects.active=rig
        rig.select_set(True)
        proxy.select_set(True)
        done=bpy.ops.object.parent_set(type='ARMATURE_AUTO')
        if 'FINISHED' not in done or not skin([proxy],rig):raise ValueError()
        autobind187.transfer(proxy, meshes, rig, mapping, height, crotch)
        bpy.data.objects.remove(proxy,do_unlink=True)
        for mesh in meshes:
            valid={g.index for g in mesh.vertex_groups if g.name in arm.bones}
            if not valid or any(not any(g.group in valid and g.weight>0 for g in v.groups)
                                for v in mesh.data.vertices):
                raise ValueError('存在未绑定顶点')
    except Exception as exc:
        raise ValueError('自动权重失败，请按距离合并重合点，清理非流形和零面积面，分离松散组件后重试。'+str(exc)) from exc
    if side_view:
        back = align.inverted()
        rig.data.transform(back)
        for mesh in meshes:
            mesh.data.transform(back,shape_keys=True)
    rig['ms_map180']=json.dumps(mapping)
    rig['ms_custom187']='ARP'
    c.view_layer.update()
    return rig


class Staging:
    """One modal review owns only the IDs created by its import."""
    def __init__(self,c):
        from .assembly174 import snapshot
        if c.mode!='OBJECT':raise ValueError('请切换到物体模式')
        self.old=snapshot()
        self.scene=c.scene
        self.time=c.scene.frame_current,c.scene.frame_subframe
        self.range=c.scene.frame_start,c.scene.frame_end,c.scene.render.fps,c.scene.render.fps_base
        self.active=c.view_layer.objects.active
        self.selected=list(c.selected_objects)
        self.layer=c.view_layer.active_layer_collection
        self.camera=c.scene.camera
        self.roots=set(c.scene.collection.children)
        self.col=bpy.data.collections.new('MotionSync · 角色预览')
        c.scene.collection.children.link(self.col)
        c.view_layer.update()
        c.view_layer.active_layer_collection=c.view_layer.layer_collection.children[self.col.name]

    def preserve_changes(self):
        # A dialog can stay open while unrelated jobs create their own IDs.
        # Restrict cleanup to the importer and the synchronous binding step.
        from .assembly174 import snapshot
        if hasattr(self,'after_import'):
            self.old.update(snapshot()-self.after_import)
            del self.after_import

    def close(self,c):
        self.preserve_changes()
        from .assembly174 import cleanup
        if c.mode=='EDIT_ARMATURE':bpy.ops.object.mode_set(mode='OBJECT')
        c.view_layer.active_layer_collection=self.layer
        sc=self.scene
        # Some importers link helpers outside the active collection.
        for child in list(sc.collection.children):
            if child not in self.roots and child.as_pointer() not in self.old:sc.collection.children.unlink(child)
        for obj in list(bpy.data.objects):
            if obj.as_pointer() in self.old:continue
            for col in list(obj.users_collection):
                if col==sc.collection or col.as_pointer() in self.old:
                    col.objects.unlink(obj)
        c.view_layer.update()
        sc.frame_start,sc.frame_end,sc.render.fps,sc.render.fps_base=self.range
        sc.frame_set(self.time[0],subframe=self.time[1])
        sc.camera=self.camera
        cleanup(self.old)
        for o in self.selected:o.select_set(True)
        c.view_layer.objects.active=self.active

    def prepare(self,c,path,key):
        col=self.col
        if key:
            self.rig,self.meshes=instance(col,key)
            return
        if not path:
            r=self.active
            if r and r.type=='MESH':r=r.find_armature()
            if not r or r.type!='ARMATURE' or not self.active.select_get():
                raise ValueError('请先选中要收录的骨架或蒙皮网格')
            objs=[r,*skin(c.scene.objects,r)]
            with TemporaryDirectory() as tmp:
                file=Path(tmp)/'copy.blend'
                bpy.data.libraries.write(str(file),set(objs),path_remap='ABSOLUTE')
                objects=load(file,col,[o.name for o in objs])
        else:
            f=Path(bpy.path.abspath(path))
            ext=f.suffix.lower()
            if not f.is_file():raise ValueError('请选择已有角色文件')
            if ext=='.blend':objects=load(f,col)
            else:
                bpy.ops.object.select_all(action='DESELECT')
                if ext in ('.gltf','.glb'):result=bpy.ops.import_scene.gltf(filepath=str(f),import_pack_images=True,disable_bone_shape=True)
                elif ext=='.fbx':result=bpy.ops.import_scene.fbx(filepath=str(f),use_anim=False)
                else:raise ValueError('仅支持 blend、fbx、glb、gltf')
                if 'FINISHED' not in result:raise ValueError('无法读取角色文件')
                objects=[o for o in bpy.data.objects if o.as_pointer() not in self.old]
                for o in objects:
                    if o.name not in col.objects:col.objects.link(o)
        c.view_layer.update()
        rigs=[o for o in objects if o.type=='ARMATURE' and skin(objects,o)]
        if len(rigs)>1:raise ValueError('检测到多个蒙皮骨架，请打开原工程后单独选中一个角色收录')
        r=self.rig=rigs[0] if rigs else None
        shapes={b.custom_shape for o in objects if o.type=='ARMATURE' for b in o.pose.bones if b.custom_shape}
        self.meshes=skin(objects,r) if r else [o for o in objects if o.type=='MESH' and o not in shapes]
        if not self.meshes:raise ValueError('未找到可用网格')
        if r:
            release(r)
            for b in r.pose.bones:
                b.custom_shape=None
                b.matrix_basis=Matrix.Identity(4)
            r['ms_custom187']='preview'
            c.view_layer.update()
        for o in self.meshes:release(o,r)
        if not r:
            self.original=[o.matrix_world.copy() for o in self.meshes]
        for o in objects:
            if o!=r and o not in self.meshes:o.hide_set(True)
        c.view_layer.update()

    def save(self,c,op):
        from . import retarget180 as rt
        name=clean_name(op.title)
        rig=self.rig
        if not rig:
            for obj,matrix in zip(self.meshes,self.original):obj.matrix_world=matrix
            c.view_layer.update()
            rig=auto_bind(c,self.col,self.meshes,op.height,op.turn,op.bind_pose)
            mapping=maps.mapping(rig)
        else:
            mapping={row.slot:row.bone for row in op.rows}
        if set(mapping)!=set(maps.CANONICAL_SLOTS):raise ValueError('请核对全部映射槽位')
        maps.validate(rig,mapping)
        rt.check(c.scene,rig)
        rt.body(rig,mapping)
        rig['ms_map180']=json.dumps(mapping)
        if op.key:
            d=metadata(op.key)
            d.update(name=name,mapping=mapping)
            store(d)
            return op.key
        if not self.rig:
            _,report=cd29.audit(rig)
            rig['ms_cd29_check']=report
            op.report({'INFO'},'已自动绑定并体检，可在权重面板一键清理')
        refresh()
        used={e[3] for e in items()}
        while True:
            uid=uuid.uuid4()
            number=uid.int%(2**31)
            if number not in used:break
        key='LIB_'+uid.hex
        rig['ms_custom187']=key
        # Embed newly imported file textures without modifying existing scene images.
        for image in bpy.data.images:
            if image.as_pointer() in self.old or image.packed_file or image.source!='FILE':continue
            if image.filepath and Path(bpy.path.abspath(image.filepath)).is_file():image.pack()
        p=folder(key)
        p.mkdir(parents=True)
        objects=[rig,*self.meshes]
        try:
            bpy.data.libraries.write(str(p/'asset.blend'),set(objects),path_remap='ABSOLUTE',fake_user=True)
            store(dict(id=key,number=number,name=name,mapping=mapping,family=maps.family(rig) if self.rig else 'ARP',
                       objects=[o.name for o in objects],auto_bound=not self.rig))
        except Exception:
            for f in ('asset.blend','meta.json'):(p/f).unlink(missing_ok=True)
            p.rmdir()
            raise
        return key


def _turn_preview(self,context):
    stage=getattr(self,'stage',None)
    if stage and not stage.rig:
        rot=Matrix.Rotation(math.radians(int(self.turn)),4,'Z')
        for obj,matrix in zip(stage.meshes,stage.original):obj.matrix_world=rot@matrix


class Review187(bpy.types.Operator):
    bl_idname='msfull160.review187'
    bl_label='核对角色并保存到本机'
    filepath:StringProperty(subtype='FILE_PATH')
    key:StringProperty()
    title:StringProperty(name='角色名称',maxlen=48)
    rows:CollectionProperty(type=maps.Row180)
    height:FloatProperty(name='参考身高',default=1.75,min=.1,max=100,unit='LENGTH')
    bind_pose:EnumProperty(name='绑定站姿',default='AUTO',items=[
        ('AUTO','自动识别','按双臂截面中心拟合倾角'),
        ('T','T-Pose','双臂水平展开'), ('A','A-Pose','双臂斜向下展开')])
    turn:EnumProperty(name='正面朝向 −Y',items=[('0','原朝向',''),('90','+90°',''),('180','180°',''),('270','−90°','')])
    add:BoolProperty(name='同时添加到场景',default=True)

    def prepare(self,c):
        self.stage=Staging(c)
        self.stage.prepare(c,self.filepath,self.key)
        from .assembly174 import snapshot
        self.stage.after_import=snapshot()
        rig=self.stage.rig
        if not self.title:
            self.title=(metadata(self.key)['name'] if self.key else
                        Path(self.filepath).stem if self.filepath else self.stage.active.name)
        if not rig:_turn_preview(self,c)
        if rig and not self.rows:
            for k,v in maps.mapping(rig).items():
                row=self.rows.add()
                row.slot=k
                row.bone=v

    def invoke(self,c,event):
        try:
            self.prepare(c)
            return c.window_manager.invoke_props_dialog(self,width=390)
        except Exception as e:
            self.cancel(c)
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}

    def check(self,c):
        if self.stage.rig or getattr(self,'last_turn',None)==self.turn:return False
        self.last_turn=self.turn
        _turn_preview(self,c)
        return True

    def draw(self,c):
        box=self.layout
        box.prop(self,'title')
        r=self.stage.rig
        if r:
            box.label(text=f'{maps.family(r)} · {len(self.stage.meshes)} 个蒙皮网格')
            box.label(text='缺少脊柱、颈或手骨时，可留空对应项')
            labels='骨盆 脊柱 胸部 颈部 头部 左上臂 左前臂 左手 右上臂 右前臂 右手 左大腿 左小腿 左脚 右大腿 右小腿 右脚'.split()
            col=box.column(align=True)
            for row,label in zip(self.rows,labels):
                line=col.row()
                line.alert=not row.bone and row.slot not in maps.optional(r)
                line.prop_search(row,'bone',r.data,'bones',text=label)
        else:
            box.label(text='无骨架 · 自动绑定 ARP 变形骨架')
            box.label(text='请确认模型直立、双臂展开，正面朝 −Y')
            box.prop(self,'bind_pose',expand=True)
            box.prop(self,'height')
            box.prop(self,'turn',expand=True)
        if not self.key:box.prop(self,'add')

    def cancel(self,c):
        if getattr(self,'stage',None):
            self.stage.close(c)
            self.stage=None

    def execute(self,c):
        try:
            if not getattr(self,'stage',None):self.prepare(c)
            self.stage.preserve_changes()
            key=self.stage.save(c,self)
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        finally:
            self.cancel(c)
        c.scene.ms187_character=key
        if not self.key:
            c.scene.ms174.model_a=key
            if self.add:return bpy.ops.msfull160.manage187(task='ADD',key=key)
        self.report({'INFO'},'已保存 · '+self.title)
        return {'FINISHED'}


class Upload187(bpy.types.Operator):
    bl_idname='msfull160.upload187'
    bl_label='选择本机角色文件'
    filepath:StringProperty(subtype='FILE_PATH')
    filter_glob:StringProperty(default='*.blend;*.glb;*.gltf;*.fbx',options={'HIDDEN'})
    def invoke(self,c,event):
        c.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}
    def execute(self,c):
        bpy.ops.msfull160.review187('INVOKE_DEFAULT',filepath=self.filepath)
        return {'FINISHED'}


class Manage187(bpy.types.Operator):
    bl_idname='msfull160.manage187'
    bl_label='管理角色库'
    task:StringProperty()
    title:StringProperty(name='新名称',maxlen=48)
    key:StringProperty(options={'HIDDEN'})

    def invoke(self,c,event):
        self.key=c.scene.ms187_character
        if self.task=='DELETE':
            return c.window_manager.invoke_confirm(self,event,title='从角色库删除？',
                message='仅移除本机库副本，保留原文件和场景中的角色。',confirm_text='删除副本')
        if self.task=='RENAME':
            self.title=metadata(self.key)['name']
            return c.window_manager.invoke_props_dialog(self)
        return self.execute(c)

    def draw(self,c):
        self.layout.prop(self,'title')

    def execute(self,c):
        from .assembly174 import snapshot,cleanup
        key=self.key or c.scene.ms187_character
        try:
            if self.task=='REFRESH':
                refresh()
                return {'FINISHED'}
            d=metadata(key)
            if self.task=='RENAME':
                d['name']=clean_name(self.title)
                store(d)
            elif self.task=='DELETE':
                p=folder(key)
                if bpy.data.filepath and Path(bpy.data.filepath).resolve()==(p/'asset.blend').resolve():
                    raise ValueError('请先关闭正在编辑的库副本')
                for scene in bpy.data.scenes:
                    if scene.library:continue
                    for k in 'abcd':
                        if getattr(scene.ms174,'model_'+k)==key:setattr(scene.ms174,'model_'+k,'ARP')
                    if scene.ms187_character==key:scene.ms187_character='ARP'
                for f in ('asset.blend','thumb.png','meta.json'):(p/f).unlink(missing_ok=True)
                if not any(p.iterdir()):p.rmdir()
                refresh()
            elif self.task=='ADD':
                if c.mode!='OBJECT':raise ValueError('请切换到物体模式')
                old=snapshot()
                col=bpy.data.collections.new('MotionSync · '+d['name'])
                c.scene.collection.children.link(col)
                try:
                    rig,meshes=instance(col,key)
                    rig.location=c.scene.cursor.location
                    c.view_layer.update()
                    cd29.activate(c,rig)
                except Exception:
                    c.scene.collection.children.unlink(col)
                    cleanup(old)
                    raise
                cleanup(old)
                if bpy.ops.ed.undo_push.poll():bpy.ops.ed.undo_push(message='添加自定义角色')
            else:raise ValueError('未知操作')
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(box,c,opt):
    sub=box.box()
    sub.label(text='本机自定义角色库',icon='ASSET_MANAGER')
    sub.prop(c.scene,'ms187_soften')
    row=sub.row(align=True)
    row.operator(Upload187.bl_idname,text='上传角色',icon='IMPORT')
    row.operator(Review187.bl_idname,text='收录选中')
    row=sub.row(align=True)
    row.prop(c.scene,'ms187_character',text='')
    row.operator(Manage187.bl_idname,text='',icon='FILE_REFRESH').task='REFRESH'
    key=c.scene.ms187_character
    if key.startswith('LIB_'):
        sub.operator(Manage187.bl_idname,text='添加角色到场景',icon='ADD').task='ADD'
        row=sub.row(align=True)
        row.operator(Manage187.bl_idname,text='重命名').task='RENAME'
        row.operator(Review187.bl_idname,text='编辑映射').key=key
        row.operator(Manage187.bl_idname,text='',icon='TRASH').task='DELETE'
    else:
        sub.label(text='选择自定义角色可编辑或添加')


def replace_roles(sc,root,obs,opt,ratio):
    """Bake against the final evaluated take after camera retiming and grip correction."""
    from . import retarget180 as rt, tools175
    from .assembly174 import ACTOR, PROP
    from .clock174 import switch_frame
    for name,src in list(obs.items()):
        if src.type!='ARMATURE':continue
        role=src['ms174_role']
        key=getattr(opt,'model_'+role.lower())
        if not key.startswith('LIB_'):continue
        col=next(x for x in root.children if src.name in x.objects)
        rig,meshes=instance(col,key)
        rig['ms174_role']=role
        rig.name='MS · '+role+' · '+metadata(key)['name']
        root['model_'+role]=key
        sc.frame_set(1)
        actor=rt.Actor(role,src,rig)
        if actor.torso and sc.ms187_soften:
            from .shoulder187 import soften
            rig['ms187_shoulder_points'] = sum(soften(m,rig,actor.m) for m in meshes)
        # Fit native stature to source leg length. World trajectory and cameras
        # then remain in exactly the original take's scale and coordinate frame.
        rig.scale=rig.scale/actor.scale
        bpy.context.view_layer.update()
        actor=rt.Actor(role,src,rig)
        end=max(2,round(src.animation_data.action.frame_range[1]))
        times=range(1,end+1)
        cuts={1,*[switch_frame(f,ratio) for f in src.get('cuts180',[])]}
        rig['cuts180']=sorted(cuts)
        actor.weapons=[(p,[]) for n,p in obs.items() if n.startswith(PROP) and
                       p.type in {'CURVE','MESH'} and p.users_collection and tools175.group(p,obs)==role]
        for frame in times:
            sc.frame_set(frame)
            actor.sample(Vector(),Vector(),Quaternion(),1.)
        rt.bake(sc,actor,1,times,cuts,[],active=True)
        rt.inspect_result(sc,root,actor,1,cuts)
        for p,_ in actor.weapons:
            for group in list(p.users_collection):group.objects.unlink(p)
        for n,obj in list(obs.items()):
            if n.startswith(ACTOR) and (obj.parent==src or obj in skin([obj],src)):
                for mesh in meshes:
                    if n.startswith('VM_Basemesh'):
                        mesh.hide_viewport=obj.hide_viewport
                        mesh.hide_render=obj.hide_render
                        if obj.animation_data and obj.animation_data.action:
                            ad=mesh.animation_data_create()
                            ad.action=obj.animation_data.action
                            ad.action_slot=obj.animation_data.action_slot
                col.objects.unlink(obj)
                del obs[n]
        col.objects.unlink(src)
        obs[name]=rig
        for mesh in meshes:obs[mesh.name]=mesh


def _choices(self,context):
    return items()


classes=[Review187,Upload187,Manage187]
OPTIONS={'ms187_character':EnumProperty(items=_choices,default=0,name='本机角色库'),
         'ms187_soften':BoolProperty(name='新建角色时柔化肩部权重突变',default=True,
                 description='仅作用于新建动作的简化躯干角色副本，保留库中原权重')}


class NativePose:
    """Expose mapped FK joints to the existing analytic pose solver."""
    def __init__(self,rig):
        from types import SimpleNamespace
        self.rig=rig
        self.mapping=m=maps.mapping(rig)
        maps.validate(rig,m)
        table={'c_root_master.x':rig.pose.bones[m['hips']]}
        for s in 'lr':
            for key,slot in zip(('arm','forearm','hand','thigh','leg','foot'),
                                ('upper_arm','forearm','hand','thigh','shin','foot')):
                name=m[slot+'_'+s]
                if name:
                    b=rig.pose.bones[name]
                    table['c_'+key+'_fk.'+s]=b
                    if key in ('hand','foot'):table[key+'.'+s]=b
        self.pose=SimpleNamespace(bones=table)
        self.head=rig.pose.bones[m['head']]
        bones=rig.data.bones
        left=bones[m['thigh_l']].head_local-bones[m['thigh_r']].head_local
        up=bones[m['head']].head_local-bones[m['hips']].head_local
        self.front=left.cross(up).normalized()

    @property
    def matrix_world(self):
        return self.rig.matrix_world

    def height(self):
        return (self.matrix_world.to_3x3()@(self.head.bone.head_local-
                self.pose.bones['foot.l'].bone.head_local)).length*1.2

    def point(self,rig,kind,H):
        from . import body176
        if kind=='HEAD':
            axis=body176._neutral(self,self.head)@self.front
            return self.matrix_world@self.head.head+axis*(.35*H)
        if kind in ('Hl','Hr') and 'hand.'+kind[-1] not in self.pose.bones:
            raise ValueError('此手未映射，无法建立目标')
        return body176.point(self,kind,H)

    def anchor(self,rig,kind):
        from . import body176
        return body176.anchor(self,kind)

    def plan(self,rig,kind,H,delta,weight,keep_hand,keep_feet,pin):
        from . import body176
        if kind!='HEAD':
            return body176.plan(self,kind,H,delta,weight,keep_hand,keep_feet,pin)
        out={}
        ray=self.point(rig,kind,H)-self.matrix_world@self.head.head
        if (ray+delta).length<1.e-8:raise ValueError('请将目标球移至头部前方')
        turn=ray.rotation_difference(ray+delta)
        body176._rotate(out,self,self.head,Quaternion().slerp(turn,weight))
        return out
