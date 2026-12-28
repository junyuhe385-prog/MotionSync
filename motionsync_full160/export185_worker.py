"""Run only on the temporary copy made by export185.bake."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

PROP = ('MS_Prop','MS_Silk','Butt |','Socket |','Leaf |')


def _role(obj):
    while obj:
        role = obj.get('ms174_role') or obj.get('role175')
        if role:
            return role
        obj = obj.parent
    return None


def _gather(sc, job):
    rigs = []
    sources = {sc.objects[name] for name in job['rigs']}
    for obj in sorted(sources, key=lambda o:o.name):
        skins = [a for a in obj.children if a.type=='ARMATURE' and 'cd29_map' in a]
        if skins and not job['deform']:
            skins.append(obj)
        for rig in skins or [obj]:
            if rig not in rigs:
                rigs.append(rig)
    owners = sources.union(rigs)
    roles = {role for obj in owners if (role := _role(obj))}
    shapes = {b.custom_shape for rig in owners for b in rig.pose.bones if b.custom_shape}
    cameras, props, bound, indirect = [], [], {}, {}
    for obj in sc.objects:
        if not rigs and obj.type in {'MESH','CURVE'} and obj.name not in job['selected']:continue
        if obj.type == 'CAMERA' and job['cameras']:
            cameras.append(obj)
        if obj.type not in {'MESH','CURVE'} or obj in shapes or obj.name.startswith(('cs_', 'WGT-')):
            continue
        if not (obj.data.vertices if obj.type=='MESH' else obj.data.splines):
            continue
        arm = obj.find_armature() if obj.type=='MESH' else None
        if arm in rigs and not obj.hide_render and len(obj.vertex_groups):
            bound[obj] = arm
            continue
        if arm and arm not in rigs:
            continue
        if not obj.hide_render and obj.type=='MESH':
            m = next((m for m in obj.modifiers if m.type=='SURFACE_DEFORM' and m.target),None)
            if m and m.target.find_armature() in rigs:
                indirect[obj] = m.target
                continue
        if 'take186' in obj:
            if job['props'] and obj.get('owner186') in owners:
                config=json.loads(obj['take186'])
                if config['first']<=job['last'] and config['last']>=job['first']:
                    props.append(obj)
            continue
        if not job['props'] or obj.hide_render:
            continue
        is_prop = obj.name.startswith(PROP) or 'ms_rigid180_backup' in obj
        if is_prop and roles and _role(obj) not in {None, *roles}:
            continue
        if obj.parent in owners or is_prop or obj.name in job['selected']:
            props.append(obj)
    return rigs,bound,indirect,props,cameras


def _skin_transfer(obj, ref, bones):
    """Project decorative Surface-Deform meshes onto a nearby weighted cage."""
    from mathutils.kdtree import KDTree
    vertices = ref.data.vertices
    groups = {g.index:g.name for g in ref.vertex_groups if g.name in bones}
    tree = KDTree(len(vertices))
    count = 0
    for v in vertices:
        if any(g.group in groups and g.weight>0 for g in v.groups):
            tree.insert(ref.matrix_world @ v.co, v.index)
            count += 1
    if not count:
        return False
    tree.balance()
    obj.vertex_groups.clear()
    mapped = {i:obj.vertex_groups.new(name=n) for i,n in groups.items()}
    by_nearest = {}
    world = obj.matrix_world
    for v in obj.data.vertices:
        _,idx,_ = tree.find(world @ v.co)
        by_nearest.setdefault(idx,[]).append(v.index)
    for idx,ids in by_nearest.items():
        for influence in vertices[idx].groups:
            if influence.group in mapped:
                mapped[influence.group].add(ids,influence.weight,'REPLACE')
    return True


def _armature(old, name, keep, dest):
    arm = bpy.data.armatures.new(name)
    new = bpy.data.objects.new(name,arm)
    dest.collection.objects.link(new)
    bpy.context.view_layer.objects.active = new
    new.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        for n in keep:
            b = old.data.bones[n]
            eb = arm.edit_bones.new(n)
            eb.head, eb.tail = b.head_local,b.tail_local
            eb.align_roll(b.matrix_local.to_3x3().col[2])
            eb.use_deform = b.use_deform
        for n,par in keep.items():
            if par:
                arm.edit_bones[n].parent = arm.edit_bones[par]
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        new.select_set(False)
    return new


def _hierarchy(rig, deform):
    names = {b.name for b in rig.data.bones if b.use_deform or not deform}
    if not names:
        raise ValueError(f'{rig.name} 没有变形骨，请取消「仅变形骨」')
    keep = {}
    for b in rig.data.bones:
        if b.name not in names:
            continue
        par = b.parent
        while par and par.name not in names:
            par = par.parent
        keep[b.name] = par.name if par else None
    return keep


def _store(array, frame, mat):
    loc,q,scale = mat.decompose()
    array[frame,:3] = loc
    array[frame,3:7] = q
    if frame and np.dot(array[frame,3:7],array[frame-1,3:7]) < 0:
        array[frame,3:7] *= -1
    array[frame,7:] = scale


def _align_rest(old, new, parents, tracks):
    """EditBone head/tail precision can change the frame of very short bones."""
    from mathutils import Vector, Quaternion
    for name,parent in parents.items():
        src = old.data.bones[name].matrix_local
        dst = new.data.bones[name].matrix_local
        if parent:
            src = old.data.bones[parent].matrix_local.inverted_safe() @ src
            dst = new.data.bones[parent].matrix_local.inverted_safe() @ dst
        if max(abs(v) for row in (src - dst) for v in row) <= 1e-5:
            continue
        delta = dst.inverted_safe() @ src
        for i,row in enumerate(tracks[name]):
            mat = Matrix.LocRotScale(Vector(row[:3]),Quaternion(row[3:7]),Vector(row[7:]))
            _store(tracks[name],i,delta @ mat)


def _write(obj, data, first):
    """Bulk write one quaternion action on a constraint-free skeleton."""
    act = bpy.data.actions.new(obj.name+' | Baked')
    slot = act.slots.new(obj.id_type,obj.name)
    ad = obj.animation_data_create()
    ad.action = act
    ad.action_slot = slot
    bag = act.layers.new('Baked').strips.new(type='KEYFRAME').channelbag(slot,ensure=True)
    count = len(next(iter(data.values())))
    pairs = np.empty((count,2),np.float32)
    pairs[:,0] = np.arange(first,first+count)
    linear = np.full(count, bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value,dtype=np.int32)
    for name,values in data.items():
        if name == '__lens__':
            channels = [('lens',0,1)]
            prefix = ''
        else:
            item = obj if name is None else obj.pose.bones[name]
            item.rotation_mode = 'QUATERNION'
            prefix = '' if name is None else item.path_from_id()+'.'
            channels = [('location',0,3),('rotation_quaternion',3,4),('scale',7,3)]
        for attr,start,width in channels:
            for i in range(width):
                pairs[:,1] = values[:,start+i]
                curve = bag.fcurves.new(prefix+attr,index=i)
                keys = curve.keyframe_points
                keys.add(count)
                keys.foreach_set('co',pairs.ravel())
                keys.foreach_set('interpolation',linear)
                curve.update()


def _shear(mat):
    x,y,z = mat.to_3x3().normalized().col
    return max(abs(x.dot(y)),abs(y.dot(z)),abs(z.dot(x)))


def _capture(sc, job, rigs, keep, props, cams, anchors, warnings):
    n = job['last']-job['first']+1
    data = {o:{None:np.empty((n,10),np.float32)} for o in rigs+props+cams}
    lens = {o:np.empty((n,1),np.float32) for o in cams}
    rest = {}
    for r in rigs:
        for name,parent in keep[r].items():
            data[r][name] = np.empty((n,10),np.float32)
            inv = r.data.bones[name].matrix_local.inverted_safe()
            rest[r,name] = inv @ r.data.bones[parent].matrix_local if parent else inv
    shear = {}
    for i,f in enumerate(range(job['first'],job['last']+1)):
        sc.frame_set(f)
        graph = bpy.context.evaluated_depsgraph_get()
        for o,tracks in data.items():
            ev = o.evaluated_get(graph)
            world = ev.matrix_world
            if o in anchors:
                world = anchors[o].evaluated_get(graph).matrix_world.inverted_safe() @ world
            _store(tracks[None],i,world)
            if o in lens:
                lens[o][i,0] = ev.data.lens
            if o in keep:
                pose = ev.pose.bones
                inverses = {p:pose[p].matrix.inverted_safe() for p in set(keep[o].values()) if p}
                for name,parent in keep[o].items():
                    local = rest[o,name]
                    if parent:
                        local = local @ inverses[parent]
                    mat = local @ pose[name].matrix
                    _store(tracks[name],i,mat)
                    if parent and job['deform']:
                        err = _shear(mat)
                        if err > 5e-5:
                            shear[o,name] = max(err,shear.get((o,name),0.))
    # Stretched parents on constrained rigs can induce a local shear that
    # FBX/glTF TRS cannot store. Use armature space only if better for the
    # whole interval. Descendants keep their original relative transforms.
    if shear:
        absolute = {k:np.empty_like(data[k[0]][k[1]]) for k in shear}
        residual = dict.fromkeys(shear,0.)
        inv_rest = {(o,b):o.data.bones[b].matrix_local.inverted_safe() for o,b in shear}
        for i,f in enumerate(range(job['first'],job['last']+1)):
            sc.frame_set(f)
            graph = bpy.context.evaluated_depsgraph_get()
            poses = {o:o.evaluated_get(graph).pose.bones for o in rigs}
            for key,track in absolute.items():
                o,name = key
                mat = inv_rest[key] @ poses[o][name].matrix
                residual[key] = max(residual[key],_shear(mat))
                _store(track,i,mat)
        changed = 0
        for key,err in shear.items():
            if residual[key] < err * .5:
                o,name = key
                keep[o][name] = None
                data[o][name] = absolute[key]
                changed += 1
        if changed:
            warnings.append(f'{changed} 根受剪切影响的变形骨已改为骨架空间独立烘焙')
    sc.frame_set(job['first'])
    return data,lens


def _copy_mesh(obj, name, dest):
    mesh = obj.data.copy()
    mesh.animation_data_clear()
    if mesh.shape_keys:
        mesh.shape_keys.animation_data_clear()
    new = bpy.data.objects.new(name,mesh)
    dest.collection.objects.link(new)
    for group in obj.vertex_groups:
        if group.name not in new.vertex_groups:
            new.vertex_groups.new(name=group.name)
    return new


def run(job):
    ctx=bpy.context
    source=bpy.data.scenes[job['scene']]
    ctx.window.scene=source
    ctx.window.view_layer=source.view_layers[job['layer']]
    rigs,bound,indirect,props,cams=_gather(source,job)
    warnings=[]
    for o in rigs:
        o.hide_viewport=False
        if o.name not in ctx.view_layer.objects:
            raise ValueError(f'{o.name} 不在活动视图层，无法可靠求值')
        o.hide_set(False)
    keep={r:_hierarchy(r,job['deform']) for r in rigs}
    # A rotating tassel inherits nonuniform grip scale. Its world matrix
    # has shear, but the weapon and the tassel relative to it are both TRS.
    weapons={o.parent:o for o in props if o.parent and o.name.startswith('MS_Prop_Wushu')}
    anchors={o:weapons[o.parent] for o in props if o.name.startswith('MS_Silk') and o.parent in weapons}
    data,lens=_capture(source,job,rigs,keep,props,cams,anchors,warnings)
    offsets={o:r.matrix_world.inverted_safe() @ o.matrix_world for o,r in bound.items()}
    for o,ref in indirect.items():
        r=ref.find_armature()
        if _skin_transfer(o,ref,keep[r]):
            bound[o]=r
            offsets[o]=r.matrix_world.inverted_safe() @ o.matrix_world
    if indirect:
        warnings.append('Surface Deform 附件以邻近蒙皮权重近似')
    names={o:o.name for o in rigs+list(bound)+props+cams}
    for o in names:
        o.name='__source185__'
    clean=bpy.data.scenes.new('Bake185')
    clean.render.fps=source.render.fps
    clean.render.fps_base=source.render.fps_base
    clean.render.resolution_x=source.render.resolution_x
    clean.render.resolution_y=source.render.resolution_y
    path=job['path']
    # Blender adds one frame on FBX import. GLB preserves its first timestamp.
    start=0 if path.lower().endswith('.fbx') else 1
    clean.frame_start=start
    clean.frame_end=start+job['last']-job['first']
    clean.unit_settings.system=source.unit_settings.system
    clean.unit_settings.scale_length=source.unit_settings.scale_length
    ctx.window.scene=clean
    out={}
    for r in rigs:
        out[r]=_armature(r,names[r],keep[r],clean)
        _align_rest(r,out[r],keep[r],data[r])
        _write(out[r],data[r],start)
    for o,r in bound.items():
        # Blender 5.3 FBX sorts by name. The importer reparents skins
        # while iterating the root list, skipping rigs after an earlier
        # skin. Sort skins after all rigs without changing rig/bone names.
        name=names[o]
        if start==0 and len(rigs)>1:
            last_rig=max(names[rig] for rig in rigs)
            if name<last_rig:
                name=('Skin | ' if last_rig<'Skin | ' else last_rig+' | Skin | ')+name
        obj=_copy_mesh(o,name,clean)
        obj.parent=out[r]
        obj.matrix_basis=offsets[o]
        obj.modifiers.new('Skin','ARMATURE').object=out[r]
    for o in props+cams:
        if o in cams:
            info=o.data.copy()
            info.animation_data_clear()
            obj=bpy.data.objects.new(names[o],info)
            clean.collection.objects.link(obj)
            _write(info,{'__lens__':lens[o]},start)
        elif o.type=='CURVE':
            mesh=bpy.data.meshes.new_from_object(o)
            obj=bpy.data.objects.new(names[o],mesh)
            clean.collection.objects.link(obj)
        else:
            obj=_copy_mesh(o,names[o],clean)
        out[o]=obj
        _write(obj,data[o],start)
    for child,parent in anchors.items():
        out[child].parent=out[parent]
    clean.frame_set(start)
    ctx.view_layer.update()
    if path.lower().endswith('.fbx'):
        forward,up,scale={'BLENDER':('-Z','Y','FBX_SCALE_NONE'),
                          'UNITY':('-Z','Y','FBX_SCALE_UNITS'),
                          'UE5':('-Y','Z','FBX_SCALE_UNITS')}[job['preset']]
        status=bpy.ops.export_scene.fbx(filepath=path,check_existing=False,
            axis_forward=forward,axis_up=up,apply_scale_options=scale,add_leaf_bones=False,
            bake_anim=True,bake_anim_use_all_bones=True,bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False,bake_anim_force_startend_keying=True,
            bake_anim_simplify_factor=0.,bake_anim_step=1., use_armature_deform_only=False,
            object_types={'ARMATURE','MESH','CAMERA'},use_mesh_modifiers=False)
    else:
        options=dict(filepath=path,check_existing=False,export_format='GLB',
            use_active_scene=True, export_cameras=job['cameras'],export_yup=True,
            export_skins=True,export_animations=True,export_frame_range=True,export_force_sampling=True,
            export_animation_mode='SCENE',export_anim_scene_split_object=False,export_optimize_animation_size=False,
            export_anim_slide_to_zero=False,export_all_influences=True,export_morph_animation=False)
        tiled = any(node.type == 'TEX_IMAGE' and node.image and node.image.source == 'TILED'
                    for obj in clean.objects if obj.type == 'MESH'
                    for mat in obj.data.materials if mat and mat.node_tree
                    for node in mat.node_tree.nodes)
        if tiled:
            # A UDIM set may have missing tiles and glTF can split each
            # skinned object across empty pivot nodes. Prefer the skin.
            options['export_materials']='NONE'
            warnings.append('GLB 遇到 UDIM 分块贴图，已省略材质并保留骨架与蒙皮')
        status=bpy.ops.export_scene.gltf(**options)
        if any(np.ptp(v)>.0001 for v in lens.values()):
            warnings.append('GLB 相机为首帧焦距，保留运动轨迹')
    if 'FINISHED' not in status:
        raise RuntimeError('导出器未生成成品')
    return dict(rigs=len(rigs),meshes=len(bound),props=len(props),cameras=len(cams),
                bones={names[r]:len(keep[r]) for r in rigs},frames=job['last']-job['first']+1,warnings=warnings)


if __name__=='__main__':
    tmp=Path(sys.argv[-1])
    try:
        report=run(json.loads((tmp/'job.json').read_text('utf8')))
        (tmp/'result.json').write_text(json.dumps(report,ensure_ascii=False),'utf8')
    except Exception as exc:
        (tmp/'error.txt').write_text(str(exc),'utf8')
        raise
