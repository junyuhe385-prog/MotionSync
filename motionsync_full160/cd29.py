"""Local CD29 skins for the MotionSync ARP control rig (Blender 5.3)."""
from pathlib import Path
import json
from .weights187 import actor, inspect_weights, report as weight_report, repair
import bpy
from bpy.props import EnumProperty
from .core import arp

MODELS = [('ARP', '原版 ARP', '保留原版模型'),
          ('nan', 'CD29 男', 'Genesis 3 男白模 · ARP 控制'),
          ('nv', 'CD29 女', 'Genesis 3 女白模 · ARP 控制')]
LABEL = {k: v for k, v, _ in MODELS}
ASSETS = Path(__file__).with_name('cd29_assets')


def controller(obj):
    while obj:
        if obj.type == 'ARMATURE' and 'c_root_master.x' in obj.pose.bones:
            return obj
        obj = obj.parent
    return None


def audit(mesh=None, rig=None, skin=None):
    """Both audit(rig) and the original audit(mesh, rig, skin) cover all meshes."""
    if rig is None:
        rig, mesh = actor(mesh), None
    if not rig:
        raise ValueError('请选中骨架或蒙皮网格')
    result = inspect_weights(rig, skin, mesh)
    return result['ok'], weight_report(result)


def attach(col, rig, key, original=None):
    if key not in ('nan', 'nv'):
        raise ValueError('未知资源')
    path = ASSETS / (key + '.blend')
    with bpy.data.libraries.load(str(path), link=False) as (_, data):
        data.objects = ['CD29 Skin ' + key, 'CD29 ' + key]
    skin, mesh = data.objects
    if not skin or not mesh or mesh.parent != skin:
        raise ValueError('CD29 骨架资源损坏')
    col.objects.link(skin)
    col.objects.link(mesh)
    # Correct only surface deformation; keep the imported vertex weights and pose keys intact.
    correct = mesh.modifiers.new('CD29 · 关节形变修正', 'CORRECTIVE_SMOOTH')
    correct.smooth_type = 'SIMPLE'
    correct.factor = .55
    correct.iterations = 16
    if rig.get('ms_auto174'):
        from .strain174 import attach as tension
        tension(mesh)
    skin.parent = rig
    skin.hide_select = True
    skin.hide_render = True
    skin.display_type = 'WIRE'
    # Both rigs share pose space. Do not apply scene-world offsets a second time.
    for name, (target, rotate) in json.loads(skin['cd29_map']).items():
        if target not in rig.data.bones:
            raise ValueError('缺少 ARP 驱动骨 ' + target)
        src = rig.data.bones[target]
        dst = skin.data.bones[name]
        if not rotate and (src.head_local - dst.head_local).length > .00001:
            raise ValueError('当前 ARP 静置骨架与资源不匹配 ' + target)
        con = skin.pose.bones[name].constraints.new('COPY_ROTATION' if rotate else 'COPY_TRANSFORMS')
        con.name = 'MS · ' + target
        con.target = rig
        con.subtarget = target
        con.owner_space = con.target_space = 'POSE'
    if original:
        mesh.color = original.color
        mesh.hide_viewport = original.hide_viewport
        mesh.hide_render = original.hide_render
        ad = original.animation_data
        if ad and ad.action:
            curves = [fc for layer in ad.action.layers for strip in layer.strips
                      for bag in strip.channelbags for fc in bag.fcurves]
            if any(fc.data_path not in ('hide_viewport', 'hide_render') for fc in curves):
                raise ValueError('原网格含额外动画，无法安全移交显隐')
            new = mesh.animation_data_create()
            new.action = ad.action
            if ad.action_slot:
                new.action_slot = ad.action_slot
    rig['ms_cd29'] = key
    rig.show_in_front = True
    mesh.name = LABEL[key] + ' · ' + rig.get('ms174_role', '模型')
    bpy.context.view_layer.update()
    skin.hide_set(True)
    ok, report = audit(mesh, rig, skin)
    if not ok:
        raise ValueError(report.replace('\n', ' '))
    rig['ms_cd29_check'] = report
    return mesh


def dress(root, obs, opt):
    # Operate exclusively on the newly appended take. Existing artist objects
    # and the cached engine result are never renamed, relinked or overwritten.
    for rig in [o for o in obs.values() if o.type == 'ARMATURE']:
        role = rig['ms174_role']
        key = getattr(opt, 'model_' + role.lower(), 'ARP')
        if key == 'ARP' or key.startswith('LIB_'):
            continue
        originals = [o for name, o in obs.items() if name.startswith(('VM_Basemesh','Eyes_Female'))
                     and (o.parent == rig or any(m.type == 'ARMATURE' and m.object == rig for m in o.modifiers))]
        body = next((o for o in originals if o.name.startswith('VM_Basemesh')), None)
        if not body:
            raise ValueError('未找到人物 ' + role + ' 的原版网格')
        col = next(c for c in root.children if rig.name in c.objects)
        attach(col, rig, key, body)
        for obj in originals:
            if obj.name in col.objects:
                col.objects.unlink(obj)
        rig.name = 'MS · ' + role + ' · ' + LABEL[key]
        root['model_' + role] = key


def activate(c, rig):
    if c.mode == 'POSE':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    rig.hide_set(False)
    rig.select_set(True)
    c.view_layer.objects.active = rig


class Add(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_add'
    bl_label = '添加可编辑 CD29 角色'
    bl_options = {'REGISTER', 'UNDO'}
    model: EnumProperty(items=MODELS[1:])

    def execute(self, c):
        if c.mode != 'OBJECT':
            self.report({'ERROR'}, '请先切换到物体模式')
            return {'CANCELLED'}
        from .assembly174 import snapshot, cleanup
        ref = Path(bpy.path.abspath(c.window_manager.msfull160_engine)).parent / 'rig' / 'MotionSync_R15.blend'
        old = snapshot()
        col = bpy.data.collections.new('MotionSync · ' + LABEL[self.model])
        c.scene.collection.children.link(col)
        try:
            with bpy.data.libraries.load(str(ref), link=False) as (_, data):
                data.objects = ['rig']
            rig = data.objects[0]
            rig.parent = None
            rig.name = 'MS · ' + LABEL[self.model]
            rig.location = c.scene.cursor.location
            col.objects.link(rig)
            shapes = {b.custom_shape for b in rig.pose.bones if b.custom_shape}
            if shapes:
                shapes_col = bpy.data.collections.new('MS · 内部控制器')
                col.children.link(shapes_col)
                for obj in shapes:
                    shapes_col.objects.link(obj)
                shapes_col.hide_render = shapes_col.hide_viewport = True
            for b in rig.pose.bones:
                if 'ik_fk_switch' in b:
                    b['ik_fk_switch'] = 1.
            attach(col, rig, self.model)
            activate(c, rig)
        except Exception as exc:
            c.scene.collection.children.unlink(col)
            cleanup(old)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        cleanup(old)
        c.scene.msfull160.new = False
        self.report({'INFO'}, '已添加 ' + LABEL[self.model] + '，已选中 ARP 控制骨架')
        return {'FINISHED'}


class Check(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_check'
    bl_label = '检查权重与蒙皮'

    def execute(self, c):
        rig = actor(c.object)
        try:
            result = inspect_weights(rig) if rig else None
            if not result:
                raise ValueError('请选中骨架或蒙皮网格')
            report = weight_report(result)
            rig['ms_cd29_check'] = report
            rig['ms_weights187'] = json.dumps(result,ensure_ascii=False)
            self.report({'INFO'} if result['ok'] else {'WARNING'}, '未绑定 {missing_verts} · 未归一 {unnormalized_verts} · 超4骨 {over4_verts}'.format(**result))
            return {'FINISHED'}
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}


class FixWeights(bpy.types.Operator):
    bl_idname = 'msfull160.skin_fix_weights'
    bl_label = '修复蒙皮权重'
    bl_options = {'REGISTER', 'UNDO'}
    limit_four: bpy.props.BoolProperty(name='每点最多保留 4 骨',default=True)

    def invoke(self, c, event):
        return c.window_manager.invoke_props_dialog(self)

    def draw(self, c):
        self.layout.label(text='清理未引用的孤儿组及空组')
        self.layout.label(text='保留修改器及粒子引用组，归一化蒙皮')
        self.layout.prop(self,'limit_four')

    def execute(self, c):
        from . import skinreview
        rig = actor(c.object)
        if not rig or c.mode != 'OBJECT' or not rig.is_editable or skinreview._active:
            self.report({'WARNING'}, '请在物体模式选中本地角色并停止扫描')
            return {'CANCELLED'}
        try:
            inspect_weights(rig)
            repair(rig, self.limit_four)
            result = inspect_weights(rig)
            rig['ms_cd29_check'] = weight_report(result)
            rig['ms_weights187'] = json.dumps(result,ensure_ascii=False)
            if skinreview.KEY in rig:
                del rig[skinreview.KEY]
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        n = result['missing_verts']
        self.report({'WARNING'} if n else {'INFO'}, f'已清理 · {n} 个留空顶点请手动赋权' if n else '权重已清理')
        return {'FINISHED'}


class Pick(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_pick'
    bl_label = '选中动作控制器'
    bl_options = {'UNDO'}
    part: EnumProperty(items=[('TORSO','躯干',''),('HEAD','头颈',''),('ARM_L','左臂',''),('ARM_R','右臂',''),
                              ('LEG_L','左腿',''),('LEG_R','右腿','')])

    def execute(self, c):
        rig = controller(c.object)
        if not rig or c.mode != 'POSE':
            return {'CANCELLED'}
        groups = {'TORSO':arp[:3]+['c_spine_03.x'], 'HEAD':arp[3:5],
                  'ARM_L':arp[5:9], 'ARM_R':arp[9:13], 'LEG_L':arp[13:16], 'LEG_R':arp[16:19]}
        names = list(groups[self.part])
        if '_' in self.part:
            side = '.' + self.part[-1].lower()
            arm = self.part.startswith('ARM')
            ctrl = ('c_hand_ik' if arm else 'c_foot_ik') + side
            switch = rig.pose.bones.get(ctrl)
            if switch is not None and switch.get('ik_fk_switch', 1.) < .5:
                names = [ctrl, ('c_arms_pole' if arm else 'c_leg_pole') + side]
        names = [n for n in names if n in rig.pose.bones and not rig.data.bones[n].hide]
        if not names:
            self.report({'WARNING'}, '当前控制器已隐藏，请检查骨骼集合')
            return {'CANCELLED'}
        for b in rig.pose.bones:
            b.select = b.name in names
        rig.data.bones.active = rig.data.bones[names[0]]
        return {'FINISHED'}


class Edit(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_edit'
    bl_label = '编辑角色动作'
    bl_options = {'UNDO'}
    task: EnumProperty(items=[('OPEN','打开动作编辑器','将时间轴切换为动作编辑器'),
                              ('COPY','复制动作','保留当前动作，新建可编辑副本'),
                              ('KEY','插入姿势关键帧','仅对选中的控制骨写入'),
                              ('BACK','返回时间轴','退出姿态模式并恢复时间轴')])

    def execute(self, c):
        rig = actor(c.object)
        if not rig or rig.library or c.mode not in {'OBJECT','POSE'} or c.scene.is_nla_tweakmode:
            self.report({'ERROR'}, '请先退出 NLA 编辑，选中模型或控制骨架')
            return {'CANCELLED'}
        if self.task == 'BACK':
            if c.mode == 'POSE':
                bpy.ops.object.mode_set(mode='OBJECT')
            editors = [a for a in c.screen.areas if a.type == 'DOPESHEET_EDITOR'
                       and a.spaces.active.mode == 'ACTION']
            area = next((a for a in editors if str(a.as_pointer()) == c.window_manager.ms_cd29_area), None)
            # Pointers are session-local. On reopening a saved editor layout, only
            # restore an unambiguous single Action editor when no timeline exists.
            if area is None and len(editors) == 1 and not any(a.ui_type == 'TIMELINE' for a in c.screen.areas):
                area = editors[0]
            if area is not None:
                area.ui_type = 'TIMELINE'
            elif editors:
                self.report({'INFO'}, '已保留原有多编辑器布局')
            c.window_manager.ms_cd29_area = ''
            return {'FINISHED'}
        ad = rig.animation_data_create()
        if self.task == 'COPY':
            if not ad.action:
                self.report({'ERROR'}, '当前没有可复制的活动动作')
                return {'CANCELLED'}
            old = ad.action
            old.use_fake_user = True
            new = old.copy()
            new.use_fake_user = False
            new.name = old.name + ' · 修订'
            slot = ad.action_slot_handle
            ad.action = new
            ad.action_slot_handle = slot
            return {'FINISHED'}
        if self.task == 'KEY':
            arp_only = controller(rig) is not None
            selected = [b for b in (c.selected_pose_bones or [])
                        if b.id_data == rig and (not arp_only or b.name.startswith('c_'))]
            if c.mode != 'POSE' or not selected:
                self.report({'ERROR'}, '请在姿态模式选中要修改的控制器')
                return {'CANCELLED'}
            for bone in selected:
                rot = {'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(bone.rotation_mode,'rotation_euler')
                for path in ('location', rot, 'scale'):
                    bone.keyframe_insert(data_path=path, frame=c.scene.frame_current, group=bone.name)
            return {'FINISHED'}
        areas = [a for a in c.screen.areas if a.type == 'DOPESHEET_EDITOR']
        area = next((a for a in areas if a.spaces.active.mode == 'ACTION'), None)
        if area is None:
            area = next((a for a in areas if a.ui_type == 'TIMELINE'), None)
            if area is None:
                self.report({'ERROR'}, '此布局没有时间轴，请先打开时间轴或动作编辑器')
                return {'CANCELLED'}
            c.window_manager.ms_cd29_area = str(area.as_pointer())
            area.ui_type = 'DOPESHEET'
            area.spaces.active.mode = 'ACTION'
        if hasattr(area.spaces.active, 'use_pin'):
            area.spaces.active.use_pin = False
        activate(c, rig)
        bpy.ops.object.mode_set(mode='POSE')
        root = rig.data.bones.get('c_root_master.x') or next((b for b in rig.data.bones if not b.hide), None)
        if root:
            for bone in rig.pose.bones:
                bone.select = bone.name == root.name
            rig.data.bones.active = root
        if not ad.action:
            act = bpy.data.actions.new('MotionSync · ' + rig.name)
            ad.action = act
            ad.action_slot = act.slots.new('OBJECT', rig.name)
        area.tag_redraw()
        return {'FINISHED'}


def choices(layout, opt, count):
    for k in 'abcd'[:count]:
        layout.prop(opt, 'model_' + k, text='人物 ' + k.upper())


def draw(layout, c, count):
    opt = c.scene.ms174
    box = layout.box()
    box.prop(opt, 'show_cd29', text='角色库与动作编辑器', toggle=True, icon='ARMATURE_DATA')
    if not opt.show_cd29:
        return
    box.label(text='新增成品 · 按人物选模型')
    choices(box, opt, count)
    row = box.row(align=True)
    for k in ('nan','nv'):
        row.operator(Add.bl_idname, text='添加' + LABEL[k], icon='ADD').model = k
    from . import library187
    library187.draw(box,c,opt)
    box.operator('msfull160.cd29_cycle', text='切换场景角色', icon='FILE_REFRESH')
    rig = actor(c.object)
    if not rig:
        box.label(text='请选择模型或骨架')
        return
    box.label(text=rig.name, icon='ARMATURE_DATA')
    row = box.row(align=True)
    row.operator(Edit.bl_idname, text='动作编辑器', icon='ACTION').task='OPEN'
    row.operator(Edit.bl_idname, text='返回时间轴').task='BACK'
    row = box.row(align=True)
    row.operator(Edit.bl_idname, text='复制动作').task='COPY'
    row.operator(Edit.bl_idname, text='选中骨插帧', icon='KEY_HLT').task='KEY'
    if c.mode == 'POSE' and controller(rig):
        for parts in ((('TORSO','躯干'),('HEAD','头颈')), (('ARM_L','左臂'),('ARM_R','右臂')), (('LEG_L','左腿'),('LEG_R','右腿'))):
            row = box.row(align=True)
            for key, caption in parts:
                row.operator(Pick.bl_idname, text=caption).part = key
    box.operator(Check.bl_idname, icon='CHECKMARK')
    box.operator(FixWeights.bl_idname, icon='BRUSH_DATA')
    for line in rig.get('ms_cd29_check','').splitlines():
        for i in range(0,len(line),18):
            box.label(text=line[i:i+18])
    from . import skinreview
    skinreview.draw(box, rig, c.scene.frame_current)
