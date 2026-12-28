"""Local, reversible fixes on generated species actions only."""
import bpy
from mathutils import Euler, Quaternion
from . import retarget183 as generic
from .. import quick176
from . import rig181 as riglib

_BACK = 'ms181_before_patch'
_LABEL = {'wing_fold_L': '收翅 · 左', 'wing_fold_R': '收翅 · 右', 'tail_fan': '尾羽滑块'}


def _items(species):
    items = [(n, n, '') for n in riglib._controls(species)]
    if species == riglib.BIRD:
        items = [(k, label, '') for k, label in _LABEL.items()] + items
    return items


def _binding(sc, rig):
    ad = rig.animation_data
    t = sc.frame_current
    if not ad or sc.is_nla_tweakmode or rig.library:
        raise ValueError('请使用本地骨架并退出 NLA 微调')
    owner = ad
    if not ad.action:
        # The uppermost active strip is the pose the user sees on overlapping edits.
        owner = next((s for tr in reversed(list(ad.nla_tracks)) if not tr.mute
                      for s in tr.strips if not s.mute and s.frame_start <= t <= s.frame_end), None)
        if not owner or not ad.use_nla or any(tr.is_solo for tr in ad.nla_tracks):
            raise ValueError('请选择 R187.1 动作范围并取消轨道独奏')
        if (owner.type != 'CLIP' or owner.repeat != 1 or owner.scale != 1 or owner.use_reverse
                or owner.use_animated_time or owner.blend_type != 'REPLACE'):
            raise ValueError('请先烘焙重映射条带')
        t += owner.action_frame_start - owner.frame_start
    act = owner.action
    if (not act or 'range181' not in act or act.library or not owner.action_slot
            or act.name.startswith(riglib.FOLD) or abs(t-round(t)) > 1.e-5):
        raise ValueError('仅支持本地 R187.1 整帧动作')
    start, end = act['range181']
    if not start <= t <= end:
        raise ValueError('请移动到 R187.1 写入范围内')
    return owner, round(t)


def _replace(fc, values, cuts):
    # Expand only the touched sparse spans. Keep the outer Bézier handles intact.
    left, right = min(values), max(values)
    pts = fc.keyframe_points
    times = [p.co.x for p in pts]
    if not times or any(abs(x-round(x)) > 1.e-5 for x in times):
        raise ValueError('请先将修正通道烘焙为整帧')
    a = int(max((x for x in times if x < left), default=times[0]))
    b = int(min((x for x in times if x > right), default=times[-1]))
    samples = {t: values.get(t, fc.evaluate(t)) for t in range(a, b+1)}
    for pt in pts:
        if pt.co.x <= a or pt.co.x >= b:
            hl, hr = pt.handle_left.copy(), pt.handle_right.copy()
            pt.handle_left_type = pt.handle_right_type = 'FREE'
            pt.handle_left, pt.handle_right = hl, hr
    for t, v in samples.items():
        pt = pts.insert(t, v, options={'FAST'})
        if t < b:
            pt.interpolation = 'CONSTANT' if t+1 in cuts else 'LINEAR'
    fc.update()


def _modify(sc, rig, act, slot, species, t):
    universal='family183' in act
    target = sc.ms184_bone if universal else getattr(sc, 'ms181_target_' + species)
    slider = not universal and species == riglib.BIRD and target in _LABEL
    if universal:
        pr=generic.extract(rig,species)
        if pr['family']!=act['family183'] or target not in pr['bones']:
            raise ValueError('请选择当前绑定已写入的控制骨')
    elif not slider and target not in riglib._controls(species):
        raise ValueError('非白名单控制骨')
    bone = rig.pose.bones[riglib.SLIDERS[target] if slider else target]
    mode = 'SLIDER' if slider else sc.ms181_patch_mode
    attr = 'rotation_quaternion' if mode == 'ROT' else 'location'
    if mode=='ROT' and bone.rotation_mode!='QUATERNION':
        if bone.rotation_mode=='AXIS_ANGLE':raise ValueError('不支持轴角控制')
        attr='rotation_euler'
    indices = (1,) if slider else range(4 if attr=='rotation_quaternion' else 3)
    bags = [bag for layer in act.layers for strip in layer.strips for bag in strip.channelbags
            if bag.slot_handle == slot.handle]
    if len(bags) != 1:
        raise ValueError('需要单层动作槽')
    curves = [bags[0].fcurves.find(bone.path_from_id(attr), index=i) for i in indices]
    if any(fc and fc.lock for fc in curves):
        raise ValueError('通道已锁定，请先解锁')
    if any(fc and fc.mute for fc in curves):
        raise ValueError('通道已静音，请先取消静音')
    if any(fc and fc.modifiers for fc in curves):
        raise ValueError('通道含修改器，请先检查动作')
    if mode == 'LOC':
        root = pr['slots']['root'] if universal else ('CTR_root' if species == riglib.CAT else 'root')
        # Retargeting can leave a single neutral key on an otherwise unwritten axis.
        if target != root and all(not fc or len(fc.keyframe_points) < (2 if universal else 1)
                                  for fc in curves):
            raise ValueError('该控制骨无位移通道，请改选局部旋转或切换至根骨')
    if any(not fc or not fc.keyframe_points for fc in curves):
        raise ValueError('通道缺失，请先检查动作')
    if universal and any(len(fc.keyframe_points)<2 for fc in curves):
        raise ValueError('该骨未写入此通道，请改选旋转或根位移')
    start, end = act['range181']
    off = t - sc.frame_current
    cuts = set(act.get('cuts180', [])) | set(act.get('cuts176', []))
    cuts.update(c+off for c in rig.get('cuts180', []))
    cuts.update(m.frame+off for m in sc.timeline_markers if m.camera)
    radius = sc.ms181_radius
    lo = max([t-radius, start, sc.frame_start+off] + [x for x in cuts if x <= t])
    hi = min([t+radius, end, sc.frame_end+off] + [x-1 for x in cuts if x > t])
    if not lo <= t <= hi:
        raise ValueError('当前帧不在编辑范围内')
    updates = {}
    for x in range(lo, hi+1):
        w = quick176.cosine(abs(x-t)/(radius+1))
        v = [fc.evaluate(x) for fc in curves]
        if mode == 'SLIDER':
            v = [min(.1, max(0., v[0]+w*.1*sc.ms181_slider_delta))]
        elif mode == 'ROT':
            delta=Euler([w*d for d in sc.ms181_angles]).to_quaternion()
            if attr=='rotation_euler':
                prev=Euler(v,bone.rotation_mode)
                v=(prev.to_quaternion() @ delta).to_euler(bone.rotation_mode,prev)
            else:
                v = Quaternion(v).normalized() @ delta
        else:
            v = [a+w*d for a, d in zip(v, sc.ms181_offset)]
        updates[x] = v
    for i, fc in enumerate(curves):
        _replace(fc, {x: v[i] for x, v in updates.items()}, cuts)
    return f'{target} · F{lo-off}–{hi-off}'


def edit(sc, species, restore=False):
    from .ui181 import target
    rig,_=target(sc,species)
    owner, t = _binding(sc, rig)
    old = owner.action
    identifier = owner.action_slot.identifier
    if restore:
        new = old.get(_BACK)
        if not isinstance(new, bpy.types.Action) or 'range181' not in new or new.name.startswith(riglib.FOLD):
            raise ValueError('没有可还原的 R187.1 快修')
    else:
        new = old.copy()
        new.use_fake_user = False
    try:
        slot = next(s for s in new.slots if s.identifier == identifier)
        if restore:
            msg = '已还原 · ' + new.name
        else:
            msg = _modify(sc, rig, new, slot, species, t)
            new[_BACK] = old
        owner.action = new
        owner.action_slot = slot
        rig.update_tag()
        sc.frame_set(sc.frame_current)
    except Exception:
        if owner.action != old:
            owner.action = old
            owner.action_slot = next(s for s in old.slots if s.identifier == identifier)
        if not restore and not new.users:
            bpy.data.actions.remove(new)
        raise
    return msg


class MS181_OT_patch(bpy.types.Operator):
    bl_idname = 'msfull160.patch181'
    bl_label = '生物动作局部快修'
    bl_options = {'REGISTER', 'UNDO'}
    species: bpy.props.StringProperty()
    restore: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        try:
            self.report({'INFO'}, edit(context.scene, self.species, self.restore))
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout, context, species):
    if species not in (riglib.CAT, riglib.BIRD):
        return
    box = layout.box()
    box.label(text='局部快修 · 当前镜头', icon='ACTION')
    sc = context.scene
    key = 'ms181_target_' + species
    from .ui181 import target
    rig,adapter=target(sc,species)
    if adapter is generic:
        box.prop_search(sc,'ms184_bone',rig.pose,'bones',text='目标骨')
        box.operator('ms181.run',text='使用选中姿态骨').op='bone'
    else:
        box.prop(sc, key)
    box.prop(sc, 'ms181_radius')
    if adapter is not generic and getattr(sc, key) in _LABEL:
        box.prop(sc, 'ms181_slider_delta')
    else:
        box.prop(sc, 'ms181_patch_mode', expand=True)
        box.prop(sc, 'ms181_angles' if sc.ms181_patch_mode == 'ROT' else 'ms181_offset')
    row = box.row(align=True)
    for label, restore in [('应用快修', False), ('还原上次', True)]:
        op = row.operator(MS181_OT_patch.bl_idname, text=label)
        op.species, op.restore = species, restore


def register():
    bpy.utils.register_class(MS181_OT_patch)
    scene = bpy.types.Scene
    for sp in (riglib.CAT, riglib.BIRD):
        setattr(scene, 'ms181_target_' + sp, bpy.props.EnumProperty(name='控制', items=_items(sp)))
    scene.ms184_bone = bpy.props.StringProperty(name='目标骨')
    scene.ms181_radius = bpy.props.IntProperty(name='前后影响帧数', min=0, max=90, default=6)
    scene.ms181_patch_mode = bpy.props.EnumProperty(items=[('ROT', '局部旋转', ''), ('LOC', '局部位移', '')])
    scene.ms181_angles = bpy.props.FloatVectorProperty(name='增量', subtype='EULER', unit='ROTATION')
    scene.ms181_offset = bpy.props.FloatVectorProperty(name='增量', subtype='TRANSLATION', unit='LENGTH')
    scene.ms181_slider_delta = bpy.props.FloatProperty(name='滑块增量', min=-1., max=1.)


def unregister():
    for key in ('target_QUADRUPED', 'target_AVIAN', 'radius', 'patch_mode', 'angles', 'offset', 'slider_delta'):
        delattr(bpy.types.Scene, 'ms181_' + key)
    del bpy.types.Scene.ms184_bone
    bpy.utils.unregister_class(MS181_OT_patch)


def jump(sc,rig,step):
    """Map action-local missing spans onto only the visible NLA strips."""
    ad=rig.animation_data
    if not ad or sc.is_nla_tweakmode:
        raise ValueError('请先写入动作并退出 NLA 微调')
    owners=[ad] if ad.action else [s for tr in ad.nla_tracks if ad.use_nla and not tr.mute
                for s in tr.strips if not s.mute and s.type=='CLIP']
    if any(tr.is_solo for tr in ad.nla_tracks): raise ValueError('请先取消轨道独奏')
    spans=[]
    covered=[]
    for owner in reversed(owners):
        gaps=owner.action.get('gaps184',()) if owner.action else ()
        if not gaps and owner==ad:continue
        off=0
        if owner!=ad:
            if owner.repeat!=1 or owner.scale!=1 or owner.use_reverse or owner.use_animated_time:
                raise ValueError('请先烘焙重映射条带')
            off=owner.frame_start-owner.action_frame_start
        for i in range(0,len(gaps),2):
            a,b=gaps[i]+off,gaps[i+1]+off
            if owner!=ad:a,b=max(a,owner.frame_start),min(b,owner.frame_end)
            pieces=[(round(a),round(b))] if a<=b else []
            for lo,hi in covered:
                pieces=[(i,j) for x,y in pieces for i,j in ((x,min(lo-1,y)),(max(hi+1,x),y)) if i<=j]
            spans.extend(pieces)
        if owner!=ad and owner.blend_type=='REPLACE':
            covered.append((round(owner.frame_start),round(owner.frame_end)))
    if not spans:return '当前角色没有记录的缺失段'
    t=sc.frame_current
    spans.sort(reverse=step<0)
    a,b=next(((a,b) for a,b in spans if (a-t)*step>0),spans[0])
    sc.frame_set(a)
    return f'缺失观测 F{a}–{b} · 共 {len(spans)} 段'
