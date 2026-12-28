"""Per-shot coupled cubic fitting, adapted from 037d339 curve_fit/action_curves.

Keep the dense Action itself (including its slots and handles) as a persistent
backup. Only replace one animation binding. Never rewrite shared source data.
"""
from bisect import bisect_right
from collections import defaultdict
import math

import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty
import numpy as np

from . import quick176

BACKUP = 'ms180_dense_action'
OPTIONS = {
    'curve_target180': EnumProperty(name='动作来源', items=[
        ('AUTO', '自动', '唯一选中条带、活动动作或当前转写条带'),
        ('ACTIVE', '活动动作', '当前角色的活动动作'),
        ('SELECTED', '选中 NLA', '当前角色的单个选中条带'),
        ('WRITE', '转写 NLA', '当前帧对应的转写条带或唯一转写条带')]),
    'curve_angle180': FloatProperty(name='角度容差 (°)', default=2., min=.01, max=180.),
    'curve_pos180': FloatProperty(name='位置容差 (% 身高)', default=1.5, min=.001, max=100.),
    'curve_gap180': IntProperty(name='最小键距 (帧)', default=4, min=1,
        description='优先保持键距，切镜和超出误差容限的快速运动允许加密'),
}


def _target(c):
    rig = c.active_object
    if not rig or rig.type != 'ARMATURE' or not rig.animation_data:
        rig = quick176.rig_of(c)
    ad = rig and rig.animation_data
    if not ad:
        raise ValueError('请选择有动作的角色')
    mode = c.scene.curve_target180
    strips = [s for tr in ad.nla_tracks for s in tr.strips if s.type == 'CLIP' and s.action]
    selected = [s for s in strips if s.select]
    if mode in {'SELECTED', 'AUTO'} and len(selected) == 1:
        return rig, selected[0]
    if mode == 'SELECTED':
        raise ValueError('请在此角色的 NLA 中单选一个动作条带')
    if mode in {'ACTIVE', 'AUTO'} and ad.action:
        return rig, ad
    if mode == 'ACTIVE':
        raise ValueError('此角色没有活动动作')
    writes = [s for s in strips if 'cuts176' in s.action or s.action.get('ms180_write')
              or s.action.name.startswith('MS180 |')]
    now = [s for s in writes if s.frame_start <= c.scene.frame_current <= s.frame_end]
    if len(now or writes) == 1:
        return rig, (now or writes)[0]
    raise ValueError('请单选一个 NLA 条带或定位到唯一转写片段')


def _cuts(sc, rig, owner):
    action = owner.action
    cuts = set(action.get('cuts176', ())) | set(action.get('cuts180', ()))
    scene = set(rig.get('cuts180', ())) | {m.frame for m in sc.timeline_markers if m.camera}
    if owner == rig.animation_data:
        cuts.update(scene)
    else:
        if owner.use_animated_time or owner.use_reverse or owner.repeat != 1:
            raise ValueError('请先烘焙变速、倒放或重复的 NLA 条带')
        for f in scene:
            if owner.frame_start < f <= owner.frame_end:
                cuts.add(owner.action_frame_start + (f - owner.frame_start) / owner.scale)
    lo, hi = action.frame_range
    return sorted({round(f, 5) for f in cuts if lo + 1 <= f <= hi})


def _height(rig):
    # Pose channels are in armature space. Match quick176's rest endpoints.
    bones = rig.data.bones
    if 'head.x' in bones and 'foot.l' in bones:
        return (bones['head.x'].tail_local - bones['foot.l'].head_local).length
    from .mapping180 import mapping
    names = mapping(rig)
    if all(names[k] and names[k] in bones for k in ('head','foot_l','foot_r')):
        base = (bones[names['foot_l']].head_local + bones[names['foot_r']].head_local) * .5
        return (bones[names['head']].head_local - base).length
    z = [p.z for b in bones for p in (b.head_local, b.tail_local)]
    return max(z) - min(z) if z else 0.


def _errors(truth, fit, kind):
    if kind == 'rotation_quaternion':
        lengths = np.linalg.norm(truth, axis=1) * np.linalg.norm(fit, axis=1)
        dot = np.abs((truth * fit).sum(axis=1)) / np.maximum(lengths, 1e-15)
        return np.degrees(2 * np.arccos(np.minimum(1., dot)))
    if kind == 'rotation_euler':
        # Sum bounds the composed rotation error for any Euler order.
        return np.degrees(np.abs(truth - fit).sum(axis=1))
    return np.linalg.norm(truth - fit, axis=1)


def _segment(t, y):
    """Solve both inner control points together, regularized toward the chord."""
    u = ((t - t[0]) / (t[-1] - t[0]))[:, None]
    v = 1 - u
    basis = np.hstack((3 * v*v*u, 3 * v*u*u))
    ends = v**3 * y[0] + u**3 * y[-1]
    chord = np.array([(2*y[0]+y[-1])/3, (y[0]+2*y[-1])/3])
    reg = 1e-5
    h = np.linalg.solve(basis.T @ basis + reg*np.eye(2),
                        basis.T @ (y - ends) + reg*chord)
    pad = .15 * np.ptp(y, axis=0) if len(t) > 5 else 0.
    h = np.clip(h, y.min(axis=0)-pad, y.max(axis=0)+pad)
    return h, ends + basis @ h


def _fit(t, y, stops, kind, tol, gap):
    # t contains every integer frame, original key and both sides of each cut.
    # Never flip quaternion signs at endpoints: retain the exact keyed values.
    handles = {}
    start = 0
    stack = []
    for stop in sorted(stops):
        stack.append((start, stop))
        start = stop + 1
    stack.append((start, len(t)-1))
    while stack:
        a, b = stack.pop()
        handles.setdefault(a, [None, None])
        handles.setdefault(b, [None, None])
        if a == b:
            continue
        h, fit = _segment(t[a:b+1], y[a:b+1])
        err = _errors(y[a:b+1], fit, kind)
        if b > a+1 and err[1:-1].max() > .999*tol:
            split = a + 1 + int(err[1:-1].argmax())
            left = t.searchsorted(t[a]+gap)
            right = t.searchsorted(t[b]-gap, side='right') - 1
            if left <= right:
                split = max(left, min(right, split))
            stack.extend(((a, split), (split, b)))
            continue
        dt = (t[b]-t[a])/3
        handles[a][1] = (t[a]+dt, h[0])
        handles[b][0] = (t[b]-dt, h[1])
    return handles


def _samples(fcs, times):
    return np.array([[fc.evaluate(float(t)) for fc in fcs] for t in times])


def _write(fcs, t, y, handles, stops):
    indices = sorted(handles)
    for j, fc in enumerate(fcs):
        points = fc.keyframe_points
        points.clear()
        points.add(len(indices))
        for p, i in zip(points, indices):
            p.co = t[i], y[i, j]
            p.interpolation = 'CONSTANT' if i in stops else 'BEZIER'
            p.handle_left_type = p.handle_right_type = 'FREE'
            left, right = handles[i]
            p.handle_left = (left[0], left[1][j]) if left else p.co
            p.handle_right = (right[0], right[1][j]) if right else p.co
        fc.update()


def _guard(fc, cuts):
    lo, hi = fc.range()
    active = [x for x in cuts if lo <= x-1 and x <= hi]
    if not active or fc.mute:
        return
    if fc.lock or fc.modifiers or not fc.keyframe_points:
        raise ValueError('请先烘焙修改器并解除曲线锁定')
    pts = fc.keyframe_points
    # Insert guard keys in the crossing interval only. Preserve the original
    # handles elsewhere and validate every integer sample after insertion.
    frames = [p.co.x for p in pts]
    grid = set()
    for x in active:
        a = frames[bisect_right(frames, x-1)-1]
        b = next(f for f in frames if f >= x)
        if fc.evaluate(a) != fc.evaluate(b) or any(p.handle_right.y != p.co.y or p.handle_left.y != p.co.y for p in pts):
            grid.update(range(math.ceil(a), math.floor(b)+1))
        grid.update((x-1, x))
    samples = {f: fc.evaluate(f) for f in grid if not any(x-1 < f < x for x in active)}
    handles = [(p.handle_left[:], p.handle_right[:]) for p in pts]
    for p, (left, right) in zip(pts, handles):
        p.handle_left_type = p.handle_right_type = 'FREE'
        p.handle_left, p.handle_right = left, right
    for i in reversed(range(len(frames))):
        if any(x-1 < frames[i] < x for x in active):
            pts.remove(pts[i], fast=True)
    for f in sorted(samples.keys() - set(frames)):
        pts.insert(f, samples[f], options={'FAST'}).interpolation = 'LINEAR'
    for p in pts:
        if any(abs(p.co.x - (x-1)) < 1e-4 for x in active):
            p.interpolation = 'CONSTANT'
    fc.update()
    if any(fc.evaluate(f) != v for f, v in samples.items()):
        raise ValueError('切镜保护校验失败 · ' + fc.data_path)


def simplify(action, slot, cuts, height, angle=2., percent=1.5, gap=4):
    cuts = sorted(set(cuts))
    if any(b-a < 1 for a, b in zip(cuts, cuts[1:])):
        raise ValueError('切镜间距不足一个动作帧，请先烘焙条带')
    bags = [bag for layer in action.layers for st in layer.strips
            for bag in st.channelbags if bag.slot_handle == slot.handle]
    if len(bags) != 1:
        raise ValueError('请先将动作槽烘焙为单层关键帧')
    curves = list(bags[0].fcurves)
    def count():
        return sum(len(fc.keyframe_points) for fc in curves)

    before = count()
    groups = defaultdict(list)
    for fc in curves:
        groups[fc.data_path].append(fc)
    peak_angle = peak_pos = 0.
    processed = 0
    edges = {f for cut in cuts for f in (cut-1, cut)}
    for path, fcs in groups.items():
        kind = path.split('.')[-1]
        if kind not in {'location', 'rotation_euler', 'rotation_quaternion'}:
            # Switches and custom properties have no angular or length units.
            # Only guard cuts, with no lossy compression of their values.
            for fc in fcs:
                _guard(fc, cuts)
            continue
        fcs.sort(key=lambda fc: fc.array_index)
        if kind == 'rotation_quaternion' and len(fcs) != 4:
            raise ValueError('四元数通道不完整，请先烘焙动作')
        if any(fc.lock or fc.mute or fc.modifiers or not fc.keyframe_points for fc in fcs):
            raise ValueError('请先烘焙修改器并解除曲线锁定和静音')
        times = {p.co.x for fc in fcs for p in fc.keyframe_points}
        if len(times) < 2:
            continue
        lo, hi = min(times), max(times)
        bounds = sorted(x for x in edges if lo <= x <= hi)
        # A subframe key inside the one-frame step would invalidate CONSTANT.
        grid = times | set(bounds) | set(range(math.ceil(lo), math.floor(hi)+1))
        active = [x for x in cuts if lo <= x-1 and x <= hi]
        t = np.array(sorted(f for f in grid
                            if (i := bisect_right(active, f)) == len(active) or f <= active[i]-1))
        stops = {int(t.searchsorted(x-1)) for x in active}
        y = _samples(fcs, t)
        tol = percent*height/100 if kind == 'location' else angle
        if tol <= 0 or not math.isfinite(tol) or not np.isfinite(y).all():
            raise ValueError('请检查身高与关键帧数值')
        handles = _fit(t, y, stops, kind, tol, gap)
        if not stops and len(handles)*len(fcs) >= sum(len(fc.keyframe_points) for fc in fcs):
            continue
        _write(fcs, t, y, handles, stops)
        actual = _samples(fcs, t)
        err = float(_errors(y, actual, kind).max())
        indices = [int(t.searchsorted(x)) for x in bounds]
        if not math.isfinite(err) or err > tol or not np.array_equal(y[indices], actual[indices]):
            raise ValueError(f'写回校验失败，已保留原动作 · {path}')
        if kind == 'location':
            peak_pos = max(peak_pos, 100*err/height)
        else:
            peak_angle = max(peak_angle, err)
        processed += len(fcs)
    if not processed:
        raise ValueError('没有可简化的位移或旋转曲线')
    if count() >= before:
        raise ValueError('在当前容差与切镜约束下无法减少关键帧')
    return before, count(), peak_angle, peak_pos


def edit(c, restore=False):
    rig, owner = _target(c)
    sc = c.scene
    old = owner.action
    if sc.is_nla_tweakmode or old.library or rig.library or not owner.action_slot:
        raise ValueError('请使用本地动作并退出 NLA 微调模式')
    ident = owner.action_slot.identifier
    backup = old.get(BACKUP)
    if restore:
        if not backup:
            raise ValueError('当前动作没有简化备份')
        new = backup
        msg = '已还原 · ' + backup.name
    else:
        if backup:
            raise ValueError('请先还原原始动作再调整容差')
        cuts = _cuts(sc, rig, owner)
        new = old.copy()
        new.use_fake_user = False
    def assign(action):
        owner.action = action
        owner.action_slot = next(slot for slot in action.slots if slot.identifier == ident)
        rig.update_tag()
    fake = old.use_fake_user
    try:
        if not restore:
            old.use_fake_user = True
            new[BACKUP] = old
            if old.name.startswith('MS180 |'):
                new['ms180_write'] = True
            new.name = 'MS · 稀疏 · ' + old.name
            slot = next(s for s in new.slots if s.identifier == ident)
            n, m, angle, pct = simplify(new, slot, cuts, _height(rig), sc.curve_angle180,
                                        sc.curve_pos180, sc.curve_gap180)
            msg = (f'{n} → {m} 键 · 减少 {100*(1-m/n):.1f}% · '
                   f'最大误差 {angle:.3f}° / {pct:.3f}% 身高')
        assign(new)
    except Exception:
        if owner.action != old:
            assign(old)
        if not restore:
            old.use_fake_user = fake
            if not new.users:
                bpy.data.actions.remove(new)
        raise
    return msg


class MS180_OT_curves(bpy.types.Operator):
    bl_idname = 'msfull160.curves180'
    bl_label = '简化为稀疏贝塞尔曲线'
    bl_options = {'REGISTER', 'UNDO'}
    restore: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, c):
        try:
            self.report({'INFO'}, edit(c, self.restore))
        except (RuntimeError, ValueError, StopIteration) as exc:
            self.report({'WARNING'}, str(exc) or '动作槽不匹配')
            return {'CANCELLED'}
        return {'FINISHED'}


classes = [MS180_OT_curves]


def draw(layout, c):
    box = layout.box()
    box.prop(c.scene, 'curve_target180')
    try:
        _, owner = _target(c)
        box.label(text=owner.action.name, icon='ACTION')
    except ValueError as exc:
        box.label(text=str(exc), icon='INFO')
    for field in ('curve_angle180', 'curve_pos180', 'curve_gap180'):
        box.prop(c.scene, field)
    box.operator(MS180_OT_curves.bl_idname, icon='IPO_BEZIER').restore = False
    box.operator(MS180_OT_curves.bl_idname, text='一键还原原始动作', icon='LOOP_BACK').restore = True
