"""R181 rig metadata and strictly scoped Blender animation channels."""
import json
import math
from pathlib import Path

FOLD = 'AquilaNipalensis_FoldWing'
BIRD = 'AVIAN'
CAT = 'QUADRUPED'
SLIDERS = {'wing_fold_L': 'CTR_Wing.L', 'wing_fold_R': 'CTR_Wing.R', 'tail_fan': 'CTR_tail'}


def _pairs(names):
    return [f'{n}.{side}' for n in names.split() for side in 'LR']


def _controls(species):
    if species == CAT:
        return ('CTR_root CTR_body_root_B CTR_gravity_b CTR_gravity_f CTR_neck_a CTR_neck_b CTR_head CTR_tail'.split()
                + ['CTR_tail_' + i for i in 'abcdefg']
                + _pairs('CTR_scapular FK_arm FK_forearm FK_palm_f FK_thigh FK_shin FK_palm_b CTR_leg_f CTR_leg_b CTR_ear'))
    if species == BIRD:
        return ('root CTR_body_root.B CTR_body_root CTR_spine_a CTR_spine_b CTR_spine_c CTR_Roll_Wing '
                'CTR_neck_a CTR_neck_b CTR_FK_neck_b CTR_FK_neck_c CTR_FK_neck_d CTR_Head_Rot CTR_Chin '
                'CTR_tail_a CTR_tail_b CTR_tail_c'.split()
                + _pairs('CTR_wing_a CTR_FK_wing_a CTR_FK_wing_b CTR_FK_wing_c upper_arm_fk forearm_fk hand_fk '
                         'hand_ik hand_heel_ik CTR_Lame CTR_toe_Rot'))
    raise ValueError(species)


def _switches(species):
    if species == CAT:
        return dict.fromkeys(_pairs('CTR_leg_f CTR_leg_b'), 'IK-FK')
    return dict.fromkeys(_pairs('upper_arm_parent'), 'IK_FK')


def _names(species):
    return sorted(set(_controls(species)) | set(_switches(species))
                  | (set(SLIDERS.values()) if species == BIRD else set()))


def profile(species):
    _controls(species)
    return json.loads((Path(__file__).parent / 'profiles' / (species + '.json')).read_text('utf-8'))


def find(sc, species):
    names = _names(species)
    matches = [o for o in sc.objects if o.type == 'ARMATURE' and all(n in o.pose.bones for n in names)]
    if len(matches) == 1:
        return matches[0]
    import bpy
    if bpy.context.active_object in matches:
        return bpy.context.active_object
    raise ValueError('请选择匹配的活动骨架 · VFX_GRACE_' + species)


def _vector(v):
    return [round(float(f), 8) for f in v]


def extract(rig, species):
    """Export rest-space transforms only. Never serialize pose keys, meshes or weights."""
    result = {}
    for n in _names(species):
        b = rig.pose.bones[n]
        result[n] = dict(head=_vector(b.bone.head_local), tail=_vector(b.bone.tail_local),
                         matrix=[_vector(row) for row in b.bone.matrix_local],
                         parent=b.parent.name if b.parent else None, rotation_mode=b.rotation_mode,
                         constraints=len(b.constraints))
    avian = species == BIRD
    sliders = {k: dict(bone=n, path='location', index=1, range=[0., 0.1])
               for k, n in SLIDERS.items()} if avian else {}
    return dict(schema=181, id='VFX_GRACE_' + species, species=species, forward='-Y', up='+Z',
                units='m', bones=result, fk_values=_fk_values(rig, species), switches=_switches(species), sliders=sliders,
                protected_actions=[FOLD] if avian else [], envelopes={},
                properties={'CTR_Head_Rot': ['FK-IK', 'Head_Follow']} if avian else {},
                read_only=[] if avian else ['CTR_spine', 'CTR_STRETCH_neck'])


def envelope(rig, species):
    """Evaluate local channels of the active action at integer source frames."""
    from mathutils import Quaternion
    ad = rig.animation_data
    curves = {(fc.data_path, fc.array_index): fc for layer in ad.action.layers
              for strip in layer.strips for bag in strip.channelbags if bag.slot_handle == ad.action_slot.handle
              for fc in bag.fcurves}
    start, end = ad.action.frame_range
    result = {}
    for n in _names(species):
        b = rig.pose.bones[n]
        result[n] = {}
        for attr in ('rotation_quaternion', 'location'):
            path = b.path_from_id(attr)
            channels = [curves.get((path, i)) for i in range(len(getattr(b, attr)))]
            values = []
            for t in range(math.floor(start), math.ceil(end) + 1):
                v = [fc.evaluate(t) if fc else default for fc, default in zip(channels, getattr(b, attr))]
                if attr == 'rotation_quaternion':
                    q = Quaternion(v).normalized()
                    v = (-q if q.w < 0 else q).to_exponential_map()
                values.append(v)
            key = 'rotvec' if attr == 'rotation_quaternion' else attr
            result[n][key] = [_vector(map(f, zip(*values))) for f in (min, max)]
    if species == CAT:
        for n, limits in _cat_limbs(rig, start, end).items():
            result[n]['rotvec'] = limits
    return result


def truth(sc, rig, profile):
    """Sample after sc.frame_set(). Inactive FK controls must not masquerade as joints."""
    import bpy
    obj = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    p = obj.pose.bones
    world = obj.matrix_world
    out = {}
    for name in profile['bones']:
        h = t = p[name]
        if name.startswith('FK_'):
            h = p['DEF_' + name[3:]]
            t = p[h.name[:-2] + '.001' + h.name[-2:]]
        elif name.startswith(('upper_arm_fk.', 'forearm_fk.', 'hand_fk.')):
            h = t = p['ORG_' + name.replace('_fk.', '.')]
        elif name in ('CTR_Head_Rot', 'CTR_head'):
            h = t = p['DEF_Head' if name == 'CTR_Head_Rot' else 'DEF_head']
        out[name] = list(world @ h.head)
        out[name + ':tail'] = list(world @ t.tail)
    if profile['species'] == BIRD:
        raw = {k: float(p[n].location[1]) for k, n in SLIDERS.items()}
        out['params_raw'] = raw
        out['params'] = {k: max(0., min(1., v * 10)) for k, v in raw.items()}
    return out


def _fk_values(rig, species):
    if species == BIRD:
        return dict.fromkeys(_switches(species), 1)
    # The cat's front and rear Copy Transforms drivers can have opposite polarity.
    drivers = {fc.data_path: fc.driver for fc in rig.animation_data.drivers}
    result = {}
    for n in _switches(species):
        part = ('arm' if '_f.' in n else 'thigh') + n[-2:]
        b = rig.pose.bones['MATCH_' + part]
        c = next(c for c in b.constraints if getattr(c, 'subtarget', '') == 'FK_' + part)
        drv = drivers[c.path_from_id('influence')]
        expr = drv.expression.replace(' ', '')
        var = drv.variables[0]
        if var.targets[0].data_path != rig.pose.bones[n].path_from_id() + '["IK-FK"]':
            raise ValueError('Unknown FK target ' + n)
        result[n] = {var.name: 1, '1-' + var.name: 0, '1.0-' + var.name: 0}[expr]
    return result


def _cat_limbs(rig, start, end):
    """The vendor keys IK. Convert evaluated MATCH transforms to FK-local rotations."""
    import bpy
    scene = bpy.context.scene
    old = scene.frame_current, scene.frame_subframe
    values = {n: [] for n in _controls(CAT) if n.startswith('FK_')}
    try:
        for t in range(math.floor(start), math.ceil(end) + 1):
            scene.frame_set(t)
            bones = rig.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones

            def applied(b):
                active = bones['MATCH_' + b.name[3:]] if b.name.startswith('FK_') else b
                return active.matrix.to_quaternion() @ active.bone.matrix_local.to_quaternion().inverted()

            for n, seq in values.items():
                b = bones[n]
                rest = b.bone.matrix_local.to_quaternion()
                q = rest.inverted() @ applied(b.parent).inverted() @ applied(b) @ rest
                seq.append((-q if q.w < 0 else q).to_exponential_map())
    finally:
        scene.frame_set(old[0], subframe=old[1])
    return {n: [_vector(map(f, zip(*seq))) for f in (min, max)] for n, seq in values.items()}




def _protect(rig, species):
    """Resolve protected actions from live constraints, never from external JSON."""
    if species != BIRD:
        return []
    from collections import Counter
    counts = Counter()
    actions = set()
    for b in rig.pose.bones:
        for c in b.constraints:
            if c.type == 'ACTION' and c.subtarget in SLIDERS.values() and c.target == rig:
                if not c.action or not c.action_slot or not c.action.name.startswith(FOLD):
                    raise ValueError('FoldWing 动作或槽位缺失 · ' + b.name)
                counts[c.subtarget] += 1
                actions.add(c.action)
    if counts != {'CTR_Wing.L': 288, 'CTR_Wing.R': 288, 'CTR_tail': 3}:
        raise ValueError('FoldWing 约束数量异常 · ' + str(counts))
    return actions


def _sample(motion, mode, first, last, target_fps):
    from mathutils import Quaternion
    frames = motion['frames']
    if mode != 'RANGE':
        first, last = 1, len(frames)
    last = last or len(frames)
    if not 1 <= first <= last <= len(frames):
        raise ValueError('源帧范围无效')
    source_fps = float(motion['fps'])
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError('源帧率无效')
    ratio = target_fps / source_fps
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError('帧率无效')
    steps = max(int(last > first), round((last - first) * ratio))
    if steps > 1048574:
        raise ValueError('目标动作过长')
    cuts = {i for i, f in enumerate(frames) if f.get('cut')}
    cuts.update(int(i) - 1 for i in motion.get('cuts', ()))
    missing = {i for lo,hi in motion.get('diagnostics',{}).get('missing_ranges',())
               for i in range(max(first,lo)-1,min(last,hi))}
    prev = first - 1
    for j in range(steps + 1):
        t = first - 1 + (last - first) * j / max(1, steps)
        a = math.floor(t)
        b = min(last - 1, a + 1)
        u = 0. if b in cuts else t - a
        src, dst = frames[a], frames[b]
        sample = dict(cut=any(k in cuts for k in range(prev + 1, a + 1)), ik_fk=src.get('ik_fk', 1))
        if motion.get('species') == BIRD:
            sample['ik_fk'] = (1-u)*sample['ik_fk'] + u*dst.get('ik_fk', 1)
        nearest = b if u >= .5 else a
        sample['missing184'] = nearest in missing or not frames[nearest].get('observed',True)
        sample['stance184'] = frames[nearest].get('stance',())
        sample['prone184'] = frames[nearest].get('prone184', False)
        prev = a
        for group in ('rotation', 'location', 'params'):
            sample[group] = {}
            for n, v in src.get(group, {}).items():
                w = dst.get(group, {}).get(n, v)
                if group == 'rotation':
                    if any(len(vec) != 4 or not 1.e-12 < sum(x*x for x in vec) < 1.e12 for vec in (v, w)):
                        raise ValueError('无效四元数 · ' + n)
                    value = Quaternion(v).normalized().slerp(Quaternion(w).normalized(), u)
                elif group == 'location':
                    if len(v) != 3 or len(w) != 3:
                        raise ValueError('无效位移 · ' + n)
                    value = [x + u * (y-x) for x, y in zip(v, w)]
                else:
                    value = v + u * (w-v)
                sample[group][n] = value
        yield sample


def _curve(bag, bone, attr, index, start, values, cuts, switch=False):
    path = bone.path_from_id() + (attr if attr.startswith('[') else '.' + attr)
    fc = bag.fcurves.new(path, index=index, group_name=bone.name)
    pts = fc.keyframe_points
    pts.add(len(values))
    for j, v in enumerate(values):
        if not math.isfinite(v):
            raise ValueError('非有限通道 · ' + path)
        pts[j].co = (start + j, v)
        pts[j].interpolation = 'CONSTANT' if switch or start + j + 1 in cuts else 'LINEAR'
    fc.update()


def _build(act, slot, rig, species, samples, start, motion):
    from mathutils import Quaternion
    bag = act.layers.new('MotionSync').strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    controls = _controls(species)
    cuts = {start + i for i, s in enumerate(samples) if s['cut']}
    if cuts:
        act['cuts180'] = sorted(cuts)
    for sample in samples:
        if species == BIRD:
            if not 0 <= sample['ik_fk'] <= 1:
                raise ValueError('IK/FK blend out of range')
        elif sample['ik_fk'] not in (0, 1):
            raise ValueError('IK/FK 开关须为 0 或 1')
        bad = (set(sample['rotation']) | set(sample['location'])) - set(controls)
        bad |= set(sample['params']) - (set(SLIDERS) if species == BIRD else set())
        if bad:
            raise ValueError('禁止写入 · ' + ', '.join(sorted(bad)))
    for n in controls:
        b = rig.pose.bones[n]
        if b.rotation_mode != 'QUATERNION':
            raise ValueError('控制骨非四元数 · ' + n)
        qs = []
        for s in samples:
            q = s['rotation'].get(n, Quaternion())
            if qs and q.dot(qs[-1]) < 0:
                q = -q
            qs.append(q)
        for i, values in enumerate(zip(*qs)):
            _curve(bag, b, 'rotation_quaternion', i, start, values, cuts)
        loc = [s['location'].get(n, (0., 0., 0.)) for s in samples]
        for i, values in enumerate(zip(*loc)):
            _curve(bag, b, 'location', i, start, values, cuts)
    # Fit only transforms on our private slot. Never feed vendor channels or sliders to R180.
    if motion.get('sparse') and len(samples) > 2:
        from .. import curves180
        scale = 2.31 if species == BIRD else .25
        fit = curves180.simplify(act, slot, cuts, scale, angle=motion.get('angle', 1.),
                                 percent=motion.get('percent', .25), gap=motion.get('gap', 4))
        act['fit181'] = list(map(float, fit))
    fks = _fk_values(rig, species)
    for n, prop in _switches(species).items():
        if prop not in rig.pose.bones[n]:
            raise ValueError(n + ' · ' + prop)
        values = ([s['ik_fk'] for s in samples] if species == BIRD else
                  [fks[n] if s['ik_fk'] else 1 - fks[n] for s in samples])
        _curve(bag, rig.pose.bones[n], '["' + prop + '"]', 0, start, values, cuts, species != BIRD)
    if species == BIRD:
        for k, n in SLIDERS.items():
            vs = [s['params'].get(k, 0.) for s in samples]
            if not all(math.isfinite(v) for v in vs):
                raise ValueError(k)
            values = [.1 * max(0., min(1., v)) for v in vs]
            _curve(bag, rig.pose.bones[n], 'location', 1, start, values, cuts)


def _baseline(rig, act, slot, undo):
    """Reset loose control channels only. Leave driven components and user props alone."""
    bag = act.layers[0].strips[0].channelbag(slot)
    keep = {(fc.data_path, fc.array_index) for fc in rig.animation_data.drivers}
    keep.update((fc.data_path, fc.array_index) for fc in bag.fcurves)
    for bone in rig.pose.bones:
        # Some VFX Grace pole targets and B-Bone tweak handles have no CTR prefix.
        if not bone.name.startswith(('CTR_', 'STRETCH_', 'FK_', 'hand_', 'toe_', 'claw_', 'root',
                                     'forearm_', 'upper_arm_')):
            continue
        rot = bone.rotation_mode
        attrs = {'location': (0.,)*3, 'scale': (1.,)*3}
        if rot == 'QUATERNION':
            attrs['rotation_quaternion'] = (1.,0.,0.,0.)
        elif rot == 'AXIS_ANGLE':
            attrs['rotation_axis_angle'] = (0.,0.,1.,0.)
        else:
            attrs['rotation_euler'] = (0.,)*3
        for name, rest in attrs.items():
            path = bone.path_from_id(name)
            v = getattr(bone, name)
            for i, value in enumerate(rest):
                if (path, i) not in keep and v[i] != value:
                    undo.append((bone, name, i, v[i]))
                    v[i] = value


def append_start(animations, fallback):
    """First integer frame after all active actions and unmuted NLA strips."""
    ends = []
    for ad in animations:
        if ad is None:
            continue
        if ad.action:
            ends.append(ad.action.frame_range[1])
        ends.extend(strip.frame_end for track in ad.nla_tracks if not track.mute
                    for strip in track.strips if not strip.mute)
    return math.floor(max(ends)) + 1 if ends else fallback


def write(sc, rig, profile, motion, mode='NEW', start=1, first=1, last=0):
    """Use a fresh slot. For frame edits, overlay a bounded strip on immutable source actions."""
    import bpy
    species = profile['species']
    if mode not in ('NEW', 'WRITE', 'APPEND', 'RANGE') or motion.get('species', species) != species:
        raise ValueError('动作模式或物种不匹配')
    if set(profile['bones']) != set(_names(species)) or any(n not in rig.pose.bones for n in _names(species)):
        raise ValueError('控制骨与模板不匹配')
    protected = _protect(rig, species)
    ad = rig.animation_data_create()
    old, old_slot = ad.action, ad.action_slot
    if ad.use_tweak_mode or old in protected:
        raise ValueError('请退出 NLA 微调或受保护动作')
    if mode == 'APPEND':
        start = append_start((ad,), start)
    fps = sc.render.fps / sc.render.fps_base
    # Validate the full solver output before creating any new Action.
    samples = list(_sample(motion, mode, first, last, fps))
    end = start + len(samples) - 1
    if start < -1048574 or end > 1048574:
        raise ValueError('目标帧超界')
    undo = []
    act = bpy.data.actions.new('MS184 | ' + rig.name)
    tracks = []
    original_time = sc.frame_current, sc.frame_subframe
    try:
        slot = act.slots.new('OBJECT', rig.name)
        from . import workflow184
        if species == CAT and motion.get('structure184') == 'HOOF':
            workflow184.hooves(samples,profile)
        _build(act, slot, rig, species, samples, start, motion)
        workflow184.metadata(act,samples,start,motion)
        act['range181'] = [start, end]
        if mode == 'NEW':
            ad.action = act
            ad.action_slot = slot
            _baseline(rig, act, slot, undo)
            act['neutralized_components182'] = len(undo)
        else:
            if not ad.use_nla or any(t.is_solo for t in ad.nla_tracks):
                raise ValueError('请启用 NLA 并取消独奏')
            def overlay(action, binding, label, extend):
                tr = ad.nla_tracks.new(prev=ad.nla_tracks[-1]) if ad.nla_tracks else ad.nla_tracks.new()
                tracks.append(tr)
                tr.name = label
                strip = tr.strips.new(label, math.floor(action.frame_range[0]), action)
                strip.action_slot = binding
                strip.extrapolation = extend
                strip.blend_type = 'REPLACE'
                strip.select = False
            if old:
                overlay(old, old_slot, 'Source | ' + old.name, 'HOLD')
                ad.action = None
            overlay(act, slot, act.name, 'NOTHING')
        for a in protected:
            a.use_fake_user = True
        if old and not old.library:
            old.use_fake_user = True
        sc.frame_end = max(sc.frame_end, end)
        sc.frame_set(start)
        return act
    except Exception:
        for bone, name, i, value in reversed(undo):
            getattr(bone, name)[i] = value
        for tr in reversed(tracks):
            ad.nla_tracks.remove(tr)
        if ad.action != old:
            ad.action = old
            if old:
                ad.action_slot = old_slot
        bpy.data.actions.remove(act)
        raise
    finally:
        if mode == 'NEW':
            sc.frame_set(original_time[0], subframe=original_time[1])


def audit(rig):
    """Read-only fingerprint for same-file before/save/reopen comparisons. No geometry exported."""
    from collections import Counter
    import hashlib
    import struct
    import bpy

    def digest(rows):
        h = hashlib.sha256()
        for row in rows:
            h.update(repr(row).encode('utf8') + b'\n')
        return h.hexdigest()

    def drivers(obj):
        return sorted((d.data_path, d.array_index, d.driver.type, d.driver.expression,
                       tuple((v.type, v.name, tuple((t.id.name if t.id else '', t.data_path, t.bone_target)
                                                   for t in v.targets)) for v in d.driver.variables))
                      for d in obj.animation_data.drivers) if obj.animation_data else []

    arm = drivers(rig)
    keys = sorted((k.name, line) for k in bpy.data.shape_keys for line in drivers(k))
    constraints = []
    actions = set()
    for b in rig.pose.bones:
        for c in b.constraints:
            if c.type == 'ACTION' and c.action and c.action.name.startswith(FOLD):
                constraints.append((b.name, c.name, c.subtarget, c.action.name,
                                    c.action_slot.identifier if c.action_slot else '', c.mute,
                                    c.target == rig, c.transform_channel, c.min, c.max))
                actions.add(c.action)
    curves = sorted((a.name, bag.slot_handle, fc.data_path, fc.array_index, len(fc.keyframe_points),
                     digest(tuple(pt.co) for pt in fc.keyframe_points)) for a in actions
                    for layer in a.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves)
    mods = []
    groups = entries = unbound = 0
    weights = hashlib.sha256()
    pack = struct.Struct('<IIf').pack
    for obj in sorted(bpy.data.objects, key=lambda x: x.name):
        for m in obj.modifiers:
            mods.append((obj.name, m.name, m.type))
            if m.type == 'SURFACE_DEFORM' and not m.is_bound:
                unbound += 1
        if obj.type != 'MESH' or not obj.vertex_groups:
            continue
        groups += len(obj.vertex_groups)
        weights.update(repr((obj.name, tuple(obj.vertex_groups.keys()), len(obj.data.vertices))).encode('utf8'))
        for vi, vertex in enumerate(obj.data.vertices):
            for membership in vertex.groups:
                entries += 1
                weights.update(pack(vi, membership.group, membership.weight))
    return dict(armature_drivers=len(arm), armature_sha256=digest(arm),
                shape_key_drivers=len(keys), shape_key_sha256=digest(keys),
                vertex_groups=groups, weight_entries=entries, weight_sha256=weights.hexdigest(),
                modifiers=dict(Counter(m[2] for m in mods)), modifiers_sha256=digest(mods),
                surface_deform_unbound=unbound, action_constraints=len(constraints),
                action_slots=dict(Counter(c[4] for c in constraints)),
                constraints_sha256=digest(sorted(constraints)), fold_curves=len(curves),
                fold_sha256=digest(curves), fold_fake_user=all(a.use_fake_user for a in actions))


def verify(before, after):
    changes = [k for k in before if k != 'fold_fake_user' and before[k] != after.get(k)]
    if not after['fold_fake_user']:
        changes.append('fold_fake_user')
    if after['surface_deform_unbound'] and 'surface_deform_unbound' not in changes:
        changes.append('surface_deform_unbound')
    return dict(ok=not changes, failed=changes)
