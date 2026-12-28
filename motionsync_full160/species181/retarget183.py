"""Animal adapters. Targets use their own rest axes, proportions and constraints.

Only the canonical source's abstract rest data and its motion channels are read.
The batch loader replaces the current file and is restricted to Blender background.
"""
import hashlib
import math
from pathlib import Path

from . import rig181 as base


def load_target(filepath):
    import bpy
    if not bpy.app.background:
        raise RuntimeError('仅允许在后台批处理进程中加载目标文件')
    p = Path(filepath).resolve(strict=True)
    if p.suffix.lower() == '.blend':
        bpy.ops.wm.open_mainfile(filepath=str(p), load_ui=False, use_scripts=False)
    elif p.suffix.lower() in {'.glb', '.gltf'}:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(p))
    else:
        raise ValueError(p.suffix)
    rig = find(bpy.context.scene)
    if not rig:
        raise ValueError('未识别的目标骨架')
    return rig


def _slots(rig):
    names = set(rig.pose.bones.keys())
    bird = False
    if {'root', 'torso', 'thigh_parent.L', 'foot_ik.L'} <= names or (
            {'root', 'torso', 'thigh_parent.L', 'hind_foot_ik.L'} <= names):
        bird = 'Wing.L' in names
        family = 'RIGIFY_AVIAN' if bird else 'RIGIFY_QUADRUPED'
        s = dict(root='root', hips='hips', chest='chest', neck=['neck'], head='head')
        horse = 'hind_foot_ik.L' in names
        if bird:
            s['tail'] = ['spine_master.002']
        else:
            s['tail'] = ['tail_master.001' if horse else 'spine_master.003']
        for side in 'LR':
            end = '.' + side
            s['rear'+side] = ('hind_foot_ik' if horse else 'foot_ik') + end
            s['rear_switch'+side] = 'thigh_parent' + end
            if bird:
                s['wing'+side] = [n+end for n in ('Wing', 'Wing.001', 'Wing.002')]
            else:
                s['front'+side] = ('forefoot_ik' if horse else 'front_foot_ik') + end
                s['front_switch'+side] = ('upper_arm_parent' if horse else 'front_thigh_parent') + end
    elif 'DRV_root' in names:
        bird = 'DRV_wing_1_L' in names
        family = 'MESH2MOTION_AVIAN' if bird else 'MESH2MOTION_QUADRUPED'
        horse = 'DRV_pelvis' in names
        prefix = '' if horse else 'DRV_'
        s = dict(root='DRV_root', hips='DRV_pelvis' if horse else ('DRV_hips' if bird else 'CTRL_Hips'),
                 chest=prefix+'spine_'+('1' if bird else '2'), head=prefix+'head',
                 neck=[prefix+'spine_'+str(i) for i in ((2, 3) if bird else (4, 5))],
                 tail=[prefix+'tail_'+str(i) for i in range(1, 5) if prefix+'tail_'+str(i) in names])
        for side in 'LR':
            if bird:
                s['wing'+side] = [f'DRV_wing_{i}_{side}' for i in (1, 2, 3)]
                s['rear'+side] = 'CTRL_Leg_' + side
            elif horse:
                s['front'+side] = 'DRV_front_target_' + side.lower()
                s['rear'+side] = 'DRV_back_target_' + side.lower()
            else:
                s['front'+side] = 'CTRL_Front_Leg_' + side
                s['rear'+side] = 'CTRL_Back_Leg_' + side
    elif {'Body', 'FrontUpperLeg.L', 'IKBackLeg.R', 'BackLeg.L'} <= names:
        family = 'QUATERNIUS_GLB'
        s = dict(root='Body', hips='Back', chest='Torso2', neck=['Neck1', 'Neck2'], head='Head',
                 tail=[f'Tail{i}' for i in range(1, 9) if f'Tail{i}' in names])
        for side in 'LR':
            s['front'+side] = [n+'.'+side for n in ('FrontUpperLeg', 'FrontLowerLeg', 'IKFrontLeg')]
            s['rear'+side] = [n+'.'+side for n in ('BackLeg', 'BackUpperLeg', 'BackLowerLeg', 'IKBackLeg')]
    elif {'_rootJoint', 'b_Hip_01'} <= names:
        family = 'KHRONOS_GLB'
        lookup = {n.rsplit('_', 1)[0]: n for n in names}
        s = dict(root='_rootJoint', hips='b_Hip_01', chest='b_Spine02_03',
                 neck=['b_Neck_04'], head='b_Head_05', tail=[lookup.get('b_Tail0'+i) for i in '123'])
        for side, prefix in (('L', 'b_Left'), ('R', 'b_Right')):
            s['front'+side] = [lookup.get(prefix+n) for n in ('UpperArm', 'ForeArm', 'Hand')]
            s['rear'+side] = [lookup.get(prefix+n) for n in ('Leg01', 'Leg02', 'Foot01', 'Foot02')]
    else:
        return None
    if any(n not in names for n in _names(s)):
        return None
    return family, base.BIRD if bird else base.CAT, s


def _names(slots):
    return {n for v in slots.values() for n in (v if isinstance(v, list) else [v])}


def find(sc, species=None):
    import bpy
    matches = []
    for obj in sc.objects:
        if obj.type == 'ARMATURE':
            data = _slots(obj)
            if data and species in (None, data[1]):
                matches.append(obj)
    if len(matches) > 1:
        if bpy.context.active_object in matches:
            return bpy.context.active_object
        raise ValueError('请选择目标骨架')
    return matches[0] if matches else None


def extract(rig, species=None):
    data = _slots(rig)
    if not data or species not in (None, data[1]):
        raise ValueError('目标绑定与物种不匹配')
    family, species, slots = data
    bones = {}
    for n in sorted(_names(slots)):
        b = rig.pose.bones[n]
        bones[n] = dict(matrix=[list(row) for row in b.bone.matrix_local],
                        head=list(b.bone.head_local), tail=list(b.bone.tail_local),
                        parent=b.parent.name if b.parent else None, rotation_mode=b.rotation_mode)
    sliders = {}
    if family == 'MESH2MOTION_AVIAN':
        for side in 'LR':
            prop = 'wing_fold_'+side.lower()
            if prop not in rig.pose.bones[slots['root']]:
                raise ValueError('缺少折翼控制属性 ' + prop)
            sliders['wing_fold_'+side] = dict(bone=slots['root'], prop=prop, range=[0., 1.])
    return dict(schema=183, id=family, family=family, species=species, slots=slots, bones=bones,
                sliders=sliders, protected_actions=sorted({c.action.name for b in rig.pose.bones
                    for c in b.constraints if c.type == 'ACTION' and c.action}))


def _leg(points, offset, sole, up, stance, lowering=None):
    """Solve in the rest bend plane, keeping the hock articulated and lengths fixed."""
    from mathutils import Quaternion, Vector
    a, b, c = points[:3]
    ab, bc = b-a, c-b
    u, v = ab.length, bc.length
    # The hoof and distal hock should follow swing without erasing the knee bend.
    swing = (points[-1]-a).rotation_difference(points[-1]+offset-a)
    hock = Quaternion().slerp(swing, .68).slerp(sole, .22)
    delta = points[-1] + offset - a - hock @ (points[-1]-c)
    limit = .9998*(u+v)
    # Near the floor relax excessive horizontal stride before lifting a
    # supporting paw. Preserve the requested Z component whenever reachable.
    vertical = delta.dot(up)
    horizontal = delta - up*vertical
    if lowering is not None:
        reach = math.sqrt(max(0., limit**2 - min(horizontal.length, .79*limit)**2))
        lowering.append(max(0., -vertical-reach+.007*limit)*stance)
        return
    # In swing, replace hard extension with a soft knee just before
    # maximum reach. Keep the planted solution and target bone lengths.
    if stance < 1. and delta.length > .935*limit:
        start = .935*limit
        reach = start + .06*limit*math.tanh((delta.length-start)/(.06*limit))
        delta = delta.lerp(delta.normalized()*reach, (1.-stance)**2)
    if delta.length > limit and stance:
        z = max(-limit, min(limit, vertical))
        projected = up*z + horizontal.normalized()*math.sqrt(max(0., limit**2-z*z))
        delta = delta.lerp(projected, stance)
    d = max(abs(u-v)+1.e-6, min(delta.length, limit))
    axis = delta.normalized() if delta.length > 1.e-7 else (c-a).normalized()
    mid = (u*u-v*v+d*d)/(2*d)
    pole = ab - (c-a).normalized()*ab.dot((c-a).normalized())
    if pole.length < .001*u:
        pole = Vector((0., 1., 0.))
    pole = (c-a).rotation_difference(axis) @ pole.normalized()
    knee = axis*mid + pole*math.sqrt(max(0., u*u-mid*mid))
    q1 = ab.rotation_difference(knee)
    q2 = bc.rotation_difference(axis*d-knee)
    result = [q1, q1.inverted() @ q2]
    if len(points) > 3:
        result.append(q2.inverted() @ hock)
    endpoint = a + axis*d + hock @ (points[-1]-c)
    return result, endpoint, (hock if len(points) > 3 else q2).inverted() @ sole


def _resting_leg(points, sink, height, offset):
    """Fold in the sagittal plane, deriving floor reach from bind lengths."""
    from mathutils import Quaternion, Vector
    front = len(points)==3
    ankle = points[-1].z
    # Plant the elbow and hock near the ankle plane. Bend the knee forward.
    levels = [ankle] if front else [ankle+.065*height,ankle]
    levels.append(ankle)
    signs = [1,-1] if front else [-1,1,-1]
    last = Quaternion()
    foot = points[0]+sink
    turns = []
    for i,(level,sign) in enumerate(zip(levels,signs)):
        bone = points[i+1]-points[i]
        dz = max(-.96*bone.length,min(.96*bone.length,level-foot.z))
        dx = max(-.28*bone.length,min(.28*bone.length,offset.x)) if i==0 else 0.
        dy = sign*math.sqrt(max(0.,bone.length**2-dz**2-dx**2))
        segment = Vector((dx,dy,dz))
        turn = bone.rotation_difference(segment)
        turns.append(last.inverted() @ turn)
        foot = foot+segment
        last = turn
    return turns,foot-sink,last.inverted()


def _fk_skin(rig, slots, rest):
    # Rest-space offsets in the same world units as the FK solver. A paw
    # joint can sit well above the sole, even on a nominally flat bind pose.
    import bpy
    paws = {slots[k+side][-1]: [] for k in ('front', 'rear') for side in 'LR'}
    chains = {'tail': slots['tail'], 'neck': slots['neck'] + [slots['head']]}
    skin = {k: [] for k in chains}
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or obj.hide_render or obj.find_armature() != rig:
            continue
        names = [g.name for g in obj.vertex_groups]
        world = obj.matrix_world
        for v in obj.data.vertices:
            weights = [(names[g.group], g.weight) for g in v.groups if g.weight > 0.]
            if not weights:
                continue
            n = max(weights, key=lambda item: item[1])[0]
            if n in paws:
                paws[n].append(world @ v.co - rest[n])
            for key, chain in chains.items():
                if n in chain:
                    local = [(k, w) for k, w in weights if k in chain]
                    total = sum(w for _, w in local)
                    skin[key].append([(k, w / total, world @ v.co - rest[k]) for k, w in local])
    return paws, skin


def _chain_clearance(chain, turns, rest, skin, up, base_z, direction):
    # Transform the weighted vertices relative to the first joint.
    # Pitch only that joint, so torso height and airborne arcs are unchanged.
    from mathutils import Quaternion, Vector
    heads, axes = {}, {}
    pos, axis = Vector(), Quaternion()
    for i, n in enumerate(chain):
        if i:
            pos = pos + axis @ (rest[n] - rest[chain[i-1]])
        axis = axis @ turns[i]
        heads[n], axes[n] = pos, axis
    side = Vector((0., direction, 0.)).cross(up).normalized()
    along = up.cross(side)
    angle = 0.
    for weights in skin:
        point = Vector()
        for n, w, offset in weights:
            point += w * (heads[n] + axes[n] @ offset)
        z = up.dot(point)
        if z < 0.:
            y = along.dot(point)
            radius = math.hypot(y, z)
            if radius > max(0., base_z):
                limit = math.asin(max(-1., min(1., -base_z / radius)))
                angle = max(angle, limit - math.atan2(z, y))
    if angle and side.length_squared:
        turns[0] = Quaternion(side, angle) @ turns[0]


def _solve(rig, profile, samples, lowering=None):
    from mathutils import Matrix, Vector, Quaternion
    family, s = profile['family'], profile['slots']
    bird = profile['species'] == base.BIRD
    src = base.profile(profile['species'])['bones']
    src_basis = {n: Matrix(b['matrix']).to_quaternion() for n, b in src.items()}
    world = rig.matrix_world
    rest = {n: world @ Vector(b['head']) for n, b in profile['bones'].items()}
    axes = {n: (world @ Matrix(b['matrix'])).to_quaternion() for n, b in profile['bones'].items()}
    size = world.to_scale()
    scale = sum(size)/3
    if scale < 1.e-7 or max(size)-min(size) > .001*scale:
        raise ValueError('需要等比缩放的目标骨架')
    root = s['root']
    root_src = 'root' if bird else 'CTR_root'
    # Translation is measured in body heights. Rotate around the source root
    # pivot converted to destination proportions, not the target object's origin.
    origin = world.translation
    src_pivot = Vector(src[root_src]['head'])
    ref = 'CTR_spine_a' if bird else 'CTR_gravity_b'
    ratio = (rest[s['hips']]-origin).z / src[ref]['head'][2]
    if ratio <= 0:
        raise ValueError('目标骨架需要世界坐标 Z 向上、-Y 向前')
    pivot = origin + src_pivot*ratio
    identity, zero = Quaternion(), Vector((0., 0., 0.))
    glb = family.endswith('_GLB')
    up_world = Vector((0., 0., 1.))
    height = ratio*src[ref]['head'][2]
    if glb and lowering is None:
        # Estimate the common body correction from the worst supporting leg.
        # Spread it over adjacent frames with a bounded vertical velocity.
        offsets = []
        list(_solve(rig, profile, samples, offsets))
        for indices in (range(1, len(offsets)), range(len(offsets)-2, -1, -1)):
            for i in indices:
                j = i-indices.step
                if not samples[max(i,j)]['cut']:
                    offsets[i] = max(offsets[i], offsets[j]-.036*height)
    fk = family == 'KHRONOS_GLB'
    # Quaternius feet use IK targets but its weighted tail is an FK chain.
    if glb and lowering is None:
        paws, skin = _fk_skin(rig, s, rest)
    for frame, sample in enumerate(samples):
        needs = []
        out = {}
        def rot(n):
            m = src_basis[n]
            return m @ sample['rotation'].get(n, identity) @ m.inverted()

        def loc(n):
            return src_basis[n] @ Vector(sample['location'].get(n, zero)) * ratio

        def put(n, q=None, offset=None):
            axis = axes[n].inverted()
            if q is not None:
                out[n, 'rotation_quaternion'] = axis @ q @ axes[n]
            if offset is not None:
                out[n, 'location'] = (axis @ offset) / scale

        q = rot(root_src)
        shift = loc(root_src)
        up = q.inverted() @ up_world
        if not bird:
            back, front = loc('CTR_gravity_b'), loc('CTR_gravity_f')
            sink = (back+front)*.5
            # On simple game rigs the proximal leg chains directly inherit the
            # torso. Keep the trunk rigid and account for sink in the IK solve.
            if glb:
                if lowering is None:
                    sink -= up*offsets[frame]
                shift += q @ sink
            else:
                put(s['hips'], rot('CTR_gravity_b'), back)
                put(s['chest'], rot('CTR_gravity_f'), front)
            neck = rot('CTR_neck_a') @ rot('CTR_neck_b')
            tail = [rot('CTR_tail') @ rot('CTR_tail_a')] + [rot('CTR_tail_'+i) for i in 'bcdefg']
        else:
            put(s['chest'], rot('CTR_spine_a') @ rot('CTR_spine_b') @ rot('CTR_spine_c'))
            neck = rot('CTR_neck_a')
            tail = [rot('CTR_tail_'+i) for i in 'abc']
        put(root, q, shift + (pivot-rest[root]) - q @ (pivot-rest[root]))
        def put_chain(key, chain, turns):
            if glb and lowering is None and (fk or key == 'tail') and skin[key]:
                base_z = (pivot + shift + q @ (rest[chain[0]] - pivot) - origin).z
                _chain_clearance(chain, turns, rest, skin[key], up, base_z - .001*height,
                                 1. if key == 'tail' else -1.)
            for n, turn in zip(chain, turns):
                put(n, turn)

        count = len(s['neck'])
        head = rot('CTR_Head_Rot' if bird else 'CTR_head')
        put_chain('neck', s['neck'] + [s['head']], [identity.slerp(neck, 1/count)]*count + [head])
        # Rigify's tail master propagates to the entire tail chain.
        count = len(s['tail'])
        put_chain('tail', s['tail'], [tail[i*len(tail)//count] for i in range(count)])
        for side in 'LR':
            end = '.' + side
            if bird:
                fold = max(0., min(1., sample['params'].get('wing_fold_'+side, 0.)))
                if profile['sliders']:
                    out[root, '["wing_fold_'+side.lower()+'"]'] = (fold,)
                for i, n in enumerate(s['wing'+side]):
                    wing = rot('CTR_FK_wing_'+'abc'[i]+end)
                    if not profile['sliders']:
                        # Rigify has no fold action. Fold into a Z in plan view:
                        # elbow aft, wrist forward, primary feathers aft.
                        ang = (1.34, -2.46, 2.52)[i] * fold * (1 if side == 'L' else -1)
                        wing = Quaternion((0., 0., 1.), ang) @ wing
                    put(n, wing)
            for key in (('rear',) if bird else ('rear', 'front')):
                target = s[key+side]
                if bird:
                    delta = loc('hand_ik'+end)
                    sole = Quaternion()
                    # Map leg reach independently from wingspan. Rebuild the
                    # moving ankle from canonical FK when the bird is airborne.
                    reach = (rest[s['hips']]-rest[target]).z
                    leg_scale = reach / src['upper_arm_fk'+end]['head'][2]
                    delta *= leg_scale/ratio
                    blend = sample['ik_fk']
                    if not 0. <= blend <= 1.:
                        raise ValueError('IK/FK blend out of range')
                    if blend:
                        a, b, c = [Vector(src[n+end]['head']) for n in
                                   ('upper_arm_fk', 'forearm_fk', 'hand_fk')]
                        qa = rot('upper_arm_fk'+end)
                        qb = qa @ rot('forearm_fk'+end)
                        flight = (qa @ (b-a) + qb @ (c-b) - (c-a))*leg_scale
                        delta = delta.lerp(flight, blend)
                        sole = identity.slerp(qb @ rot('hand_fk'+end), blend)
                else:
                    src_foot = 'CTR_leg_'+('b' if key == 'rear' else 'f')+end
                    delta, sole = loc(src_foot), rot(src_foot)
                if glb:
                    points = [rest[n] for n in target]
                    src_anchor = Vector(src[src_foot]['head'])*ratio
                    src_z = (pivot-origin+loc(root_src)+q @ (src_anchor+origin-pivot+delta)).z
                    stance = max(0., min(1., (height*.17-src_z)/(.13*height)))
                    # Sole origins are at ground level in the canonical rig,
                    # whereas GLBs place the end joint at the ankle.
                    bind = points[-1]-origin
                    delta += up*((bind.z - up.dot(bind) + up.dot(src_anchor))*stance)
                    if sample.get('prone184') and family == 'QUATERNIUS_GLB':
                        if lowering is not None:
                            needs.append(0.)
                            continue
                        turns, foot, relative = _resting_leg(points, sink, height, delta)
                        for n, turn in zip(target, turns):
                            put(n, turn)
                        put(target[-1], q @ sole, pivot+shift+q @ (foot-pivot)-points[-1])
                        continue
                    if lowering is not None:
                        _leg(points, delta-sink, sole, up, stance, needs)
                        continue
                    if fk and paws[target[-1]]:
                        normal = sole.inverted() @ up
                        depth = -min(normal.dot(v) for v in paws[target[-1]])
                        gap = depth + .0003*height - bind.z
                        delta += up * max(gap*stance, gap - src_z)
                    turns, foot, relative = _leg(points, delta-sink, sole, up, stance)
                    for n, turn in zip(target, turns):
                        put(n, turn)
                    if family == 'QUATERNIUS_GLB':
                        # Exported IK* bones have no parents or constraints.
                        put(target[-1], q @ sole, pivot+shift+q @ (foot-pivot)-points[-1])
                    else:
                        put(target[-1], relative)
                else:
                    put(target, sole, delta)
                    if key+'_switch'+side in s:
                        switch = s[key+'_switch'+side]
                        out[switch, '["IK_FK"]'] = (0.,)
                        out[switch, '["IK_Stretch"]'] = (0.,)
        if lowering is not None:
            lowering.append(min(.22*height, max(needs)))
        else:
            yield out


def _build(act, slot, rig, profile, samples, start):
    rows = list(_solve(rig, profile, samples))
    cuts = {start+i for i, frame in enumerate(samples) if frame['cut']}
    if cuts:
        act['cuts180'] = sorted(cuts)
    bag = act.layers.new('MotionSync').strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    driven = {fc.data_path for fc in rig.animation_data.drivers}
    for n, attr in rows[0]:
        b = rig.pose.bones[n]
        seq = [row[n, attr] for row in rows]
        if attr == 'rotation_quaternion':
            for a, q in zip(seq, seq[1:]):
                if q.dot(a) < 0:
                    q.negate()
            if b.rotation_mode != 'QUATERNION':
                if b.rotation_mode == 'AXIS_ANGLE':
                    raise ValueError('不支持轴角控制器 ' + n)
                attr = 'rotation_euler'
                angles = [seq[0].to_euler(b.rotation_mode)]
                for q in seq[1:]:
                    angles.append(q.to_euler(b.rotation_mode, angles[-1]))
                seq = angles
        path = b.path_from_id() + (attr if attr.startswith('[') else '.'+attr)
        if path in driven:
            raise ValueError('已有驱动 ' + path)
        for i, column in enumerate(zip(*seq)):
            base._curve(bag, b, attr, i, start, column, cuts)
    # Explicit neutral keys cover the imported GLB action's remaining pose.
    # This leaves all driven channels, constraints and rotation modes intact.
    keep = {(fc.data_path, fc.array_index) for fc in bag.fcurves}
    count = 0
    for b in rig.pose.bones:
        defaults = {'location': (0.,)*3, 'scale': (1.,)*3}
        if b.rotation_mode == 'QUATERNION':
            defaults['rotation_quaternion'] = (1., 0., 0., 0.)
        elif b.rotation_mode == 'AXIS_ANGLE':
            defaults['rotation_axis_angle'] = (0., 0., 1., 0.)
        else:
            defaults['rotation_euler'] = (0.,)*3
        for attr, values in defaults.items():
            path = b.path_from_id(attr)
            if path in driven or (path, 0) in keep:
                continue
            if any(abs(a-b0) > 1.e-7 for a, b0 in zip(getattr(b, attr), values)):
                for i, value in enumerate(values):
                    base._curve(bag, b, attr, i, start, [value], cuts)
                    count += 1
    act['neutralized_components182'] = count


def write(sc, rig, profile, motion, mode='NEW', start=1, first=1, last=0):
    import bpy
    if mode not in {'NEW', 'WRITE', 'APPEND', 'RANGE'} or motion['species'] != profile['species']:
        raise ValueError('动作模式或物种不匹配')
    if extract(rig, profile['species']) != profile:
        raise ValueError('目标骨架已有变化，请重新提取绑定')
    ad = rig.animation_data_create()
    old, old_slot = ad.action, ad.action_slot
    if ad.use_tweak_mode or (old and old.name in profile['protected_actions']):
        raise ValueError('请退出 NLA 微调或受保护动作')
    if mode == 'APPEND':
        start = base.append_start((ad,), start)
    samples = list(base._sample(motion, mode, first, last, sc.render.fps/sc.render.fps_base))
    end = start+len(samples)-1
    if start < -1048574 or end > 1048574:
        raise ValueError('目标帧超界')
    act = bpy.data.actions.new('MS184 | '+rig.name)
    tracks = []
    try:
        slot = act.slots.new('OBJECT', rig.name)
        from . import workflow184
        if profile['species']==base.CAT and motion.get('structure184')=='HOOF':
            workflow184.hooves(samples,base.profile(base.CAT))
        _build(act, slot, rig, profile, samples, start)
        workflow184.metadata(act,samples,start,motion)
        if motion.get('sparse') and len(samples)>2:
            from .. import curves180
            root=profile['slots']['hips']
            scale=abs((rig.matrix_world.to_quaternion() @ rig.data.bones[root].head_local).z)
            cuts=set(act.get('cuts180',())) | {m.frame for m in sc.timeline_markers if m.camera}
            result=curves180.simplify(act,slot,cuts,scale,angle=1.,percent=.25,gap=4)
            act['fit181']=list(map(float,result))
        act['range181'] = [start, end]
        act['family183'] = profile['family']
        if mode == 'NEW':
            ad.action = act
            ad.action_slot = slot
        else:
            if not ad.use_nla or any(t.is_solo for t in ad.nla_tracks):
                raise ValueError('请启用 NLA 并取消独奏')
            def overlay(action, binding, extend):
                t = ad.nla_tracks.new(prev=ad.nla_tracks[-1]) if ad.nla_tracks else ad.nla_tracks.new()
                tracks.append(t)
                t.name = action.name
                strip = t.strips.new(t.name, math.floor(action.frame_range[0]), action)
                strip.action_slot = binding
                strip.extrapolation = extend
                strip.blend_type = 'REPLACE'
            if old:
                overlay(old, old_slot, 'HOLD')
                ad.action = None
            overlay(act, slot, 'NOTHING')
        if old and not old.library:
            old.use_fake_user = True
        sc.frame_end = max(sc.frame_end, end)
        sc.frame_set(start)
        return act
    except Exception:
        for t in reversed(tracks):
            ad.nla_tracks.remove(t)
        if ad.action != old:
            ad.action = old
            if old:
                ad.action_slot = old_slot
        bpy.data.actions.remove(act)
        raise


def dirty(rig):
    """Non-neutral basis without corresponding keys/drivers at current time."""
    ad = rig.animation_data
    paths = {fc.data_path for fc in ad.drivers} if ad else set()
    def include(action, slot):
        if action and slot:
            paths.update(fc.data_path for l in action.layers for st in l.strips for bag in st.channelbags
                         if bag.slot_handle == slot.handle for fc in bag.fcurves)
    if ad:
        include(ad.action, ad.action_slot)
        for t in ad.nla_tracks:
            if not t.mute:
                for st in t.strips:
                    if st.type == 'CLIP' and not st.mute:
                        include(st.action, st.action_slot)
    bad = []
    for b in rig.pose.bones:
        path = b.path_from_id()+'.'
        rot = b.matrix_basis.to_quaternion()
        if ((abs(rot.w) < .999999 and not any(path+k in paths for k in
                    ('rotation_euler', 'rotation_quaternion', 'rotation_axis_angle')))
                or (b.location.length > 1.e-6 and path+'location' not in paths)
                or (max(abs(x-1) for x in b.scale) > 1.e-5 and path+'scale' not in paths)):
            bad.append(b.name)
    return bad


def audit(rig):
    """Fingerprints include the native fold action and imported animation library."""
    import bpy
    report = base.audit(rig)
    constraints = sorted((b.name, c.name, c.type, c.mute, getattr(c, 'subtarget', ''),
                          c.action.name if c.type == 'ACTION' and c.action else '')
                         for b in rig.pose.bones for c in b.constraints)
    actions = {}
    for a in bpy.data.actions:
        if 'family183' in a:
            continue
        h = hashlib.sha256()
        count = 0
        for layer in a.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        h.update(repr((bag.slot_handle, fc.data_path, fc.array_index,
                                      [(tuple(k.co), k.interpolation) for k in fc.keyframe_points])).encode())
                        count += 1
        if any(fc.data_path.startswith("pose.bones[") for layer in a.layers for strip in layer.strips
               for bag in strip.channelbags for fc in bag.fcurves):
            actions[a.name] = dict(curves=count, sha256=h.hexdigest())
    fold = bpy.data.actions.get("RIG_Wing_Fold")
    report.update(native_actions=actions, constraints=len(constraints),
                  fold_fake_user=bool(fold.use_fake_user) if fold else True,
                  constraints_sha256=hashlib.sha256(repr(constraints).encode()).hexdigest(),
                  action_constraints=sum(c[2]=='ACTION' for c in constraints),
                  fold_curves=sum(v['curves'] for n, v in actions.items() if n.startswith('RIG_Wing_Fold')),
                  fold_sha256=actions.get('RIG_Wing_Fold', {}).get('sha256', ''))
    return report


def verify(before, after):
    return base.verify(before, after)
