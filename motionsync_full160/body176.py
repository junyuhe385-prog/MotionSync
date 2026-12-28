"""Pose-space analytic controls. Read an evaluated ARP pose, return local channel values only."""
import math
from mathutils import Quaternion, Vector

_FRONT = Vector((0., -1., 0.))
_ROOT = 'c_root_master.x'
_EPS = 1.e-8


def _frame(rig, bone):
    return (rig.matrix_world @ bone.matrix).to_quaternion()


def _neutral(rig, bone):
    return _frame(rig, bone) @ bone.bone.matrix_local.to_quaternion().inverted()


def _rotate(out, rig, bone, delta, inherited=None):
    """Convert a world rotation increment to a local key, factoring out parent motion."""
    frame = _frame(rig, bone)
    raw = bone.matrix_basis.to_quaternion()
    relative = inherited.inverted() @ delta if inherited is not None else delta
    q = (raw @ frame.inverted() @ relative @ frame).normalized()
    if bone.rotation_mode == 'QUATERNION':
        if q.dot(bone.rotation_quaternion) < 0:
            q.negate()
        out[bone.name, 'rotation_quaternion'] = q
    elif bone.rotation_mode != 'AXIS_ANGLE':
        out[bone.name, 'rotation_euler'] = Vector(q.to_euler(bone.rotation_mode, bone.rotation_euler))
    else:
        raise ValueError('暂不支持轴角控制骨')


def _translate(out, rig, bone, delta):
    transform = rig.matrix_world @ bone.matrix @ bone.matrix_basis.inverted_safe()
    out[bone.name, 'location'] = bone.location + transform.to_3x3().inverted() @ delta


def _joint(kind):
    return ('hand.' if kind[0] == 'H' else 'foot.') + kind[-1]


def point(rig, kind, H):
    bones = rig.pose.bones
    world = rig.matrix_world
    if kind == 'ROOT':
        return world @ bones[_ROOT].head
    if kind == 'HEAD':
        head = bones['c_head.x']
        return world @ head.head + (_neutral(rig, head) @ _FRONT) * (.35 * H)
    tip = bones[_joint(kind)]
    return world @ tip.head.lerp(tip.tail, .36 if kind[0] == 'H' else .70)


def anchor(rig, kind):
    tip = rig.pose.bones[_joint(kind)]
    return rig.matrix_world @ tip.head, _frame(rig, tip)


def _ik(bones, kind):
    name = ('c_hand_ik.' if kind[0] == 'H' else 'c_foot_ik.') + kind[-1]
    control = bones.get(name)
    switch = control.get('ik_fk_switch', 1.) if control else 1.
    if .001 < switch < .999:
        raise ValueError('当前帧 IK/FK 正在混合，请避开切换帧')
    return control if switch <= .001 else None


def _chain(bones, kind):
    names = ('arm', 'forearm', 'hand') if kind[0] == 'H' else ('thigh', 'leg', 'foot')
    return [bones['c_' + n + '_fk.' + kind[-1]] for n in names]


def _bend(out, rig, kind, goal, turn, shift, keep):
    bones = rig.pose.bones
    ik = _ik(bones, kind)
    if ik:
        # The IK control is relative to the trajectory, independent of the pelvis.
        joint, _ = anchor(rig, kind)
        _translate(out, rig, ik, goal + turn @ (rig.matrix_world @ ik.head - joint) - rig.matrix_world @ ik.head)
        _rotate(out, rig, ik, turn)
        return
    upper, lower, end = _chain(bones, kind)
    a, b, wrist = (rig.matrix_world @ x.head + shift for x in (upper, lower, end))
    first, second = b - a, wrist - b
    x, y = first.length, second.length
    if min(x,y) < _EPS:
        raise ValueError('骨骼长度无效')
    if kind[0] == 'H':
        shoulder = bones.get('c_shoulder.' + kind[-1])
        if shoulder:
            pivot = rig.matrix_world @ shoulder.head
            # ARP arm FK follows the shoulder endpoint but does not inherit its rotation.
            vec = a - pivot
            send = (goal - wrist) * .18
            if vec.length > _EPS and (vec + send).length > _EPS:
                swing = vec.rotation_difference(vec + send)
                # Once the arm straightens, turn the clavicle only as far
                # as needed to clear the reach limit, up to 18 degrees.
                goal_axis = goal - pivot
                if goal_axis.length > _EPS and (goal - pivot - swing @ vec).length > x + y:
                    cos_a = (vec.length_squared + goal_axis.length_squared - (x+y)**2)
                    cos_a /= 2 * vec.length * goal_axis.length
                    full = vec.rotation_difference(goal_axis)
                    extra = full.angle - math.acos(min(1., max(-1., cos_a)))
                    if extra > swing.angle:
                        swing = Quaternion(full.axis, extra)
                if swing.angle > math.radians(18):
                    swing = Quaternion(swing.axis, math.radians(18))
                _rotate(out, rig, shoulder, swing)
                a = pivot + swing @ vec
    axis = goal - a
    length = max(abs(x - y) + _EPS, min(x + y, axis.length))
    if axis.length < _EPS:
        raise ValueError('目标与关节重合')
    axis.normalize()
    # Parallel transport the original plane to avoid flipping near a straight limb.
    old_axis = (first + second).normalized()
    pole = first - old_axis * first.dot(old_axis)
    if pole.length < x * .001:
        forward = _neutral(rig, upper) @ _FRONT
        pole = forward - old_axis * forward.dot(old_axis)
        if kind[0] == 'H':
            pole.negate()
    if pole.length < _EPS:
        pole = old_axis.orthogonal()
    pole = old_axis.rotation_difference(axis) @ pole.normalized()
    z = (x*x - y*y + length*length) / (2 * length)
    elbow = axis*z + pole*math.sqrt(max(0., x*x - z*z))
    A = first.rotation_difference(elbow)
    B = (A @ second).rotation_difference(axis*length - elbow) @ A
    _rotate(out, rig, upper, A)
    _rotate(out, rig, lower, B, A)
    _rotate(out, rig, end, turn if keep else B, B)


def _look(out, rig, H, delta, weight):
    bones = rig.pose.bones
    neck, head = bones['c_neck.x'], bones['c_head.x']
    torso = _neutral(rig, neck.parent)
    forward = _neutral(rig, head) @ _FRONT
    target = point(rig, 'HEAD', H) + delta
    pivot = rig.matrix_world @ neck.head
    base = rig.matrix_world @ head.head - pivot
    origin = pivot + base
    # Neck rotation also moves the eye line. Correct this small parallax locally.
    for _ in range(3):
        q = torso.inverted() @ (target - origin)
        if q.length < _EPS:
            raise ValueError('请将目标球移至头部前方')
        yaw = max(-75., min(75., math.degrees(math.atan2(q.x, -q.y))))
        pitch = max(-45., min(45., math.degrees(math.atan2(q.z, math.hypot(q.x,q.y)))))
        ray = Quaternion((0,0,1), math.radians(yaw)) @ Quaternion((1,0,0), -math.radians(pitch)) @ _FRONT
        swing = forward.rotation_difference(torso @ ray)
        neck_delta = Quaternion().slerp(swing, .30)
        origin = pivot + neck_delta @ base
    total = Quaternion().slerp(swing, weight)
    partial = Quaternion().slerp(swing, .3 * weight)
    _rotate(out, rig, neck, partial)
    # ARP's head_free flag can be stale in stripped rigs. Follow the evaluated link.
    follow = next((c.influence for c in head.parent.constraints
                   if c.type == 'CHILD_OF' and c.subtarget == neck.name and not c.mute), 1.)
    _rotate(out, rig, head, total, Quaternion().slerp(partial, follow))


def _reach(rig, kind):
    ik = _ik(rig.pose.bones, kind)
    if ik:
        upper, lower = (rig.pose.bones['%s_ik.%s' % (n,kind[-1])] for n in ('thigh','leg'))
        hip, knee, foot = [rig.matrix_world @ x for x in (upper.head, lower.head, lower.tail)]
    else:
        hip, knee, foot = (rig.matrix_world @ x.head for x in _chain(rig.pose.bones, kind))
    return hip, foot, (knee - hip).length + (foot - knee).length


def _supported(rig, step):
    # Keep the requested direction, shortening only if a leg would stretch.
    # The intersection of both reachable spheres with the edit ray is an interval.
    if step.length < _EPS:
        return step
    axis = step.normalized()
    length = step.length
    for kind in ('Fl', 'Fr'):
        hip, foot, reach = _reach(rig, kind)
        v = foot - hip
        d = v.dot(axis)
        length = min(length, d + math.sqrt(max(0., d*d + reach*reach - v.length_squared)))
    return axis * max(0., length)


def _pin_shift(rig, kind, goal, H):
    # Pull the pelvis by only the unreachable residual. Spare a tiny margin
    # at full extension to avoid the singularity of Blender's native IK.
    hip, _, reach = _reach(rig, kind)
    axis = goal - hip
    if axis.length <= reach:
        return Vector()
    overflow = axis.length - reach
    if overflow > .09 * H:
        raise ValueError('锁定区间超出腿长，请缩短区间或改选支撑帧')
    return axis.normalized() * (overflow + min(.0008 * H, .4 * overflow))


def plan(rig, kind, H, delta, weight, keep_hand=True, keep_feet=True, pin=None):
    """Return local channels for a single frame. delta is the unweighted world offset."""
    out = {}
    weight = min(1., max(0., weight))
    step = Vector(delta) * weight
    if kind == 'HEAD':
        _look(out, rig, H, Vector(delta), weight)
    elif kind == 'ROOT':
        if keep_feet:
            step = _supported(rig, step)
        _translate(out, rig, rig.pose.bones[_ROOT], step)
        if keep_feet:
            for leg in ('Fl', 'Fr'):
                ankle, _ = anchor(rig, leg)
                _bend(out, rig, leg, ankle, Quaternion(), step, True)
    else:
        joint, basis = anchor(rig, kind)
        goal = joint + step
        turn = Quaternion()
        shift = Vector()
        if pin is not None:
            goal = joint.lerp(pin[0], weight)
            turn = basis.slerp(pin[1], weight) @ basis.inverted()
            shift = _pin_shift(rig, kind, goal, H)
            if shift.length > _EPS:
                _translate(out, rig, rig.pose.bones[_ROOT], shift)
                other = 'Fr' if kind == 'Fl' else 'Fl'
                _bend(out, rig, other, anchor(rig, other)[0], Quaternion(), shift, True)
        _bend(out, rig, kind, goal, turn, shift, kind[0]=='F' or keep_hand)
    return out
