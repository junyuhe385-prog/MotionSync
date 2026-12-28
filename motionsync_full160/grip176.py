"""Single-sample, world-space pole grip solve. All writes belong to the edit layer."""
from math import acos, radians, sqrt
from mathutils import Matrix, Quaternion, Vector
from .aim175 import capture, endpoints, limited, along

_IDENT = Quaternion()
_SHOULDER = radians(18.)
_TORSO = radians(12.)


def palm(rig, side):
    hand = rig.pose.bones['hand.'+side]
    return rig.matrix_world @ hand.head.lerp(hand.tail, .36)


def _between(a, b):
    if min(a.length_squared, b.length_squared) < 1.e-16:
        return Quaternion()
    return a.rotation_difference(b)


def _orient(out, M, bone, parent, delta, amount):
    if bone.rotation_mode != 'QUATERNION':
        raise ValueError('双手握杆需要四元数 FK 控制骨')
    basis = (M @ bone.matrix).to_quaternion()
    local = bone.rotation_quaternion
    q = (local @ basis.inverted() @ parent.inverted() @ delta @ basis).normalized()
    if q.dot(local) < 0:
        q.negate()
    out[bone.name] = local.slerp(q, amount) if amount < 1 else q


def _arm(out, M, bones, start, wrist, turn, chest, amount):
    """Absolute segment swings with the old elbow as the bending guide."""
    a, b, hand = bones
    r, h, w = (M @ p.head for p in bones)
    X, Y = (h-r).length, (w-h).length
    u = wrist-start
    if min(u.length, X, Y) < 1.e-7:
        raise ValueError('持械链长度异常')
    D = min(X+Y-1.e-7, max(abs(X-Y)+1.e-7, u.length))
    u.normalize()
    guide = _between(w-r, u) @ (h-r)
    pole = guide-u*guide.dot(u)
    if pole.length < 1.e-7:
        pole = u.orthogonal()
    t = (X*X-Y*Y+D*D)/(2*D)
    v = t*u + sqrt(max(0., X*X-t*t))*pole.normalized()
    A = _between(h-r, v)
    B = _between(A @ (w-h), D*u-v) @ A
    _orient(out, M, a, chest, A, amount)
    _orient(out, M, b, A, B, amount)
    _orient(out, M, hand, B, turn, amount)


def plan(node, rig, u, focus, weight, primary):
    """Return local ARP rotations and a world-space rigid proxy matrix.

    focus is a world displacement at station u. A zero displacement repairs
    an existing grip. No scene changes or dependency-graph updates here.
    """
    point, pivot, wrists, main = capture(node, rig, u)
    if weight <= 0 or node['blade175'].hide_viewport or primary != main:
        return {}, node.matrix_world.copy()
    side = 'r' if main == 'l' else 'l'
    M = rig.matrix_world
    pb = rig.pose.bones
    if any(pb['c_hand_ik.'+s].get('ik_fk_switch', 0) < .96 for s in (main, side)):
        raise ValueError('双手握杆需要两臂为 FK 模式')
    chain, wrist, _, _ = wrists[side]
    driver, grip, _, _ = wrists[main]
    collar = pb['c_shoulder.'+side]
    chest = pb['c_spine_02.x']
    shoulder, elbow = (M @ p.head for p in chain[:2])
    clav = M @ collar.head
    center = M @ chest.head
    vertical = (M @ chest.tail-center).normalized()
    H = float(node['height175'])
    reach = (shoulder-elbow).length + (elbow-wrist).length
    R = limited(_between(point-pivot, point+focus-pivot), 1.22)
    shift = point+focus-pivot-R @ (point-pivot)
    if shift.length > .085*H:
        shift = shift.normalized()*(.085*H)
    a, b = endpoints(node)
    base, tip = (pivot+shift+R @ (x-pivot) for x in (a,b))
    L = (tip-base).length
    axis = (tip-base).normalized()
    start = min(.88, along(pivot, a, b)+.121)*L
    end = .90*L

    def nearest(r):
        return base + axis*min(end, max(start, (r-base).dot(axis)))

    # 1. Bring the clavicle forward before asking the upper torso to rotate.
    def forward(C):
        head = center + C @ (clav-center)
        sh = center + C @ (shoulder-center)
        goal = nearest(sh)
        need = max(0., (goal-sh).length-.94*reach)
        max_arc = min(_SHOULDER, need/max((sh-head).length, 1.e-8))
        Q = limited(_between(sh-head, goal-head), max_arc)
        return head+Q @ (sh-head), Q

    C = Quaternion()
    root, Q = forward(C)
    # 2. The shoulder follows the upper spine. Solve the dominant arm against
    # its previous world grip rather than dragging it around with the torso.
    aim = nearest(root)-root
    tangent = vertical.cross(root-center)
    lift = tangent.dot(aim.normalized())
    if aim.length > .94*reach and abs(lift) > 1.e-8:
        tilt = (aim.length-.94*reach)/lift
        C = Quaternion(vertical, max(-_TORSO, min(_TORSO, tilt)))
        moved, bend = forward(C)
        if (nearest(moved)-moved).length < aim.length:
            root, Q = moved, bend
        else:
            C = Quaternion()

    # 3. For a near miss, rotate the shaft about the actual clash point.
    # The pivot moves at most .02H, preserving both the clash and pole length.
    hand_length = (palm(rig,side)-wrist).length
    extra = (nearest(root)-root).length-reach-hand_length
    if focus.length_squared < 1.e-16 and extra > 0:
        # No explicit edit target: aim for the tangent of the reachable
        # sphere. Limit this small correction so a fast swing stays intact.
        radial = root-pivot
        D = radial.length
        radius = reach+hand_length
        offset = (pivot-base).dot(axis)
        span = min(end-offset,max(start-offset,sqrt(max(0.,D*D-radius*radius))))
        if D > 1.e-7 and span > 1.e-7:
            limit = acos(min(1., max(-1., (D*D+span*span-radius*radius)/(2*span*D))))
            change = max(0.,axis.angle(radial)-limit)
            R = limited(_between(axis,radial), min(change,radians(8.)))
            base, tip = (pivot+R @ (p-pivot) for p in (a,b))
            axis = (tip-base).normalized()
            extra = (nearest(root)-root).length-reach-hand_length
    if 0 < weight < 1 and extra > .03*H and focus.length_squared>1.e-16:
        # The body may have changed its stance in the next frame. Fade out
        # the target displacement before it can pull the pole off the palm.
        return plan(node,rig,u,Vector(),weight,primary)
    target = pivot+shift+R @ (point-pivot)
    if 0 < extra < .03*H and (point-pivot).length > .08*H:
        toward = root-nearest(root)
        v = pivot+shift-target
        q = limited(_between(v,v+toward.normalized()*min(.02*H, extra+.005*H)),
                    .02*H/v.length)
        moved = target+q @ v
        shift = moved-pivot
        R = q @ R
        base, tip = (moved+R @ (p-pivot) for p in (a,b))
        axis = (tip-base).normalized()

    # Select the nearest previous station in the reachable part of the shaft.
    # The transverse hand axis follows the pole. A small palm pad keeps the
    # carpal joint and palm surface on the actor's side of the shaft.
    foot = (root-base).dot(axis)
    closest = base+axis*foot
    radial = closest-root
    span = .995*reach+hand_length
    half = sqrt(max(0., span*span-radial.length_squared))
    station = min(foot+half, max(foot-half, (palm(rig,side)-base).dot(axis)))
    slot = base+axis*min(end, max(start,station))
    X = -axis if side == 'l' else axis
    r = radial.normalized() if radial.length > 1.e-7 else axis.orthogonal().normalized()
    Y = Quaternion(X,radians(55)) @ r
    Z = X.cross(Y).normalized()
    rotation = Matrix((X,Y,Z)).transposed().to_quaternion()
    turn = rotation @ (M @ chain[2].matrix).to_quaternion().inverted()
    pad_z,pad_y=(.02765,.0229) if rig.get('ms_cd29') else (.0266,.0026)
    goal = slot+Z*(pad_z*H)-Y*(pad_y*H)
    out = {}
    _orient(out, M, chest, _IDENT, C, weight)
    _orient(out, M, collar, C, Q @ C, weight)
    _arm(out, M, chain, root, goal, turn, C, weight)
    other = center+C @ (M @ driver[0].head-center)
    # Rotate the dominant hand around its contact station, within the original
    # wrist offset. Do not let the shaft run diagonally through the palm.
    old=(M @ driver[2].matrix).to_quaternion()
    arm=R @ (grip-pivot)
    ix=axis if (old @ Vector((1,0,0))).dot(axis)>=0 else -axis
    iz=arm-ix*arm.dot(ix)
    if iz.length>1.e-6:
        iz.normalize()
        iy=iz.cross(ix).normalized()
        twist=Quaternion(ix, radians(38))
        iy=twist@iy
        iz=ix.cross(iy)
        turn_main=Matrix((ix,iy,iz)).transposed().to_quaternion() @ old.inverted()
        pad=iz*(pad_z*H)-iy*(pad_y*H)
        _arm(out,M,driver,other,pivot+shift+pad,turn_main,C,weight)
    else:
        _arm(out,M,driver,other,pivot+shift+arm,R,C,weight)
    rot = _IDENT.slerp(R,weight)
    pose = Matrix.Translation(pivot+weight*shift) @ rot.to_matrix().to_4x4()
    return out, pose @ Matrix.Translation(-pivot) @ node.matrix_world


def curl(rig, sides='lr', weight=1., original=None):
    """Return only the selected fingers. A mapping can fade each side separately.

    The original curl(rig, amount) and keyword weight calls are still valid.
    """
    if isinstance(sides,(float,int)):
        sides,weight='lr',sides
    elif isinstance(sides,dict):
        weight=sides
    pb=rig.pose.bones
    result={}
    for side in 'lr':
        if side not in sides:
            continue
        amount=float(weight.get(side,0.) if isinstance(weight,dict) else weight)
        if not amount>0. or not pb.get('hand.'+side):
            continue
        amount=min(amount,1.)
        base=pb.get('c_thumb1_base.'+side)
        if base and base.rotation_mode=='XYZ':
            basis=(pb['hand.'+side].bone.matrix_local.inverted()@base.bone.matrix_local).to_quaternion()
            swing=Quaternion((1,0,0),.35)@Quaternion((0,1,0),-.8 if side=='l' else .8)
            rest=basis.inverted()@swing@basis
            source=original(base) if original else base.rotation_euler
            value=source.to_quaternion().slerp(rest,amount)
            result[(base.name,'rotation_euler')]=Vector(value.to_euler('XYZ',source))
        for finger in ('index','middle','ring','pinky'):
            for i,angle in enumerate((-1.08,-.63,-.26),1):
                control=pb.get('c_'+finger+str(i)+'.'+side)
                if not control or control.rotation_mode!='XYZ':continue
                v=Vector(original(control) if original else control.rotation_euler)
                v.x+=amount*(angle-v.x)
                result[(control.name,'rotation_euler')]=v
    return result
