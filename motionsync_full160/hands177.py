"""R177. Single-sample contact feasibility. No writes, retiming or model calls."""

from math import atan2, sqrt, isfinite, cos, radians
from mathutils import Matrix, Quaternion
from .aim175 import along, capture, endpoints, limited
from .grip176 import _arm, _between, _orient, _SHOULDER, palm


def _support(node, rig, u, main, weight, twist=1., source=False):
    result=_pad(node,rig,u,main,weight,twist,source)
    # A bare ARP can reach the same shaft by moving contact towards
    # the finger pad instead of extending the wrist beyond its limit.
    if not result and not source and not rig.get('ms_cd29'):
        return _pad(node,rig,u,main,weight,twist,True)
    return result


def _pad(node, rig, u, main, weight, twist, source):
    """Project onto the finite, reachable shaft on either side of the driving hand.

    Return only the supporting FK arm. The chest and primary stay unchanged:
    a correction which would require moving the weapon is left to manual IK.
    """
    side = 'r' if main == 'l' else 'l'
    pb = rig.pose.bones
    if node.get('kind175') != 'SPEAR' or node['blade175'].hide_viewport:
        return {}
    if not all(pb.get('c_hand_ik.'+s) and
               pb['c_hand_ik.'+s].get('ik_fk_switch', 0.) >= .96 for s in (side,main)):
        return {}
    H = float(node['height175'])
    base, end = endpoints(node)
    length = (end-base).length
    if not (H > 1.e-6 and length > .3*H and isfinite(length+H)):
        return {}
    axis = (end-base).normalized()
    _, _, wrists, _ = capture(node,rig,u)
    chain, wrist, _, _ = wrists[side]
    collar = pb.get('c_shoulder.'+side)
    if not collar or any(p.rotation_mode!='QUATERNION' for p in (*chain,collar)):
        return {}
    # Preserve a visible gap between hands and avoid wrapping around the tip.
    pivot = along(wrists[main][1],base,end)*length
    pad = .075*H
    hand = palm(rig,side)
    station = (hand-base).dot(axis)
    front = station >= pivot
    low,high = (pivot+pad, length-.09*H) if front else (.025*H, pivot-pad)
    if low > high:
        return {}
    M = rig.matrix_world
    root, elbow = (M@p.head for p in chain[:2])
    clav = M@collar.head
    reach = (root-elbow).length + (elbow-wrist).length
    if reach < .12*H:
        return {}

    # Temporary source actors use the same ARP hand as the dressed
    # CD29 actor. They have no mesh and therefore no ms_cd29 marker.
    z, y = (.02765,.0229) if source or rig.get('ms_cd29') else (.0266,.0026)
    radial = sqrt(z*z+y*y)*H
    margin = .995*reach
    def station_range(origin):
        t = axis.dot(origin-base)
        normal = base + axis*t - origin
        # The wrist is on the shoulder-facing side of the shaft.
        square = margin*margin - (normal.length-radial)**2
        if square < 0:
            return 1.,0.,normal
        half = sqrt(square)
        return max(t-half,low),min(t+half,high),normal

    a, b, normal = station_range(root)
    Q = Quaternion()
    start = root
    if a > b:
        target = base + axis*max(low, min(high, axis.dot(root-base)))
        Q = limited(_between(root-clav, target-clav), _SHOULDER)
        start = clav + Q@(root-clav)
        a,b,normal = station_range(start)
    if a > b or normal.length < .01*H:
        return {}
    slot = base + axis*max(a,min(b,station))
    # An x tangent holds a pole across the curled fingers. Mirror for a
    # reversed grip. The wrist pad points back towards the shoulder.
    X = -axis if (side=='l') == front else axis
    Y = Quaternion(X,atan2(z,y)) @ normal.normalized()
    Z = X.cross(Y).normalized()
    goal = slot + Z*(z*H) - Y*(y*H)
    # Float32 world transforms can shift the tangent by several ulps after
    # NLA retiming. Keep a tiny tolerance inside the existing 0.5% margin.
    if (goal-wrist).length > .31*H or not .035*H < (goal-start).length <= margin+2e-6*H:
        return {}
    turn = Matrix((X,Y,Z)).transposed().to_quaternion() @ (M@chain[2].matrix).to_quaternion().inverted()
    # Fade orientation at a hold boundary without losing palm contact.
    # Interpolate the palm offset, then solve the arm for the new wrist.
    if twist < 1.:
        turn = Quaternion().slerp(turn,twist)
        # Slide along the finite shaft if the old contact is at full reach.
        offset = -(turn @ (hand-wrist))
        # Use the closest reachable station. Allow the palm to stay
        # within the same contact tolerance as an unedited hold, keeping
        # as much of the original translation as the arm permits.
        clearance = .028*H
        foot = axis.dot(start-base-offset)
        normal = base+offset+axis*foot-start
        half = sqrt(max(0.,(margin+clearance)**2-normal.length_squared))
        desired = axis.dot(wrist-base-offset)
        station = min(high,max(low,min(foot+half,max(foot-half,desired))))
        center = base+station*axis+offset
        goal = center+(wrist-center).normalized()*min(clearance,(wrist-center).length)
        if (goal-start).length>margin:
            goal=start+(center-start).normalized()*min(margin,(center-start).length)
        if (goal-center).length>.029*H:
            return {}
    if (goal-wrist).length > .31*H or not .035*H < (goal-start).length <= margin+2e-6*H:
        return {}
    changes = {}
    if Q.angle > 1e-6:
        _orient(changes,M,collar,Quaternion(),Q,1.)
    _arm(changes,M,chain,start,goal,turn,Quaternion(),1.)
    # Check the full target before fading. Avoid near-singular elbow flips
    # and wrist snaps even if the support point is within the reach sphere.
    for bone, angle in zip(chain,(90.,95.,105.)):
        if abs(changes[bone.name].dot(bone.rotation_quaternion.normalized())) < cos(radians(angle)*.5):
            return {}
    if weight < 1.:
        changes = {k:pb[k].rotation_quaternion.slerp(v,weight) for k,v in changes.items()}
    return {(bone,'rotation_quaternion'):q for bone,q in changes.items()}


def inspect(node,rig,u=1.,source=False):
    """Report palm gaps as fractions of height; reach_l means left as support."""
    base,end = endpoints(node)
    H = float(node['height175'])
    main = capture(node,rig,u)[3]
    result = {'primary':main}
    for s in 'lr':
        p = palm(rig,s)
        gap = (p-base.lerp(end,along(p,base,end))).length/H if H>1e-6 else 1.
        result[s] = gap if isfinite(gap) else 1.
        result['reach_'+s] = result[s] <= .03 or (result[s] <= .31 and bool(
            _support(node,rig,u,'r' if s=='l' else 'l',1.,source=source)))
    return result


def snap(node,rig,u,primary,weight=1.,twist=1.,source=False):
    """Return edit-layer channels and no prop override; never move the weapon."""
    if primary not in ('l','r') or not 0 < weight <= 1:
        return {},None
    return _support(node,rig,u,primary,weight,twist,source),None
