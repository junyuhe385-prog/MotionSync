"""Shot-local rigid prop fitting. World vectors in Blender units, time in scene frames."""
from math import pi, cos, sin, exp, radians, atan2
from mathutils import Vector, Matrix, Quaternion

UP=Vector((0,0,1))
X=Vector((1,0,0))
FORWARD=Vector((0,-1,0))


def unit(v, fallback):
    return v.normalized() if v.length_squared>1e-14 else fallback.copy()


def clamp(v):
    return min(1.,max(0.,v))


def ramp(t):
    return .5-.5*cos(pi*clamp(t))


def envelope(f,edit):
    a,b,n=edit['first'],edit['last'],edit['fade']
    return ramp(min(f-a+1,b-f+1)/(n+1)) if a<=f<=b else 0.


def pulse(age,duration):
    if age<0 or age>=duration:return 0.
    t=age/duration
    return cos(t*pi*1.6)*exp(-4*t)*(.5+.5*cos(pi*t))


def turn(a,b,w):
    q=a.rotation_difference(b)
    return Quaternion().slerp(q,clamp(w)) @ a


def frame(axis,last=None):
    # Transport the lateral axis through vertical poses. No Euler wrapping.
    right=unit(UP.cross(axis),X)
    if last is not None:
        prev=last @ X
        transported=unit(prev-axis*axis.dot(prev),right)
        if right.dot(transported)<0:right.negate()
        right=turn(transported,right,.32*min(1.,UP.cross(axis).length*3))
    up=unit(axis.cross(right),FORWARD)
    return Matrix((up.cross(axis),up,axis)).transposed().to_quaternion()


def hint(axis,screen):
    if not screen:return axis
    right,up,dx,dy,trust=screen
    side=axis.dot(right)
    vertical=axis.dot(up)
    if side*side+vertical*vertical<.08:return axis
    delta=atan2(side*dy-vertical*dx,side*dx+vertical*dy)
    if abs(delta)>radians(48):return axis
    return Quaternion(right.cross(up),delta*.23*clamp((trust-.5)*2)) @ axis


def solve(samples,slots,side,kind,cuts,edits=(),visual=None):
    result={}
    other='l' if side=='r' else 'r'
    off=slots.get('Grip_Off')
    stock=slots.get('Stock')
    rifle=kind=='RIFLE'
    prev=None
    for f,s in sorted(samples.items()):
        if f in cuts:prev=None
        h=s['height']
        main=s['palm_'+side].copy()
        second=s['palm_'+other]
        shoulder=s['shoulder_'+side]
        upper=main-shoulder
        across=second-main
        fore=unit(main-s['elbow_'+side],unit(upper,FORWARD))
        separation=across.length/h
        reach=upper.length/h
        # An independent hand near the chest is not a foregrip observation.
        if rifle:
            expected=max(.155,off.length/h) if off else .17
            plausible=ramp((separation-.032)/.046)*ramp((expected+.128-separation)/.082)
            plausible*=ramp((unit(across,fore).dot(unit(upper,fore))+.22)/.65)
            assist=unit(across,fore)
            axis=turn(fore,assist,.82*plausible)
            level=ramp((upper.z/h+.14)/.115)*ramp((.32-reach)/.09)
            if stock and stock.z<0:
                lateral=unit(s['shoulder_'+other]-shoulder,X)
                normal=unit(lateral.cross(UP)*(1 if side=='r' else -1),axis)
                if normal.dot(axis)<0:normal.negate()
                if off:
                    e=s['elbow_'+other]
                    available=(e-s['shoulder_'+other]).length+(second-e).length
                    slack=available-(shoulder+frame(axis) @ (off-stock)-s['shoulder_'+other]).length
                    shoulder=shoulder+normal*min(.048*h,max(0.,slack-.006*h))
                pitch=atan2(stock.y,-stock.z)
                line=unit(main-shoulder,axis)
                butt=Quaternion(unit(UP.cross(line),X),-pitch) @ line
                axis=turn(axis,butt,level*.67*plausible)
        else:
            plausible=ramp((.117-separation)/.064)
            ahead=unit(second-s['elbow_'+other],fore)
            agreement=fore.dot(ahead)
            if s.get('clasp') and agreement>.67 and abs(across.dot(fore))<.115*h:
                plausible=1.
            axis=turn(fore,ahead,.44*plausible)
            level=0.
        if off is None:plausible=0.
        axis=hint(axis,(visual or {}).get(f))
        if prev:
            prev_axis=prev['base']
            angle=prev_axis.angle(axis,0.)
            axis=turn(prev_axis,axis,min(.83,radians(27)/max(1e-6,angle)))
            if prev['natural']>.96:
                plausible=ramp(plausible/.78)
            plausible=prev['natural']+max(-.28,min(.28,plausible-prev['natural']))
        if plausible<.001:plausible=0.
        if plausible>.999:plausible=1.
        base=axis.copy()
        weight=plausible
        look=None
        amount=kick=0.
        for e in edits:
            if e['mode']=='KICK':
                if e['first']<=f<=e['last']:
                    kick+=sum(pulse(f-i,e['duration'])*e['strength'] for i in e['events'])
                continue
            u=envelope(f,e)
            if not u:continue
            if e['mode']=='AIM':
                look=s.get('targets',{}).get(e['key'])
                if look is not None:
                    amount=u
            else:
                weight+=((1. if e['mode']=='HOLD' else 0.)-weight)*u
        if off is None:weight=0.
        last=prev['neutral'] if prev else None
        rot=frame(axis,last)
        neutral=rot.copy()
        if not rifle and off and plausible>0 and separation>.05:
            # Shared point is the projection of the two measured grip estimates
            # into the overlap of the reachable spheres, not the dominant wrist.
            point=main.lerp(second-rot @ off,.5)
            for _ in range(3):
                for hand,offset in ((side,Vector()),(other,rot @ off)):
                    start=s['shoulder_'+hand]
                    elbow=s['elbow_'+hand]
                    radius=.94*((elbow-start).length+(s['palm_'+hand]-elbow).length)
                    reach_vec=point+offset-start
                    if reach_vec.length>radius:point=start+reach_vec.normalized()*radius-offset
            main=main.lerp(point,plausible*ramp((separation-.05)/.09))
        if stock and rifle:
            align=shoulder-(main+rot @ stock)
            level=ramp(level/.68)*ramp((.2-align.length/h)/.076)*plausible
            main+=align*level
        if look is not None:
            # Keep the stock fixed for a shouldered turn. Iterate because
            # the off-axis stock changes the main grip's world position.
            pivot=main.copy()
            for _ in range(4):
                axis=turn(base,unit(look-main,base),amount)
                rot=frame(axis,last)
                if rifle and stock:main=pivot.lerp(shoulder-rot @ stock,level*amount)
        if abs(kick)>1.e-6:
            kick=max(-.5,min(kick,2.))
            main-=axis*(h*(.013 if rifle else .019)*kick)
            axis=Quaternion(rot @ X,-radians(3.4 if rifle else 8.)*kick) @ axis
            rot=frame(axis,last)
        if prev:
            last=prev['rotation']
            rot.make_compatible(last)
            # Protect interval edges and targets that cross the grip origin.
            a=last.rotation_difference(rot).angle
            if (amount or kick) and a>radians(38):
                rot=last.slerp(rot,radians(38)/a)
                axis=rot @ UP
        grip=main+rot @ off if off else second
        # Release if the proposed offhand socket is anatomically unreachable.
        if off:
            limit=(s['elbow_'+other]-s['shoulder_'+other]).length+(second-s['elbow_'+other]).length
            weight*=ramp((limit+.06*h-(grip-s['shoulder_'+other]).length)/(.045*h))
        label=('ONE_HAND' if weight<.45 else 'AIM' if level>.55 or amount>.5 or
               (not rifle and upper.z>-.095*h) else 'HIP' if upper.z<-.185*h else 'LOW_READY')
        prev=result[f]=dict(kind=kind,main=main,off=grip,weight=weight,pose='TRIGGER',rotation=rot,
            axis=axis,neutral=neutral,base=base,natural=plausible,look=look,look_weight=amount,state=label,kick=kick)
    return result
