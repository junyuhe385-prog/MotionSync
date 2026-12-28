"""Per-shot tail and flight direction evidence, independent of wing folding."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

def distant_glide(front, back, px, width, fps):
    """Require a sustained, foreshortened and nearly level torso."""
    if len(px) < fps or np.median(px) > .2*width:
        return False
    dx,dy = ((front-back)/px[:,None]).T
    # A reversal across the lens can look frontal during a real bank.
    if np.ptp(np.percentile(dx, [10,90])) > .65:
        return False
    return np.mean((np.hypot(dx,dy) > .08) & (abs(dx) < .55) & (abs(dy) < .22)) > .75


def _glide_height(z, unit, fps):
    # Without a ground anchor, a tracking tilt can span several body
    # lengths. Keep the short stroke motion and attenuate broad sweeps.
    slow = _smooth(z, .14*fps)
    mid = np.median(slow)
    return z + (mid + .26*unit*np.tanh((slow-mid)/unit) - slow)


def heading(bill, tail, center, px, signal, ground, fps):
    # A black silhouette is often a better side-view cue than the two eyes.
    norm = lambda a: np.linalg.norm(a, axis=-1)
    s = max(.6, fps/24.)
    delta = tail - bill
    forward = delta[:,0] / np.maximum(norm(delta), .42*px)
    v = gaussian_filter1d(center[:,0], 1.8*s, order=1, mode='nearest')*fps/px
    flight = np.clip(abs(v)/1.6,0.,.6)*(~ground)
    evidence = median_filter(forward, size=max(3,2*round(2*s)+1),mode='nearest')
    u = gaussian_filter1d(evidence-.65*flight*np.sign(v),2.1*s,mode='nearest')
    # Hysteresis stops a single occluded frame from flipping the whole rig.
    sign = 1 if np.median(u[:min(8,len(u))]) >= 0 else -1
    facing = []
    for t in range(len(u)):
        if u[t]*sign < -.48:
            sign *= -1
        facing.append(sign)
    side = np.clip(.44*u+.56*np.asarray(facing),-.997,.997)
    lateral = -1. if np.median(signal)<-.006 else 1.
    return gaussian_filter1d(lateral*np.arccos(side),1.65*s,mode='nearest')


def tail_fold(p, contours, center, tail, px):
    """CTR_tail.Y increases when rectrices close. Ignore slices intersecting a wing."""
    import cv2
    widths=np.full(len(px),np.nan)
    for t,poly in enumerate(contours):
        if len(poly)<4: continue
        def point(k): return p[k][t]
        a,b=point('tail_left'),point('tail_right')
        tip=point('tail_tip')
        root=point('lower_spine')
        base=root[:2] if root[2]>.26 else .65*center[t]+.35*tail[t]
        end=tip[:2] if tip[2]>.27 else tail[t]
        vec=end-base
        L=np.linalg.norm(vec)
        if L<.13*px[t]:continue
        u=vec/L
        normal=np.array([-u[1],u[0]])
        # Only sample posterior to the pelvis. Work in a small normalized ROI.
        scale=160./px[t]
        origin=np.array([8.,96.])
        def warp(points):
            return np.int32(np.round((points-base)@np.stack([u,normal],1)*scale+origin))
        region=np.zeros((193,220),np.uint8)
        cv2.fillPoly(region,[warp(poly)],1)
        for side in ('left','right'):
            samples=[point(side+'_'+k) for k in ('wing_shoulder','wing_elbow','wrist','wing_tip')]
            valid=[q[:2] for q in samples if q[2]>.19]
            if len(valid)<2:continue
            wing=warp(np.array(valid))
            if len(wing)>2:cv2.fillConvexPoly(region,cv2.convexHull(wing),0)
            cv2.polylines(region,[wing],False,0,11)
        # Tail landmarks can remain visible when the detector labels a folded
        # wing at the tail. Reject paired points inside the projected wing.
        span=abs((a[:2]-b[:2])@normal)/L
        posterior=min((a[:2]-base)@u,(b[:2]-base)@u)>.55*L
        distal=max(np.linalg.norm(q[:2]-end) for q in (a,b))<.48*L
        reliable=posterior and distal and min(a[2],b[2])>.18
        for side in ('left','right'):
            wt=point(side+'_wing_tip')
            if wt[2]>.27 and np.linalg.norm(wt[:2]-end)>.23*px[t]:
                if min(np.linalg.norm(wt[:2]-q[:2]) for q in (a,b))<.05*px[t]:
                    reliable=False
        if reliable and L<.85*px[t]:
            widths[t]=span
        slices=[]
        for col in (8+scale*L*np.linspace(.68,.94,8)).astype(int):
            if not 0<=col<220:continue
            runs=np.flatnonzero(np.diff(np.r_[0,region[:,col],0])).reshape(-1,2)
            for i,j in runs:
                if i<=99 and j>=93 and 3<j-i<83:
                    slices.append((j-i)/160.)
        if len(slices)<3:continue
        width=np.median(slices)*px[t]/L
        if reliable:
            width=.45*width+.55*span
        widths[t]=min(width,.85)
    ok=np.isfinite(widths)
    if not ok.any():return np.ones(len(px))*.5
    widths=np.interp(np.arange(len(px)),np.flatnonzero(ok),widths[ok])
    # Orthographic and oblique views have different apparent tail breadths.
    # Aggregate sustained breadth; single-frame narrow slices are often masked.
    from scipy.ndimage import percentile_filter
    widths=percentile_filter(widths,68,size=9,mode='nearest')
    lo,hi=np.percentile(widths,[15,85])
    # Saturate the fan once projected breadth reaches ~1/4 of tail length;
    # extremely wide slices at takeoff mostly indicate foreshortening.
    lo=min(lo,.09)
    hi=np.clip(hi,.17,.24)
    return gaussian_filter1d(np.clip((hi-widths)/(hi-lo),0.,1.),2.,mode='nearest')


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def _ramp(t):
    t = np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def _smooth(v, sigma):
    return gaussian_filter1d(v, sigma, axis=0, mode='nearest')


def reject_midair_support(p, boxes, ground, fold, fps):
    """Reject brief apparent perches in shots dominated by open wings."""
    if np.mean(fold.mean(1)<.4)<.55:
        return
    # In a bank, claws can be visible but tucked halfway up the silhouette.
    # Require both detections and sustained flight evidence in the same shot.
    l,r = p['left_foot'],p['right_foot']
    height = (boxes[:,3]-boxes[:,1]).clip(1.)
    level = (.5*(l[:,1]+r[:,1])-boxes[:,1])/height
    for a,b in _runs(ground):
        if b-a>.8*fps:
            continue
        valid = np.minimum(l[a:b,2],r[a:b,2])>.12
        if b-a<.09*fps or (valid.any() and np.median(level[a:b][valid])<.66):
            ground[a:b] = False


def _step_peaks(feet, valid, px, fps):
    """Find repeated foot separation despite camera pan and swapped labels."""
    from scipy.signal import find_peaks
    if len(px)<fps or valid.mean()<.65:
        return None
    t = np.arange(len(px))
    gap = np.abs(feet[:,0,0]-feet[:,1,0])/px
    gap = _smooth(np.interp(t,t[valid],gap[valid]),max(.6,.033*fps))
    if np.ptp(np.percentile(gap,[10,90]))<.12:
        return None
    peaks,_ = find_peaks(gap,prominence=.05,distance=max(1,.18*fps))
    if len(peaks)<4 or np.median(np.diff(peaks))>.63*fps:
        return None
    return peaks,gap


def _walk(xyz, offset, rot, rest, ref, unit, peaks, gap):
    """Recover camera-follow travel from successive double-support poses."""
    # Resolve front/rear foot swaps by alternating support at measured maxima.
    # At each maximum the new support reaches forward by half the stride.
    n = len(xyz)
    t = np.arange(n)
    step = int(round(np.median(np.diff(peaks))))
    knots = np.r_[max(0,peaks[0]-step),peaks,min(n-1,peaks[-1]+step)]
    reach = .5*unit*np.clip(gap[knots],.09,.19)
    phase = np.interp(t,knots,np.arange(len(knots)))
    segment = np.minimum(phase.astype(int),len(knots)-2)
    u = phase-segment
    stride = reach[:-1]+reach[1:]
    # Horizontal path follows the fitted torso. Conserve vertical body bob,
    # removing the slower vertical drift of the tracking camera.
    direction = _smooth(-rot[:,:,1],step)
    direction[:,2] = 0.
    direction /= np.linalg.norm(direction,axis=1,keepdims=True).clip(.1)
    distance = np.interp(t,knots,np.r_[0.,np.cumsum(stride)])
    travel = np.cumsum(np.diff(distance,prepend=0)[:,None]*direction,axis=0)
    bob = xyz[:,2]-_smooth(xyz[:,2],step)
    travel[:,2] = np.clip(bob-bob[0],-.025*unit,.025*unit)
    correction = xyz[0]+travel-xyz
    # Keep a planted foot stationary until the next exchange. The other foot
    # moves between those same anchors with a smooth lift and toe clearance.
    ids = knots.astype(int)
    base = travel[ids,None]+np.einsum('nij,kj->nki',rot[ids],rest-ref)
    base[:,:,2] = np.mean(base[0,:,2])
    for j in range(2):
        signed = np.where(np.arange(len(ids))%2==j,1.,-1.)
        anchors = base[:,j]+direction[ids]*(signed*reach)[:,None]
        support = segment%2==j
        planted = np.flatnonzero(signed[:-1]>0)
        anchors[planted+1] = anchors[planted]
        q = _ramp(u)[:,None]
        world = (1-q)*anchors[segment]+q*anchors[segment+1]
        world[:,2] += .042*unit*np.sin(np.pi*u)**2*(~support)
        offset[:,j] = world-travel
    return correction


def _flight(data):
    """Only blend on the airborne side. Feet are fully in IK on contact."""
    fps = data['fps']
    ground = data['ground']
    # A brief contraction at stroke reversal should not extend the legs.
    air = median_filter((~ground).astype('u1'),max(3,2*round(fps*.085)+1),
                        mode='nearest').astype(bool)
    slow = max(1.,data['meta'].get('beat_period_frames',0.)/(.62*fps))
    blend = np.zeros(len(air))
    tuck = blend.copy()
    brake = blend.copy()
    for a,b in _runs(air):
        t = np.arange(a,b)
        rise = (t-a+1)/(fps*slow) if a else np.ones(len(t))
        land = (b-t)/(fps*slow) if b<len(air) else np.ones(len(t))
        blend[a:b] = _ramp(np.minimum(rise,land)/.19)
        tuck[a:b] = _ramp((rise-.06)/.25)*_ramp((land-.1)/.29)
        brake[a:b] = _ramp((.48-land)/.34)*_ramp(land/.13)
    data['flight'] = blend
    data['meta']['blend_frames'] = int(((blend>0)&(blend<1)).sum())
    data['meta']['brake_frames'] = int((brake>.1).sum())
    return tuck,brake


def _wings(sk,data,angles,rot,brake):
    from scipy.spatial.transform import Rotation
    fps = data['fps']
    spread = 1.-data['fold']
    ids = [[sk.names.index('CTR_FK_wing_'+b+s) for b in 'abc'] for s in ('.L','.R')]
    # Separate the slower bilateral difference (bank) from the common
    # elevation. Side-on views often see only one of the two wingtips.
    elev = angles[:,[i[0] for i in ids],1]*[-1.,1.]
    common = _smooth(elev.mean(1), max(.58,.024*fps))
    period = data['meta'].get('beat_period_frames')
    if period:
        common = .22*common+.78*data['initial'][:,ids[1][0],1]/.74
        elev = .3*elev+.7*common[:,None]
    bank = _smooth((elev[:,1]-elev[:,0])*.5,max(1.5,.11*fps))
    bank = np.clip(bank,-.54,.54)*spread.min(1)*data['flight']
    # Transfer part of the observed cant to the torso around its long axis.
    # The shoulder below removes this part to preserve overall wing height.
    roll = .57*bank
    # A bird already nose-up can brake by increasing wing incidence alone.
    pitch = -.16*brake*spread.mean(1)*_ramp((.41+rot[:,2,1])/.37)
    rot[:] = rot@Rotation.from_rotvec(np.c_[pitch,roll,np.zeros(len(bank))]).as_matrix()
    # Short, causal distal delays scale with time, not number of samples.
    t = np.arange(len(common))
    time_scale = max(fps,(period or 0.)/.62)
    lag = lambda sec: np.interp(t-sec*time_scale,t,common)
    elbow,tip = lag(.035),lag(.082)
    velocity = gaussian_filter1d(common, max(.65,fps*.027),order=1,mode='nearest')*time_scale
    phase = np.tanh(velocity/5.)
    recovery = np.maximum(phase,0.)
    power = np.maximum(-phase,0.)
    active = spread.mean(1)
    for j,(a,b,c) in enumerate(ids):
        side = 1.-2*j
        wing = spread[:,j,None]
        # Articulate in rest-space axes before converting to each mirrored
        # controller basis. Positive Z sweep on the left retracts the elbow.
        angles[:,a,1] = -side*(common*1.12+.46*(elev[:,j]-common)+
                              .54*(-side*bank)) - roll
        angles[:,a,0] += (.12*power-.09*recovery-.19*brake)*active
        angles[:,a,2] += side*(.19*recovery-.09*power-.13*brake)
        angles[:,b,1] = .60*angles[:,b,1]-side*np.clip(.63*(elbow-common),-.33,.33)
        angles[:,b,2] -= side*(.34*recovery+.055*power)
        angles[:,b,0] += .095*power-.11*recovery
        angles[:,c,1] = .56*angles[:,c,1]-side*np.clip(.79*(tip-elbow),-.36,.36)
        angles[:,c,2] += side*(.23*recovery+.10*power+.08*brake)
        angles[:,c,0] += .18*power-.20*recovery-.14*brake
        for index,limit in zip((a,b,c),([.34,1.37,.39],[.28,.48,.45],[.36,.52,.41])):
            angles[:,index] = _smooth(np.clip(angles[:,index],-np.array(limit),limit),.52)*wing
    angles[:,sk.names.index('CTR_tail_a'),2] += .28*bank
    angles[:,sk.names.index('CTR_tail_b'),0] -= .13*brake


def animate(sk,data,angles,pos,points,rot,location):
    """Apply flight articulation, then resolve perch contacts in world space."""
    unit, fps = sk.unit,data['fps']
    ref = sk.origin
    root = sk.root
    pivot = sk.head(root)
    sides = ('.L','.R')
    rest = np.stack([sk.head('hand_ik'+s) for s in sides])
    feet = points[:,data['feet']]*unit
    local = np.einsum('nji,nkj->nki',rot,feet-pos[:,None]*unit)+ref
    toe = np.array([.7*sk.head('hand_fk'+s)+.3*sk.head('hand_fk'+s,'tail') for s in sides])
    delta = _smooth((local-toe)/unit,1.)
    delta = np.clip(delta,[-.04,-.135,-.055],[.04,.135,.14])
    xyz = location[root]@sk.basis[0].T+pivot+rot@(ref-pivot)
    tuck,brake = _flight(data)
    _wings(sk,data,angles,rot,brake)
    if data['meta'].get('distant_glide'):
        xyz[:,2] = _glide_height(xyz[:,2], unit, fps)
    # Keep the native rest bend at the switch. Draw the shank back after
    # push-off and reach forward before the last part of the descent.
    for j,s in enumerate(sides):
        for b,target in (('upper_arm_fk',.67*tuck-.19*brake),
                         ('forearm_fk',1.04*tuck-.08*brake),
                         ('hand_fk',.05*tuck-.10*brake)):
            idx = sk.names.index(b+s)
            angles[:,idx] *= (.12*tuck)[:,None]
            angles[:,idx,0] += target*(1.-.12*tuck)
    # Static perching: both feet stay close to the same image points.
    # In this case changing apparent body length is a poor depth cue.
    uv = data['uv'][:,data['feet']]
    screen = uv*data['body_px'][:,None,None]
    valid = data['weight'][:,data['feet']]>.13
    grounded = data['flight']==0.
    perch = np.zeros(len(rot),bool)
    walking = np.zeros_like(perch)
    correction = np.zeros_like(xyz)
    offset = np.einsum('nij,nkj->nki',rot,rest-ref+delta*unit)
    for a,b in _runs(grounded):
        if b-a < max(4,.25*fps): continue
        v = valid[a:b].all(1)
        if v.mean()<.40: continue
        mid = screen[a:b][v].mean(1)
        reach = np.ptp(np.percentile(mid,[8,92],axis=0),axis=0)
        if np.linalg.norm(reach)>.34*np.median(data['body_px'][a:b]): continue
        steps = _step_peaks(screen[a:b],v,data['body_px'][a:b],fps)
        if steps is not None:
            walking[a:b] = True
            correction[a:b] = _walk(xyz[a:b],offset[a:b],rot[a:b],rest,ref,unit,*steps)
            data['meta']['step_peaks'] = data['meta'].get('step_peaks',0)+len(steps[0])
            continue
        perch[a:b] = True
        center = xyz[a:b]+offset[a:b].mean(1)
        correction[a:b] = center[0]-center
    # Continue any accumulated drift removal across flight boundaries.
    bias = np.zeros(3)
    last = 0
    for a,b in _runs(perch | walking):
        xyz[last:a] += bias
        xyz[a:b] += correction[a:b]+bias
        bias += correction[b-1]
        last = b
    xyz[last:] += bias
    data['meta']['perch_frames'] = int(perch.sum())
    for j,s in enumerate(sides):
        world = xyz+offset[:,j]
        support = grounded & ~walking & (perch | (data['contact'][:,j]>.32))
        for a,b in _runs(support):
            if b-a<2: continue
            gap = world[a]-world[a:b]
            gap *= np.minimum(1.,.13*unit/np.linalg.norm(gap,axis=1).clip(1.e-7))[:,None]
            world[a:b] += gap
        name = 'hand_ik'+s
        basis = np.array(sk.bones[name]['matrix'])[:3,:3]
        location[name] = (np.einsum('nji,nj->ni',rot,world-xyz)+ref-rest[j])@basis
    location[root] = (xyz-pivot-rot@(ref-pivot))@sk.basis[0]


def hovering(p,contours,fps):
    """Detect resolved slow-motion beats where a wing crosses the body.

    An oblique hovering bird can project both tips onto the tail. Use the
    signed silhouette breadth normal to the beak-tail axis, independently
    of side labels. Require repeated beats, ascent and stable body scale.
    """
    from scipy.signal import find_peaks
    n = len(contours)
    if n<2*fps: return None
    bill,tip = p['bill'],p['tail_tip']
    good = np.minimum(bill[:,2],tip[:,2])>.14
    if good.mean()<.65: return None
    t = np.arange(n)
    def track(points):
        a = np.array([np.interp(t,t[good],x[good]) for x in points[:,:2].T]).T
        return _smooth(median_filter(a,(5,1),mode='nearest'),.09*fps)
    head,tail = track(bill),track(tip)
    axis = head-tail
    length = np.linalg.norm(axis,axis=1)
    body = np.median(length)
    if body<4 or np.std(length)>.16*body: return None
    sign = np.sign(np.median(axis[:,0]))
    if np.median(sign*axis[:,0])<.24*body: return None
    altitude = (head[0,1]-head[:,1])/body
    if np.ptp(altitude)<.63 or altitude[-1]<.55: return None
    normal = sign*axis[:,::-1]*[1.,-1.]/np.maximum(length[:,None]*body,1.)
    breadth = np.zeros((n,2))
    for i,poly in enumerate(contours):
        if len(poly)<4: continue
        d = (poly-tail[i])@normal[i]
        breadth[i] = [d.min(),d.max()]
    breadth = _smooth(median_filter(breadth,(5,1),mode='nearest'),.08*fps)
    wave = breadth.sum(1)
    peaks,_ = find_peaks(wave,prominence=.31,height=.48,distance=.44*fps)
    if len(peaks)<2: return None
    period = np.median(np.diff(peaks))
    if period<.55*fps: return None
    # Touchdown may precede the final recovery. Look for a plateau in
    # altitude, then let the wing close only after the last large stroke.
    ground = np.zeros(n,bool)
    opening = np.ones(n)
    settled = abs(altitude-np.median(altitude[-round(.4*fps):]))<.05
    if np.mean(settled[-round(.56*fps):])>.85:
        moving = np.flatnonzero(~settled)
        land = int(moving[-1]+1) if len(moving) else n
        ground[land:] = True
        end = max(land,peaks[-1])
        width = np.maximum(-breadth[:,0],breadth[:,1])
        # The wings need time to sweep aft after the final lift, even
        # when one disappears into the frontal silhouette.
        delayed = np.interp(t-.14*period,t,width)
        opening[end:] = _ramp((delayed[end:]-.26)/.47)
        opening = _smooth(opening,.10*fps)
    # A local midline follows the changing angle of attack during braking.
    from scipy.ndimage import percentile_filter
    baseline = percentile_filter(wave,50,size=round(period),mode='nearest')
    elevation = np.clip(1.65*(wave-.72*baseline),-1.15,1.24)
    return opening,ground,elevation,period
