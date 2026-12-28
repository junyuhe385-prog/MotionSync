"""Retarget the fitted proxy onto native leg IK targets; keep FK angles untouched."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.spatial.transform import Rotation


def smooth(a, width):
    return gaussian_filter1d(a,width,axis=0,mode='nearest')


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def lock(x, stance, unit, fps, run=False):
    """Use the touchdown position for the whole step, easing offsets in air."""
    delta=np.zeros_like(x)
    amount=np.zeros(len(x))
    softness=max(1,round((.06 if run else .13)*fps))
    for a,b in intervals(stance):
        if b-a<2:continue
        anchor=x[a]
        d=anchor-x[a:b]
        # Bound a mistracked plant by the distance the paw can sweep in
        # one support interval. Do not truncate normal full-length steps.
        reach=unit*np.clip((b-a)*(.185 if run else .052)*30/fps,.38,1.2)
        d*=np.minimum(1.,reach/np.linalg.norm(d,axis=1).clip(1.e-6))[:,None]
        delta[a:b]=d
        amount[a:b]=1.
        for j in range(1,softness+1):
            gain=.5+.5*np.cos(np.pi*j/(softness+1))
            for i,u in ((a-j,0),(b-1+j,-1)):
                if 0<=i<len(x) and gain>amount[i]:
                    delta[i]=gain*d[u]
                    amount[i]=gain
    return x+delta


def swing(x,foot,unit,fps):
    """Couple horizontal acceleration to clearance between planted steps."""
    for a,b in intervals(~foot):
        i,j=max(0,a-1),min(len(x)-1,b)
        if j-i<3 or j-i>fps*.7:continue
        dist=np.linalg.norm(x[j,:2]-x[i,:2])/unit
        if dist<.10:continue
        t=(np.arange(a,b)-i)/(j-i)
        arc=np.sin(np.pi*t)
        height=unit*np.clip(dist*.24,.085,.176)
        x[a:b,2]=np.maximum(x[a:b,2],height*arc)
        # Ease both ends so that a paw travels slowly at ground proximity.
        travel=t**3*(10-15*t+6*t*t)
        straight=x[i,:2]+travel[:,None]*(x[j,:2]-x[i,:2])
        gain=(.18*arc**2)[:,None]
        x[a:b,:2]=straight+gain*(x[a:b,:2]-straight)


def run_clearance(x,foot,unit,fps):
    """On a calibrated gallop, resolve the roll through toe-off and impact.
    Scale swing clearance with actual horizontal speed in world space.
    """
    if len(x)<3:return
    for a,b in intervals(foot):
        if b-a<2:continue
        for i,j in ((a-1,a),(b,b-1)):
            if 0<=i<len(x) and x[i,2]<.13*unit:
                d=x[i,:2]-x[j,:2]
                if np.linalg.norm(d)*fps/30<.21*unit:
                    x[i,:2]=x[j,:2]+d*.18
    speed=np.linalg.norm(np.gradient(x[:,:2],axis=0),axis=1)*fps/30
    clearance=np.minimum(.36*speed,.32*unit)
    free=~foot
    x[free,2]=np.maximum(x[free,2],clearance[free])


def flex(x,foot,axis,rot,unit,fps,run,hind):
    """Pitch in the sagittal plane. A trailing hind paw extends on push-off."""
    if len(x)<2:return np.zeros(len(x))
    # Negative local Y points forward. A positive local X rotation points
    # the toes downwards. Follow the metacarpus/metatarsus during extension.
    trailing=np.arctan2(axis[:,1],np.maximum(-axis[:,2],.05*unit))
    v=np.gradient(x,axis=0)*fps/(30*unit)
    forward=-np.sum(v*rot[:,:,1],axis=1)
    speed=np.hypot(forward,v[:,2])
    ascent=np.arctan2(v[:,2],np.maximum(abs(forward),.05))
    pitch=(.61 if hind else .42)+.60*trailing+.31*ascent
    pitch*=np.clip(speed/.12+.42,0,1)
    pitch=smooth(pitch.clip(-.20,1.18 if run else .55),max(.6,.027*fps))
    lift=np.clip(x[:,2]/(unit*(.22 if run else .14)),0,1)
    return pitch*lift*(~foot)*(rot[:,2,2]>.35)


def apply(sk,data,rot,pos,location):
    unit=sk.unit
    meta=data['meta']
    n=len(rot)
    root=sk.root
    basis=sk.basis[0]
    pivot=sk.head(root)
    run=meta['stride']=='RUN'
    fps=data['fps']
    ref=sk.origin
    rest=np.array([sk.head('FK_palm_'+k,'tail')
                    for k in ('f.L','b.L','f.R','b.R')])
    local=data['transfer'][:,data['feet']]*unit
    # Rigid root frame of the destination before support correction.
    limb=np.einsum('nji,nkj->nki',rot,local-pos[:,None]*unit)+ref
    stride=(limb-rest)
    xyz=pos*unit
    if not data['known']:
        # Estimate the cat's travel per step from its own anatomy. Do not
        # convert zoom-induced apparent size jitter into foot travel.
        lengths=np.array([np.linalg.norm(sk.head(b+'.L','tail')-sk.head(b+'.L'))
                          for b in ('FK_arm','FK_forearm','FK_palm_f','FK_thigh','FK_shin','FK_palm_b')])
        factor=float(lengths.sum()/lengths.dot(meta['bone_scale']))
        xyz=xyz[:1]+(xyz-xyz[:1])*factor
        xyz[:,:2]=smooth(xyz[:,:2],max(1.,fps*.08))
        meta['root_scale']=factor
    # Independent fore/hind gravity controls preserve a play bow or a down.
    for j,b in enumerate(('CTR_gravity_b','CTR_gravity_f')):
        v=-data['meta']['sink'][:,j,None]*unit*np.array([[0.,0.,1.]])
        location[b]=v@sk.basis[sk.names.index(b)]
    names=['CTR_leg_'+k for k in ('f.L','b.L','f.R','b.R')]
    anchors=np.stack([sk.head(k) for k in names])
    ankle=anchors+stride
    world=xyz[:,None]+np.einsum('nij,nkj->nki',rot,ankle-ref)
    if __package__:
        from .gait182 import stationary_pan,remove_pan,pan_gain
    else:
        from gait182 import stationary_pan,remove_pan,pan_gain
    paws=data['uv'][:,data['feet']]
    pan=stationary_pan(paws,fps,data['known'],data['weight'][:,data['feet']])
    meta['stationary_pan']=bool(pan.any())
    meta['pan_ranges_1based']=[[int(a+1),int(b)] for a,b in intervals(pan)]
    if pan.any():
        # Remove image-space drift in the stationary section, preserving
        # local foot offsets so the first real swing is still observable.
        gain=pan_gain(paws,pan,fps)
        paws=paws-remove_pan(paws.mean(1),gain,1.)[:,None]
        drift=remove_pan(world.mean(1),gain,1.5)
        xyz-=drift
        world-=drift[:,None]
    support=data['contact'].copy()
    valid=data['weight'][:,data['feet']]>.08
    if run:
        # During a gallop the camera may follow the subject. Sole height
        # is better evidence for an impact than a low screen velocity.
        z=data['uv'][:,data['feet'],1]
        low=np.array([np.percentile(z[v,j],12) if v.any() else 0. for j,v in enumerate(valid.T)])
        proximity=np.exp(-((z-low)/.102)**2)*valid
        # At speed, a low paw moving forward during touchdown is not
        # supporting yet. Pin only slow world-space samples near the floor.
        speed=np.linalg.norm(np.gradient(world[:,:,:2],axis=0),axis=2)/unit*fps/30 if n>1 else np.zeros_like(z)
        support=np.maximum(support,proximity)*np.exp(-(speed/.165)**2)
        support=np.maximum(support,.31*proximity)
    stance=(support>.32)&(rot[:,2,2,None]>.35)
    target=world.copy()
    if not data['known']:
        stance_floor=np.median(world[:,:,2][stance]) if stance.any() else np.percentile(world[:,:,2],12)
        xyz[:,2]-=stance_floor
        world[:,:,2]-=stance_floor
        target[:,:,2]-=stance_floor
        # Reduce camera bob using only grounded samples. Leave flight intact.
        heights=np.array([np.median(z[c]) if c.any() else 0. for z,c in zip(world[:,:,2],stance)])
        bias=smooth(heights.clip(-.22*unit,.22*unit),1.55)
        if run:
            # A moving camera can bias the body height relative to all
            # four legs after landing. Restore the supporting plane only
            # when several paws agree; preserve the measured flight arc.
            planted=(stance.sum(1)>=3)&(rot[:,2,2]>.75)&(data['upright']>.72)
            root_floor=xyz[:,2]-bias-pivot[2]-(rot@(ref-pivot))[:,2]
            residual=np.sign(root_floor)*np.maximum(np.abs(root_floor)-.055*unit,0.)
            bias+=smooth(np.where(planted,residual,0.),1.8)
        if 'background_pan_px' in meta and not run:
            # Limit compression on upright, fragmented walks when a merged
            # box may put the other animal's paws under this torso.
            floor=xyz[:,2]-bias-pivot[2]-(rot@(ref-pivot))[:,2]
            level=(rot[:,2,2]>.82) & (np.max(meta['sink'],axis=1)<.28)
            correction=np.minimum(floor+.095*unit,0.)
            bias+=smooth(np.where(level,correction,0.),1.3)
        xyz[:,2]-=bias
        target[:,:,2]-=bias[:,None]
    if not run:
        # Suppress depth oscillations due to side-on scale uncertainty. Recover
        # horizontal root velocity from stationary supporting feet.
        offset=target[:,:,:2]-xyz[:,None,:2]
        if n>1:
            velocity=np.diff(xyz[:,:2],axis=0)
            alt=-np.diff(offset,axis=0)
            conf=np.minimum(support[1:],support[:-1])**2
            amount=conf.sum(1)
            estimate=(alt*conf[:,:,None]).sum(1)/amount.clip(.01)[:,None]
            blend=.84*np.clip(amount/.45,0,1)[:,None]
            velocity=smooth(velocity*(1-blend)+estimate*blend,1.4)
            updated=np.vstack([xyz[0,:2],xyz[0,:2]+np.cumsum(velocity,axis=0)])
            target[:,:,:2]+=(updated-xyz[:,:2])[:,None,:]
            xyz[:,:2]=updated
    knee=data['transfer'][:,np.asarray(data['feet'])-1]*unit
    axis=np.einsum('nji,nkj->nki',rot,local-knee)
    pitch_stats={}
    shoulder=np.zeros((n,3))
    # When the hindquarters enter well after the shoulders, carry a
    # planted rest pose until one swing before the first reliable step.
    if not run and data.get('crop') is not None and data['crop'][0]:
        for j in (1,3):
            seen=np.flatnonzero(valid[:,j])
            if len(seen) and .5*fps<=seen[0]<1.5*fps:
                first=seen[0]
                end=first-round((.31 if j==1 else .40)*fps)
                if end>=2 and (rot[:first,2,2]>.35).all():
                    stance[:end,j]=True
                    stance[end:first,j]=False
    for j,name in enumerate(names):
        x=target[:,j]
        foot=stance[:,j]
        x[:,:2]=lock(x[:,:2],foot,unit,fps,run)
        # Outside the crop there is no evidence for simultaneous liftoff.
        # Carry a nearby touchdown backward only across an unseen prefix.
        seen=np.flatnonzero(valid[:,j])
        if not run and len(seen) and 0<seen[0]<.5*fps:
            first=seen[0]
            if foot[first:first+2].any():
                first+=int(not foot[first])
                if np.linalg.norm(x[0,:2]-x[first,:2])<.64*unit and (rot[:first,2,2]>.35).all():
                    x[:first,:2]=x[first,:2]
                    foot[:first]=True
        z=x[:,2]
        # Contact constraints must not be applied to inverted animals.
        roll=rot[:,2,2]>.35
        lift=np.maximum(z,0)
        if not run:
            dz=paws[:,j,1]
            pad=percentile_filter(dz,12,size=max(7,int(.72*fps)),mode='nearest')
            lift=np.maximum(.32*lift,np.clip(dz-pad,0,.24)*unit*.68)
        lift*=1.-np.clip(support[:,j]/.32,0,1)
        z[roll]=smooth(lift,.65 if run else 1.)[roll]
        z[roll&foot]=0.
        if not run and roll.all():
            swing(x,foot,unit,fps)
        if run and data['known'] and roll.all():
            run_clearance(x,foot,unit,fps)
        pitch=flex(x,foot,axis[:,j],rot,unit,fps,run,j%2==1)
        # Rotate around the sole and preserve clearance at the leading toe.
        z+=.093*unit*np.sin(pitch.clip(0))
        control=np.einsum('nji,nj->ni',rot,x-xyz)+ref-anchors[j]
        if not data['known'] and n>2:
            # Sudden contact changes on occluded or rolling subjects can
            # make the IK target snap. Ease only abnormally fast jumps in
            # the body frame, keeping clean walks and fast gallops intact.
            speed=np.linalg.norm(np.diff(control,axis=0),axis=1)*fps/(30*unit)
            jump=np.maximum(np.r_[0.,speed],np.r_[speed,0.])
            if np.percentile(speed,80)<.16:
                mix=np.clip((jump-.18)/.12,0.,1.)
                from scipy.ndimage import maximum_filter1d
                mix=maximum_filter1d(mix,5)[:,None]
                control+=mix*(smooth(control,1.25)-control)
                pitch+=mix[:,0]*(smooth(pitch,1.25)-pitch)
        if j%2==0 and not run:
            # At the end of a long stance let the shoulder follow a
            # trailing forepaw slightly instead of stretching the chain.
            base='CTR_gravity_f'
            origin=sk.head('FK_arm'+name[-2:])+location[base]@sk.basis[sk.names.index(base)].T
            reach=control+rest[j]-origin
            distance=np.linalg.norm(reach,axis=1)
            length=sum(np.linalg.norm(sk.head(b,'tail')-sk.head(b))
                       for b in ('FK_arm.L','FK_forearm.L','FK_palm_f.L'))
            extra=(distance-1.075*length).clip(0,.12*unit)
            shoulder+=foot[:,None]*reach*(extra/distance.clip(1.e-6))[:,None]
        pitch_stats[name]=np.degrees([pitch.min(),pitch.max()]).round(2).tolist()
        mat=np.asarray(sk.bones[name]['matrix'])[:3,:3]
        location[name]=control@mat
        # Cancel torso tilt before applying sagittal flexion.
        normal=rot[:,2,:]
        tilt=np.cross(normal, np.array([0.,0.,1.]))
        tilt*=-np.minimum(1.,.68/np.linalg.norm(tilt,axis=1).clip(1.e-6))[:,None]
        sole=Rotation.from_rotvec(tilt@mat)*Rotation.from_rotvec(pitch[:,None]*mat[0])
        data.setdefault('sole',{})[name]=sole.as_quat()[:,[3,0,1,2]]
    if not run:
        location['CTR_gravity_f']+=smooth(shoulder,max(.7,.04*fps))@sk.basis[sk.names.index('CTR_gravity_f')]
    meta['swing_pitch_deg']=pitch_stats
    location[root]=(xyz-pivot-rot@(ref-pivot))@basis
    data['support']=stance
    meta['stance_count']=stance.sum(axis=0).tolist()

def prone_pose(p, fps, azimuth):
    """Conservative whole-shot test in a pelvis-relative image frame."""
    left, right, hip, belly, spine = (p[k] for k in
        ('front_left_paw','front_right_paw','tail_base','belly_bottom','back_middle'))
    valid = np.minimum.reduce([v[:,2] for v in (left,right,hip,belly,spine)]) > .22
    if valid.sum() < max(8,.52*fps,.78*len(valid)):
        return
    a,b = [v[valid,:2]-hip[valid,:2] for v in (left,right)]
    forward = (a+b)*.5
    span = np.linalg.norm(forward,axis=1)
    scale = np.median(span)
    if scale < 8:
        return
    # A foreshortened low torso can still have a large shoulder-to-paw
    # gap. Look for paws separated in depth, and a low ventral silhouette.
    split = a-b
    clearance = hip[valid,1]+forward[:,1]-belly[valid,1]
    depth = belly[valid,1]-spine[valid,1]
    low = ((clearance < .42*span) & (clearance > -.08*span) &
           (depth > .12*span) & (np.linalg.norm(split,axis=1) > .28*span) &
           (abs(split[:,1]) > .085*span))
    # A short rise at either end must not be overwritten by a down pose.
    window = max(3,round(.32*fps))
    if low.mean() < .78 or np.convolve(low,np.ones(window),'valid').min() < .45*window:
        return
    for v in (a,b):
        if np.percentile(np.linalg.norm(v-np.median(v,0),axis=1),90) > .085*scale:
            return
    # Bilateral feet determine which side of the camera the trunk faces.
    sign = 1 if np.median(split[:,0]) >= 0 else -1
    heading = np.arccos(np.clip(-np.median(forward[:,0])/scale,-.95,.95))*sign
    nose = p['nose']
    muzzle = nose[:,:2]-p['back_base'][:,:2]
    ok = np.flatnonzero(np.minimum(nose[:,2],p['back_base'][:,2])>.30)
    if len(ok):
        muzzle = np.stack([np.interp(np.arange(len(nose)),ok,v[ok]) for v in muzzle.T],1)
        muzzle = smooth(muzzle/scale,max(1.,.10*fps))
    else:
        muzzle = np.tile([-.52*np.cos(heading),.19],(len(nose),1))
    yaw = sign*np.arccos(np.clip(-muzzle[:,0]/.52,-.98,.98))-heading
    pitch = np.clip((muzzle[:,1]-.19)*1.5,-.30,.36)
    # Use a robust shot estimate so landmark chatter cannot pump the
    # pelvis or drag a planted paw. Cap lateral reach in trunk units.
    sink = np.clip(.83-.35*np.median(clearance/span),.66,.745)
    spread = np.clip(.18*(np.median(np.linalg.norm(split,axis=1)/span)-.28),.01,.065)
    reach = np.clip(.80-.75*np.median(depth/span),.35,.60)
    return heading+azimuth, yaw.clip(-1.95,1.95), pitch, sink, spread, reach


def down(sk,data,angles,rot,location):
    heading,yaw,pitch,sink,spread,extension = data['prone']
    rot[:] = Rotation.from_rotvec([0.,0.,heading]).as_matrix()
    n = len(rot)
    location[sk.root] = np.zeros((n,3))
    for k in ('CTR_gravity_b','CTR_gravity_f'):
        angles[:,sk.names.index(k)] = 0.
        location[k] = np.tile([0.,0.,-sink*sk.unit],(n,1)) @ sk.basis[sk.names.index(k)]
    for k,w in [('CTR_neck_a',.32),('CTR_neck_b',.32),('CTR_head',.36)]:
        angles[:,sk.names.index(k)] = np.stack([pitch,pitch*0,yaw],1)*w
    # The uncorrected fit can convert spurious torso reversals into
    # high-frequency tail and ear motion. Retain the slower articulation.
    for i,name in enumerate(sk.names):
        if name.startswith(('CTR_tail','CTR_ear')):
            angles[:,i] = smooth(angles[:,i],max(1.,.12*data['fps']))
    data['sole'] = {}
    for suffix,sign in (('.L',1),('.R',-1)):
        for side,reach in [('f',extension),('b',.20)]:
            k = 'CTR_leg_'+side+suffix
            basis = np.asarray(sk.bones[k]['matrix'])[:3,:3]
            location[k] = np.tile([sign*spread,-reach,0.],(n,1))*sk.unit @ basis
            data['sole'][k] = np.tile([1.,0.,0.,0.],(n,1))
    data['support'] = np.ones((n,4),bool)
    data['meta'].update(prone=True,prone_sink=float(sink),prone_spread=float(spread),stride='PRONE',stance_count=[n]*4)
