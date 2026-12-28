"""Shot-local correspondence, proportions and ground contacts, with no new inference."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gauss, median_filter
from scipy.interpolate import PchipInterpolator

PAIRS = ('front','back')
JOINTS = ('thai','knee','paw')
SIDES = ('left','right')

def smooth(x, sigma):
    return gauss(x,sigma,axis=0,mode='nearest')

def crossings(delta):
    a=np.sign(delta)
    a=a[a!=0]
    return int(np.count_nonzero(np.diff(a)))

def path(chain, ids, unit, fps):
    # Pair of successive assignment bits is a second-order Viterbi state.
    # Degenerate observations are skipped and reconstructed on the chosen path.
    n=len(ids)
    if n<2:return np.zeros(n,int)
    q=chain[ids]
    x=np.stack([q,q[:,::-1]],1)[...,:2]
    conf=np.stack([q,q[:,::-1]],1)[...,2]
    dt=np.diff(ids)*30./fps
    v=(x[1:,None]-x[:-1,:,None])/dt[:,None,None,None,None,None]/unit[ids[1:],None,None,None,None,None]
    reliability=np.minimum(conf[1:,None],conf[:-1,:,None])*[.12,.35,1.]
    vel=np.linalg.norm(v,axis=-1)
    # A stationary supporting paw must not be replaced by the passing leg.
    transition=(np.minimum(vel,.3)**2*reliability).sum((3,4))*.4
    transition+=np.array([[0,.0015],[.0015,0]])[None]
    transition[:,:,1]+=.0008
    cost=transition[0].copy()
    cost[1]+=.0015
    pointers=[]
    for i in range(1,n-1):
        prev=v[i-1,:,:,None]
        cur=v[i,None]
        acc=np.linalg.norm(cur-prev,axis=-1)
        weight=np.minimum(reliability[i-1,:,:,None],reliability[i,None])
        lock=(np.linalg.norm(prev[...,2,:],axis=-1)<.025)&(dt[i]<3)
        swap_cost=(lock*np.minimum(vel[i,None,...,2],.18)**2).sum(-1)
        trial=cost[:,:,None]+(weight*np.minimum(acc,.24)**2).sum((-1,-2))+swap_cost
        pointers.append(trial.argmin(0))
        cost=trial.min(0)+transition[i]
    result=list(np.unravel_index(cost.argmin(),cost.shape))
    for prev in reversed(pointers):
        result.insert(0,int(prev[result[0],result[1]]))
    return np.asarray(result)

def bridge_joints(chain, ids, scale, fps):
    """Reject isolated joint substitutions after side assignment, before gap fill."""
    if len(ids)<4:
        return {}
    xy=chain[ids,:,:,:2]
    unit=scale[ids,None,None]
    # A short, two-sided robust prediction on distinct observations. Ignore
    # missing crossings here, as their interpolants would perpetuate a kink.
    width=2*max(2,round(.10*fps))+1
    median=lambda v: median_filter(v,(width,)+(1,)*(v.ndim-1),mode='nearest')
    seg=np.diff(xy,axis=2)
    length=np.linalg.norm(seg,axis=-1)/unit
    direction=seg/np.linalg.norm(seg,axis=-1,keepdims=True).clip(1.e-6)
    bend=np.arccos(np.clip(np.prod(direction,axis=2).sum(-1),-1,1))
    spike=np.abs(length-median(length))>np.maximum(.095,.35*median(length))
    kink=np.abs(bend-median(bend))>.55
    # A knee from the opposing track may have a plausible length and even
    # bend. Also test segment direction against the local vector median.
    deviation=np.linalg.norm(seg-median(seg),axis=-1)/unit
    odd=spike | (deviation>.21) | (kink[:,:,None] & (deviation>.09))
    suspect=np.stack([odd[:,:,0],odd.any(2),odd[:,:,1]],axis=2)
    residual=xy-median(xy)
    jump=np.linalg.norm(residual,axis=-1)/unit
    # Fast cyclic motion has legitimate local extrema (especially a
    # gallop). Require a residual above that pair's normal travel budget.
    pace=np.median(np.linalg.norm(np.diff(chain[...,:2],axis=0),axis=-1)/scale[1:,None,None])
    relative=np.linalg.norm(residual-np.median(residual,axis=2,keepdims=True),axis=-1)/unit
    reject=suspect & (jump>max(.105,pace*3.5)) & ((relative>pace*1.6)|(pace<.07))
    # Preserve genuinely fast paw extrema unless the distal segment
    # also exceeds an anatomical length estimate.
    reject[:,:,2]&=length[:,:,1]>1.45*median(length[:,:,1])
    report={}
    for side,joint in np.ndindex(2,3):
        hit=reject[:,side,joint]
        ok=ids[~hit]
        if len(ok)<2:continue
        bad=ids[hit]
        bad=bad[(bad>ok[0])&(bad<ok[-1])]
        if not len(bad):continue
        track=chain[:,side,joint]
        track[bad,:2]=PchipInterpolator(ok,track[ok,:2],axis=0)(bad)
        track[bad,2]=np.minimum(.12,track[bad,2]*.23)
        report[SIDES[side]+'_'+JOINTS[joint]]=(bad+1).tolist()
    return report


def recover(p, px, boxes, size, fps, known):
    report={}
    n=len(px)
    t=np.arange(n)
    for pair in PAIRS:
        raw=np.stack([np.stack([p[pair+'_'+s+'_'+j] for j in JOINTS],1) for s in SIDES],1)
        paws=raw[:,:,2,:2]
        diff=paws[:,0]-paws[:,1]
        reliable=raw[:,:,2,2].min(1)>.24
        # A cut-off limb may be a duplicate of the two visible front paws.
        crop=((boxes[:,0]<.012*size[0])|(boxes[:,2]>.988*size[0]))
        edge=np.min(np.minimum(paws[:,:,0],size[0]-paws[:,:,0]),1)<.26*px
        overlap=(np.linalg.norm(diff,axis=1)<.12*px)
        valid=reliable & ~overlap & ~(edge & crop)
        if pair=='back' and not known:
            # At entry the detector may label the visible forepaws twice.
            # Do not anchor either hind chain to an occluded pelvis.
            hip=p['tail_base']
            gap=np.abs(hip[:,0]-p['neck_base'][:,0])
            valid &= ~(crop & ((hip[:,2]<.26)|(gap<.55*px)))
        ids=np.flatnonzero(valid)
        result=raw.copy()
        swapped=[]
        repairs={}
        if len(ids)>=2:
            bits=path(raw,ids,px,fps)
            swapped=ids[bits>0].tolist()
            result[swapped]=result[swapped,::-1]
            repairs=bridge_joints(result,ids,px,fps)
            # Shape-preserving interpolation on full chains, not two copies of
            # one leg. Extend final offsets with the torso when out of frame.
            anchor=p['neck_base' if pair=='front' else 'tail_base'][:,:2]
            if pair=='back' and not known and ids[0] and crop[0]:
                # Carry the first measurable hip offset with the shoulders.
                i=ids[0]
                neck=p['neck_base'][:,:2]
                anchor=anchor.copy()
                anchor[:i]=neck[:i]+(anchor[i]-neck[i])*px[:i,None]/px[i]
            anchor=smooth(median_filter(anchor,(5,1)),2.)
            pred=PchipInterpolator(ids,result[ids,:,:,:2],axis=0)(t.clip(ids[0],ids[-1]))
            for i in (ids[0],ids[-1]):
                outside=t<i if i==ids[0] else t>i
                pred[outside]+=((anchor[outside]-anchor[i])[:,None,None,:])
            for i in np.flatnonzero(~valid):
                # At a crossing keep a single observed leg only when it
                # agrees with the motion extrapolated from both directions.
                j=raw[i,:,2,2].argmax()
                err=np.linalg.norm(pred[i,:,2]-paws[i,j],axis=1)
                k=int(err.argmin())
                result[i,:,:,:2]=pred[i]
                result[i,:,:,2]=.135
                if raw[i,j,2,2]>.36 and err[k]<.08*px[i] and not edge[i]:
                    result[i,k,:,:2]=.7*pred[i,k]+.3*raw[i,j,:,:2]
                    result[i,k,:,2]=raw[i,j,:,2]*.8
                if i<ids[0] or i>ids[-1]:
                    result[i,:,:,2]=.065
        elif overlap.any():
            # A resting side-on pair has no measurable phase difference.
            result[overlap,1,:,2]*=.2
        for i,side in enumerate(SIDES):
            for j,label in enumerate(JOINTS):
                d=result[:,i,j]
                d[:,:2]=smooth(median_filter(d[:,:2],(3,1)),.68 if known else 1.)
                p[pair+'_'+side+'_'+label]=d
        report[pair]=dict(before=crossings(diff[:,0]),after=crossings(result[:,0,2,0]-result[:,1,2,0]),
                          joint_repairs_1based=repairs,swap_frames=swapped,bridged=int((~valid).sum()))
    return report

def proportions(p,sk,px,known):
    init=np.ones(6)
    if known:return init
    for i,pair in enumerate(PAIRS):
        for j in (1,2):
            runs=[]
            for side in SIDES:
                a,b=[p[pair+'_'+side+'_'+JOINTS[k]] for k in [j-1,j]]
                good=np.minimum(a[:,2],b[:,2])>.39
                d=np.linalg.norm(a[:,:2]-b[:,:2],axis=1)/px
                runs.extend(d[good & (d>.035) & (d<1.05)])
            if len(runs)>=6:
                name=('FK_forearm.L','FK_palm_f.L','FK_shin.L','FK_palm_b.L')[2*i+j-1]
                fraction=np.linalg.norm(sk.head(name,'tail')-sk.head(name))/sk.unit
                init[i*3+j]=np.clip(np.percentile(runs,65)/fraction,.6,1.8)
    return init

def stationary_pan(paws, fps, known, weights=None):
    """Local common motion only while the inter-paw shape stays fixed."""
    n=len(paws)
    if known or n<8:return np.zeros(n,bool)
    v=np.gradient(smooth(paws,.8),axis=0)*fps/30.
    relative=np.linalg.norm(v-v.mean(1,keepdims=True),axis=2)
    speed=np.linalg.norm(v,axis=2)
    width=min(n//2,max(4,round(.22*fps)))
    mask=np.zeros(n,bool)
    for i in range(n):
        sl=slice(max(0,i-width),min(n,i+width+1))
        pace=np.percentile(speed[sl],72)
        mask[i]=(.009<pace<.075 and np.percentile(relative[sl],72)<.34*pace
                 and np.percentile(relative[sl],95)<.014)
    # Rapid reframing also moves the feet together. Require strong
    # coherence in the surrounding windows and during the displacement.
    half=max(3,round(.14*fps))
    for i in np.flatnonzero(~mask):
        sl=slice(max(0,i-half),min(n,i+half+1))
        pace=np.percentile(speed[sl],72)
        if pace>=.06 and np.percentile(relative[sl],85)<min(.042,.22*pace):
            mask[i]=True
    if weights is not None:
        mask &= (weights>.08).sum(1)>=2
    return mask


def pan_gain(paws,mask,fps):
    """Keep the shared camera component through a small postural change.
    Fast strides and jumps must retain their full common displacement.
    """
    from scipy.ndimage import maximum_filter1d
    v=np.gradient(smooth(paws,.8),axis=0)*fps/30.
    spread=np.linalg.norm(v-v.mean(1,keepdims=True),axis=2).max(1)
    speed=np.linalg.norm(v.mean(1),axis=1)
    nearby=maximum_filter1d(mask,2*round(.7*fps)+1)
    coherent=np.clip((.05-spread)/.034,0.,1.)*np.clip((.08-speed)/.025,0.,1.)
    return np.where(mask,1.,nearby*coherent)


def remove_pan(values,mask,sigma):
    """Integrate drift increments so a gate change cannot teleport the root."""
    drift=smooth(values,sigma)
    step=np.diff(drift,axis=0,prepend=drift[:1])
    return np.cumsum(step*mask[:,None],axis=0)


def phases(paws,weights,fps,known):
    # Coordinates in body units. Relative pace and repeated airborne
    # intervals separate gallop from alternating footfalls.
    rate=fps/30.
    pan=stationary_pan(paws,fps,known,weights)
    if pan.any():
        gain=pan_gain(paws,pan,fps)
        paws=paws-remove_pan(paws.mean(1),gain,1.)[:,None]
    z=paws[:,:,1]
    vf=np.gradient(smooth(paws,.8),axis=0)*rate if len(paws)>1 else np.zeros_like(paws)
    speed=np.linalg.norm(vf,axis=2)
    floor=median_filter(z,(5,1),mode='nearest')
    from scipy.ndimage import percentile_filter
    floor=percentile_filter(floor,15,size=(max(7,round(.75*fps)),1),mode='nearest')
    height=np.maximum(z-floor,0)
    fast=(np.min(height,axis=1)>.067).mean()>.07 or np.percentile(speed,72)>.116
    stride='RUN' if fast else 'WALK_TROT'
    contact=np.exp(-(speed/.058)**2-(height/.115)**2)*np.clip(weights*2.5,0,1)
    if not fast:
        for i,j in ((0,2),(1,3)):
            side=np.clip((speed[:,i]-speed[:,j])/.075,-1,1)
            contact[:,i]*=1.-.5*side
            contact[:,j]*=1.+.5*side
    return np.clip(smooth(contact,.68),0,1),stride
