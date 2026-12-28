"""Short within-shot holes only. Interpolate in ARP local rotation space."""
import numpy as np
from mathutils import Quaternion
from .continuity174 import runs, smooth, norm, applyrc, transpose, channels, set_samples
from .core import arp

def edge_gaps(t, R, f, delta, fps):
    # Partial bodies near frame edges lack enough shoulders for the overlap test.
    # Require a bounded box supported on both sides; don't bridge cuts or exits.
    visible=t['vis']
    w,h=t['size']
    centers=t['box_center']
    p=t['P'][:,5:7].mean(1)
    scale=f.reshape(-1)/np.maximum(1.e-6,-p[:,2])
    projection=p[:,:2]*[1,-1]*scale[:,None]+[w/2,h/2]+t['offset']
    result=[]
    for a,b in runs(~visible):
        pad=max(4,int(fps*.36))
        if a<pad or b+pad>len(p) or b-a>min(48,round(fps*1.25)):continue
        if not (visible[a-pad:a].all() and visible[b:b+pad].all()):continue
        if t['score'][a:b,:11].max()>1.1:continue
        if t['manual'][a-pad:b+pad].any() or np.any(p[a:b,2]>=0):continue
        z=np.array([a-1,b])
        size=t['h'][z]
        if min(size)<.17*h or max(size)>1.7*min(size):continue
        if norm(centers[b]-centers[a-1])>.75*np.mean(size):continue
        if not np.all((centers[z]>[.025*w,.04*h])&(centers[z]<[.975*w,.96*h])):continue
        if min(t['score'][a-pad:a,:7].max(),t['score'][b:b+pad,:7].max())<2.3:continue
        if np.max(t['score'][a-1:b+1,13:17])>1.9:continue
        # Extend a damped center velocity briefly. Match both transitions in camera
        # space so the puppet doesn't pop to the center as its track drops.
        at=np.arange(a-pad,b+pad)
        goal=centers[at].copy()
        u=np.linspace(0.,1.,b-a+2)[1:-1,None]
        left,right=centers[z]
        v0=(left-centers[a-4])/3
        v1=(centers[b+3]-right)/3
        goal[pad:-pad]=(1-u)*left+u*right+u*(1-u)*min(10,b-a)*((1-u)*v0-u*v1)
        goal[:,1]+=t['h'][at]*.52
        goal=smooth(goal,2)
        err=goal-projection[at]
        if not np.isfinite(err).all() or norm(err).max()>.54*w:continue
        fall=np.sin(np.linspace(0,np.pi/2,pad))**2
        weight=np.r_[fall,np.ones(b-a),fall[::-1]][:,None]
        correction=np.c_[err*[1,-1]/scale[at,None],np.zeros(len(at))]
        delta[at]=delta[at]*(1-weight)+applyrc(transpose(R[at]),correction)*weight
        result.append((a,b))
    return result

def interpolate(rig, intervals, n):
    # Keep the evaluated root path (it includes moving-camera parent transforms).
    # Slerp between short velocity predictors, bounded to avoid extrapolation spin.
    fc=channels(rig)
    count=0
    for name in arp:
        key='pose.bones["'+name+'"].rotation_quaternion'
        group=[fc.get((key,i)) for i in range(4)]
        if not all(g and len(g.keyframe_points)==n and not g.mute and not g.modifiers for g in group):continue
        tmp=np.empty((4,n,2),'f')
        for g,data in zip(group,tmp):g.keyframe_points.foreach_get('co',data.ravel())
        if not np.allclose(tmp[:,:,0],np.arange(1,n+1)):continue
        val=tmp[:,:,1].T.copy()
        changed=np.zeros(n,bool)
        for start,end in intervals:
            a,b=start-2,end
            if not 1<=a<b<n-1:continue
            y,q,r,z=(Quaternion(val[i].tolist()).normalized() for i in (a-1,a,b,b+1))
            if q.dot(y)<0:y.negate()
            if q.dot(r)<0:r.negate()
            if r.dot(z)<0:z.negate()
            def offset(p,near):
                diff=near.rotation_difference(p)
                return diff.axis,min(.20,diff.angle)
            axis0,da=offset(q,y)
            axis1,db=offset(r,z)
            for i in range(a+1,b):
                u=(i-a)/(b-a)
                v=u*u*(3-2*u)
                l=q@Quaternion(axis0,da*min(2.,i-a)*(1-u)**2)
                h=r@Quaternion(axis1,db*min(2.,b-i)*u**2)
                x=l.slerp(h,v)
                if x.dot(q)<0:x.negate()
                val[i]=x
                changed[i]=True
        if changed.any():
            count+=1
            for i,g in enumerate(group):set_samples(g,val[:,i],changed)
    return count
