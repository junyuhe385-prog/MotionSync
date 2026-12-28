"""Independent motion and appearance verification for sparsely visible targets."""
import cv2 as cv
import numpy as np


def _appearance(im):
    lab=cv.cvtColor(im,cv.COLOR_BGR2LAB).astype(np.int32)
    return (lab[:,:,0]//20)*1024+(lab[:,:,1]//8)*32+lab[:,:,2]//8


def _palette(rgb,m):
    # Broaden colour bins slightly across changes in illumination.
    counts=np.bincount(_appearance(rgb)[m>0],minlength=13*1024)
    hist=counts.reshape(13,32,32).astype('f')
    hist=cv.GaussianBlur(hist,(3,3),.65)
    hist=(hist+.25*np.roll(hist,1,axis=2)+.25*np.roll(hist,-1,axis=2))
    return np.minimum(1,hist.ravel()/max(1,hist.max()*.14))


def _local_motion(prev,gray,rect,delta,bg):
    # Predict the optical-flow window with the last reliable target velocity.
    x,y,w,h=rect
    roi=np.zeros_like(prev)
    cv.rectangle(roi,(x,y),(x+w,y+h),255,-1)
    q=cv.goodFeaturesToTrack(prev,220,.006,8,mask=roi)
    if q is None:return None
    nxt,st,err=cv.calcOpticalFlowPyrLK(prev,gray,q,np.float32(q+delta),maxLevel=2,
                                      flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    back,bst,_=cv.calcOpticalFlowPyrLK(gray,prev,nxt,q.copy(),maxLevel=2,flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    a,b=q[:,0],nxt[:,0]
    shift=np.linalg.norm(b-(a@bg[:2,:2].T+bg[:2,2]),axis=1)
    valid=(st.ravel()>0)&(bst.ravel()>0)&(err.ravel()<14)&(np.linalg.norm(back[:,0]-a,axis=1)<2.)
    valid&=(shift>max(2.,.2*np.linalg.norm(delta-bg[:2,2])))&(np.linalg.norm(b-a-delta,axis=1)<max(15,.55*np.linalg.norm(delta)))
    return a[valid],b[valid]


def rescue(sam,im,i,state,pts,vis,meta,cam):
    """Run a positive-point SAM query on the moving part, even with zero original points."""
    x,y,w,h,area,conf=meta
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    H,W=gray.shape
    size=np.array([w,h])
    if state.get('disabled'):return
    if not state:
        from points187 import mask
        m,s=mask(sam,[x,y,w,h])
        if not m.any() or s<.45:
            state['disabled']=True
            return
        state.update(palette=_palette(im,m),gray=gray,center=np.array([x+w/2,y+h/2]),i=i,
                     velocity=np.zeros(2),scale=1.)
        return
    k=state['i']
    dt=i-k
    old=state['center']
    scale=state['scale']
    delta=state['velocity']*dt
    pred=old+delta
    ratio=1.
    known=vis[i]&vis[k]&np.isfinite(pts[i]).all(1)&np.isfinite(pts[k]).all(1)
    if known.sum()>=3:
        d=np.median(pts[i,known]-pts[k,known],0)
        if k==0 or np.linalg.norm(d-delta)<.15*scale*np.linalg.norm(size):
            delta=d
            pred=old+d
    bg=cam[i]@np.linalg.inv(cam[k])
    ospan=scale*size
    motion=_local_motion(state['gray'],gray,np.int32(np.r_[old-ospan/2,ospan]),delta,bg)
    support=0
    if motion is not None:
        a,b=motion
        if len(a)>=3:
            A,inl=cv.estimateAffinePartial2D(a,b,ransacReprojThreshold=3.)
            if A is not None and inl.sum()>=3:
                keep=inl.ravel()>0
                support=int(keep.sum())
                if np.linalg.norm(np.ptp(a[keep],axis=0))>.32*np.linalg.norm(ospan) and .8<A[0,0]<1.12:
                    ratio=.65*A[0,0]+.35
                pred=old+np.median((b[keep]-old)-(a[keep]-old)*ratio,0)
                a,b=a[keep],b[keep]
    # With little support keep the prior size. An adaptive zoom extrapolated
    # through a narrow slit quickly shrinks a large object into a few pixels.
    if support<8 or np.linalg.norm(np.ptp(a,axis=0))<.36*np.linalg.norm(ospan):
        ratio=1.
    scale*=ratio
    if support>=5:
        extrema=np.percentile(b,[5,95],axis=0)
        scale=max(scale,.92*float(np.max((extrema[1]-extrema[0])/size)))
    if vis[i].sum()>=4:
        valid=vis[i]&np.isfinite(pts[i]).all(1)
        if valid.sum()>=4:
            A,inl=cv.estimateAffinePartial2D(pts[0,valid],pts[i,valid],ransacReprojThreshold=5.)
            if A is not None and inl.sum()>=4:
                obs=A@np.r_[x+w/2,y+h/2,1.]
                if np.linalg.norm(obs-pred)<.22*np.linalg.norm(ospan) and .8*scale<A[0,0]<1.22*scale:
                    pred=.45*pred+.55*obs
                    scale=.55*scale+.45*A[0,0]
            if valid.sum()>=6:
                spread=np.ptp(pts[i,valid],axis=0)
                scale=max(scale,min(1.05*state['scale'],float(np.max(spread/size))))
    scale=np.clip(scale,.81*state['scale'],1.18*state['scale'])
    drift=pred-old
    state.update(gray=gray,i=i,velocity=drift/dt if k==0 else .42*state['velocity']+.58*drift/dt,
                 center=pred,scale=scale)
    if vis[i].mean()>.5:return
    quality=0.
    span=size*scale
    low=np.maximum(0,pred-.58*span)
    high=np.minimum([W,H],pred+.58*span)
    if support>=3 and min(high-low)>=12:
        color=state['palette'][_appearance(im)]
        moving=np.zeros_like(gray)
        for pt in np.int32(b):cv.circle(moving,tuple(pt),max(8,int(min(span)*.09)),1,-1)
        scores=cv.GaussianBlur(color*moving,(0,0),max(2,min(span)*.03))
        left,top=np.int32(low);right,bottom=np.int32(high)
        _,peak,_,loc=cv.minMaxLoc(scores[top:bottom,left:right])
        if peak>.15:
            q=np.float32([loc+low])
            ms,ss,_=sam.predict(point_coords=q,point_labels=np.array([1]),box=np.r_[low,high].astype('f'),multimask_output=True)
            for m,s in zip(ms,ss):
                if s<.48:continue
                yy,xx=np.nonzero(m)
                if not .008*area*scale**2<len(xx)<2.2*area*scale**2:continue
                ink=color[yy,xx].mean()
                hits=m[np.clip(b[:,1].astype(int),0,H-1),np.clip(b[:,0].astype(int),0,W-1)].sum()
                if ink>.26 and hits>=2 and (moving[yy,xx]>0).mean()>.06:
                    quality=max(quality,float(s)*min(1.,ink*1.8)*min(1.,hits/4))
    return [*pred,scale,quality,support]

