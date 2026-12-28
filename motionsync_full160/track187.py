"""Image observations, not camera extrinsics. Coordinates are video pixels."""
import cv2 as cv
import numpy as np


def smooth(x,sigma=2):
    return cv.GaussianBlur(np.asarray(x,float),(1,2*int(3*sigma)+1),sigma,borderType=cv.BORDER_REPLICATE)


def fill(x,ok):
    if not ok.any():raise ValueError('没有可靠观测，请重新框选或用 M 补锚')
    t=np.arange(len(ok))
    return np.array([np.interp(t,t[ok],v[ok]) for v in x.T]).T


def background(xy,v):
    # Estimate incremental camera motion even after initial corners have left the frame.
    sequence=[np.eye(3)]
    trusted=[]
    for i in range(1,len(xy)):
        ok=v[i-1]&v[i]
        a,b=xy[i-1,ok],xy[i,ok]
        step=np.eye(3)
        good=False
        if len(a)>=5:
            M,inl=cv.estimateAffinePartial2D(a,b,ransacReprojThreshold=2.2)
            if M is not None and inl.sum()>=max(5,.52*len(a)) and .92<np.linalg.norm(M[:,0])<1.08 and abs(M[0,1])<.1:
                step[:2]=M
                good=True
        trusted.append(good)
        sequence.append(step@sequence[-1])
    return np.array(sequence),float(np.mean(trusted))


def static_measure(cfg,seed,sign,n):
    cap=cv.VideoCapture(cfg['video'])
    def get(i):
        cap.set(1,seed+sign*i)
        ok,x=cap.read()
        if not ok:raise ValueError('无法读取背景帧')
        return cv.resize(x,(640,round(x.shape[0]*640/x.shape[1])))
    try:
        bg=np.median([get(int(i)) for i in np.linspace(0,n-1,17)],0).astype('uint8')
        ratio=cap.get(3)/640
        cap.set(1,seed)
        boxes=[]
        # Use a robust background only for static shots.
        for i in range(n):
            if sign<0:x=get(i)
            else:
                ok,im=cap.read()
                if not ok:raise ValueError('视频解码中断')
                x=cv.resize(im,(640,bg.shape[0]))
            fg=cv.cvtColor(cv.absdiff(x,bg),cv.COLOR_BGR2GRAY)
            fg=cv.morphologyEx((fg>5).astype('uint8'),cv.MORPH_OPEN,np.ones((3,3),'uint8'))
            cc=cv.findContours(fg,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            boxes.append([np.array(cv.boundingRect(p))*ratio for p in cc if cv.contourArea(p)>90])
        return boxes
    finally:cap.release()


def moving(boxes,box,xy,v):
    """Do not mistake the stationary boundary of an occluder for a moving edge."""
    c=np.array(box[:2])+.5*np.array(box[2:])
    d=np.linalg.norm(box[2:])
    arr=np.zeros((len(v),4))
    for i,candidates in enumerate(boxes):
        if not candidates:continue
        pts=xy[i,v[i]]
        ref=np.median(pts,0) if len(pts)>=3 else c
        def score(b):
            span=np.linalg.norm(b[2:])
            return np.linalg.norm(b[:2]+b[2:]*.5-ref)+.23*abs(span-d)
        b=min(candidates,key=score)
        if score(b)<d*.65 and .3*d<np.linalg.norm(b[2:])<2*d:
            arr[i]=b
            c=b[:2]+b[2:]*.5
    if not arr[0,2] or np.mean(arr[:,2]>0)<.65:return None
    left,top,w,h=arr.T
    x,y=left+w/2,top+h/2
    ratio=box[2]/box[3]
    stuck=lambda z:np.array([np.ptp(z[max(0,i-3):i+4])<=5 for i in range(len(z))])
    l,r=stuck(left),stuck(left+w)
    cut=(l^r)&(w<h*ratio*.98)
    size=np.where(cut,np.maximum(w,h*min(1.,ratio)*.96),w)
    x+=.5*(size-w)*np.where(l,-1,1)
    good=(w>0)&(h>0)&(w>.30*size)
    occ=cut|(w<.58*h*ratio)
    values=np.c_[x,y,np.sqrt(size*h)]
    return values,good,occ


def renew(cfg,seed,sign,n,rows,box):
    # Refresh background corners when distant panorama points leave the image.
    cap=cv.VideoCapture(cfg['video'])
    cap.set(1,seed)
    prev=None;trail=[np.eye(3)];ok=0
    try:
        for i in range(n):
            if sign<0:cap.set(1,seed-i)
            good,frame=cap.read()
            if not good:raise ValueError('背景解码失败')
            gray=cv.resize(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),None,fx=.5,fy=.5)
            if prev is not None:
                mask=np.full_like(prev,255)
                center=rows[i-1,:2]/2;span=np.array(box[2:])*rows[i-1,2]*.29
                cv.rectangle(mask,tuple(np.int32(center-span)),tuple(np.int32(center+span)),0,-1)
                points=cv.goodFeaturesToTrack(prev,160,.015,9,mask=mask)
                T=np.eye(3)
                if points is not None and len(points)>9:
                    y,status,_=cv.calcOpticalFlowPyrLK(prev,gray,points,None)
                    v=status.ravel()>0
                    if v.sum()>9:
                        A,inlier=cv.estimateAffinePartial2D(points[v],y[v],ransacReprojThreshold=1.8)
                        if A is not None and inlier.sum()>.55*v.sum() and abs(A[0,0]-1)<.04 and abs(A[0,1])<.04:
                            A[:,2]*=2
                            T[:2]=A;ok+=1
                trail.append(T@trail[-1])
            prev=gray
    finally:cap.release()
    return np.array(trail),ok/max(1,n-1)


def _texture(cfg,seed,boxes):
    # A fit can have many inliers on blank sky: sample actual background corners.
    cap=cv.VideoCapture(cfg['video'])
    try:
        cap.set(1,seed)
        ok,im=cap.read()
        if not ok:return 0.
        grey=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        strength=cv.cornerMinEigenVal(grey,5)
        for x,y,w,h in boxes:
            x,y,w,h = map(int, (x,y,w,h))
            strength[max(y-8,0):y+h+8,max(x-8,0):x+w+8]=0.
        return float(np.mean(strength>.00015))
    finally:cap.release()


def _stabilize(rows,camera,mode,texture,fps,box):
    raw=rows[:,:2].copy()
    n=len(rows)
    if n<2:
        return 'OFF','short_clip'
    zoom=np.linalg.norm(camera[:,:2,0],axis=1)
    if not np.isfinite(camera).all() or np.min(zoom)<.05 or np.max(zoom)>20:
        return 'OFF','ill_conditioned'
    if texture<.001 and mode!='FULL':
        return 'OFF','low_texture'
    inv=np.linalg.inv(camera)
    stable=(inv@np.c_[raw,np.ones(n)][:,:,None])[:,:2,0]
    def speeds(p):return np.linalg.norm(np.diff(p,axis=0),axis=1)
    base=max(1.,speeds(raw).max())
    surge=speeds(stable).max()>max(2*base,.02*np.linalg.norm(box[2:]))
    if mode=='HIGHPASS' or (mode=='AUTO' and surge):
        # Remove slow pan from the correction, not from the target. Bound
        # both amplitude and velocity so bad camera increments cannot accumulate.
        correction=stable-raw
        hp=correction-smooth(correction,max(2.,fps*.10))
        hp=smooth(hp,max(1.,fps*.04))
        hp-=hp[0]
        gain=min(1.,.02*np.linalg.norm(box[2:])/max(1e-6,np.linalg.norm(hp,axis=1).max()))
        while gain>.01 and speeds(raw+hp*gain).max()>1.025*base:gain*=.5
        rows[:,:2]=raw+gain*hp
        return 'HIGHPASS','step_surge' if surge else 'requested'
    rows[:,:2]=stable
    rows[:,2]/=zoom
    rows[:,3]-=np.unwrap(np.arctan2(camera[:,1,0],camera[:,0,0]))
    if np.percentile(np.linalg.norm(stable-stable[0],axis=1),95)<.012*np.linalg.norm(box[2:]):
        rows[:,:2]=stable[0]
    return 'FULL','requested' if mode=='FULL' else 'reliable'


def _recover(rows,visible,occ,obs,fps,W,H):
    # Sparse observations require independent agreement of optical flow, SAM
    # and initial foreground colour. Interpolated long gaps remain lost.
    confirmed=(obs[:,3]>=.48)&(obs[:,4]>=5)
    if confirmed.sum()<2:return []
    knots=np.flatnonzero(confirmed)
    t=np.arange(len(rows))
    near=np.searchsorted(knots,t)
    l=knots[np.maximum(0,near-1)]
    r=knots[np.minimum(len(knots)-1,near)]
    values=fill(obs,confirmed)
    active=(t>=knots[0])&(t<=knots[-1])&(visible<.5)
    valid=active&((r-l)<=max(5,.28*fps))
    valid[knots]=True
    good=valid&(values[:,3]>=.58)&(values[:,4]>=8)
    good&=(values[:,0]>=0)&(values[:,0]<W)&(values[:,1]>=0)&(values[:,1]<H)
    rows[active,:3]=values[active,:3]
    measured=~active&(visible>=.3)
    if measured.any():rows[active,3:]=fill(rows[:,3:],measured)[active]
    visible[valid]=np.maximum(visible[valid],values[valid,3])
    occ[active&~valid]=True
    occ[good]=False
    return knots.tolist()



def solve(cfg,z,masks,seed,sign,boxes,fps):
    xy,v=z['xy'],z['visible']
    n=len(xy)
    H,W=map(int,z['shape'])
    split=np.cumsum(np.r_[0,z['sizes']])
    bg=split[-2]
    cam,trust=background(xy[:,bg:],v[:,bg:])
    stationary=trust>.82 and np.max(np.linalg.norm(cam[:,:2,2],axis=1))<9
    contours=static_measure(cfg,seed,sign,n) if stationary and len(boxes)==1 and n>=24 else None
    results=[];texture=None
    for j,box in enumerate(boxes):
        part=slice(split[j],split[j+1])
        p,ok=xy[:,part],v[:,part]
        center=np.array(box[:2])+.5*np.array(box[2:])
        visible=ok.mean(1)
        rows=np.zeros((n,6));rows[0,:3]=[*center,1]
        valid=np.zeros(n,bool);valid[0]=True
        consensus=np.zeros(n);consensus[0]=1
        for i in range(1,n):
            vis=ok[i]&np.isfinite(p[i]).all(1)
            if vis.sum()<4:continue
            a,b=p[0,vis],p[i,vis]
            M,inl=cv.estimateAffinePartial2D(a,b,ransacReprojThreshold=4)
            if M is None or inl.sum()<4:continue
            s=np.linalg.norm(M[:,0])
            if not .025<s<10:continue
            rows[i,:2]=M@np.r_[center,1.]
            rows[i,2]=s
            rows[i,3]=np.arctan2(M[1,0],M[0,0])
            valid[i]=True
            consensus[i]=inl.sum()/len(vis)
            if vis.sum()>=10:
                # Signed local foreshortening. Relax to neutral on ill-conditioned point sets.
                L=np.linalg.lstsq(np.c_[a,np.ones(len(a))],b,rcond=None)[0][:2].T
                if np.linalg.det(L)>0 and np.linalg.cond(L)<6:
                    U=M[:,:2].T@L/(s*s)
                    rows[i,4:]=np.clip([U[0,1]+U[1,0],U[1,1]-U[0,0]],-.7,.7)*min(1,visible[i]*1.7)
        rows[valid,3]=np.unwrap(rows[valid,3])
        occ=~valid|(visible<.20)
        rows=fill(rows,valid)
        m=masks[j]
        keep=m[:,5]>.62
        # A pole can split a silhouette into two individually high-scoring
        # halves. Reject isolated area collapses bracketed by larger masks.
        keys=np.flatnonzero(keep)
        for idx in range(2,len(keys)-2):
            i=keys[idx]
            if visible[i]>=.65 or keys[idx+2]-keys[idx-2]>fps:continue
            area=min(m[keys[idx-2:idx],4].max(),m[keys[idx+1:idx+3],4].max())
            if m[i,4]<.60*area:keep[i]=False
        if keep.sum()>=3:
            vals=fill(np.c_[m[:,:2]+m[:,2:4]/2,np.sqrt(m[:,4])],keep)
            span=max(1,np.linalg.norm(box[2:]))
            blend=np.clip((np.linalg.norm(rows[:,:2]-vals[:,:2],axis=1)/span-.04)*5+.28,0,.92)
            trusted=np.min(abs(np.arange(n)[:,None]-np.flatnonzero(keep)),axis=1)<max(6,fps*.35)
            blend*=trusted
            rows[:,:2]+=blend[:,None]*(vals[:,:2]-rows[:,:2])
            rows[:,2]+=.4*blend*(vals[:,2]/max(1,vals[0,2])-rows[:,2])
        moving_obj=moving(contours,box,p,ok) if contours else None
        if moving_obj:
            val,reliable,clipped=moving_obj
            obs=fill(val,reliable)
            # A clipped silhouette can shrink to a sliver without changing physical depth.
            supported=reliable & ~clipped
            if supported.sum()>3:
                obs[:,2]=fill(obs[:,2:3],supported).ravel()
                soft=fill(obs[:,:1],supported).ravel()
                obs[:,0]=np.where(clipped|~reliable,.44*soft+.56*obs[:,0],obs[:,0])
            rows[:,:2]=obs[:,:2]
            rows[:,2]=smooth(obs[:,2:3],max(3,fps/6)).ravel()/max(1,obs[0,2])
            occ=clipped|~reliable|(visible<.09)
        # A changing side view may leave only a wheel or track in the affine consensus.
        # Prefer independent full silhouettes to a tiny rotating patch in those frames.
        if not moving_obj and keep.sum()>=4 and np.any(consensus<.10):
            weak=np.clip((.10-consensus)/.04,0,1)
            gate=smooth(weak[:,None],2.).ravel()*trusted
            cover=np.clip(vals[:,2]/max(1.,vals[0,2]),.025,10.)
            rows[:,2]+=gate*(cover-rows[:,2])
            rows[:,:2]+=gate[:,None]*(vals[:,:2]-rows[:,:2])
            # Do not pull long turns across a 2pi boundary.
            trusted_turn=consensus>=.10
            reference=fill(rows[:,3:4],trusted_turn).ravel()
            rows[:,3]+=gate*(reference-rows[:,3])
            rows[:,4:]*=1-gate[:,None]
            occ|=(consensus<.07)&~trusted
        # Reflect the selected object origin, not the mean of a disappearing point set.
        if not moving_obj and keep.sum()>=4:
            # Short outliers from a nearly edge-on affine solution are masked by temporal votes.
            for ch in range(3):
                med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(rows[:,ch],4,mode='edge'),9),axis=-1)
                rows[:,ch]=med
        recovered=[]
        if not moving_obj and 'recovery' in z:
            recovered=_recover(rows,visible,occ,z['recovery'][j],fps,W,H)
        rows[:,3:]=smooth(rows[:,3:],2.5)
        rows[:,3:]-=rows[0,3:]
        for i in range(1,n):
            rows[i,3:]=rows[i-1,3:]+np.clip(rows[i,3:]-rows[i-1,3:],-.18,.18)
        if cfg.get('smooth',True):
            rows[:,:3]=smooth(rows[:,:3],max(1.,fps/15))
        if moving_obj:rows[:,:2]=smooth(rows[:,:2],2.1)
        rows[:,2]=np.maximum(.025,rows[:,2]/rows[0,2])
        raw=rows.copy()
        if cfg.get('stabilize',True) and trust<.55 and not j:
            dense,score=renew(cfg,seed,sign,n,rows,box)
            if score>trust:cam,trust=dense,score
        applied='OFF'; reason='disabled'
        if cfg.get('stabilize',True):
            reason='low_support'
            if trust>.55:
                if texture is None:texture=_texture(cfg,seed,boxes)
                applied,reason=_stabilize(rows,cam,cfg.get('bg_mode','AUTO'),texture,fps,box)
        results.append(dict(fps=fps,width=W,height=H,roi=box,poses=rows.tolist(),raw=raw.tolist(),
                            background=trust,stationary=bool(stationary),lost=np.flatnonzero(occ).tolist(),
                            recovery_samples=recovered,background_mode=applied,background_reason=reason,
                            background_texture=texture,confidence=visible.tolist(),method='SAM'))
    return results
