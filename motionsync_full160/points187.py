"""Shared online queries for the R174.6 runtime. No weights in the add-on."""
from pathlib import Path
import sys
import cv2 as cv
import numpy as np


def load(engine):
    root=Path(engine).resolve().parent/'models173'
    sys.path[:0]=[str(root/k) for k in ('deps','sam2','co-tracker')]
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from cotracker.predictor import CoTrackerOnlinePredictor
    sam=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(root/'sam2.1_hiera_tiny.pt')))
    co=CoTrackerOnlinePredictor(checkpoint=str(root/'scaled_online.pth')).cuda().eval()
    return torch,sam,co


def mask(sam,box):
    x,y,w,h=box
    masks,scores,_=sam.predict(box=np.float32([x,y,x+w,y+h]),multimask_output=True)
    def rank(m,s):
        inside=m[max(0,int(y)):int(y+h),max(0,int(x)):int(x+w)].sum()
        iou=inside/max(1,w*h+m.sum()-inside)
        return float(s)+.45*iou
    j=max(range(len(scores)),key=lambda i:rank(masks[i],scores[i]))
    return masks[j].astype('uint8'),float(scores[j])


def prompt(sam,boxes,shape):
    h,w=shape
    union=np.zeros(shape,np.uint8)
    seeds=[];metas=[]
    for box in boxes:
        x,y,r,s=map(int,box)
        m,score=mask(sam,box)
        raw=m.copy()
        m[:y]=0;m[y+s:]=0;m[:,:x]=0;m[:,x+r:]=0
        if m.sum()<32 or score<.28:
            m[y:y+s,x:x+r]=1
            score=0.
        union[y:y+s,x:x+r]=1
        union|=m
        d=cv.distanceTransform(m,cv.DIST_L2,3)
        yy,xx=np.where(d>=min(5,max(1.,d.max()*.25)))
        pts=np.c_[xx,yy]
        seeds.append(pts[np.linspace(0,len(pts)-1,min(68,len(pts)),dtype=int)])
        metas.append((cv.boundingRect(m),int(m.sum()),score))
    ys,xs=np.mgrid[.06:.97:.13,.05:.96:.10]
    p=(np.c_[xs.ravel(),ys.ravel()]*[w,h]).astype(int)
    seeds.append(p[union[p[:,1],p[:,0]]==0])
    return seeds,metas


def track(models,cfg,seed,boxes,last):
    torch,sam,co=models
    cap=cv.VideoCapture(cfg['video'])
    step=co.step
    reverse=last<seed
    n=abs(last-seed)+1
    def read(i):
        if reverse or i==0:cap.set(1,seed-i if reverse else seed)
        ok,im=cap.read()
        if not ok:raise ValueError('视频帧解码失败')
        return im
    try:
        with torch.inference_mode():
            start=read(0)
            H,W=start.shape[:2]
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                sam.set_image(cv.cvtColor(start,cv.COLOR_BGR2RGB))
                pts,meta=prompt(sam,boxes,(H,W))
            scale=np.array([639/(W-1),359/(H-1)])
            queries=np.vstack(pts)
            q=torch.tensor(np.c_[np.zeros(len(queries)),queries*scale],device='cuda',dtype=torch.float32)[None]
            co(torch.empty((1,1,3,360,640),device='cuda'),is_first_step=True,queries=q,add_support_grid=True)
            buf=[];seen=0
            for j in range(0,max(1,n-step),step):
                while len(buf)<2*step:
                    if seen<n:
                        im=start if seen==0 else read(seen)
                        buf.append(cv.resize(im,(640,360))[:,:,::-1])
                        seen+=1
                    else:buf.append(buf[-1])
                X=torch.from_numpy(np.stack(buf)).permute(0,3,1,2)[None].float().cuda()
                pred,vis=co(X,add_support_grid=True)
                buf=buf[step:]
            xy=pred[0,:n].cpu().numpy()/scale
            v=vis[0,:n].cpu().numpy()
            xy[0]=queries;v[0]=True
            return dict(xy=xy,visible=v,sizes=np.array(list(map(len,pts))),meta=np.array([[*b,size,score] for b,size,score in meta]),shape=[H,W])
    finally:cap.release()


def resegment(models,cfg,z,seed,sign):
    """Occasional independent silhouette measures, shared embedding across all targets."""
    torch,sam,_=models
    n=len(z['visible'])
    h,w=z['shape']
    out=np.zeros((len(z['meta']),n,6))
    sections=np.cumsum(np.r_[0,z['sizes']])
    cap=cv.VideoCapture(cfg['video'])
    jump=max(4,int(round(cap.get(5)/5)))
    from track187 import background
    from rescue187 import rescue
    bg=sections[-2]
    cam,trust=background(z['xy'][:,bg:],z['visible'][:,bg:])
    fixed=trust>.82 and np.max(np.linalg.norm(cam[:,:2,2],axis=1))<9
    states={}
    for j in range(len(z['meta'])):
        visible=z['visible'][:,sections[j]:sections[j+1]]
        weak=(visible.sum(1)<3)|(visible.mean(1)<.2)
        # Preserve the contour solver on stationary single-target shots. One
        # sporadic low vote is handled by temporal smoothing in solve().
        if (not fixed or len(z['meta'])>1 or n<24) and (weak.sum()>=jump or np.any(visible.sum(1)<3)):
            states[j]={}
    if states:z['recovery']=np.zeros((len(z['meta']),n,5))
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            for i in sorted(set(range(0,n,jump))|{n-1}):
                cap.set(1,seed+i*sign)
                ok,im=cap.read()
                if not ok:continue
                sam.set_image(cv.cvtColor(im,cv.COLOR_BGR2RGB))
                for j,(x,y,r,s,area,conf) in enumerate(z['meta']):
                    section=slice(sections[j],sections[j+1])
                    v=z['visible'][i,section]
                    if j in states:
                        obs=rescue(sam,im,i,states[j],z['xy'][:,section],z['visible'][:,section],z['meta'][j],cam)
                        if obs is not None:z['recovery'][j,i]=obs
                    if v.sum()<3:continue
                    pts=z['xy'][i,section][v]
                    if not np.isfinite(pts).all():continue
                    low,high=np.percentile(pts,[3,97],axis=0)
                    center=(high+low)/2
                    span=np.maximum((high-low)*1.38,np.array([r,s])*.48)
                    corner=np.maximum(center-span/2,0)
                    rect=np.r_[corner,np.minimum([w,h],center+span/2)-corner]
                    if min(rect[2:])<10:continue
                    m,score=mask(sam,rect)
                    cc=cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
                    if not cc:continue
                    poly=max(cc,key=cv.contourArea)
                    a,b,rw,rh=cv.boundingRect(poly)
                    hit=np.mean(m[np.clip(pts[:,1].astype(int),0,h-1),np.clip(pts[:,0].astype(int),0,w-1)])
                    if hit>.48 and score>.45 and min(rw,rh)>8 and rw<=span[0]*2.2 and rh<=span[1]*2.2:
                        out[j,i]=a,b,rw,rh,float(cv.contourArea(poly)),score
    finally:cap.release()
    return out
