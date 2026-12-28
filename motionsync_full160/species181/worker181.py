"""External motion-env process. Only plain arrays and rig metadata cross the boundary."""
import sys, json, time
from pathlib import Path
import cv2 as cv, numpy as np, torch
import pose181,solve181

def store(dst,data):
    path=Path(dst)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,allow_nan=False,default=lambda x:x.tolist()),'utf8')
    tmp.replace(path)

def mask(sam,im,box):
    h,w=im.shape[:2]
    pad=int(.26*max(box[2]-box[0],box[3]-box[1]))
    x,y=np.maximum(0,np.int32(box[:2])-pad)
    r,b=np.minimum([w,h],np.int32(box[2:])+pad)
    img=im[y:b,x:r]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
        sam.set_image(cv.cvtColor(img,cv.COLOR_BGR2RGB))
        masks,score,_=sam.predict(box=np.asarray(box,'f')-[x,y,x,y],multimask_output=False)
    outlines=cv.findContours(masks[0].astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not outlines or score[0]<.28:return [],0.
    p=max(outlines,key=cv.contourArea)
    if cv.contourArea(p)<15:return [],0.
    return (cv.approxPolyDP(p,max(.7,.002*pad),True).reshape(-1,2)+[x,y]).tolist(),float(score[0])

def observe(sam,model,im,box):
    h,w=im.shape[:2]
    clipped=np.clip(box,0,[w,h,w,h])
    pts=model(im,clipped)
    contour,score=mask(sam,im,clipped)
    return pts,contour,score

def run(engine,job):
    cfg=json.loads(job.read_text('utf8'))
    kind=cfg['species']
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model=pose181.load(kind)
    sys.path.insert(0,str(engine/'app'))
    import neural173
    sam=neural173.init('sam')
    loaded=time.monotonic()-t
    cap=cv.VideoCapture(cfg['source'])
    for _ in range(cfg['first']-1):cap.grab()
    tracks=cfg['tracks']
    for tr in tracks:tr.update(contours=[],points=[],mask_scores=[])
    for i in range(len(tracks[0]['boxes'])):
        ok,im=cap.read()
        if not ok:raise IOError(f'Video frame {i} failed')
        for tr in tracks:
            box=tr['boxes'][i]
            if tr['valid'][i]:
                pts,contour,score=observe(sam,model,im,box)
                if i in tr.get('retry',[]) and (score<.45 or np.max(pts[:,2])<.35):
                    tr['valid'][i]=False;contour=[];score=0.
                    pts[:,2]=0
            else:
                pts=np.zeros((len(pose181.names(kind)),3))
                pts[:,:2]=np.mean(np.reshape(box,(2,2)),0)
                contour,score=[],0.
            tr['points'].append(pts.tolist())
            tr['contours'].append(contour)
            tr['mask_scores'].append(score)
        if i%20==0:print('SAM + pose',i,len(tracks[0]['boxes']),flush=True)
    cap.release()
    del model,sam
    torch.cuda.empty_cache()
    vision=time.monotonic()-t-loaded
    import layout183
    layout=layout183.anchors(cfg)
    for j,tr in enumerate(tracks):
        prefix=job.parent/(job.stem+('' if not j else '_'+str(j+1)))
        obs=dict(species=kind,names=pose181.names(kind),fps=cfg['fps'],cuts=cfg['cuts'],size=cfg['size'],**tr,**cfg.get('calibration',{}))
        store(str(prefix)+'.obs.json',obs)
        start=time.monotonic()
        motion=solve181.solve(obs,cfg['profile'])
        motion['diagnostics'].update(load_s=loaded,vision_s=vision,solve_s=time.monotonic()-start,
            cuda_alloc_MiB=torch.cuda.max_memory_allocated()/1048576,cuda_reserved_MiB=torch.cuda.max_memory_reserved()/1048576,
            visible=sum(tr['valid']),masks=sum(s>0 for s in tr['mask_scores']))
        if layout:
            motion['group183']=dict(layout=layout,index=j)
        store(str(prefix)+'.motion.json',motion)
        print(motion['diagnostics'],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
