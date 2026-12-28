"""Species-only COCO discovery, frame IDs are 1-based throughout."""
from pathlib import Path
import cv2 as cv, numpy as np, sys, json, time
cv.setNumThreads(1)
def detect(im):
    from detect import grid,net
    h,w=im.shape[:2];r=640/max(h,w)
    x=np.full((640,640,3),114,dtype='f')
    x[:int(h*r),:int(w*r)]=cv.resize(im,(int(w*r),int(h*r)))
    p=net.run(None,{net.get_inputs()[0].name:x.transpose(2,0,1)[None]})[0][0]
    result={}
    for kind,classes in [('AVIAN',[14]),('QUADRUPED',[15,16,17,18,19,21])]:
        prob=p[:,4]*p[:,5+np.array(classes)].max(1)
        k=prob>.035
        q,g=p[k],grid[k]
        wh=np.exp(q[:,2:4])*g[:,2:]/r
        c=(q[:,:2]+g[:,:2])*g[:,2:]/r
        ids=cv.dnn.NMSBoxes(np.c_[c-.5*wh,wh].tolist(),prob[k].tolist(),.035,.48) if k.any() else []
        result[kind]=[]
        for i in ids:
            a,b=np.maximum(0,c[i]-wh[i]*.5).astype(int)
            d,e=np.minimum([w,h],c[i]+wh[i]*.5).astype(int)
            if min(d-a,e-b)<6:continue
            mid=im[b+(e-b)//4:e-(e-b)//4,a+(d-a)//4:d-(d-a)//4]
            result[kind].append([int(a),int(b),int(d),int(e),round(float(prob[k][i]),4),*np.mean(mid,(0,1)).astype(int).tolist()])
    return result

def scan(engine,path,first,last,out):
    sys.path.insert(0,str(Path(engine)/'detector'))
    t=time.perf_counter()
    v=cv.VideoCapture(str(path))
    fps=v.get(cv.CAP_PROP_FPS)
    if not v.isOpened() or fps<=0:raise ValueError('Video decode failed')
    boxes=[];thumb=[]
    for f in range(1,first):v.grab()
    while last<first or len(boxes)<=last-first:
        ok,im=v.read()
        if not ok:break
        size=im.shape[1::-1]
        boxes.append(detect(im))
        thumb.append(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(160,80),interpolation=cv.INTER_AREA))
        if len(boxes)%50==0:print('YOLOX',len(boxes),flush=True)
    v.release()
    if not boxes:raise ValueError('No frames')
    dst=Path(out)
    np.save(dst.with_suffix('.npy'),np.asarray(thumb))
    ds=dict(source=str(path),first=first,fps=fps,size=list(thumb[0].shape[::-1]),detections=boxes,seconds=time.perf_counter()-t)
    ds['size']=[int(vv) for vv in size]
    dst.write_text(json.dumps(ds),'utf8')
    return ds

def transitions(seq):
    """Hard cuts plus coherent residual runs; return closed 1-based spans."""
    d=np.diff(np.asarray(seq,dtype='f'),axis=0)
    mag=np.abs(d).mean((1,2))
    broad=(np.abs(d)>1).mean((1,2))
    hard=(mag>22)&(broad>.55)
    spans=[[int(i+2),int(i+2)] for i in np.flatnonzero(hard)]
    ids=np.flatnonzero((mag>1.04)&(broad>.14)&~hard)
    for run in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
        if len(run)<4 or len(run)>45:continue
        a,b=run[0],run[-1]+1
        delta=d[a:b].sum(0)
        if np.abs(delta).mean()>14 and np.abs(delta).mean()>.52*mag[a:b].sum():
            spans.append([int(a+2),int(b+1)])
    # A continuous pan or a handheld camera jolt can cover the whole image.
    # Keep actual cuts. Only suppress candidates with matching translated texture.
    def continuous(a,b):
        scores=[]
        for i in range(a-1,b):
            template=seq[i-1,14:66,22:138]
            if template.shape!=(52,116) or template.std()<4:return False
            corr=cv.matchTemplate(seq[i],template,cv.TM_CCOEFF_NORMED)
            _,score,_,(x,y)=cv.minMaxLoc(corr)
            scores.append(score)
            if a==b:return score>.69 and abs(x-22)+abs(y-14)>=2
        return min(scores)>.87 and np.median(scores)>.94
    return sorted([a,b] for a,b in spans if not continuous(a,b))

def avian_blobs(d):
    # Small, high-contrast moving subjects below the detector's effective stride.
    v=cv.VideoCapture(d['source'])
    for _ in range(d['first']-1):v.grab()
    for row in d['detections']:
        ok,img=v.read()
        if not ok:raise ValueError('Video truncated')
        g=cv.cvtColor(cv.resize(img,None,fx=.5,fy=.5),cv.COLOR_BGR2GRAY)
        cut=int(np.clip(np.percentile(g,60)*.36,32,85))
        binary=cv.morphologyEx((g<cut).astype('uint8'),cv.MORPH_CLOSE,np.ones((3,3),'uint8'))
        for cnt in cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(cnt)
            if min(w,h)<8 or w>g.shape[1]*.32 or h>g.shape[0]*.45 or cv.contourArea(cnt)<.19*w*h:continue
            if np.median(g[max(0,y-6):y+h+6,max(0,x-6):x+w+6])<cut*.8 and np.mean(g[max(0,y-6):y+h+6,max(0,x-6):x+w+6])<25:continue
            crop=img[2*y+h//2:2*y+3*h//2,2*x+w//2:2*x+3*w//2]
            row['AVIAN'].append([2*x,2*y,2*(x+w),2*(y+h),.029,*np.mean(crop,(0,1)).astype(int).tolist()])
    v.release()

def associate(d,kind,f,seeds):
    n=len(d['detections'])
    out=[dict(boxes=[s[:4]]*n,valid=[False]*n) for s in seeds]
    for step in (-1,1):
        old=np.array(seeds,float)
        vel=np.zeros((len(seeds),2))
        miss=np.zeros(len(seeds),int)
        for j,tr in enumerate(out):tr['valid'][f]=True
        for i in range(f+step,n if step>0 else -1,step):
            if max(i,i-step)+1 in d['cuts']:break
            boxes=d['detections'][i][kind]
            scores=[]
            for j,o in enumerate(old):
                wh=np.maximum(5,o[2:4]-o[:2])
                mid=o[:2]+wh/2+vel[j]*min(miss[j]+1,4)
                for k,box in enumerate(boxes):
                    b=np.array(box,float)
                    r=(b[2:4]-b[:2])/wh
                    shift=np.linalg.norm(((b[:2]+b[2:4])*.5-mid)/wh)
                    color=np.mean(abs(b[5:8]-o[5:8]))/128
                    if shift>min(.86,.5+miss[j]*.04) or min(r)<.34 or max(r)>2.95 or color>1:continue
                    score=shift+.20*abs(np.log(r)).sum()+color*.45-.18*b[4]
                    scores.append((score,j,k))
            used=set();taken=[]
            for _,j,k in sorted(scores):
                if j in used or k in taken:continue
                b=np.asarray(boxes[k],float)
                if any(np.linalg.norm((b[:2]+b[2:4]-np.array(boxes[l][:2])-boxes[l][2:4])/np.maximum(1,b[2:4]-b[:2]))<.36 for l in taken):continue
                vel[j]=.45*vel[j]+.55*(b[:2]+b[2:4]-old[j,:2]-old[j,2:4])/(2*(miss[j]+1))
                old[j]=b;miss[j]=0
                out[j]['valid'][i]=True
                used.add(j);taken.append(k)
            for j,tr in enumerate(out):
                if j not in used:miss[j]+=1
                tr['boxes'][i]=old[j,:4].astype(int).tolist()
    for tr in out:
        bridge(tr,d['cuts'],kind)
    if kind=='AVIAN' and len(out)==1:
        _flight_edge(d,out[0])
    return out

def _flight_edge(d,tr):
    """Trace a fast entering bird backwards to the crop edge; recheck with SAM+pose."""
    seen=np.flatnonzero(tr['valid'])
    if not len(seen):return
    first=int(seen[0])
    if not 0<first<=min(len(tr['valid'])//3,round(1.25*d['fps'])):return
    if any(1<c<=first+1 for c in d['cuts']):return
    box=np.array(tr['boxes'][first],float)
    width,height=d['size']
    if min(*box[:2],width-box[2],height-box[3])>.06*min(width,height):return
    cap=cv.VideoCapture(d['source'])
    buf=[]
    try:
        for _ in range(d['first']-1):cap.grab()
        for _ in range(first+1):
            ok,img=cap.read()
            if not ok:return
            buf.append(cv.resize(cv.cvtColor(img,cv.COLOR_BGR2GRAY),(640,360),interpolation=cv.INTER_AREA))
    finally:cap.release()
    scale=np.array([640/width,360/height]*2)
    box*=scale
    for i in range(first-1,-1,-1):
        src,dst=buf[i+1],buf[i]
        x,y,u,v=box.astype(int)
        mask=np.zeros_like(src);mask[max(y,0):v,max(0,x):u]=255
        pts=cv.goodFeaturesToTrack(src,80,.02,4,mask=mask)
        if pts is None or len(pts)<6:break
        q,ok,_=cv.calcOpticalFlowPyrLK(src,dst,pts,None)
        back,valid,_=cv.calcOpticalFlowPyrLK(dst,src,q,None)
        keep=(ok*valid).ravel().astype(bool)&(np.linalg.norm(back-pts,axis=2).ravel()<1.)
        if keep.sum()<6:break
        flow=(q-pts)[keep,0]
        delta=np.median(flow,axis=0)
        if np.linalg.norm(delta)>.26*max(u-x,v-y) or np.median(np.linalg.norm(flow-delta,axis=1))>6:break
        box+=np.tile(delta,2)
        clipped=np.clip(box,0,[640,360,640,360])
        if min(clipped[2:]-clipped[:2])<10:break
        tr['boxes'][i]=np.rint(clipped/scale).astype(int).tolist()
        tr['valid'][i]=True
        tr['retry'].append(i)

def bridge(tr,cuts,kind):
    """Short gaps bracketed by the same appearance track get a fresh wide visual pass."""
    if kind!='AVIAN':return []
    valid=np.asarray(tr['valid'])
    holes=np.flatnonzero(np.diff(np.r_[False,~valid,False])).reshape(-1,2)
    retry=[]
    for a,b in holes:
        if not a or b>=len(valid) or b-a>18 or any(a<c<=b+1 for c in cuts):continue
        left,right=np.array(tr['boxes'][a-1],float),np.array(tr['boxes'][b],float)
        wh=np.maximum(left[2:]-left[:2],right[2:]-right[:2])
        limit=.7 if b-a>6 else 1.2
        if np.linalg.norm((right[:2]+right[2:]-left[:2]-left[2:])/(2*wh))>limit:continue
        if b-a>6 and np.min(np.minimum(left[2:]-left[:2],right[2:]-right[:2])/wh)<.6:continue
        for i in range(a,b):
            pos=left+(right-left)*(i-a+1)/(b-a+1)
            mid=(pos[:2]+pos[2:])/2
            tr['boxes'][i]=np.r_[mid-.82*wh,mid+.68*wh].astype(int).tolist()
            tr['valid'][i]=True
            retry.append(int(i))
    tr['retry']=retry
    return retry

def prepare(d,thumb,kind,first,x=0,y=0,seeds=None):
    boundaries(d,thumb)
    f=first-d['first']
    if seeds is None:
        a,b=np.array(d['size'])*[x,y]
        seeds=[min(d['detections'][f][kind],key=lambda z:np.hypot(z[0]+z[2]-2*a,z[1]+z[3]-2*b)-z[4]*80)]
    merge_shots(d,kind,[(first,seeds)])
    return d



def boundaries(d,thumb):
    d['transitions']=transitions(np.load(thumb))
    d['cuts']=sorted({1}|{k for a,b in d['transitions'] for k in ((a,b+1) if a!=b else (a,)) if k<=len(d['detections'])})

def shot(d,f):
    return max(t for t in d['cuts'] if t<=f-d['first']+1)

def merge_shots(d,kind,anchors):
    """Associate each user-labelled shot independently. No extrapolation across cuts."""
    if not anchors or len({len(row) for _,row in anchors})!=1:raise ValueError('Inconsistent cast')
    if kind=='AVIAN':avian_blobs(d)
    out=None
    for frame,seeds in anchors:
        i=frame-d['first']
        if not 0<=i<len(d['detections']):raise ValueError('Invalid cast frame')
        block=associate(d,kind,i,seeds)
        if out is None:
            out=block
            continue
        for dst,src in zip(out,block):
            for j,valid in enumerate(src['valid']):
                if valid:
                    dst['valid'][j]=True
                    dst['boxes'][j]=src['boxes'][j]
            if 'retry' in src:dst['retry'].extend(src['retry'])
    d['tracks']=out
    d['anchors']=[frame for frame,_ in anchors]

def select(engine,d,kind):
    sys.path.insert(0,str(engine/'app'))
    from scout174 import draw
    title='MotionSync R187.1 | Select or drag ROI'
    n=len(d['detections'])
    i=max(range(n),key=lambda k:sum(r[4] for r in d['detections'][k][kind][:4]))
    v=cv.VideoCapture(d['source'])
    sel=[];drag=[];anchors={};warning=""
    def click(event,x,y,flags,data):
        x=int(x/ratio);y=int(y/ratio)
        if event==cv.EVENT_LBUTTONDOWN:drag[:]=[x,y]
        if event!=cv.EVENT_LBUTTONUP or not drag:return
        a,b=drag
        if abs(a-x)>10 and abs(b-y)>10:
            x1,x2=sorted((max(0,min(a,w)),max(0,min(x,w))))
            y1,y2=sorted((max(0,min(b,h)),max(0,min(y,h))))
            if min(x2-x1,y2-y1)<8:return
            boxes.append([x1,y1,x2,y2,1.,*im[y1:y2,x1:x2].mean((0,1)).tolist()])
            j=len(boxes)-1
        else:
            opts=[((2*x-u-r)**2+(2*y-v-s)**2,j) for j,(u,v,r,s,*_) in enumerate(boxes) if u<=x<=r and v<=y<=s]
            if not opts:return
            j=min(opts)[1]
        if j in sel:sel.remove(j)
        elif len(sel)<4:sel.append(j)
    cv.namedWindow(title)
    cv.setMouseCallback(title,click)
    previous=-1
    try:
        while True:
            if i!=previous:
                v.set(cv.CAP_PROP_POS_FRAMES,d['first']-1+i)
                ok,im=v.read()
                if not ok:raise IOError('Cannot decode selection frame')
                h,w=im.shape[:2];ratio=min(1152/w,690/h,1.)
                scaled=cv.resize(im,None,fx=ratio,fy=ratio)
                boxes=list(d['detections'][i][kind])
                sel.clear();previous=i
            rows=[((x+u)*.5,(y+v)*.5,u-x,v-y,p) for x,y,u,v,p,*_ in boxes]
            current=d['first']+i
            sid=shot(d,current)
            preview=draw((current,rows,scaled,ratio),sel)
            line=warning or f'Shot {sid}  [Space] Pin A-D  [X] Clear pins  [J/L] +/-15   Pinned: {len(anchors)}'
            cv.putText(preview,line,(12,23),0,.55,(0,0,0),4,cv.LINE_AA)
            cv.putText(preview,line,(12,23),0,.55,(240,240,240),1,cv.LINE_AA)
            cv.imshow(title,preview)
            key=cv.waitKey(30)&255
            if key==27 or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:return None
            if key!=255:warning=''
            if key==120:anchors.clear()
            if key in (10,13,32):
                if sel:
                    if anchors and len(sel)!=len(next(iter(anchors.values()))[1]):
                        warning='Select the same number of roles in the same order'
                        continue
                    anchors[sid]=(current,[boxes[j] for j in sel])
                if key!=32 and anchors:return list(anchors.values())
            if key==114:sel.clear()
            if key in (97,100,106,108):i=(i+{97:-1,100:1,106:-15,108:15}[key])%n
    finally:
        cv.destroyAllWindows()
        v.release()

def auto_cast(d,kind,count=1):
    """Prefer a confidently visible principal subject over tiny background hits."""
    count=max(1,min(4,int(count)))
    area=max(1,d['size'][0]*d['size'][1])
    def quality(r):
        span=((r[2]-r[0])*(r[3]-r[1])/area)**.5
        return r[4]*min(1.,span/.135)**.7
    def rank(i):
        scores=sorted((quality(r) for r in d['detections'][i][kind]),reverse=True)[:count]
        return (len(scores),min(scores,default=0),sum(scores))
    options=None
    if kind=='QUADRUPED' and count>1:
        if __package__:from . import cast183
        else:import cast183
        count,ids=cast183.cast_limit(d,count)
        if ids:
            options={i:sorted(cast183.separate(d['detections'][i][kind]),key=lambda r:-quality(r))[:count] for i in ids}
    if options:
        i=max(options,key=lambda i:(min(map(quality,options[i])),sum(map(quality,options[i]))))
        seeds=options[i]
    else:
        i=max(range(len(d['detections'])),key=rank)
        seeds=sorted(d['detections'][i][kind],key=lambda r:-quality(r))[:count]
    seeds.sort(key=lambda r:r[0]+r[2])
    if not seeds:raise RuntimeError('No subject found. Select ROI manually.')
    return [(d['first']+i,seeds)]


def shared_vertical_pan(d,thumb):
    """Independent full-frame phase correlation corroborated by three tracks."""
    if len(d['tracks'])<3:return None
    frames=np.asarray(thumb,dtype=np.float32)
    h=d['size'][1]
    y=np.stack([(np.asarray(t['boxes'])[:,1]+np.asarray(t['boxes'])[:,3])*.5 for t in d['tracks']])
    seen=np.array([t['valid'] for t in d['tracks']],bool)
    dy=np.zeros(len(frames))
    for i in range(1,len(frames)):
        if i+1 in d['cuts']:continue
        good=seen[:,i]&seen[:,i-1]
        if good.sum()<3:continue
        motion=y[good,i]-y[good,i-1]
        if abs(np.median(motion))<.009*h:continue
        (_,shift),score=cv.phaseCorrelate(frames[i-1],frames[i])
        shift*=h/frames.shape[1]
        if (score>.68 and .008*h<abs(shift)<.14*h and
            np.sum(np.abs(motion-shift)<max(.008*h,.25*abs(shift)))>=3):
            dy[i]=shift
    return dy.tolist() if np.any(dy) else None


def main(engine,job):
    cfg=json.loads(job.read_text('utf8'))
    d=scan(engine,cfg['source'],cfg['first'],cfg['last'],job.with_suffix('.det.json'))
    kind=cfg['species']
    boundaries(d,job.with_suffix('.det.npy'))
    if cfg.get('confirm',True):
        choice=select(engine,d,kind)
        if not choice:raise SystemExit(2)
        anchors=choice
    else:
        anchors=auto_cast(d,kind,cfg.get('count',1))
    merge_shots(d,kind,anchors)
    if kind=='QUADRUPED' and len(d['tracks'])>1:
        if __package__:from . import cast183
        else:import cast183
        cast183.recover(d,d['tracks'],anchors,np.load(job.with_suffix('.det.npy'),mmap_mode='r'))
    if kind=='QUADRUPED' and not cfg.get('calibration') and len(d['tracks'])>=3:
        delta=shared_vertical_pan(d,np.load(job.with_suffix('.det.npy')))
        if delta:
            for tr in d['tracks']:tr['pan_y_px']=delta
    d.pop('detections')
    d['species']=kind
    d['profile']=cfg['profile']
    if cfg.get('calibration'):d['calibration']=cfg['calibration']
    job.write_text(json.dumps(d),'utf8')
    print('Tracks',len(d['tracks']),'Boundaries',d['cuts'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
