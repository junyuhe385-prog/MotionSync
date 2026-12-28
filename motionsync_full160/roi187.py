"""Single shared selector. Frames in the UI and input files are one-based."""
import cv2 as cv
import numpy as np
from pathlib import Path
import sys


def select(cfg,end):
    names=cfg.get('targets',['Object'])
    cap=cv.VideoCapture(cfg['video'])
    f=cfg['start'];slot=0;anchors={};drag=[];down=False
    title='MotionSync | A/D frame   1-4 object   M anchor   R reset   Enter run   Esc cancel'
    cv.namedWindow(title,cv.WINDOW_AUTOSIZE)
    def mouse(e,x,y,flags,data):
        nonlocal down
        pt=(max(0,min(x,w)),max(0,min(y,h)))
        if e==cv.EVENT_LBUTTONDOWN:
            drag[:]=[pt,pt];down=True
        elif down:
            drag[1]=pt
            if e==cv.EVENT_LBUTTONUP:down=False
    cv.setMouseCallback(title,mouse)
    shown=None
    try:
        while True:
            if shown!=f:
                cap.set(1,f-1)
                ok,im=cap.read()
                if not ok:raise ValueError('无法解码参考帧')
                H,W=im.shape[:2];scale=min(1.,1050/W,600/H)
                w,h=round(W*scale),round(H*scale)
                frame=cv.resize(im,(w,h));shown=f
            out=frame.copy();box=None
            for j,data in anchors.items():
                if f in data:
                    x,y,r,s=(np.array(data[f])*scale).astype(int)
                    cv.rectangle(out,(x,y),(x+r,y+s),(255,200,50),2)
                    cv.putText(out,str(j+1),(x,y+20),0,.6,(255,210,50),2)
            if drag:
                (x,y),(u,v)=np.rint(np.array(drag)*[W/w,H/h]).astype(int)
                if min(abs(u-x),abs(v-y))>=16:box=list(map(int,[min(x,u),min(y,v),abs(u-x),abs(v-y)]))
                cv.rectangle(out,*drag,(40,230,110) if box else (0,0,255),2)
            cv.putText(out,f'F{f}/{end}   #{slot+1} {names[slot]}    targets {len(anchors)}/{len(names)}',(8,24),0,.6,(0,220,255),2)
            cv.imshow(title,out);key=cv.waitKey(25)&255
            if key==27 or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:return None
            if down:continue
            if key in (ord('a'),ord('d'),65,68):
                f=max(cfg['start'],min(end,f+(1 if key in (68,100) else -1)));drag.clear()
            if 49<=key<49+len(names):slot=key-49;drag.clear()
            if key in (82,114):anchors.clear();drag.clear();slot=0
            if key in (13,10,77,109):
                if box:
                    anchors.setdefault(slot,{})[f]=box
                    drag.clear()
                if key in (10,13):
                    if len(anchors)==len(names):return [anchors[i] for i in range(len(names))]
                    slot=next(i for i in range(len(names)) if i not in anchors)
    finally:
        cap.release();cv.destroyAllWindows()


def run(cfg,legacy):
    cap=cv.VideoCapture(cfg['video'])
    fps=cap.get(5);end=cfg['end'] or int(cap.get(7));W,H=int(cap.get(3)),int(cap.get(4))
    cap.release()
    start=cfg['start']
    if not (fps>0 and end>start>=1):raise ValueError('请检查视频和帧范围')
    marks=cfg.get('anchors') or [{start:r} for r in cfg.get('boxes',[])] or select(cfg,end)
    if not marks:return {'cancelled':True}
    if not 1<=len(marks)<=4:raise ValueError('可同时选择 1–4 个目标')
    groups={}
    for j,m in enumerate(marks):
        for f,box in m.items():
            f=int(f);x,y,w,h=box
            if not (start<=f<=end and x>=0 and y>=0 and x+w<=W and y+h<=H and min(w,h)>=16):
                raise ValueError('锚框超出范围或过小')
            groups.setdefault(f,[]).append((j,box))
    parts=[[] for _ in marks];models=None
    if cfg['method']=='SAM':
        import points187,track187
        models=points187.load(cfg['engine'])
    for f,items in groups.items():
        boxes=[b for _,b in items]
        for direction,last in [(1,end),(-1,start)]:
            if last==f:continue
            if models:
                z=points187.track(models,cfg,f-1,boxes,last-1)
                masks=points187.resegment(models,cfg,z,f-1,direction)
                results=track187.solve(cfg,z,masks,f-1,direction,boxes,fps)
            else:
                results=[legacy(dict(cfg,roi=b,start=f,end=last,sign=direction)) for b in boxes]
            for (j,_),row in zip(items,results):parts[j].append((f,direction,row))
    out=[]
    for entries in parts:
        ref=entries[0][2];rows=[];raw=[];lost=[]
        if 'background_mode' in ref and len(entries)>1:
            segments=[dict(anchor=a, direction=d, mode=r['background_mode'],
                           reason=r.get('background_reason')) for a,d,r in entries]
            samples=sorted({a-start+d*i for a,d,r in entries for i in r.get('recovery_samples',[])})
            ref=dict(ref,background_segments=segments,recovery_samples=samples)
            if len({s['mode'] for s in segments})>1:
                # An uncompensated point and a point in a stabilized coordinate
                # system must not be interpolated as if in the same space.
                ref.update(background_mode='OFF',background_reason='mixed_anchor_modes')
                entries=[(a,d,dict(r,poses=r['raw'])) for a,d,r in entries]
        quality=[]
        for f in range(start,end+1):
            spans=[(abs(f-a),r) for a,d,r in entries if (f-a)*d>=0]
            def mix(field):
                pairs=[]
                for i,r in spans:
                    x=np.array(r.get(field,r['poses'])[i])
                    x[2]*=np.sqrt(np.prod(r['roi'][2:])/np.prod(ref['roi'][2:]))
                    if pairs:
                        x[3]+=2*np.pi*round((pairs[0][0][3]-x[3])/(2*np.pi))
                    pairs.append((x,(.04 if i in r['lost'] else 1.)/(1+i)**2))
                return np.average([x for x,_ in pairs],axis=0,weights=[u for _,u in pairs]).tolist()
            rows.append(mix('poses'));raw.append(mix('raw'))
            quality.append(max(float(r['confidence'][i]) if 'confidence' in r else float(i not in r['lost']) for i,r in spans))
            if all(i in r['lost'] for i,r in spans):lost.append(f-start)
        gaps=[]
        for i in lost:
            if gaps and gaps[-1]['end']==i+start-1:gaps[-1]['end']=i+start
            else:gaps.append(dict(state='OCCLUDED',start=i+start,end=i+start))
        for channel in (rows,raw):
            for row,angle in zip(channel,np.unwrap([v[3] for v in channel])):row[3]=float(angle)
        out.append(dict(ref,poses=rows,raw=raw,lost=lost,confidence=quality,intervals=gaps,anchors=sorted(set(a for a,d,r in entries))))
    return dict(out[0],targets=out)
