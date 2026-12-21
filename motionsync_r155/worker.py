"""CPU video worker. Coordinates are relative to the camera, Z up."""
import json,itertools
from pathlib import Path
import numpy as np, cv2, mediapipe as mp
names="hips spine chest neck head shoulder_l upper_arm_l forearm_l hand_l shoulder_r upper_arm_r forearm_r hand_r thigh_l shin_l foot_l thigh_r shin_r foot_r".split()
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
def frame(y,x):
    y=unit(y)
    z=unit(np.cross(x,y))
    bad=np.linalg.norm(z,axis=-1)<.99
    z[bad]=unit(np.cross(np.eye(3)[np.argmin(abs(y[bad]),axis=1)],y[bad]))
    return np.stack([np.cross(y,z),y,z],axis=-1)
def suppress(v,limit):
    # Correct isolated reversals only. Preserve sustained changes including fast turns.
    a,b=np.diff(v,axis=0)[:-1],np.diff(v,axis=0)[1:]
    mask=((unit(a)*unit(b)).sum(-1)<-.68)&(np.linalg.norm(a-b,axis=-1)>limit)
    w=v.copy()
    w[1:-1][mask]+=.42*(b-a)[mask]
    return w
def solve(seq,fps,width,height,out,variant='full'):
    idx=np.array([i for i,row in enumerate(seq) if row is not None])
    if len(idx)<max(2,.18*len(seq)):return False
    t=np.arange(len(seq))
    interp=t.copy()
    for a,b in zip(idx,idx[1:]):
        if b-a>max(5,round(.35*fps)):interp[a+1:b]=a
    def fill(k):
        data=np.stack([seq[i][k] for i in idx])
        return np.stack([np.interp(interp,idx,col) for col in data.reshape(len(idx),-1).T],1).reshape((len(t),)+data.shape[1:])
    p=fill(0);root=fill(1);span=fill(2)
    scale=.50/max(10,np.median(span))
    shift=(root-[width*.5,height*.5])*scale
    p-=p[:,[23,24]].mean(1,keepdims=True)
    p+=np.stack([shift[:,0],np.zeros(len(t)),-shift[:,1]],1)[:,None]
    p[:,:,2]-=np.percentile(p[:,[29,30,31,32],2],3)
    hip=(p[:,23]+p[:,24])/2
    chest=(p[:,11]+p[:,12])/2
    ears=(p[:,7]+p[:,8])/2
    head=chest+suppress(ears-chest,.035)
    up=unit(chest-hip)
    side=unit(p[:,11]-p[:,12])
    neck=chest+.32*(head-chest)
    x=np.stack([hip,.66*hip+.34*chest,chest,neck,head,.68*chest+.32*p[:,11],p[:,11],p[:,13],p[:,15],.68*chest+.32*p[:,12],p[:,12],p[:,14],p[:,16],p[:,23],p[:,25],p[:,27],p[:,24],p[:,26],p[:,28]],1)
    tips=[x[:,1],chest,neck,head,head+up,p[:,11],p[:,13],p[:,15],p[:,19],p[:,12],p[:,14],p[:,16],p[:,20],p[:,25],p[:,27],p[:,31],p[:,26],p[:,28],p[:,32]]
    rots=[]
    for j,end in enumerate(tips):
        y=end-x[:,j]
        ref=side if j<5 or j>=13 else up
        if j==4:
            ref=unit(suppress(unit(p[:,7]-p[:,8]),.28))
            y=unit(suppress(unit(np.cross(p[:,0]-ears,ref)),.3))
            y=np.where((y*up).sum(1,keepdims=True)<0,-y,y)
        if j in (5,6,7,8,9,10,11,12,13,14,16,17):
            # Parallel transport the twist reference through vertical limbs.
            ref=ref.copy()
            for k,v in enumerate(unit(y)):
                prev=ref[k-1] if k else ref[k]
                u=prev-v*(prev@v)
                ref[k]=unit(u) if np.linalg.norm(u)>.05 else np.eye(3)[abs(v).argmin()]
        rots.append(frame(y,ref))
    if not np.isfinite(x).all() or any(np.min(np.linalg.det(r))<.995 for r in rots):return False
    # Compare rotation increments against the two-frame turn before correcting a spike.
    head_r=rots[4]
    def angle(a,b):
        return np.arccos(np.clip(((a*b).sum((1,2))-1)/2,-1,1))
    delta=angle(head_r[1:],head_r[:-1])
    skip=angle(head_r[2:],head_r[:-2])
    spike=(np.minimum(delta[1:],delta[:-1])>.28)&(skip<.55*np.minimum(delta[1:],delta[:-1]))
    raw=head_r.copy()
    for i in np.where(spike)[0]+1:
        u,_,v=np.linalg.svd(raw[i-1]+raw[i+1])
        if np.linalg.det(u@v)>.99:head_r[i]=u@v
    issues=[]
    for i in np.flatnonzero(angle(head_r[1:],head_r[:-1])>1.1):
        issues.append([int(i)+1,int(i)+2,'Head turn / check ID'])
    for mask,label in [(~np.isin(t,idx),'Missing / estimated'),(fill(3)>.5,'Overlap / check ID'),(fill(4)<.55,'Head visibility')]:
        hit=t[mask]
        if len(hit):
            for g in np.split(hit,np.where(np.diff(hit)>1)[0]+1):issues.append([int(g[0])+1,int(g[-1])+1,label])
    np.savez_compressed(out,world_positions=x,world_rots=np.stack(rots,1),joint_names=names,char_h=1.7,fps=fps,issues=json.dumps(sorted(issues)),observed=np.isin(t,idx),raw_rot=raw,raw_head=ears,raw_wrist=p[:,[15,16]],model_variant=str(variant))
    return True
def assign(history,det):
    if not det:return []
    def cost(i,j):
        if not history[i]:return .95+.03*i
        h=history[i];q=h[-1];pred=q[1] if len(h)==1 else q[1]+.65*(q[1]-h[-2][1])
        return np.linalg.norm(pred-det[j][1])/max(15,q[2])+.65*np.linalg.norm(q[5]-det[j][5])+.3*abs(np.log(max(q[2],1)/max(det[j][2],1)))
    scores=sorted((sum(cost(i,j) for j,i in enumerate(order)),order) for order in itertools.permutations(range(len(history)),len(det)))
    ambiguous=len(scores)>1 and scores[1][0]-scores[0][0]<.15 and all(history)
    for j,i in enumerate(scores[0][1]):
        if ambiguous or cost(i,j)>1.3:det[j][3]=1
    return scores[0][1]
def run(d,video,out,n,variant='full'):
    d=Path(d);variant=(variant or 'full').lower()
    model_path=d/f'pose_{variant}.task'
    if not model_path.exists() and variant=='full' and (d/'pose.task').exists():
        model_path=d/'pose.task'
    if not model_path.is_file():
        raise FileNotFoundError(f'Model file not found for variant={variant}: {model_path}')
    model_bytes=model_path.read_bytes()
    n=int(n);out=Path(out);out.mkdir(exist_ok=True,parents=True)
    cap=cv2.VideoCapture(video);fps=cap.get(5)
    if not cap.isOpened() or not 1<=fps<=240 or not 1<=n<=4:raise ValueError('Unsupported video or FPS')
    tracks=[[] for _ in range(n)];history=[[] for _ in tracks]
    opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=n,min_pose_detection_confidence=.38,min_pose_presence_confidence=.42)
    backup=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),num_poses=n,min_pose_detection_confidence=.26,min_pose_presence_confidence=.33)
    k=0
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as task,mp.tasks.vision.PoseLandmarker.create_from_options(backup) as retry:
        while True:
            ok,img=cap.read()
            if not ok:break
            H,W=img.shape[:2]
            res=task.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)),round(1000*k/fps))
            if n>1 and len(res.pose_landmarks)<n:
                # Independent recovery on overlapping vertical strips, remap into full-frame coordinates.
                for left,right in [(0,int(.65*W)),(int(.35*W),W)]:
                    if len(res.pose_landmarks)>=n:break
                    local=retry.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img[:,left:right],cv2.COLOR_BGR2RGB)))
                    for a,b in zip(local.pose_landmarks,local.pose_world_landmarks):
                        if len(res.pose_landmarks)>=n:break
                        if any(not .04< a[i].x <.96 for i in (11,12,23,24)):continue
                        for z in a:z.x=(left+z.x*(right-left))/W
                        def torso(points):
                            return np.array([[points[i].x*W,points[i].y*H] for i in (11,12,23,24)])
                        corner=torso(a);length=np.linalg.norm(corner[:2].mean(0)-corner[2:].mean(0))
                        if any(np.linalg.norm(torso(old).mean(0)-corner.mean(0))<.65*length for old in res.pose_landmarks):continue
                        res.pose_landmarks.append(a);res.pose_world_landmarks.append(b)
            det=[]
            for a,b in zip(res.pose_landmarks,res.pose_world_landmarks):
                px=np.array([[z.x*W,z.y*H] for z in a])
                root=px[[23,24]].mean(0);top=px[[11,12]].mean(0)
                span=np.linalg.norm(top-root)
                cx,cy=((top+root)*.5).astype(int);s=max(2,int(span*.19))
                roi=img[max(0,cy-s):max(0,cy+s),max(0,cx-s):max(0,cx+s)]
                color=np.median(roi.reshape(-1,3),axis=0)/255 if roi.size else np.zeros(3)
                det.append([np.array([[z.x,z.z,-z.y] for z in b]),root,span,0,min(a[i].visibility for i in [0,7,8]),color])
            det.sort(key=lambda row:row[1][0])
            for q,r in itertools.combinations(det,2):
                if np.linalg.norm(q[1]-r[1])<1.15*max(q[2],r[2]):q[3]=r[3]=1
            for tr in tracks:tr.append(None)
            for i,row in zip(assign(history,det),det):
                tracks[i][-1]=row;history[i]=(history[i]+[row])[-2:]
            k+=1
            if k%25==0:print('Frames',k,flush=True)
    cap.release()
    if not k:raise ValueError('No frames')
    files=[f'person{i+1}.npz' for i,tr in enumerate(tracks) if solve(tr,fps,W,H,out/f'person{i+1}.npz',variant=variant)]
    if not files:raise ValueError('No stable person detected')
    (out/'done.json').write_text(json.dumps(files))
    print(f'Complete variant={variant} files={files} frames={k}',flush=True)
