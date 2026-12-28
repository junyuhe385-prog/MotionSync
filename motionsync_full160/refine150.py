import numpy as np,json,os
from select130 import spans

def stabilize160(y,good,face):
 # Work in the neck frame. Require stationary neighbours and a stable face witness.
 rel=y[:,3].transpose(0,2,1)@y[:,4]
 def angle(a,b):return np.arccos(np.clip(((a*b).sum()-1)/2,-1.,1.))
 events=[]
 for i in range(2,len(y)-2):
  if not good[i-2:i+3].all() or events and i+1-events[-1]<3:continue
  a,b,c,d,e=rel[i-2:i+3]
  peak=min(angle(b,c),angle(c,d))
  if not .017<peak<.24 or max(angle(b,c),angle(c,d))>.26:continue
  if max(angle(a,b),angle(d,e),angle(b,d))>.63*peak:continue
  if np.max(np.linalg.norm(np.diff(face[i-2:i+3],axis=0),axis=1))>min(.04,.55*peak):continue
  u,_,v=np.linalg.svd(.25*b+.50*c+.25*d)
  if np.linalg.det(u@v)>.999:
   y[i,4]=y[i,3]@u@v
   events.append(i+1)
 return events

def solve(d,y,R,t,pts):
 from support import unit,swing,norm,exp
 z=np.load(d/'observe150.npz');raw=z['face'];flow=z['flow']
 state=np.load(d/'heading130.npz');valid=state['valid'].copy()
 for k in ['shot_cut','review95','identity_rejected','relocked','exclude105']:
  if k in t:valid&=~t[k].astype(bool)
 if 'point95' in t:valid&=~t['point95'].any(1)
 dot=lambda a,b:(a*b).sum(-1)
 h=(R@y[:,4])[:,:,2];net=state['observed']
 face=unit(np.nan_to_num(raw[:,:3]+raw[:,3:6]))
 # Convert learned vertical component into the rig camera pitch convention.
 face[:,1]*=-1
 good=valid&(raw[:,6]>.89)&(raw[:,7]>30)&(h[:,2]<-.15)&(dot(h,face)>.6)&((dot(net,face)>.56)|((raw[:,6]>.93)&(dot(h,face)>.77)))
 w=np.zeros_like(h);spikes=[];timing=[]
 for a,b in spans(good):
  if b-a<4:continue
  s=slice(a,b);r=h[s];m=face[s]
  for j in range(1,b-a-1):
   pre=r[j]-r[j-1];post=r[j+1]-r[j];mid=unit((r[j-1]+r[j+1])[None])[0]
   delta=np.linalg.norm(mid-r[j])
   if delta<.024 or pre@post>=0:continue
   # Discount learned facial bias using adjacent frames. A supported snap stays intact.
   witness=m[j]-.5*(m[j-1]+m[j+1])
   if witness@(r[j]-mid)>.45*delta**2:continue
   if np.linalg.norm(m[j+1]-m[j-1])>.32:continue
   w[a+j]=.55*swing(r[j:j+1],mid[None],.135)[0];spikes.append(a+j+1)
 # When the old observation flips hemisphere, require several consistent frontal
 # estimates with bilateral support before easing the held direction towards them.
 lost=valid&(raw[:,6]>.90)&(raw[:,7]>35)&(dot(h,face)>.62)&(h[:,2]<-.4)&(dot(net,h)<.45)
 for a,b in spans(lost):
  if b-a<4:continue
  v=face[a:b].copy()
  if np.median(norm(np.diff(v,axis=0)))>.17:continue
  for _ in range(2):v[1:-1]=.25*v[:-2]+.5*v[1:-1]+.25*v[2:]
  w[a:b]+=.23*swing(h[a:b],unit(v),.31)*np.minimum(1,np.minimum(np.arange(b-a),np.arange(b-a)[::-1])/2)[:,None]
 if os.getenv('MS_NEURAL150')!='1':w[:]=0
 world=np.einsum('nji,nj->ni',R,w)
 for j,k in [(4,1.),(3,.15),(2,.015)]:y[:,j]=exp(k*world)@y[:,j]
 for j,p,q in [(6,5,7),(7,7,9),(10,6,8),(11,8,10)]:
  v=(R@(pts[:,j+1]-pts[:,j])[:,:,None])[:,:,0]
  px=t['whole_px'][:,q]-t['whole_px'][:,p]
  ok=valid&(t['score'][:,[p,q]].min(1)>1.65)&(norm(px)>.065*t['boxes'][:,2])&(norm(v[:,:2])>.42*norm(v))&(dot(unit(px),unit(v[:,:2]))>.74)
  for a,b in spans(ok):
   if b-a<7:continue
   def angle(u):return np.unwrap(np.arctan2(u[:,1],u[:,0]))
   x=angle(v[a:b]);target=angle(px[a:b]);vel=np.diff(x);goal=np.diff(target)
   u=int(abs(goal).argmax());k=int(abs(vel).argmax())
   if not 0<abs(u-k)<=2 or abs(goal[u])<.13 or goal[u]*vel[k]<=0:continue
   f=flow[a+u+1,q-7];move=t['whole_px'][a+u+1,q]-t['whole_px'][a+u,q]
   if not np.isfinite(f).all() or f[:2]@move<.48*(move@move):continue
   best=np.mean((goal-vel)**2);corr=None;idx=np.arange(len(x))
   for delay in [.18,.35,.6]:
    shift=np.interp(idx+delay*(k-u),idx,x)-x
    delta=np.clip(shift,-.065,.065)*np.exp(-.12*(idx-u-.5)**2)*np.clip(np.minimum(idx,idx[::-1])/2,0,1)
    dv=np.diff(x+delta);score=np.mean((goal-dv)**2)
    if abs(abs(dv).argmax()-u)>=abs(k-u) or abs(dv).max()<.992*abs(vel[k]):continue
    if score<.98*best:corr=delta;best=score
   if corr is not None:
    timing.append([j,int(a+u+1)])
    if os.getenv('MS_FLOW150')=='1':y[a:b,j]=exp(R[a:b,2,:]*corr[:,None])@y[a:b,j]
 # R155: reject short unsupported reversals relative to the neck.
 spike155=[]
 rel=y[:,3].transpose(0,2,1)@y[:,4]
 def angle(a,b):
  return np.arccos(np.clip(((a*b).sum(axis=(-2,-1))-1)/2,-1.,1.))
 step=angle(rel[1:],rel[:-1])
 span=angle(rel[2:],rel[:-2])
 for i in np.flatnonzero((np.minimum(step[1:],step[:-1])>.28)&(span<.48*np.minimum(step[1:],step[:-1])))+1:
  if not valid[i-1:i+2].all() or (spike155 and spike155[-1]==i):continue
  if good[i] and good[i-1] and good[i+1] and norm((face[i]-.5*(face[i-1]+face[i+1]))[None])[0]>.1:continue
  if step[i-1]>1.35 or step[i]>1.35:continue
  u,_,v=np.linalg.svd(.36*rel[i-1]+.28*rel[i]+.36*rel[i+1])
  if np.linalg.det(u@v)>.999:
   y[i,4]=y[i,3]@u@v
   spike155.append(int(i+1))
 info=dict(stable160=stabilize160(y,good,face),spike155=spike155,adjusted=int((norm(w)>1.e-6).sum()),head=spikes,valid=int(good.sum()),phase=timing)
 info['neck163']=neck163(y,R,t,raw,valid)
 (d/'motion150.json').write_text(json.dumps(info,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
 return info

def floor(scene,arm,pts,H,t):
 import bpy
 n=len(pts);correction=np.zeros(n)
 # A low pelvis alone also occurs in squats. Require low torso or horizontal trunk.
 low=(pts[:,0,2]<.35*H)&((pts[:,4,2]<.60*H)|(abs(pts[:,4,2]-pts[:,0,2])<.26*H))
 low&=~t['shot_cut'].astype(bool)
 if 'point95' in t:low&=~t['point95'].any(1)
 if not low.any():return correction
 obj=max((o for o in scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' and m.object==arm for m in o.modifiers)),key=lambda o:len(o.data.vertices),default=None)
 if obj is None:return correction
 for a,b in spans(low):
  if b-a<3:continue
  for i in range(a,b):
   scene.frame_set(i+1);e=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());v=np.empty(len(e.data.vertices)*3,'f')
   e.data.vertices.foreach_get('co',v);row=np.asarray(e.matrix_world)[2]
   z=(v.reshape(-1,3)@row[:3]+row[3]).min()
   if -.16*H<z<-.001*H:correction[i]=min(.045*H,-z)
  # Local support envelope without crossing cuts or authored frames.
  x=correction[a:b].copy()
  correction[a+1:b-1]=np.maximum(x[1:-1],.25*x[:-2]+.5*x[1:-1]+.25*x[2:])
 return correction



def neck163(y,R,t,raw,valid):
 # Bridge only unreliable head observations in the moving chest frame.
 # This keeps genuine body turns and independently supported looks intact.
 n=len(y);changed=[]
 bad=t.get('facing163',np.zeros(n,bool)).copy()
 blocked=t['shot_cut'].astype(bool)|t['exclude105']|t['point95'].any(1)
 rel=y[:,2].transpose(0,2,1)@y[:,4]
 h=(R@y[:,4])[:,:,2]
 face=np.nan_to_num(raw[:,:3]+raw[:,3:6]);face[:,1]*=-1
 face/=np.maximum(1.e-7,np.linalg.norm(face,axis=1,keepdims=True))
 witness=(raw[:,6]>.92)&(raw[:,7]>30)&((face*h).sum(1)>.82)
 def polar(m):
  u,_,v=np.linalg.svd(m)
  if np.linalg.det(u@v)<0:u[:,-1]*=-1
  return u@v
 def angle(m):return np.arccos(np.clip((np.trace(m)-1)/2,-1,1))
 for a,b in spans(bad&~blocked):
  if a<2 or b+1>=n or b-a>round(float(t['fps'])*1.2) or blocked[a-1:b+1].any():continue
  if not valid[a-1] or not valid[b]:continue
  l,r=rel[a-1],rel[b]
  if angle(l.T@r)>1.85 or max(angle(l),angle(r))>1.85:continue
  for i in range(a,b):
   if witness[i]:continue
   u=(i-a+1)/(b-a+1)
   guess=polar(l*(1-u)+r*u)
   err=angle(guess.T@rel[i])
   gain=np.clip((err-.09)*.85,0,.88)
   if gain<=0:continue
   y[i,4]=y[i,2]@polar((1-gain)*rel[i]+gain*guess)
   changed.append(int(i+1))
 return changed


