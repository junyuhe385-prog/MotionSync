"""Shot-local final motion pass on freshly loaded ARP takes only.
Evidence is in source pixels. Never change existing scene actions or disk caches.
"""
import json
import numpy as np
from mathutils import Quaternion, Vector, Matrix

ROOT='c_root_master.x'
HEAD='c_head.x'
ARMS=['c_arm_fk.l','c_arm_fk.r','c_forearm_fk.l','c_forearm_fk.r']
NAMES=['head.x']*5+[a+'.'+side for a in ('arm','forearm','hand','thigh','leg','foot') for side in 'lr']
def norm(x):
    return np.linalg.norm(x,axis=-1)
def runs(mask):
    delta=np.diff(np.r_[False,mask,False].astype('i'))
    return list(zip(np.where(delta==1)[0].tolist(),np.where(delta<0)[0].tolist()))
def smooth(x,r=2):
    if len(x)<2:return x.copy()
    weights=np.arange(1,r+2,dtype=float)
    weights=np.r_[weights,weights[-2::-1]]
    z=np.pad(x,[(r,r)]+[(0,0)]*(x.ndim-1),mode='edge')
    return sum(z[j:j+len(x)]*v for j,v in enumerate(weights))/weights.sum()
def clampvec(v,m):
    return v*np.minimum(1,np.asarray(m)/np.maximum(norm(v),1e-8))[...,None]
def yz(a):
    z=np.zeros((len(a),3,3))
    z[:,0,0]=z[:,1,1]=np.cos(a);z[:,0,1]=-np.sin(a);z[:,1,0]=np.sin(a);z[:,2,2]=1
    return z
def applyrc(R,v):
    return np.einsum('nij,n...j->n...i',R,v)
def transpose(r):return r.transpose(0,2,1)
def axis_angle(rot):
    angle=norm(rot)
    x,y,z=(rot/np.maximum(1.e-9,angle[:,None])).T
    u=np.zeros_like(x)
    k=np.stack([u,-z,y,z,u,-x,-y,x,u],axis=1).reshape(-1,3,3)
    return np.eye(3)+np.sin(angle)[:,None,None]*k+(1-np.cos(angle))[:,None,None]*(k@k)

def profile(t):
    with np.load(t,allow_pickle=False) as z:
        v,s,b=z['whole_px'][:,:17].astype(float),z['score'][:,:17],z['boxes']
        w,h=map(int,z['size'])
        valid=np.isfinite(v).all(2)&(v[:,:,0]>0)&(v[:,:,0]<w)&(v[:,:,1]>0)&(v[:,:,1]<h)
        s=np.where(valid&np.isfinite(s),s,0.)
        manual=np.zeros(len(v),bool)
        for field in ('manual179','manual_id179','exclude105'):
            if field in z :manual|=z[field].reshape(len(v),-1).any(1)
        return dict(uv=np.nan_to_num(v),score=s,box_center=b[:,:2].astype(float),h=np.clip(np.nan_to_num(b[:,2]/1.19),20,2*h),manual=manual,
                    cut=z['shot_cut'].reshape(-1).astype(bool),size=(w,h))

def gaps(visible,tr,peer,proj,fps):
    """Interpolate only short, two-sided identity gaps consistent with overlap."""
    uv,s,h=tr['uv'],tr['score'],tr['h']
    c=uv[:,5:7].mean(1)
    result=[]
    if peer is None:return result
    for a,b in runs(~visible):
        if a<2 or b+1>=len(visible) or b-a>round(.80*fps) or not visible[a-2] or not visible[b+1]:continue
        if tr['manual'][a-1:b+1].any():continue
        ix=[a-1,b]
        if (s[ix,5:7].min(1)<1.65).any():continue
        if max(h[ix])>1.9*min(h[ix]):continue
        if np.max(norm(c[ix]-proj[ix,5:7].mean(1))/h[ix])>.24:continue
        if norm(c[b]-c[a-1])>h[ix].mean()*1.25:continue
        # Require another person close to the predicted path. Never bridge a true exit.
        interp=np.linspace(c[a-1],c[b],b-a+2)[1:-1]
        p=peer['uv'][a:b,5:7].mean(1)
        valid=peer['score'][a:b,5:7].min(1)>1.65
        x=proj[a:b,5:7].mean(1)
        H=np.mean(h[ix])
        if (valid&(norm(p-interp)<.42*H)).mean()<.5:continue
        if np.max(norm(x-interp))>.33*H:continue
        if np.min(x[:,0])<.12*H or np.max(x[:,0])>tr['size'][0]-.12*H:continue
        if np.max(norm(np.diff(proj[a-1:b+1,5:7].mean(1),axis=0)))>.22*H:continue
        result.append((a,b))
    return result

def solve(t,P,R,f,rg,visible,peer,fps,armed):
    # P is in camera coordinates (negative Z in front), R world -> camera.
    uv,s,h=t['uv'],t['score'],t['h']
    dim=np.asarray(t['size'])
    n=len(P)
    def project(p):
        return p[...,:2]*[1,-1]*f/np.maximum(1e-5,-p[...,2:])+dim*.5+t["offset"][:,None]
    old=project(P)
    valid=(P[:,:,2]<-1.e-5).all(1)&~t['manual']
    holes=gaps(visible,t,peer,old,fps)
    ok=valid&visible
    conf=s[:,5:7].min(1)
    upper=(s[:,15:17].max(1)<2.05)&(s[:,13:15].min(1)<2.)
    shoulders=uv[:,5:7].mean(1)
    axis=uv[:,5]-uv[:,6]
    pred=old[:,5]-old[:,6]
    center=old[:,5:7].mean(1)
    scale=f.reshape(-1)/np.maximum(1.e-5,-P[:,5:7,2].mean(1))
    width=np.maximum(1.,norm(P[:,5]-P[:,6])*scale)
    root=rg[:,None,:]
    U=np.repeat(np.eye(3)[None],n,0)
    gaze=np.zeros(n)
    shift=np.zeros((n,3))
    # Constrain yaw only on sustained conflicts with partial body evidence.
    eligible=ok&upper&(conf>2.2)&(abs(axis[:,0])>.32*width)&(axis[:,0]*pred[:,0]<0)
    eligible&=(np.abs(axis[:,1])<.42*abs(axis[:,0]))&(width>dim[0]*.045)
    turns=np.zeros(n)
    if not armed:
        for a,b in runs(smooth(eligible.astype(float),2)>.48):
            if b-a<max(4,round(.17*fps)):continue
            # Prefer the smaller turn, and penalize inconsistencies across the window.
            angles=np.deg2rad(np.arange(-112,113,4))
            cost=[]
            for ang in angles:
                M=R[a:b]@yz(np.full(b-a,ang))@transpose(R[a:b])
                v=applyrc(M,P[a:b,5]-P[a:b,6])
                target=np.clip(axis[a:b,0]/width[a:b],-.95,.95)
                cost.append((v[:,0]*scale[a:b]/width[a:b]-target)**2+.055*ang**2)
            cost=np.array(cost).T
            path=np.zeros_like(cost,int)
            reg=(angles[None,:]-angles[:,None])**2*6
            for i in range(1,len(cost)):
                D=reg+cost[i-1]
                path[i]=D.argmin(1)
                cost[i]+=D.min(1)
            j=cost[-1].argmin()
            for i in reversed(range(b-a)):
                turns[a+i]=angles[j]
                j=path[i,j]
        turns=smooth(turns,4)*valid
        U=R@yz(turns)@transpose(R)
        # Parent-space translation only in a cropped shot with missing feet.
        moved=applyrc(U,P-root)+root
        err=shoulders-project(moved)[:,5:7].mean(1)
        obs=ok&upper&(conf>1.65)&(width>.065*dim[0])&(norm(err)>.035*dim[1])
        obs&=(norm(err)<dim[0]*.52)&(norm(axis)>.25*width)&(norm(axis)<2.4*width)
        delta=np.zeros_like(err)
        delta[obs]=clampvec(err[obs],np.minimum(.40*dim[1],2.1*width[obs]))
        # Two-sided recovery through short losses. Only bridge a partial-body gap.
        for a,b in runs(~obs):
            if a and b<n and b-a<fps*1.1 and upper[a:b].all() and norm(err[b]-err[a-1])<.38*dim[0]:
                delta[a:b]=np.linspace(delta[a-1],delta[b],b-a+2)[1:-1]
        delta=smooth(delta,4)*smooth(upper.astype(float),3)[:,None]*valid[:,None]
        shift[:,:2]=delta*[1,-1]/scale[:,None]
    adjusted=applyrc(U,P-root)+root+shift[:,None]
    # Independent head yaw: require facial evidence and a coherent front-facing torso.
    span=uv[:,3,0]-uv[:,4,0]
    head=applyrc(U,t['head'])
    face=(s[:,:5].min(1)>2.15)&ok&(span>.13*width)&(span<.70*width)&(head[:,2]>.28)&(abs(turns)<.1)
    face&=(abs(uv[:,3,1]-uv[:,4,1])<.4*span)&(np.abs(uv[:,1,0]-uv[:,2,0])>.08*span)
    target=np.arctan2(1.38*(uv[:,0,0]-uv[:,3:5,0].mean(1)),np.maximum(1.,span))
    yaw=np.arctan2(head[:,0],head[:,2])
    gaze=smooth(np.where(face,np.clip(target-yaw,-.34,.34),0.),2)*.78*valid
    updates={HEAD:transpose(R)@axis_angle(np.stack([gaze*0,gaze,gaze*0],1))@R}
    if not armed:updates[ROOT]=yz(turns)
    if t['fk'].any():
        # Damped screen-space swing on FK chains. No bone length or key timing changes.
        for side in (0,1):
            a,b,c=5+side,7+side,9+side
            parent=np.repeat(np.eye(3)[None],n,0)
            for i,j,control in ((a,b,ARMS[side]),(b,c,ARMS[side+2])):
                v=adjusted[:,j]-adjusted[:,i]
                L=norm(v)
                desired=uv[:,j]-uv[:,i]
                unit=f.reshape(-1)/np.maximum(1.e-5,-adjusted[:,i,2])
                residual=uv-project(adjusted)
                end=residual[:,j].copy()
                if i==a:
                    # The elbow swing contributes to both endpoints. Bound wrist leverage.
                    link=adjusted[:,c]-adjusted[:,i]
                    share=np.clip(L/np.maximum(1.e-8,norm(link)),.40,.72)
                    linked=(s[:,c]>2.2)&(norm(residual[:,c])<.9*unit*L)
                    end[linked]=(.59*end+.41*residual[:,c]*share[:,None])[linked]
                # When global location is uncertain, don't drive a shoulder to
                # compensate for a whole-character camera or depth offset.
                torso=clampvec(residual[:,5:7].mean(1),.65*L*unit)
                anchor=torso*(.53 if armed else .20)
                diff=(end-anchor)*[1,-1]/unit[:,None]
                rhs=np.c_[diff,np.zeros(n)]
                swing=np.cross(v,rhs)/np.maximum(1.e-9,L[:,None]**2)
                good=ok&(np.minimum(s[:,i],s[:,j])>2.2)&(norm(desired)<1.45*unit*L)
                good&=(norm(diff)<.85*L)&(s[:,a]>2.0)&(np.abs(turns)<.24)&t['fk'][:,side]
                swing=clampvec(swing,.18 if armed else .24)*good[:,None]
                swing=smooth(swing,2)*.88*ok[:,None]*t['fk'][:,side,None]
                M=axis_angle(swing)
                test=adjusted[:,i]+applyrc(M,v)
                before=norm(project(adjusted)[:,j]-uv[:,j])
                after=norm(project(test[:,None])[:,0]-uv[:,j])
                bad=good&(after>before+1.)
                swing*=np.where(bad,.12,1.)[:,None]
                if not armed and i==a:
                    # Under partial framing a large yaw fix can leave both upper
                    # arms splayed. Require sustained bilateral elbow evidence.
                    obsdir=uv[:,7:9]-uv[:,5:7]
                    high=(s[:,5:9].min(1)>2.35)&ok&upper&(abs(turns)>.26)
                    high&=(obsdir[:,:,1]>.64*norm(obsdir)).all(1)&(obsdir[:,:,1].min(1)>.21*width)
                    high&=(obsdir[:,:,1].max(1)<1.45*width)&(width>.065*dim[0])
                    active=smooth(high.astype(float),2)>.5
                    arm=np.c_[desired*[1,-1],np.zeros(n)]
                    aim=arm/np.maximum(norm(arm)[:,None],1.e-7)
                    aim[:,2]=np.clip(v[:,2]/np.maximum(L,1.e-6),-.45,.45)
                    cross=np.cross(v,aim)
                    angle=np.arctan2(norm(cross),(v*aim).sum(1))
                    turn=cross/np.maximum(norm(cross)[:,None],1.e-7)*np.minimum(angle,.99)[:,None]
                    strong=smooth(turn*(high&active)[:,None],3)*.86
                    strong*= (ok&t['fk'][:,side])[:,None]
                    accept=norm(strong)>1.e-4
                    moved=adjusted[:,i]+applyrc(axis_angle(strong),v)
                    accept&=norm(project(moved[:,None])[:,0]-uv[:,j])<before
                    swing[accept]=strong[accept]
                M=axis_angle(swing)
                updates[control]=transpose(R)@transpose(U)@transpose(parent)@M@parent@U@R
                for l in ([b,c] if i==a else [c]):
                    adjusted[:,l]=adjusted[:,i]+applyrc(M,adjusted[:,l]-adjusted[:,i])
                parent=M@parent
    return updates,applyrc(transpose(R),shift),holes,turns,gaze


def channels(o):
    ad=o.animation_data
    if not ad or not ad.action or ad.nla_tracks or ad.action.library:return {}
    return {(f.data_path,f.array_index):f for l in ad.action.layers for st in l.strips
            for bag in st.channelbags if bag.slot_handle==ad.action_slot_handle for f in bag.fcurves}

def set_samples(fc,x,changed):
    if not changed.any():return
    pts=fc.keyframe_points
    tmp=np.empty((len(pts),2),'f')
    pts.foreach_get('co',tmp.ravel())
    tmp[changed,1]=x[changed]
    pts.foreach_set('co',tmp.ravel())
    fc.update()

def write(rig,name,M,fac,delta=None):
    curves=channels(rig)
    key='pose.bones["'+name+'"].'
    q=delta is None
    group=[curves.get((key+('rotation_quaternion' if q else 'location'),i)) for i in range(4 if q else 3)]
    n=len(fac)
    if any(not fc or len(fc.keyframe_points)!=n for fc in group):return 0
    pts=np.empty((n,2),'f')
    src=[]
    for fc in group:
        fc.keyframe_points.foreach_get('co',pts.ravel())
        if not np.allclose(pts[:,0],np.arange(1,n+1),atol=1.e-5):return 0
        src.append(pts[:,1].copy())
    src=np.array(src).T
    x=src.copy()
    if q:
        changed=np.max(abs(M-np.eye(3)),axis=(1,2))>1.e-5
        if not changed.any():return 0
        for i in np.flatnonzero(changed):
            orig=Quaternion(src[i].tolist())
            parent=fac[i]@orig.inverted()
            out=parent.inverted()@Matrix(M[i].tolist()).to_quaternion()@parent@orig
            if orig.dot(out)<0:out.negate()
            x[i]=out.normalized()
    else:
        changed=norm(delta)>1.e-7
        for i in np.flatnonzero(changed):
            x[i]+=np.array(fac[i].inverted()@Vector(delta[i]))
    if not np.isfinite(x).all():raise ValueError('Nonfinite motion')
    for i,fc in enumerate(group):set_samples(fc,x[:,i],changed)
    return int(changed.sum())

def visibility(mesh,ranges):
    if not ranges or mesh is None:return []
    curves=channels(mesh)
    fcs=[curves.get((p,0)) for p in ('hide_viewport','hide_render')]
    if any(not f or f.modifiers or f.mute for f in fcs):return []
    accepted=[]
    for a,b in ranges:
        change=[]
        for fc in fcs:
            pts=fc.keyframe_points
            i=next((i for i,k in enumerate(pts) if abs(k.co.x-(a+1))<.001),None)
            if not i or i+1>=len(pts) or abs(pts[i+1].co.x-(b+1))>.001:break
            if any(k.interpolation!='CONSTANT' for k in pts):break
            if [round(pts[j].co.y) for j in [i-1,i,i+1]]!=[0,1,0]:break
            change.append(pts[i])
        if len(change)==2:
            for pt in change:pt.co.y=0
            accepted.append([a+1,b])
    for fc in fcs:fc.update()
    return accepted

def process(sc,obs,cams,folder,info,fps,old,window=None):
    rigs=sorted([r for r in obs.values() if r.type=='ARMATURE'],key=lambda r:r['ms174_role'])
    if not cams or not rigs or len(rigs)>2 :return {}
    if not all(channels(rig) for rig in rigs) or not fps or not np.isfinite(fps) or fps<=0:return {}
    bounds=info.get('frames') or list(rigs[0].animation_data.action.frame_range)
    n=int(bounds[-1])
    if n<10 or n>20000 or bounds[0]!=1 or cams[0][0]!=1:return {}
    data=[];bodies=[];names=[ROOT,HEAD]+ARMS
    cfg=json.loads((folder/'config.json').read_text('utf-8-sig')) if (folder/'config.json').exists() else {}
    if any(cfg.get(k) for k in ('edits','edits179','pins166','swap_shots')):return {'skip':'manual anchors'}
    weapons=info.get('weapons') or ('NONE' if info.get('file','').endswith('/actor.blend') else 'UNKNOWN')
    if not isinstance(weapons,str):return {}
    kinds=[x.strip() for x in weapons.split('/')]
    spec=folder/'weapons174.json'
    if spec.is_file():
        kinds=[('NONE' if rec.get('kind')=='UNKNOWN' and i<len(kinds) and kinds[i]=='NONE' else rec.get('kind','UNKNOWN')) for i,rec in enumerate(json.loads(spec.read_text(encoding='utf-8-sig')))]
    for i,r in enumerate(rigs):
        take=folder/f'take_{i}'
        t=take/'observed173.npz'
        if not t.exists():t=take/'track.npz'
        if not t.exists() or not channels(r) or r.animation_data.action.as_pointer() in old:return {}
        if any(k not in r.pose.bones for k in NAMES+names):return {}
        try:
            dd=profile(t)
        except (ValueError, KeyError, IndexError, OSError):
            return {'skip':'unavailable observation format'}
        if not all('c_hand_ik.'+side in r.pose.bones for side in 'lr') or not r.pose.bones[ROOT].parent:return {}
        kind=kinds[i] if i<len(kinds) else 'UNKNOWN'
        armed=kind!='NONE'
        dd['armed']=armed
        allow=np.full((n,2),not armed,bool)
        path=take/'bound169.json'
        if armed and (kind=='SWORD' or (len(rigs)==1 and kind=='UNKNOWN')) and path.is_file():
            try:
                binding=json.loads(path.read_text(encoding='utf-8-sig')).get('frames',[])
                if not isinstance(binding,list) or not all(isinstance(b,dict) for b in binding):binding=[]
            except (ValueError,AttributeError,OSError):
                binding=[]
            if len(binding)==n:
                # Only relax a free arm on one-handed props. Protect switches bilaterally.
                for l,side in enumerate('lr'):
                    free=np.array([b.get('hand')=='rl'[l] and not b.get('support_hand') for b in binding])
                    allow[:,l]=smooth(free.astype(float),4)>.999
        dd['allow']=allow
        if dd['uv'].shape!=(n,17,2) or dd['score'].shape!=(n,17) or len(dd['cut'])!=n or min(dd['size'])<=0:return {}
        if len(dd['uv'])!=n or dd['manual'].any():return {'skip':'length or manual edits'}
        data.append(dd)
        bodies.append([o for name,o in obs.items() if name.startswith(('VM_Basemesh','Eyes_Female')) and
                       (o.parent==r or any(m.type=='ARMATURE' and m.object==r for m in o.modifiers))])
    w,h=data[0]['size']
    if any(t['size']!=(w,h) for t in data):return {}
    cut=np.logical_or.reduce([d['cut'] for d in data])
    for frame,_ in cams:
        if 1<=frame<=n:cut[frame-1]=True
    start,end=0,n
    if window:
        # Keep enough context for a full occlusion and both velocity samples.
        margin=max(16,round(2*fps))
        start=max(0,window[0]-1-margin)
        end=min(n,(window[1] or n)+margin)
        if start>=end:return {}
    borders=sorted({start,end}|{int(i) for i in np.flatnonzero(cut) if start<i<end})
    R=np.zeros((n,3,3));f=np.ones((n,1,1))
    for t in data:
        t.update(offset=np.zeros((n,2)),P=np.zeros((n,17,3)),head=np.zeros((n,3)),fk=np.zeros((n,2),bool),rg=np.zeros((n,3)),
                 vis=np.ones(n,bool),fac={k:[] for k in names+['base']})
    ci=0
    for t in data:t['fac']={k:[None]*n for k in names+['base']}
    for i in range(start,end):
        while ci+1<len(cams) and i+1>=cams[ci+1][0]:ci+=1
        cam=cams[ci][1]
        sc.frame_set(i+1)
        V=cam.matrix_world.normalized().inverted_safe()
        R[i]=np.array(V.to_3x3())
        vertical=cam.data.sensor_fit=='VERTICAL' or (cam.data.sensor_fit=='AUTO' and h>w)
        if cam.data.type!='PERSP':return {'skip':'camera'}
        f[i]=cam.data.lens*(h/cam.data.sensor_height if vertical else w/cam.data.sensor_width)
        for k,(r,t) in enumerate(zip(rigs,data)):
            t['offset'][i]=np.array([-cam.data.shift_x,cam.data.shift_y])*(h if vertical else w)
            pb=r.pose.bones
            W=r.matrix_world
            A=V@W
            t['P'][i]=[A@pb[x].head for x in NAMES]
            t['rg'][i]=A@pb[ROOT].head
            t['head'][i]=A.to_quaternion()@pb[HEAD].matrix.to_quaternion()@pb[HEAD].bone.matrix_local.to_quaternion().inverted()@Vector((0,-1,0))
            for key in names:
                t['fac'][key][i]=(W@pb[key].matrix).to_quaternion()
            t['fac']['base'][i]=(W@pb[ROOT].parent.matrix@pb[ROOT].parent.bone.matrix_local.inverted_safe()@pb[ROOT].bone.matrix_local).to_3x3()
            for side,L in enumerate('lr'):
                t['fk'][i,side]=t['allow'][i,side] and pb['c_hand_ik.'+L].get('ik_fk_switch',0.)>.96
            if bodies[k]:t['vis'][i]=not bodies[k][0].hide_viewport
    if not np.isfinite(R).all() or not np.isfinite(f).all() or np.min(f)<=0:return {}
    if not all(np.isfinite(t['P']).all() and np.isfinite(t['rg']).all() for t in data):return {}
    results={}
    for k,(r,t) in enumerate(zip(rigs,data)):
        armed=t['armed']
        full={};loc=np.zeros((n,3));spans=[];turns=np.zeros(n);gaze=np.zeros(n)
        for a,b in zip(borders,borders[1:]):
            if b-a<6:continue
            sl=slice(a,b)
            def part(d):return {key:(val[sl] if isinstance(val,np.ndarray) else val) for key,val in d.items()}
            updates,delta,holes,turn,head=solve(part(t),t['P'][sl],R[sl],f[sl],t['rg'][sl],t['vis'][sl],
                part(data[1-k]) if len(data)==2 else None,fps,armed)
            from .hold175 import edge_gaps
            extra=edge_gaps(part(t),R[sl],f[sl],delta,fps) if not armed else []
            holes.extend(extra)
            for key,matrix in updates.items():
                if key not in full:full[key]=np.repeat(np.eye(3)[None],n,0)
                full[key][sl]=matrix
            spans.extend([(a+lo,a+hi) for lo,hi in holes])
            loc[sl]=delta;turns[sl]=turn;gaze[sl]=head
        report={key:write(r,key,M,t['fac'][key]) for key,M in full.items()}
        report['location']=write(r,ROOT,None,t['fac']['base'],loc)
        report['yaw_max']=round(float(np.degrees(abs(turns)).max()),2)
        report['yaw_segments']=[[a+1,b] for a,b in runs(abs(turns)>.05)]
        report['bridged']=[]
        for mesh in bodies[k]:
            if mesh.animation_data and mesh.animation_data.action and mesh.animation_data.action.as_pointer() not in old:
                ok=visibility(mesh,spans)
                if ok:report['bridged']=ok
        if report['bridged'] and not armed:
            from .hold175 import interpolate
            report['interpolated']=interpolate(r,report['bridged'],n)
        report['armed_guard']=armed
        results[r['ms174_role']]=report
        r['ms_auto174']=json.dumps(report)
    return results
