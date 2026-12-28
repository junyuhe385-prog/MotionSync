"""World-space palm targets. Sample first, then install reversible NLA clips."""
import json
import math
import bpy
from mathutils import Vector, Quaternion, Matrix
from . import aim175, body176, gesture185, grip176, layers176, quick176

_KEY='arms186'
_PREFIX='MS186 · '


def _model(rig):
    p=rig.pose.bones
    arp='c_arm_fk.l' in p
    if arp:
        head,chest,foot='c_head.x','c_spine_02.x','foot.l'
    else:
        head,chest,foot='head','chest','foot_fk.L'
    if head not in p or chest not in p:
        raise ValueError('请选择 ARP、CD29 控制骨架或 Rigify 角色')
    chains={}
    for s in 'lr':
        names=(('c_arm_fk.'+s,'c_forearm_fk.'+s,'c_hand_fk.'+s) if arp else
               tuple(n+'.'+s.upper() for n in ('upper_arm_fk','forearm_fk','hand_fk')))
        if not all(n in p for n in names):raise ValueError('缺少双臂 FK 控制链')
        chains[s]=tuple(p[n] for n in names)
    if arp and 'head.x' in p and foot in p:
        h=quick176.height(rig)
    elif foot in p:
        h=(rig.matrix_world.to_3x3()@(p[head].bone.tail_local-p[foot].bone.head_local)).length
    else:
        h=3.3*sum((rig.matrix_world.to_3x3()@b.bone.vector).length for b in chains['l'][:2])
    if h<1e-6:raise ValueError('角色尺寸无效')
    return arp,chains,p[head],p[chest],h


def _hand(rig,arp,s,end):
    return rig.pose.bones.get('hand.'+s if arp else 'ORG-hand.'+s.upper(),end)


def _palm(rig,arp,s,end):
    if arp and 'hand.'+s in rig.pose.bones:return grip176.palm(rig,s)
    hand=_hand(rig,arp,s,end)
    return rig.matrix_world@hand.head.lerp(hand.tail,.36)


def sample(rig):
    arp,chains,head,chest,h=_model(rig)
    m=rig.matrix_world
    data=dict(head=m@head.head,chest=m@chest.head,height=h)
    for s,(a,b,end) in chains.items():
        data['palm_'+s]=_palm(rig,arp,s,end)
        data['elbow_'+s]=m@b.head
        data['shoulder_'+s]=m@a.head
    return data


def _amount(x):
    if not math.isfinite(x):raise ValueError('权重无效')
    return max(0.,min(1.,x))


def _arm(out,rig,arp,s,chain,target,axis,w,main,roll=None):
    if not w:return
    m=rig.matrix_world
    hand=_hand(rig,arp,s,chain[2])
    palm=_palm(rig,arp,s,chain[2])
    wrist=m@hand.head
    turn=Quaternion()
    if axis is not None and axis.length>1e-6:
        # Barrel follows the extended index. The support hand wraps across
        # the fore-end. A continuous cross product avoids an antipodal flip.
        old=(m@hand.matrix).to_quaternion()@Vector((0,1,0) if main else (1,0,0))
        ray=axis.normalized()
        cross=old.cross(ray)
        if not main:cross*=old.dot(ray)*2.
        if cross.length>1e-6:
            turn=Quaternion(cross.normalized(),math.radians(24 if main else 20)*cross.length*w)
    if roll and axis and (main or roll[1]=='PISTOL'):
        # Match a palm plane, not just a wrist point. Derive thumb-side
        # from the rest metacarpals to avoid feedback from finger animation.
        fingers=rig.data.bones
        def base(n):
            return fingers.get('c_'+n+'1.'+s if arp else 'f_'+n+'.01.'+s.upper())
        index,pinky=base('index'),base('pinky')
        if index and pinky:
            rest=hand.bone.matrix_local.to_3x3().inverted_safe()
            thumb=(m@hand.matrix).to_3x3() @ (rest @ (index.head_local-pinky.head_local))
            def basis(forward,up):
                x=forward.cross(up).normalized()
                return Matrix((x,forward,x.cross(forward))).transposed().to_quaternion()
            old= (m@hand.tail-wrist).normalized()
            if old.cross(thumb).length>1e-6:
                up=roll[0] @ Vector((0,1,0))
                wanted=(axis-up*(.06 if main else .18)).normalized()
                delta=basis(wanted,up) @ basis(old,thumb).inverted()
                turn=Quaternion().slerp(aim175.limited(delta,math.radians(130)),w)
    goal=palm.lerp(target,w)-turn@(palm-wrist)
    if arp:
        body176._bend(out,rig,'H'+s,goal,turn,Vector(),True)
        return
    suffix='.'+s.upper()
    ctrl=rig.pose.bones.get('upper_arm_parent'+suffix)
    switch=ctrl.get('IK_FK',1.) if ctrl else 1.
    if switch<.999:
        if switch>.001:raise ValueError('请避开 Rigify IK/FK 切换帧')
        ik=rig.pose.bones['hand_ik'+suffix]
        body176._translate(out,rig,ik,goal+turn@(m@ik.head-wrist)-m@ik.head)
        body176._rotate(out,rig,ik,turn)
        return
    if not all(b.rotation_mode=='QUATERNION' for b in chain):
        raise ValueError('Rigify 双臂 FK 需要四元数控制器')
    local={}
    grip176._arm(local,m,chain,m@chain[0].head,goal,turn,Quaternion(),1.)
    out.update({(name,'rotation_quaternion'):v for name,v in local.items()})


def _look(out,rig,arp,head,h,row):
    target=row.get('look')
    amount=_amount(row.get('look_weight',0.))
    if target is None or not amount:return
    ray=target-rig.matrix_world@head.head
    if ray.length<1.e-6:return
    if arp:
        body176._look(out,rig,h,target-body176.point(rig,'HEAD',h),amount)
    else:
        front=body176._neutral(rig,head)@Vector((0,-1,0))
        q=aim175.limited(front.rotation_difference(ray),math.radians(65))
        body176._rotate(out,rig,head,Quaternion().slerp(q,amount))


def _fingers(bindings,main,w,pose):
    result={}
    for s,b,attr,values in bindings:
        amount=1. if s==main else w
        if not amount:continue
        target=values[gesture185.obs.STATES.index(pose if s==main else 'GRIP')]
        old=getattr(b,attr)
        if attr=='rotation_quaternion':
            value=old.slerp(Quaternion(target),amount)
        else:
            value=Vector(old).lerp(Vector(target),amount)
        result[b.name,attr]=value
    return result


def _runs(rig,side,rows,cuts,model):
    arp,chains,head,chest,h=model
    other='r' if side=='l' else 'l'
    fingers=[(b[0],b[3],b[4],gesture185._pose(rig,b))
             for b in gesture185._bindings(rig,'lr',True)]
    groups={'双臂':[],'手势':[],'注视':[]}
    paths={}
    for t,row in rows:
        w=_amount(row['weight'])
        arms={};look={}
        roll=(row['rotation'],row['kind']) if 'kind' in row else None
        _arm(arms,rig,arp,side,chains[side],row['main'],row.get('axis'),1.,True,roll)
        _arm(arms,rig,arp,other,chains[other],row.get('off'),row.get('axis'),w,False,roll)
        _look(look,rig,arp,head,h,row)
        hands=_fingers(fingers,side,w,row.get('pose','TRIGGER'))
        for runs,values in zip(groups.values(),(arms,hands,look)):
            if not values:continue
            data={}
            for key,value in values.items():
                if key not in paths:paths[key]=layers176._path(rig,key)
                if not all(map(math.isfinite,value)):raise ValueError('手部目标坐标无效')
                data[paths[key]]=tuple(value)
            if not runs or runs[-1][-1][0]!=t-1 or t in cuts or runs[-1][-1][1].keys()!=data.keys():
                runs.append([])
            runs[-1].append((t,data))
    return groups,paths


def _push(ad,tracks):
    a=ad.action
    if not a:return {}
    slot=ad.action_slot
    lo,hi=a.frame_range
    if (not slot or ad.action_blend_type!='REPLACE' or ad.action_influence!=1.
            or abs(lo-round(lo))>.0001 or hi<=lo):
        raise ValueError('主动作须为整数帧起点、正常替换混合且有有效槽')
    tr=ad.nla_tracks.new(prev=ad.nla_tracks[-1]) if ad.nla_tracks else ad.nla_tracks.new()
    tracks.append(tr)
    tr.name=_PREFIX+'原动作'
    st=tr.strips.new(tr.name,round(lo),a)
    st.action_slot=slot
    st.extrapolation=ad.action_extrapolation
    st.blend_type='REPLACE'
    state=dict(action=a,slot=slot.identifier)
    ad.action=None
    return state


def _remove(rig,tracks,state,static):
    ad=rig.animation_data
    for tr in reversed(tracks):ad.nla_tracks.remove(tr)
    if state:layers176._assign(ad,state['action'],state['slot'])
    for path,value in static.items():rig.path_resolve(path)[:]=value
    rig.update_tag()


def restore(sc,rig):
    if _KEY not in rig:return False
    saved=rig[_KEY].to_dict()
    ad=rig.animation_data
    if not ad or ad.action or ad.use_tweak_mode:raise ValueError('主动作已改变或正在微调，保留当前编辑')
    tracks=[]
    for name,clips in saved['tracks'].items():
        tr=ad.nla_tracks.get(name)
        if not tr or len(tr.strips)!=len(clips) or any(
                st.action!=clips[str(i)] for i,st in enumerate(tr.strips)):
            raise ValueError('双臂轨道已变更，保留当前编辑')
        tracks.append(tr)
    owned=[st.action for tr in tracks for st in tr.strips if st.action.get('arms186_owned')]
    _remove(rig,tracks,saved['state'],json.loads(saved['static']))
    del rig[_KEY]
    layers176._discard(owned)
    sc.frame_set(sc.frame_current,subframe=sc.frame_subframe)
    return True


def apply(sc,rig,side,rows,cuts):
    if side not in ('l','r') or not rows:raise ValueError('请选择主手并指定有效区间')
    if _KEY in rig:raise ValueError('请先还原双臂修正')
    ad=rig.animation_data_create()
    if rig.library or ad.use_tweak_mode or not ad.use_nla or any(t.is_solo for t in ad.nla_tracks):
        raise ValueError('请使用本地角色并退出 NLA 独奏或微调')
    at=sc.frame_current,sc.frame_subframe
    model=_model(rig)
    def frames():
        for t in sorted(rows):
            sc.frame_set(t)
            row=rows[t]
            for key in ('main','off','axis','look'):
                v=row.get(key)
                if v is not None and (len(v)!=3 or not all(map(math.isfinite,v))):
                    raise ValueError('手部或注视目标必须是有效的三维坐标')
            yield t,row
    tracks=[];state={};static={}
    tx={'fresh':[]}
    try:
        boundaries=set(cuts)
        boundaries.update(m.frame for m in sc.timeline_markers if m.camera)
        boundaries.update(rig.get('cuts180',()))
        groups,paths=_runs(rig,side,frames(),boundaries,model)
        if set(paths.values()).intersection(fc.data_path for fc in ad.drivers):
            raise ValueError('手臂或头部控制通道有驱动，保留原动作')
        sc.frame_set(at[0],subframe=at[1])
        state=_push(ad,tracks)
        bindings=[(None,None,None,rig.pose.bones[name],attr,path) for (name,attr),path in paths.items()]
        static=gesture185._snap_defaults(rig,bindings)
        count=len(tracks)
        gesture185._static(rig,static,tracks)
        if len(tracks)>count:
            tracks[-1].name=_PREFIX+'静置保护'
            hold=tracks[-1].strips[0].action
            hold['arms186_owned']=True
            tx['fresh'].append(hold)
        for name,runs in groups.items():
            if not runs:continue
            tr=ad.nla_tracks.new(prev=ad.nla_tracks[-1]) if ad.nla_tracks else ad.nla_tracks.new()
            tracks.append(tr)
            tr.name=_PREFIX+name
            for run in runs:
                a=layers176._clip(tx,rig,run)
                a.name=tr.name
                a['arms186_owned']=True
                t=run[0][0]
                st=tr.strips.new(a.name,t,a)
                st.action_slot=a.slots[0]
                st.blend_type='REPLACE'
                st.extrapolation='NOTHING'
                if len(run)==1:st.frame_end=t+.01
        rig[_KEY]=dict(state=state,static=json.dumps(static),
                       tracks={tr.name:{str(i):st.action for i,st in enumerate(tr.strips)} for tr in tracks})
        rig.update_tag()
        report=dict(frames=len(rows),tracks=[tr.name for tr in tracks],max_main=0.,max_off=0.)
        for t,row in frames():
            for name,s in (('main',side),('off','r' if side=='l' else 'l')):
                if name=='off' and row['weight']<.999:continue
                err=(_palm(rig,model[0],s,model[1][s][2])-row[name]).length/model[-1]
                report['max_'+name]=max(report['max_'+name],err)
        return report
    except Exception:
        _remove(rig,tracks,state,static)
        if _KEY in rig:del rig[_KEY]
        layers176._discard(tx['fresh'])
        raise
    finally:
        sc.frame_set(at[0],subframe=at[1])
