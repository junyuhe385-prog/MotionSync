"""Lightweight post-import review. Scene frame numbers are one-based.
No video decoding, inference or scene resimulation. Source evidence is immutable.
"""
import json
import math
import time
from collections import Counter
from . import aim175, grip176, layers176, hands177

UNKNOWN='UNCERTAIN'
TWO='TWO_HAND'
LABEL={UNKNOWN:'证据不足 · 保留原动作',TWO:'双手握杆','ONE_L':'左手单持',
       'ONE_R':'右手单持','SWITCH':'换手 / 收放'}
def weights(state):
    return {'ONE_L':(1.,0.),'ONE_R':(0.,1.),TWO:(1.,1.)}.get(state,(0.,0.))

def spans(data):
    out=[]
    for t in sorted(data):
        if out and out[-1][1]==t-1:out[-1][1]=t
        else:out.append([t,t])
    return out

def strong_far(row,side):
    return row.get('s'+side,0.)>1.5 and (row.get(side) or 0.)>.16

def _cosine(step):
    return .5-.5*math.cos(math.pi*step/4)


def _feather(records):
    # Stay inside verified holds. Do not extrapolate IK into missing or
    # open-palm observations. One-frame contacts keep positional support.
    for t,d in records.items():
        if d['state']!=TWO:
            continue
        step=4
        for direction in (-1,1):
            for j in range(1,4):
                f=t+j*direction
                if f not in records or records[max(f,f-direction)]['cut']:
                    break
                state=records[f]['state']
                if state==UNKNOWN:
                    step=min(step,j)
                if state!=TWO:
                    break
        if step<4:
            d['feather']=_cosine(step)
            if 'arm' in d:
                d['arm']=d.get('options',{}).get(step) or d['arm']
            if not d['obs'].get('block') and 'arm' not in d:
                d['w']=(d['feather'],)*2


def transitions(records):
    _feather(records)
    # Five-sample raised cosine around a supported change. A visible free
    # hand is always excluded, even in a transition. Never span an occlusion.
    occupied=set()
    for f,b in records.items():
        a=records.get(f-1)
        if not a or b['cut'] or a['state']==b['state'] or a.get('owner') or b.get('owner'):continue
        before,after=a['state'],b['state']
        if {before,after}&{UNKNOWN,'SWITCH'}:continue
        # Shift the blend onto the two-hand side if the opposite wrist
        # is already extended on the single-hand side of the transition.
        def valid(start):
            return all(t in records and t not in occupied and not records[t].get('owner') and
                       (t==start or not records[t]['cut']) and
                       records[t]['state']==(before if t<f else after) and
                       not any(strong_far(records[t]['obs'],s) for s in 'lr')
                       for t in range(start,start+5))
        start=next((i for i in (f-2,f-3,f-1,f-4,f,f-5) if valid(i)),None)
        if start is None:continue
        window=range(start,start+5)
        for j,t in enumerate(window):
            cur=records[t]
            v=.5-.5*math.cos(math.pi*(j+1)/6)
            w=tuple(0. if strong_far(cur['obs'],s) else (1-v)*x+v*y
                    for s,x,y in zip('lr',weights(before),weights(after)))
            if 'arm' in cur:cur['review']=True
            cur.update(state='SWITCH',w=w)
            cur.pop('arm',None)
            occupied.add(t)

def frame_info(node,t):
    i=t-node['range175'][0]
    if 'states177' not in node or not 0<=i<len(node['states177']):return None
    state=(UNKNOWN,'ONE_L','ONE_R',TWO,'SWITCH')[int(node['states177'][i])]
    w=weights(state)
    if state in ('SWITCH',TWO):w=json.loads(node.get('mix177','{}')).get(str(t),w)
    return state,w

def _prepare(node,obs,first,last,ratio):
    start,end=node['range175']
    cuts=set(node['cuts175'])
    records={}
    for t in range(start,end+1):
        i=min(last,first+math.floor((t-start)/ratio+1.e-6))-1
        r=obs[i] if 0<=i<len(obs) else {}
        state=r.get('state',UNKNOWN)
        owner=bool(r.get('finger_only'))
        if not r.get('reliable') and not owner:state=UNKNOWN
        if state==TWO and (node['kind175']!='SPEAR' or any(strong_far(r,s) for s in 'lr')):state=UNKNOWN
        records[t]=dict(obs=r,cut=t in cuts,state=state,w=weights(state),source=i+1,
                        owner=owner,review=owner or bool(r.get('near') and state==UNKNOWN))
    return records

def _anchors(records):
    # Check all prospective arm edits. For single grips, inspect the point
    # nearest the centre of each short, constant-identity visual run.
    anchors={}
    chunk=[]
    prev=None
    for t,r in records.items():
        if r['state']==UNKNOWN:prev=None;continue
        if prev!=(r['state'],r['owner']) or r['cut'] or len(chunk)>=10 or r['state']==TWO:
            chunk=[]
            anchors[t]=chunk
        chunk.append(t)
        prev=(r['state'],r['owner'])
    return {v[len(v)//2]:v for v in anchors.values()}

def _check(node,rig,t,run,records):
    d=records[t]
    if not aim175.active(node,t):
        for f in run:records[f].update(state=UNKNOWN,w=(0.,0.))
        return
    if d['owner']:
        # Require a confirmed 3D hold inside this import, including RANGE.
        hold=d['obs']['hold']
        if not any(row['source']==hold and row['state']==TWO for row in records.values()):
            for f in run:records[f].update(state=UNKNOWN,w=(0.,0.))
        return
    if d['state']!=TWO:
        side=d['state'][-1].lower()
        a,b=aim175.endpoints(node)
        palm=grip176.palm(rig,side)
        gap=(palm-a.lerp(b,aim175.along(palm,a,b))).length/node['height175']
        main=aim175.capture(node,rig,1.)[3]
        if gap>.085 or main!=side:
            for f in run:
                row=records[f]
                row.update(state=UNKNOWN,w=(0.,0.),review=not any(strong_far(row['obs'],s) for s in 'lr'))
        return
    source=d.get("temporary",False)
    g=hands177.inspect(node,rig,source=source)
    main=g['primary']
    other='l' if main=='r' else 'r'
    d['gap']=g[other]
    if g[main]>.075 or not g['reach_'+other] or d['obs'].get('primary') not in ('',None,main):
        d.update(state=UNKNOWN,w=(0.,0.),review=True)
    elif g[other]>.03:
        arm,_=hands177.snap(node,rig,1.,main,source=source)
        if arm:
            d['arm']=arm
            d['options']={j:hands177.snap(node,rig,1.,main,twist=_cosine(j),source=source)[0] for j in range(1,4)}
        else:d.update(state=UNKNOWN,w=(0.,0.),review=True)

def _write(tx,node,records):
    transitions(records)
    rig=node['ms175_owner']
    edits={};repaired=[];suspect=[];mix={};codes=[]
    # Read per-axis finger values at the actual sample time. Only the
    # imported action or the new, unscaled REPLACE strip is eligible.
    fingers=set('lr')
    ad=rig.animation_data
    if not rig.get('ms_cd29') and not all(rig.pose.bones.get('c_thumb1_base.'+s) for s in 'lr'):
        fingers.clear()
    controls={s:{rig.pose.bones[n].path_from_id(k):n for n,k in grip176.curl(rig,s)} for s in fingers}
    paths={k:v for hand in controls.values() for k,v in hand.items()}
    protected={fc.data_path for fc in ad.drivers}
    tracks=[tr for tr in ad.nla_tracks if tr.name!=layers176.TRACK]
    clip=ad if ad.action else tracks[-1].strips[-1]
    if clip!=ad and not (clip.action and 'cuts176' in clip.action and clip.scale==1 and
                         clip.frame_start==node['range175'][0]):fingers.clear()
    curves={}
    if fingers and clip.action and clip.action_slot:
        bag=layers176._bag(clip.action,clip.action_slot)
        if bag:
            for fc in bag.fcurves:
                if fc.data_path not in paths:continue
                if fc.mute or fc.modifiers or fc.lock:protected.add(fc.data_path)
                else:curves.setdefault(paths[fc.data_path],[]).append(fc)
    fingers={s for s in fingers if not set(controls[s])&protected}
    def original(bone):
        v=bone.rotation_euler.copy()
        for fc in curves.get(bone.name,()):v[fc.array_index]=fc.evaluate(source_t)
        return v
    for t,d in records.items():
        state=d['state']
        codes.append(str((UNKNOWN,'ONE_L','ONE_R',TWO,'SWITCH').index(state)))
        if state=='SWITCH' or d['w']!=weights(state):mix[t]=d['w']
        if d.get('review'):suspect.append(t)
        if state==UNKNOWN:continue
        vals=d.get('arm',{}).copy()
        if vals:repaired.append(t)
        if fingers:
            source_t=t if clip==ad else t-clip.frame_start+clip.action_frame_start
            vals.update(grip176.curl(rig,{s:v for s,v in zip('lr',d['w']) if s in fingers},original=original))
        if vals:edits[t]=vals
    if edits:
        layers176.write_sparse(tx,rig,edits)
        rig['healed177']=json.dumps(sorted(set(json.loads(rig.get('healed177','[]'))+repaired)))
    node['states177']=''.join(codes)
    node['mix177']=json.dumps(mix)
    node['review177']=json.dumps(spans(suspect))
    node['snap177']=json.dumps(spans(repaired))
    return dict(counts=dict(Counter(d['state'] for d in records.values())),
                feather=spans(t for t,d in records.items() if 'feather' in d),
                finger_only=spans(t for t,d in records.items() if d.get('owner') and d['state']!=UNKNOWN),
                repaired=spans(repaired),review=spans(suspect),edited=len(edits))

def apply(sc,root,handles,folder,opt,ratio,temporary=False):
    start=time.perf_counter()
    from . import vision177,tools175
    tx=layers176.begin(sc)
    stats={};jobs=[];samples={}
    at=sc.frame_current,sc.frame_subframe
    try:
        for node in handles:
            role=node['role175']
            obs=vision177.read(folder,'AB'.index(role),node['kind175'])
            _,first,last=tools175.interval(root,role,opt,ratio)
            records=_prepare(node,obs,first,last,ratio)
            jobs.append((node,records))
            for t,run in _anchors(records).items():
                samples.setdefault(t,[]).append((node,run,records))
        for t,jobs_at in sorted(samples.items()):
            sc.frame_set(t)
            for node,run,records in jobs_at:
                if temporary:records[t]["temporary"]=True
                _check(node,node['ms175_owner'],t,run,records)
        for node,records in jobs:
            stats[node['role175']]=_write(tx,node,records)
        sc.frame_set(at[0],subframe=at[1])
        if not temporary:layers176.commit(tx)
    except Exception as e:
        import traceback
        traceback.print_exc()
        layers176.rollback(tx)
        for node in handles:
            for k in ('states177','mix177','review177','snap177'):
                if k in node:del node[k]
        sc.frame_set(at[0],subframe=at[1])
        root['auto177']=json.dumps({'error':str(e)},ensure_ascii=False)
        return '握持复核未应用 · '+str(e)
    seconds=round(time.perf_counter()-start,4)
    root['auto177']=json.dumps(dict(roles=stats,seconds=seconds,samples=len(samples)))
    print('AUTO177',root['auto177'],flush=True)
    n=sum(b-a+1 for s in stats.values() for a,b in s['repaired'])
    return (f'副手吸合 {n} 帧' if n else '握持复核完成')+f' · {seconds:.2f}s'
