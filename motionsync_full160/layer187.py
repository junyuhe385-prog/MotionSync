"""Reversible object-level NLA, shot guards and localized offsets."""
import bpy,math,json
from mathutils import Quaternion,Vector
import numpy as np
KEY='ms_rigid180_backup'


def layers(ob):
    data=ob[KEY]
    tracks=ob.animation_data.nla_tracks
    tr=tracks.get(data['track'])
    if not tr or len(tr.strips)!=1 or tr.strips[0].action!=data['take']:
        raise ValueError('刚体轨道已被编辑，请检查轨道与动作')
    return data,tr,tr.strips[0]


def insert(ad,act,slot,name,ext):
    tracks=ad.nla_tracks
    tr=tracks.new(prev=tracks[-1]) if len(tracks) else tracks.new()
    try:
        tr.name=name
        start=act.frame_range[0]
        st=tr.strips.new(name,math.floor(start),act)
        st.action_slot=slot
        st.extrapolation=ext
        if start%1:st.frame_start=start
        return tr
    except Exception:
        tracks.remove(tr)
        raise


def channels(action,slot):
    if action and slot:
        for layer in action.layers:
            for strip in layer.strips:
                bag=strip.channelbag(slot)
                if bag:
                    for fc in bag.fcurves:
                        if not fc.mute:yield fc.data_path,fc.array_index


def static_base(ob,ad,state,act,slot):
    # NLA uses RNA defaults outside a strip, even when the strip is muted.
    # Only fill unanimated components. Never mask the artist's other tracks.
    needed=set(channels(act,slot))
    def subtract(strips):
        for st in strips:
            if st.mute:continue
            if st.type=='META':subtract(st.strips)
            elif st.type=='CLIP':needed.difference_update(channels(st.action,st.action_slot))
    for track in ad.nla_tracks:
        if not track.mute:subtract(track.strips)
    if not needed:return None
    base=bpy.data.actions.new('MS187 | 静置变换')
    try:
        sl=base.slots.new(id_type='OBJECT',name=ob.name)
        bag=base.layers.new('Static').strips.new(type='KEYFRAME').channelbag(sl,ensure=True)
        for path,i in sorted(needed):
            fc=bag.fcurves.new(data_path=path,index=i)
            for f in (0,1):fc.keyframe_points.insert(f,float(state[path][i]))
        rest=insert(ad,base,sl,'MS187 | 静置基线','HOLD')
        state['rest_track']=rest.name
        state['rest_action']=base
        return rest
    except Exception:
        if not base.users:bpy.data.actions.remove(base)
        raise


def mount(sc,ob,state,act,times,result,cuts):
    ad=ob.animation_data;fresh=[]
    try:
        slot=ad.action_slot
        ad.action=None
        if state.get('old'):
            old=state['old']
            sl=next(x for x in old.slots if x.identifier==state['slot'])
            base=insert(ad,old,sl,'MS187 | 原动作',state['extrap'])
            fresh.append(base);state['base']=base.name
        rest=static_base(ob,ad,state,act,slot)
        if rest:fresh.append(rest)
        tr=insert(ad,act,slot,'MS187_Rigid | '+ob.name,'NOTHING')
        fresh.append(tr)
        spans=[]
        for i in result['lost']:
            f=round(times[i])
            if spans and f<=spans[-1][1]+1:spans[-1][1]=f
            else:spans.append([f,f])
        ob[KEY]=dict(state,take=act,track=tr.name,spans=json.dumps(spans),cuts=json.dumps(cuts))
        sc.frame_set(sc.frame_current,subframe=sc.frame_subframe)
    except Exception:
        for tr in reversed(fresh):ad.nla_tracks.remove(tr)
        if KEY in ob:del ob[KEY]
        raise


def detach(ob):
    data,tr,st=layers(ob)
    ad=ob.animation_data
    if ad.action:raise ValueError('已有新的活动动作，请先保存并移出')
    base=ad.nla_tracks.get(data.get('base',''))
    if data.get('base') and (not base or len(base.strips)!=1 or base.strips[0].action!=data['old']):
        raise ValueError('原动作轨已改变')
    rest=ad.nla_tracks.get(data.get('rest_track',''))
    if data.get('rest_track') and (not rest or len(rest.strips)!=1 or rest.strips[0].action!=data['rest_action']):
        raise ValueError('静置基线已改变')
    ad.nla_tracks.remove(tr)
    if rest:ad.nla_tracks.remove(rest)
    if base:ad.nla_tracks.remove(base)
    ad.use_nla=data['use_nla']


def edit(sc,ob,cmd):
    state,tr,st=layers(ob)
    if cmd=='MUTE':
        tr.mute=not tr.mute
        sc.frame_set(sc.frame_current)
        return
    if cmd in ('NEXT','PREV'):
        fs=[a for a,b in json.loads(state['spans'])]
        if not fs:raise ValueError('没有待复核区间')
        if cmd=='NEXT':f=next((i for i in fs if i>sc.frame_current),fs[0])
        else:f=next((i for i in reversed(fs) if i<sc.frame_current),fs[-1])
        sc.frame_set(f);return
    if cmd=='UNDO':
        if not state.get('previous'):raise ValueError('无可撤回修改')
        new=state['previous'];del state['previous']
    else:
        src=st.action
        cuts=json.loads(state['cuts'])
        new=src.copy()
        try:
            if cmd=='THIN':
                from . import curves180
                height=sc.rigid180_height
                curves180.simplify(new,new.slots[0],cuts,height,sc.rigid180_angle,sc.rigid180_pos,3)
            else:
                f=sc.frame_current
                if not st.frame_start<=f<=st.frame_end:raise ValueError('当前帧在轨道外')
                curves=new.layers[0].strips[0].channelbags[0].fcurves
                n=sc.rigid180_radius
                for name in ['location',{'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(ob.rotation_mode,'rotation_euler')]:
                    group=sorted((fc for fc in curves if fc.data_path==name),key=lambda fc:fc.array_index)
                    keys={i for i in range(f-n,f+n+1) if st.frame_start<=i<=st.frame_end and not any(min(f,i)<k<=max(f,i) for k in cuts)}
                    import mathutils as mu
                    for i,vals in [(i,[fc.evaluate(i) for fc in group]) for i in sorted(keys)]:
                        t=.5+.5*math.cos(math.pi*(i-f)/n)
                        if name=='location':
                            depth=sc.camera.matrix_world.to_quaternion()@Vector((0,0,-1)) if sc.camera else Vector((0,1,0))
                            if ob.parent:depth=(ob.parent.matrix_world@ob.matrix_parent_inverse).inverted_safe().to_3x3()@depth
                            vec=Vector(vals)+t*(Vector(sc.rigid180_move)+depth*sc.rigid180_push)
                        else:
                            q=Quaternion(vals) if name=='rotation_quaternion' else Quaternion(vals[1:],vals[0]) if name=='rotation_axis_angle' else mu.Euler(vals,ob.rotation_mode).to_quaternion()
                            q=q@mu.Euler([x*t for x in sc.rigid180_turn]).to_quaternion()
                            vec=q if name=='rotation_quaternion' else [q.angle,*q.axis] if name=='rotation_axis_angle' else q.to_euler(ob.rotation_mode,mu.Euler(vals,ob.rotation_mode))
                        for fc,y in zip(group,vec):fc.keyframe_points.insert(i,y).interpolation='CONSTANT' if i+1 in cuts else 'LINEAR'
            state['previous']=src
        except Exception:
            bpy.data.actions.remove(new);raise
    st.action=new;st.action_slot=new.slots[0];state['take']=new
    sc.frame_set(sc.frame_current)
