"""One local edit track per object, with bounded, scene-persistent undo.

Input rows are local RNA values at integer scene frames. Keep template actions
immutable. On an NLA take, only replace intersecting managed strips. Unrelated
animation, drivers, track order and switch channels belong to the animator.
"""
import json
import math
import bpy

TRACK = 'MS · 局部精修层'
_STATE = 'ms176_layer'
_HISTORY = 'ms176_undo'
_OWN = 'ms176_generated'
_CHANNELS = {'location':3, 'rotation_quaternion':4, 'rotation_euler':3}


def begin(scene):
    if scene.is_nla_tweakmode:
        raise ValueError('请退出 NLA 微调模式')
    return {'scene':scene, 'items':{}, 'fresh':[]}


def _bag(act, slot):
    return next((bag for layer in act.layers for strip in layer.strips
                 for bag in strip.channelbags if bag.slot_handle==slot.handle), None)


def _track(ad):
    return next((t for t in ad.nla_tracks if t.name==TRACK), None)


def _describe(ad):
    tr=_track(ad)
    if not tr:
        return {}
    if tr.mute or tr.lock or tr!=ad.nla_tracks[-1]:
        raise ValueError('请将局部精修层移至顶层并解除静音和锁定')
    desc={}
    for st in tr.strips:
        a=st.action
        if (not a or not a.get(_OWN) or st.mute or st.blend_type!='REPLACE' or
            st.extrapolation!='NOTHING' or st.use_animated_time or st.use_animated_influence or
            abs(st.frame_start-a['lo176'])>.001 or abs(st.frame_end-a['hi176'])>.02):
            raise ValueError('检测到手动调整的精修轨道，请先还原或重命名轨道')
        desc[str(a['lo176'])]=a
    return desc


def _snapshot(obj):
    ad=obj.animation_data
    a=ad.action if ad else None
    if (obj.library or (ad and (ad.use_tweak_mode or
        any(t.is_solo for t in ad.nla_tracks))) or
        (a and (a.library or not ad.action_slot or ad.action_influence!=1 or
        ad.action_blend_type!='REPLACE'))):
        raise ValueError('请使用本地动作，退出独奏和 NLA 微调')
    state=dict(obj=obj,healed177=obj.get('healed177','[]'))
    if _STATE in obj:
        state['state']=obj[_STATE].to_dict()
    if a:
        state.update(action=a,slot=ad.action_slot.identifier)
    else:
        if ad and not ad.use_nla:
            raise ValueError('请先启用 NLA')
        state['strips']=_describe(ad) if ad else {}
        if _base(ad):state['baseclip']=_base(ad)
    return state


def _assign(ad,action,ident):
    ad.action=action
    ad.action_slot=next(s for s in action.slots if s.identifier==ident)


def _strips(ad,clips):
    tr=_track(ad)
    if tr:
        # Blender retains the last evaluated values when the final curve for
        # an RNA channel disappears. Seed unkeyed paths before re-evaluation,
        # including a driver-only weapon empty with a neutral local matrix.
        released={fc.data_path for st in tr.strips for fc in _bag(st.action,st.action_slot).fcurves}
        for a in clips.values():
            if not released:break
            for fc in _bag(a,a.slots[0]).fcurves:released.discard(fc.data_path)
        if released:
            static=_static(_base(ad))
            for path in released:
                prop=ad.id_data.path_resolve(path)
                prop[:]=static.get(path, (1.,0.,0.,0.) if len(prop)==4 else (0.,0.,0.))
    if not clips:
        if tr:ad.nla_tracks.remove(tr)
        return
    if not tr:
        tr=ad.nla_tracks.new(prev=ad.nla_tracks[-1]) if ad.nla_tracks else ad.nla_tracks.new()
        tr.name=TRACK
    for strip in list(tr.strips):
        if clips.get(str(strip.action['lo176']))!=strip.action:
            tr.strips.remove(strip)
    kept={s.action for s in tr.strips}
    for key in sorted(clips,key=int):
        a=clips[key]
        if a in kept:continue
        st=tr.strips.new(a.name,int(key),a)
        st.action_slot=a.slots[0]
        st.extrapolation='NOTHING'
        st.blend_type='REPLACE'
        if a['lo176']==a['hi176']:st.frame_end=st.frame_start+.01
        if abs(st.frame_start-int(key))>.001:raise ValueError('精修片段位置冲突')


def _restore(item):
    obj=item['obj']
    if 'healed177' in item:obj['healed177']=item['healed177']
    ad=obj.animation_data_create()
    if 'action' in item:
        _assign(ad,item['action'],item['slot'])
        if 'restore_static' in item:_values(obj,json.loads(item['restore_static']))
    else:
        if item.get('baseclip')!=_base(ad):
            _strips(ad,{})
            _set_base(obj,ad,item.get('baseclip'))
        _strips(ad,item['strips'])
    if 'state' in item:obj[_STATE]=item['state']
    elif _STATE in obj:del obj[_STATE]
    obj.update_tag()


def _path(obj,key):
    name,attr=key
    if attr not in _CHANNELS:raise ValueError('不支持的快修通道')
    return obj.pose.bones[name].path_from_id(attr) if name else attr


def _new(tx,obj,old=None):
    action=old.copy() if old else bpy.data.actions.new(TRACK)
    tx['fresh'].append(action)
    action.use_fake_user=False
    action[_OWN]=True
    if old:
        action.name=TRACK+' · '+obj.name
    else:
        sl=action.slots.new('OBJECT',obj.name)
        action.layers.new('Local').strips.new(type='KEYFRAME').channelbags.new(sl)
    return action


_BASE = 'MS · 静置保护'


def _base(ad):
    tr=next((t for t in ad.nla_tracks if t.name==_BASE),None) if ad else None
    if not tr:return None
    if len(tr.strips)!=1 or not tr.strips[0].action or not tr.strips[0].action.get('static176') or tr.mute or tr.lock:
        raise ValueError('静置保护轨道发生变化，请检查轨道')
    return tr.strips[0].action


def _static(clip):
    return json.loads(clip['static176']) if clip else {}


def _values(obj,values):
    for path,value in values.items():
        obj.path_resolve(path)[:]=value


def _set_base(obj,ad,clip):
    existing=_base(ad)
    if existing==clip:return
    tr=next((t for t in ad.nla_tracks if t.name==_BASE),None)
    if tr:
        old_values=_static(existing)
        ad.nla_tracks.remove(tr)
        _values(obj,old_values)
    if not clip:return
    tracks=[t for t in ad.nla_tracks if t.name!=TRACK]
    tr=ad.nla_tracks.new(prev=tracks[-1]) if tracks else ad.nla_tracks.new()
    tr.name=_BASE
    st=tr.strips.new(_BASE,1,clip)
    st.action_slot=clip.slots[0]
    st.extrapolation='HOLD'
    st.blend_type='REPLACE'


def _protect(tx,obj,ad,paths):
    # NOTHING still resets unkeyed non-default transform channels in Blender.
    # Explicitly retain those exceptional rest values below the local edits.
    nondefault={}
    for path in paths:
        value=tuple(obj.path_resolve(path))
        default=(1.,0.,0.,0.) if len(value)==4 else (0.,0.,0.)
        if value!=default:nondefault[path]=value
    if not nondefault:return
    for tr in ad.nla_tracks:
        if tr.mute:continue
        for st in tr.strips:
            if st.mute or not st.action or not st.action_slot:continue
            bag=_bag(st.action,st.action_slot)
            if bag:
                for fc in bag.fcurves:
                    if not fc.mute:nondefault.pop(fc.data_path,None)
        if not nondefault:return
    for fc in ad.drivers:
        if not fc.mute:nondefault.pop(fc.data_path,None)
    if not nondefault:return
    constants=_static(_base(ad))
    constants.update(nondefault)
    clip=_clip(tx,obj,[(1,constants),(2,constants)])
    clip.name=_BASE
    clip['static176']=json.dumps(constants)
    # Remove the managed track transiently when inserting a first base under it.
    tracks=_describe(ad)
    if tracks:_strips(ad,{})
    _set_base(obj,ad,clip)
    if tracks:_strips(ad,tracks)


def _patch(fc,lo,hi,samples,static,bounds=None):
    pts=fc.keyframe_points
    off=lo-int(pts[0].co.x) if pts else -1
    dense=(off>=0 and off+len(samples)<=len(pts)
           and all(pts[off+j].co.x==lo+j and pts[off+j].interpolation in {'LINEAR','CONSTANT'}
                   for j in range(len(samples)))
           and (off==0 or (pts[off-1].co.x==lo-1 and pts[off-1].interpolation in {'LINEAR','CONSTANT'}))
           and (off+len(samples)==len(pts) or pts[off+len(samples)].co.x==hi+1))
    if dense:
        for j,v in enumerate(samples):pts[off+j].co.y=v
    elif not pts:
        for j,v in enumerate([static]+samples+[static]):
            if bounds is None or bounds[0]<=lo-1+j<=bounds[1]:
                pts.insert(lo-1+j,v,options={'FAST'}).interpolation='LINEAR'
    else:
        # Adding a key to an AUTO Bezier curve changes neighboring handles,
        # sometimes even beyond the next two keys. Freeze the original handles
        # and preserve integer samples just on the two intersected segments.
        if fc.extrapolation!='CONSTANT':raise ValueError('请将稀疏曲线切换为常值外推')
        xs=[pt.co.x for pt in pts]
        left=max((math.ceil(x) for x in xs if x<lo),default=lo-1)
        right=min((math.floor(x) for x in xs if x>hi),default=hi+1)
        if bounds is not None:left,right=max(math.ceil(bounds[0]),left),min(math.floor(bounds[1]),right)
        if right-left>120000:raise ValueError('稀疏曲线间隔过长，请先烘焙')
        guards=[(f,fc.evaluate(f)) for frames in (range(left,lo),range(hi+1,right+1)) for f in frames]
        handles=[(pt.handle_left[:],pt.handle_right[:]) for pt in pts]
        for pt,(a,b) in zip(pts,handles):
            pt.handle_left_type=pt.handle_right_type='FREE'
            pt.handle_left=a;pt.handle_right=b
        for f,v in guards:
            if f not in xs:pts.insert(f,v,options={'FAST'}).interpolation='LINEAR'
        for j,v in enumerate(samples):pts.insert(lo+j,v,options={'FAST'}).interpolation='LINEAR'
    fc.update()


def _active(tx,item,rows):
    obj=item['obj'];old=item['action'];ad=obj.animation_data
    action=_new(tx,obj,old)
    slot=next(s for s in action.slots if s.identifier==item['slot'])
    bag=_bag(action,slot)
    if not bag:raise ValueError('无法编辑空动作槽')
    lo,hi=rows[0][0],rows[-1][0]
    curves={(fc.data_path,fc.array_index):fc for fc in bag.fcurves}
    released={}
    for path in rows[0][1]:
        static=tuple(obj.path_resolve(path))
        if not any((path,i) in curves for i in range(len(static))):
            released[path]=static
        for i in range(len(static)):
            key=(path,i)
            fc=curves.get(key)
            if fc and (fc.mute or fc.lock or fc.modifiers):
                raise ValueError('目标曲线被锁定、静音或带有修改器')
            if not fc:fc=bag.fcurves.new(path,index=i)
            pts=fc.keyframe_points
            _patch(fc,lo,hi,[v[path][i] for _,v in rows],static[i])
    state=item.get('state',{})
    if state.get('live')!=old:
        state=dict(base=old,changes='[]')
    defaults=json.loads(state.get('defaults','{}'))
    defaults.update(released)
    if released:item['restore_static']=json.dumps(released)
    edits=json.loads(state['changes'])
    edits.append([lo,hi,list(rows[0][1])])
    obj[_STATE]=dict(base=state['base'],live=action,changes=json.dumps(edits),defaults=json.dumps(defaults))
    _assign(ad,action,item['slot'])


def _clip(tx,obj,rows):
    a=_new(tx,obj)
    lo,hi=rows[0][0],rows[-1][0]
    a['lo176']=lo;a['hi176']=hi
    bag=a.layers[0].strips[0].channelbags[0]
    if lo==hi:rows=rows+[(hi+1,rows[0][1])]
    for path,v in rows[0][1].items():
        if path.endswith('rotation_quaternion'):
            prev=v
            for _,values in rows:
                q=values[path]
                if sum(a*b for a,b in zip(prev,q))<0:
                    values[path]=q=tuple(-x for x in q)
                prev=q
        for i in range(len(v)):
            fc=bag.fcurves.new(path,index=i)
            pts=fc.keyframe_points
            pts.add(len(rows))
            pts.foreach_set('co',[x for t,values in rows for x in (t-lo+1,values[path][i])])
            for pt in pts:pt.interpolation='LINEAR'
            fc.update()
    return a


def _read(a,t,data):
    for fc in a.layers[0].strips[0].channelbags[0].fcurves:
        arr=data.setdefault(fc.data_path,[])
        arr.append(fc.evaluate(t-a['lo176']+1))


def _nla(tx,item,rows):
    obj=item['obj'];scene=tx['scene']
    clips=item['strips'].copy()
    lo,hi=rows[0][0],rows[-1][0]
    values=dict(rows)
    names=set(rows[0][1])
    for key,a in list(clips.items()):
        x,y=a['lo176'],a['hi176']
        if x>hi or y<lo:continue
        clips.pop(key)
        lo=min(lo,x);hi=max(hi,y)
        for f in range(x,y+1):
            data={}
            _read(a,f,data)
            names.update(data)
            data.update(values.get(f,{}))
            values[f]=data
    # An overlap between e.g. an ankle fix and an earlier arm fix must
    # preserve the evaluated lower stack for channels outside each patch.
    current=(scene.frame_current,scene.frame_subframe)
    changed=False
    try:
        for f,data in values.items():
            missing=names-data.keys()
            if missing:
                scene.frame_set(f);changed=True
                for path in missing:data[path]=tuple(obj.path_resolve(path))
    finally:
        if changed:scene.frame_set(current[0],subframe=current[1])
    clips[str(lo)]=_clip(tx,obj,sorted(values.items()))
    ad=obj.animation_data_create()
    _protect(tx,obj,ad,names)
    _strips(ad,clips)


def write(tx,obj,rows):
    if not rows:raise ValueError('无可编辑帧')
    if any(rec['obj']==obj for rec in tx['items'].values()):raise ValueError('重复快修对象')
    paths={k:_path(obj,k) for k in rows[0][1]}
    if not paths:raise ValueError('无可编辑通道')
    clean=[]
    for j,(frame,values) in enumerate(rows):
        if frame!=rows[0][0]+j or values.keys()!=paths.keys():raise ValueError('不连续的快修采样')
        data={paths[k]:tuple(v) for k,v in values.items()}
        if any(len(data[path])!=_CHANNELS[k[1]] or not all(map(math.isfinite,data[path])) for k,path in paths.items()):
            raise ValueError('无效快修样本')
        clean.append((int(frame),data))
    item=_snapshot(obj)
    tx['items'][str(len(tx['items']))]=item
    if 'action' in item:_active(tx,item,clean)
    else:_nla(tx,item,clean)
    obj.update_tag()


def write_sparse(tx,obj,rows):
    """Batch sparse grip edits, one immutable source snapshot per actor.
    Never key a missing hand or bridge a cut with an interpolated edit.
    """
    if not rows:return
    if any(rec['obj']==obj for rec in tx['items'].values()):raise ValueError('重复快修角色')
    item=_snapshot(obj)
    tx['items'][str(len(tx['items']))]=item
    paths={}
    runs=[]
    for t,values in sorted(rows.items()):
        if not values:continue
        data={}
        for k,v in values.items():
            if k not in paths:paths[k]=_path(obj,k)
            if len(v)!=_CHANNELS[k[1]] or not all(map(math.isfinite,v)):raise ValueError('握持数值异常')
            data[paths[k]]=tuple(v)
        if not runs or runs[-1][-1][0]!=t-1 or runs[-1][-1][1].keys()!=data.keys():runs.append([])
        runs[-1].append((t,data))
    if not runs:raise ValueError('没有有效握持样本')
    ad=obj.animation_data
    if 'action' not in item:
        clips=item['strips'].copy()
        for run in runs:
            x,y=run[0][0],run[-1][0]
            if any(a['lo176']<=y and a['hi176']>=x for a in clips.values()):
                raise ValueError('本段已有快修，保留人工结果')
            clips[str(x)]=_clip(tx,obj,run)
        _protect(tx,obj,ad,set(paths.values()))
        _strips(ad,clips)
    else:
        old=item['action']
        if item.get('state',{}).get('live')==old:raise ValueError('请保留已有快修')
        action=_new(tx,obj,old)
        slot=next(s for s in action.slots if s.identifier==item['slot'])
        curves={(fc.data_path,fc.array_index):fc for fc in _bag(action,slot).fcurves}
        defaults={}
        for path in paths.values():
            static=tuple(obj.path_resolve(path))
            spans=[run for run in runs if path in run[0][1]]
            if not all((path,i) in curves for i in range(len(static))):defaults[path]=static
            for i,value in enumerate(static):
                fc=curves.get((path,i))
                if fc:
                    if fc.lock or fc.mute or fc.modifiers:raise ValueError('握持通道被保护')
                    for run in spans:_patch(fc,run[0][0],run[-1][0],[v[path][i] for _,v in run],value,old.frame_range)
                else:
                    fc=_bag(action,slot).fcurves.new(path,index=i)
                    samples={}
                    for run in spans:
                        samples.setdefault(run[0][0]-1,value)
                        samples[run[-1][0]+1]=value
                        samples.update((f,v[path][i]) for f,v in run)
                    lo,hi=old.frame_range
                    samples={t:v for t,v in samples.items() if lo<=t<=hi}
                    pts=fc.keyframe_points
                    pts.add(len(samples))
                    pts.foreach_set('co',[v for pair in sorted(samples.items()) for v in pair])
                    for pt in pts:pt.interpolation='LINEAR'
                    fc.update()
        item['restore_static']=json.dumps(defaults)
        edits=[[r[0][0],r[-1][0],list(r[0][1])] for r in runs]
        obj[_STATE]=dict(base=old,live=action,changes=json.dumps(edits),defaults=item['restore_static'])
        _assign(ad,action,item['slot'])
    obj.update_tag()


def _discard(actions):
    for action in set(actions):
        if action and not action.users and action.get(_OWN):bpy.data.actions.remove(action)


def _actions(item):
    if 'action' in item:yield item['action']
    if 'baseclip' in item:yield item['baseclip']
    yield from item.get('strips',{}).values()


def rollback(tx):
    for item in reversed(list(tx['items'].values())):_restore(item)
    _discard(tx['fresh'])
    tx['items'].clear();tx['fresh'].clear()


def commit(tx):
    scene=tx['scene']
    if not tx['items']:return 0
    entries=scene[_HISTORY].to_dict() if _HISTORY in scene else {}
    for item in tx['items'].values():
        ad=item['obj'].animation_data
        if ad.action:item['after']=ad.action
        else:item['after_strips']=_describe(ad)
    dropped=entries.pop('4',{})
    history={str(int(i)+1):v for i,v in entries.items()}
    history['0']=tx['items']
    scene[_HISTORY]=history
    _discard(a for it in dropped.values() for a in _actions(it))
    return len(tx['items'])


def undo(scene):
    if _HISTORY not in scene:return 0
    history=scene[_HISTORY].to_dict()
    if '0' not in history:return 0
    top=history.pop('0')
    current=[]
    for item in top.values():
        obj=item['obj']
        if not obj or obj.name not in scene.objects:raise ValueError('快修对象已被删除')
        now=_snapshot(obj)
        if now.get('action')!=item.get('after') or now.get('strips')!=item.get('after_strips'):
            raise ValueError('角色动作或轨道已变更，无法安全撤回')
        current.append(now)
    for item in top.values():_restore(item)
    scene[_HISTORY]={str(int(i)-1):v for i,v in history.items()}
    _discard(a for it in current for a in _actions(it))
    return len(top)


def _trim_active(tx,item,left,right):
    obj=item['obj'];state=item['state'];ad=obj.animation_data
    keep=[];affected={}
    for x,y,names in json.loads(state['changes']):
        if x>right or y<left:
            keep.append([x,y,names]);continue
        if x<left:keep.append([x,left-1,names])
        if y>right:keep.append([right+1,y,names])
        for path in names:affected.setdefault(path,set()).update(range(max(x,left),min(y,right)+1))
    if not affected:return False
    base=state['base']
    defaults=json.loads(state.get('defaults','{}'))
    if not keep:
        _assign(ad,base,item['slot'])
        _values(obj,defaults)
        del obj[_STATE]
        return True
    a=_new(tx,obj,item['action'])
    def curves(clip):
        slot=next(s for s in clip.slots if s.identifier==item['slot'])
        return {(fc.data_path,fc.array_index):fc for fc in _bag(clip,slot).fcurves}
    orig=curves(base)
    for (path,i),fc in curves(a).items():
        if path not in affected:continue
        src=orig.get((path,i))
        for pt in fc.keyframe_points:
            f=pt.co.x
            if f in affected[path]:
                pt.co.y=src.evaluate(f) if src else defaults.get(path,(1.,0.,0.,0.) if path.endswith('rotation_quaternion') else (0.,0.,0.))[i]
        fc.update()
    _assign(ad,a,item['slot'])
    obj[_STATE]=dict(base=base,live=a,changes=json.dumps(keep),defaults=json.dumps(defaults))
    return True


def clear(scene,left,right):
    tx=begin(scene)
    try:
        for obj in scene.objects:
            ad=obj.animation_data
            if not ad:continue
            if ad.action:
                if _STATE not in obj or obj[_STATE].get('live')!=ad.action:continue
                item=_snapshot(obj)
                if not _trim_active(tx,item,left,right):continue
            else:
                if not _track(ad):continue
                item=_snapshot(obj)
                clips=item['strips'].copy()
                changed=False
                for key,a in list(clips.items()):
                    x,y=a['lo176'],a['hi176']
                    if x>right or y<left:continue
                    changed=True
                    clips.pop(key)
                    for start,end in ((x,left-1),(right+1,y)):
                        if start>end:continue
                        rows=[]
                        for t in range(start,end+1):
                            data={}
                            _read(a,t,data)
                            rows.append((t,data))
                        clips[str(start)]=_clip(tx,obj,rows)
                if not changed:continue
                _strips(ad,clips)
                if not clips:_set_base(obj,ad,None)
            tx['items'][str(len(tx['items']))]=item
            if 'healed177' in obj:
                obj['healed177']=json.dumps([f for f in json.loads(obj['healed177']) if not left<=f<=right])
            obj.update_tag()
        return commit(tx)
    except Exception:
        rollback(tx)
        raise
