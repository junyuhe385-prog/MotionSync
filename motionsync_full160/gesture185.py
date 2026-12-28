"""Independent hand channels for imported MotionSync takes and reversible overrides."""
import json
import math
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Quaternion, Vector
from . import gesture185_obs as obs, layers176, grip176

AUTO = "MS · 自动手势"
EDIT = "MS · 手势覆写"
BASE = "MS · 原始手指"
NAMES = ('放松','张掌','握拳','食指指向','握柄','扳机预备')
FINGERS = ('index','middle','ring','pinky','thumb')
# Values are local flexion, positive here points into the palm.
ANGLES = np.array([
    [.18,.26,.11], [0.,0.,0.], [1.26,1.48,.87], [1.18,1.39,.79],
    [1.08,.63,.26], [1.08,.63,.26]
],dtype=float)


def _rig(c):
    from .quick176 import rig_of
    r=rig_of(c)
    if r:return r
    ob=c.active_object
    if ob and ob.type=='MESH':ob=ob.find_armature()
    return ob if ob and ob.type=='ARMATURE' else None


def _bindings(rig, sides, generic):
    """Resolve complete finger chains only. No fuzzy guessing or controller creation."""
    ad=rig.animation_data
    protected={fc.data_path for fc in ad.drivers} if ad else set()
    result=[]
    pb=rig.pose.bones
    arp='c_root_master.x' in pb
    if not arp and not generic:return result
    names={b.name.rsplit(':',1)[-1]:b for b in pb}
    for s in sides:
        for finger in FINGERS:
            chain=[]
            for j in range(1,4):
                if arp:
                    bone=pb.get(f'c_{finger}{j}.{s}')
                else:
                    prefix='Left' if s=='l' else 'Right'
                    label='thumb' if finger=='thumb' else 'f_'+finger
                    candidates=(f'{label}.{j:02}.{s.upper()}',f'{finger}_{j:02}_{s}',
                                f'{prefix}Hand{finger.title()}{j}')
                    bone=next((names[k] for k in candidates if k in names),None)
                if not bone:break
                chain.append((bone,j-1))
            if len(chain)<3:continue
            if arp and finger=='thumb' and pb.get('c_thumb1_base.'+s):
                chain.append((pb['c_thumb1_base.'+s],3))
            for bone,j in chain:
                mode=bone.rotation_mode
                attr='rotation_quaternion' if mode=='QUATERNION' else 'rotation_euler'
                path=bone.path_from_id(attr)
                if (mode=='AXIS_ANGLE' or any(bone.lock_rotation) or path in protected
                        or (bone.lock_rotations_4d and bone.lock_rotation_w)):continue
                result.append((s,finger,j,bone,attr,path))
    return result


def _pose(rig,binding):
    s,finger,j,b,attr,path=binding
    arp='c_root_master.x' in rig.pose.bones
    if j==3:
        curled=grip176.curl(rig,s).get((b.name,attr))
        full=Vector(curled) if curled is not None else Vector()
        return np.outer([.1,0.,1.,1.,1.,1.],tuple(full))
    values=ANGLES[:,j].copy()
    if finger=='index':
        values[3]=0.
        values[5]=(.24,.42,.18)[j]
    if finger=='thumb':
        values*=.42
        if arp:
            values[4:]=0.
    # Standard ARP flexes about -X. Generic rigs derive a local bend axis
    # from the index/pinky palm plane (independent of rest-bone roll).
    axis=Vector((-1.,0.,0.))
    if not arp:
        others=_palm_axis(rig,s,b)
        if others is not None:axis=others
    if attr=='rotation_euler' and arp:
        return np.outer(values,tuple(axis))
    q=[Quaternion(axis,float(v)) for v in values]
    if attr=='rotation_euler':q=[v.to_euler(b.rotation_mode) for v in q]
    return np.array([tuple(v) for v in q])


def _palm_axis(rig,s,b):
    roots={f:bone for side,f,j,bone,_,_ in _bindings(rig,s,True) if not j}
    if not all(k in roots for k in ('index','pinky')):return None
    across=roots['index'].bone.head_local-roots['pinky'].bone.head_local
    ref=roots['index'].bone.vector
    normal=across.cross(ref)*(-1 if s=='l' else 1)
    axis=b.bone.vector.cross(normal)
    if axis.length<1e-12:return None
    return b.bone.matrix_local.to_3x3().inverted() @ axis.normalized()


def _clip(rig,bindings,weights,first,cuts,title):
    a=bpy.data.actions.new(title)
    try:
        slot=a.slots.new('OBJECT',rig.name)
        bag=a.layers.new('Fingers').strips.new(type='KEYFRAME').channelbags.new(slot)
        n=len(weights)
        times=np.arange(1,n+1)
        for row in bindings:
            s,_,_,bone,attr,path=row
            v=weights[:,int(s=='r')]@_pose(rig,row)
            if v.shape[1]==4:v/=np.maximum(1e-9,np.linalg.norm(v,axis=1,keepdims=True))
            for i,y in enumerate(v.T):
                fc=bag.fcurves.new(path,index=i)
                pts=fc.keyframe_points
                pts.add(n)
                pts.foreach_set('co',np.column_stack((times,y)).astype('f').ravel())
                for k,pt in enumerate(pts):
                    pt.interpolation='CONSTANT' if k+1 in cuts else 'LINEAR'
                fc.update()
        a['gesture185']=title
        a['start185']=first
        return a
    except Exception:
        bpy.data.actions.remove(a)
        raise


def _strip(ad,action,first,title,tracks,extrap='NOTHING',before_fixes=False):
    stack=ad.nla_tracks
    previous=stack[-1] if stack else None
    if before_fixes and previous and previous.name==layers176.TRACK:
        if len(stack)==1:
            # Blender has no insert-before-first. Rebuild only validated
            # managed strips, retaining their exact action IDs for undo.
            saved=layers176._describe(ad)
            layers176._strips(ad,{})
            try:
                return _strip(ad,action,first,title,tracks,extrap)
            finally:
                layers176._strips(ad,saved)
        previous=stack[-2]
    tr=stack.new(prev=previous) if previous else stack.new()
    tracks.append(tr)
    tr.name=title
    st=tr.strips.new(title,first,action)
    st.action_slot=action.slots[0]
    st.extrapolation=extrap
    st.blend_type='REPLACE'
    st.select=False
    return st


def _separate(rig,paths,tracks):
    """An active action outranks every NLA strip. Route only conflicting
    finger channels to a lower track and retain the unmodified original."""
    ad=rig.animation_data
    if not ad.action:return
    original=ad.action
    slot=ad.action_slot
    if not slot:raise ValueError('当前动作没有有效槽')
    bag=layers176._bag(original,slot)
    if not bag or not any(fc.data_path in paths for fc in bag.fcurves):return
    lo,hi=original.frame_range
    if (abs(lo-round(lo))>.001 or ad.action_influence!=1. or ad.action_blend_type!='REPLACE'
            or len(original.slots)!=1 or len(original.layers)!=1 or hi-lo<1):
        raise ValueError('多槽、特殊混合或子帧动作请先烘焙副本')
    body=original.copy()
    base=original.copy()
    body.use_fake_user=base.use_fake_user=False
    for action,keep in ((body,False),(base,True)):
        curves=layers176._bag(action,action.slots[0]).fcurves
        for fc in list(curves):
            if (fc.data_path in paths)!=keep:curves.remove(fc)
    if not layers176._bag(body,body.slots[0]).fcurves:
        raise ValueError('仅含手指的动作请先推入 NLA')
    base.name=BASE
    body.name=original.name+' · 身体'
    # Preserve coverage even if some channels have keys on a shorter range.
    base.use_frame_range=True
    base.frame_start=int(lo)
    base.frame_end=math.ceil(hi)
    _strip(ad,base,round(lo),BASE,tracks,ad.action_extrapolation,True)
    ad.action=body
    ad.action_slot=body.slots[0]
    return dict(original=original,body=body)


def _sync_active(sc,rig,state,paths):
    """Rebase the freshly committed R177 edit and its undo on body-only actions."""
    if not state or 'ms176_layer' not in rig:return
    local=rig['ms176_layer']
    if local.get('live')!=state['original']:return
    history=sc.get('ms176_undo',{}).get('0',{})
    item=next((x for x in history.values() if x.get('obj')==rig and
               x.get('after')==state['original'] and x.get('action')==local['base']),None)
    if item is None or 'state' in item:
        raise ValueError('保留已有局部精修及撤回记录')
    prior=local['base'].copy()
    prior.use_fake_user=False
    bag=layers176._bag(prior,prior.slots[0])
    for fc in list(bag.fcurves):
        if fc.data_path in paths:bag.fcurves.remove(fc)
    old_local=local.to_dict()
    old_item=item.to_dict()
    changes=[[x,y,[p for p in keys if p not in paths]]
             for x,y,keys in json.loads(local['changes'])]
    def keep(data):
        return json.dumps({p:v for p,v in json.loads(data).items() if p not in paths})
    defaults=keep(local.get('defaults','{}'))
    static=keep(item.get('restore_static','{}'))
    local['base']=item['action']=prior
    local['live']=item['after']=state['body']
    local['changes']=json.dumps(changes)
    local['defaults']=defaults
    item['restore_static']=static
    def revert():
        rig['ms176_layer']=old_local
        item.update(old_item)
    return revert


def _snap_defaults(rig,bindings):
    ad=rig.animation_data
    defaults={path:list(getattr(bone,attr)) for _,_,_,bone,attr,path in bindings}
    for tr in ad.nla_tracks:
        if tr.mute:continue
        for st in tr.strips:
            if st.mute or not st.action or not st.action_slot:continue
            bag=layers176._bag(st.action,st.action_slot)
            if bag:
                for fc in bag.fcurves:
                    if not fc.mute:defaults.pop(fc.data_path,None)
    return defaults


def _static(rig,defaults,tracks):
    values={p:v for p,v in defaults.items() if v!=([0.,0.,0.] if len(v)==3 else [1.,0.,0.,0.])}
    if values:
        a=layers176._clip({'fresh':[]},rig,[(1,values),(2,values)])
        a.name=BASE
        _strip(rig.animation_data,a,1,BASE,tracks,'HOLD',True)


def _restore(rig,state,tracks):
    ad=rig.animation_data
    if state:
        ad.action=state['original']
        ad.action_slot=state['original'].slots[0]
    for t in reversed(tracks):ad.nla_tracks.remove(t)
    rig.update_tag()


def _contact(node,first,n):
    from . import auto177
    if node is None:return np.zeros((n,2))
    return np.array([(auto177.frame_info(node,t) or (None,(0.,0.)))[1]
                     for t in range(first,first+n)])


def _automatic(sc,rig,bindings,weights,cuts,start,role,node,undo):
    tracks=[]
    ad=rig.animation_data_create()
    if not ad.use_nla or ad.use_tweak_mode or any(t.is_solo for t in ad.nla_tracks):
        raise ValueError('请退出 NLA 独奏或微调')
    state=None
    try:
        clip=_clip(rig,bindings,weights,start,cuts,AUTO)
        state=_separate(rig,{b[-1] for b in bindings},tracks)
        if state:clip['source185']=state['original']
        defaults=_snap_defaults(rig,bindings)
        _static(rig,defaults,tracks)
        _strip(ad,clip,start,AUTO+' · '+role,tracks,before_fixes=True)
        clip['codes185']=''.join(str(v) for v in weights.argmax(2).flat)
        rig.update_tag()
        revert=_sync_active(sc,rig,state,{b[-1] for b in bindings})
        if revert:undo.append(revert)
    except Exception:
        _restore(rig,state,tracks)
        raise
    undo.append(lambda:_restore(rig,state,tracks))
    return clip


def imported(sc,root,objects,folder,opt,ratio,handles,undo):
    """Import cached hand animation. Corrupt or absent evidence never blocks body import."""
    if not getattr(sc,'gesture185',None) or not sc.gesture185.auto:return ''
    t0=time.perf_counter()
    from .tools175 import interval
    summary={}
    if opt.mode=='NEW':
        targets={o.get('ms174_role'):o for o in objects.values() if o.type=='ARMATURE'}
    else:
        targets={r:getattr(opt,r.lower()) for r in root.get('actors','')}
    for role,rig in targets.items():
        if not rig or not role:continue
        try:
            bindings=_bindings(rig,'lr',sc.gesture185.generic)
            if not bindings:continue
            take=Path(folder)/('take_'+str('ABCD'.index(role)))/'track.npz'
            if not take.is_file():continue
            d=obs.tracks(take,sc.render.fps/sc.render.fps_base/ratio)
            if d is None:continue
            start,first,last=interval(root,role,opt,ratio)
            w,cuts=d
            frames=min(len(w),last)-first+1
            count=(int(math.ceil((frames-1)*ratio-1.e-6))+1 if opt.mode=='NEW'
                   else int(root['target_range'][1]-start+1))
            if count<2 or frames<1:continue
            indices=np.minimum(frames-1,np.floor(np.arange(count)/ratio+1.e-6).astype(int))+first-1
            weights=w[indices]
            boundaries=set(np.flatnonzero(np.diff(np.cumsum(cuts)[indices]))+1)
            node=next((h for h in handles if h['role175']==role),None)
            # R177's held fingers take priority. The older solver can still
            # independently clear or undo contact edits and arm absorption.
            if node is not None and getattr(opt,'grip177',True):
                contact=_contact(node,start,count)
                for i in np.flatnonzero(contact.max(axis=1)>0):
                    weights[i]=obs.apply_contact(weights[i],contact[i],
                                                 firearm=node.get('kind175')=='FIREARM')
            clip=_automatic(sc,rig,bindings,weights,boundaries,start,role,node,undo)
            summary[role]={s:dict(zip(obs.STATES,map(int,np.bincount(weights[:,j].argmax(1),minlength=6))))
                           for j,s in enumerate('lr')}
        except Exception as exc:
            traceback.print_exc()
            summary[role]={'skip':str(exc)}
    if not summary:return ''
    root['gesture185']=json.dumps(summary,ensure_ascii=False)
    done=sum('skip' not in info for info in summary.values())
    print('GESTURE185',round(time.perf_counter()-t0,3),summary,flush=True)
    return f' · 手势 {done}/{len(summary)}'


def override(sc,rig,opt):
    if rig is None:raise ValueError('请选择带手指骨的角色')
    if 'edit185' in rig:raise ValueError('请先还原上次手势覆写')
    first,last=opt.first,opt.last
    n=last-first+1
    if n<1 or n>30000:raise ValueError('请检查起止范围，最长 30000 帧')
    bindings=_bindings(rig,opt.side,opt.generic)
    if not bindings:raise ValueError('没有可写手指骨，检查通用骨架开关或手部锁定')
    ad=rig.animation_data_create()
    if rig.library or not ad.use_nla or ad.use_tweak_mode or any(t.is_solo for t in ad.nla_tracks):
        raise ValueError('请使用本地角色并退出 NLA 独奏或微调')
    tracks=[]
    state=None
    try:
        state=_separate(rig,{b[-1] for b in bindings},tracks)
        defaults=_snap_defaults(rig,bindings)
        _static(rig,defaults,tracks)
        weights=np.zeros((max(n,2),2,len(obs.STATES)))
        weights[:,:,obs.STATES.index(opt.pose)]=1.
        clip=_clip(rig,bindings,weights,first,set(),EDIT)
        st=_strip(ad,clip,first,EDIT,tracks)
        if n==1:st.frame_end=first+.01
        blend=min(opt.transition,(n-1)//2)
        if blend:st.blend_in=st.blend_out=blend
        rig['edit185']=dict(state=state or {},defaults=json.dumps(defaults),
                            tracks={t.name:t.strips[0].action for t in tracks})
        rig.update_tag()
    except Exception:
        _restore(rig,state,tracks)
        raise
    sc.frame_set(sc.frame_current,subframe=sc.frame_subframe)


def restore(sc,rig):
    if not rig or 'edit185' not in rig:raise ValueError('此角色没有手势覆写')
    saved=rig['edit185'].to_dict()
    ad=rig.animation_data
    if saved['state'] and ad.action!=saved['state']['body']:
        raise ValueError('主体动作已变更，保留当前编辑')
    tracks=[]
    for name,act in saved['tracks'].items():
        tr=ad.nla_tracks.get(name)
        if not tr or len(tr.strips)!=1 or tr.strips[0].action!=act:
            raise ValueError('手势轨道已变更，保留当前编辑')
        tracks.append(tr)
    _restore(rig,saved['state'],tracks)
    for path,v in json.loads(saved['defaults']).items():
        rig.path_resolve(path)[:]=v
    del rig['edit185']
    sc.frame_set(sc.frame_current,subframe=sc.frame_subframe)


class Settings(bpy.types.PropertyGroup):
    expanded: BoolProperty(default=False)
    auto: BoolProperty(name='导入时自动识别',default=True)
    generic: BoolProperty(name='通用手指映射',description='尝试标准 Rigify、UE5 或 Mixamo 手指链。自定义骨轴请先检查姿态',default=False)
    side: EnumProperty(name='手',items=[('l','左手',''),('r','右手',''),('lr','双手','')])
    pose: EnumProperty(name='预设',items=[(v,k,'') for v,k in zip(obs.STATES,NAMES)])
    first: IntProperty(name='起始',default=1)
    last: IntProperty(name='结束',default=25)
    transition: IntProperty(name='过渡帧',default=3,min=0,max=60)


class Override(bpy.types.Operator):
    bl_idname='ms185.gesture'
    bl_label='手势区间覆写'
    bl_options={'REGISTER','UNDO'}
    reset: BoolProperty(default=False)

    def execute(self,c):
        try:
            if self.reset:restore(c.scene,_rig(c))
            else:override(c.scene,_rig(c),c.scene.gesture185)
        except Exception as e:
            self.report({'WARNING'},str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout,context):
    o=context.scene.gesture185
    box=layout.box()
    box.prop(o,'expanded',text='手势 · 区间覆写',emboss=False,icon='TRIA_DOWN' if o.expanded else 'TRIA_RIGHT')
    if not o.expanded:return
    box.prop(o,'auto')
    box.prop(o,'generic')
    row=box.row(align=True)
    row.prop(o,'side',text='')
    row.prop(o,'pose',text='')
    row=box.row(align=True)
    row.prop(o,'first')
    row.prop(o,'last')
    box.prop(o,'transition')
    row=box.row(align=True)
    row.operator(Override.bl_idname,text='覆写手势')
    row.operator(Override.bl_idname,text='一键还原').reset=True


def register():
    bpy.utils.register_class(Settings)
    bpy.utils.register_class(Override)
    bpy.types.Scene.gesture185=PointerProperty(type=Settings)


def unregister():
    del bpy.types.Scene.gesture185
    bpy.utils.unregister_class(Override)
    bpy.utils.unregister_class(Settings)
