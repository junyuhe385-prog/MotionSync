"""Flatten evaluated ARP parent chains into a new non-destructive NLA strip."""
import math
import bpy
from mathutils import Matrix, Vector
from .core import arp
from .assembly174 import PROP

ROOT=arp[0]
def height(r):
    b=r.data.bones
    m=r.matrix_world.to_3x3()
    lengths=[sum((m@b[f'{name}.{side}'].vector).length for name in ('c_thigh_fk','c_leg_fk')) for side in 'lr']
    h=sum(lengths)*.5
    if h<=1e-7 or not math.isfinite(h):raise ValueError('腿长无效')
    return h

def root_world(r):
    return r.matrix_world@r.pose.bones[ROOT].matrix

def check(r):
    if r is None or any(n not in r.pose.bones for n in arp):raise ValueError('请为每人指定兼容的 ARP 目标')
    scale=r.matrix_world.to_scale()
    if min(scale)<1e-7 or max(scale)>min(scale)*1.001 or r.matrix_world.to_3x3().determinant()<=0:
        raise ValueError('角色需要正向均匀缩放')
    ad=r.animation_data
    if ad:
        if not ad.use_nla or any(t.is_solo for t in ad.nla_tracks):raise ValueError('请先退出独奏并启用 NLA')
        if ad.action and (ad.action_influence!=1 or ad.action_blend_type!='REPLACE' or not ad.action_slot or ad.action.frame_range[0]%1):
            raise ValueError('活动动作存在特殊混合或子帧，建议新增角色')
    if r.library or r.mode!='OBJECT':raise ValueError('请切至本地角色物体模式')

def end(r):
    ad=r.animation_data
    if not ad:return 0
    return math.ceil(max([0]+([ad.action.frame_range[1]] if ad.action else [])+
                        [s.frame_end for t in ad.nla_tracks for s in t.strips]))

def switch_paths(action,slot):
    if not action or not slot:return set()
    return {fc.data_path for layer in action.layers for st in layer.strips
            for bag in st.channelbags if bag.slot_handle==slot.handle
            for fc in bag.fcurves if not fc.mute and fc.data_path.endswith('["ik_fk_switch"]')}

def missing_switches(dst,action,ad):
    # A new NOTHING strip still makes Blender evaluate unkeyed RNA defaults
    # outside its range. Only seed previously static channels, never user curves.
    paths=switch_paths(action,action.slots[0])-switch_paths(ad.action,ad.action_slot)
    for tr in ad.nla_tracks:
        if tr.mute:continue
        for st in tr.strips:
            if not st.mute:paths-=switch_paths(st.action,st.action_slot)
    paths.difference_update(fc.data_path for fc in ad.drivers if not fc.mute)
    return {p:float(dst.path_resolve(p)) for p in sorted(paths)}

def place(dst,action,start,undo):
    fresh=not dst.animation_data
    ad=dst.animation_data_create()
    old,slot=ad.action,ad.action_slot
    tracks=[]
    defaults=missing_switches(dst,action,ad)
    def restore():
        for t in reversed(tracks):ad.nla_tracks.remove(t)
        if old:ad.action=old;ad.action_slot=slot
        if fresh:dst.animation_data_clear()
        for b in dst.pose.bones:
            if 'ik_fk_switch' in b and (p:=b.path_from_id('["ik_fk_switch"]')) in defaults:
                b['ik_fk_switch']=defaults[p]
        dst.update_tag()
    undo.append(restore)
    def strip(clip,f,sl,extra):
        # Keep prior non-overlapping local fixes on the uppermost track.
        from .layers176 import TRACK
        stack=ad.nla_tracks
        above=bool(stack and stack[-1].name==TRACK)
        pred=stack[-2] if above and len(stack)>1 else stack[-1] if stack else None
        tr=stack.new(prev=pred) if pred else stack.new()
        tracks.append(tr)
        tr.name='MS174 | '+clip.name
        st=tr.strips.new(clip.name,f,clip)
        st.action_slot=sl
        st.extrapolation=extra
        st.blend_type='REPLACE'
    if defaults:
        base=bpy.data.actions.new('MS174 | IK-FK base')
        sl=base.slots.new('OBJECT',dst.name)
        bag=base.layers.new('Static switches').strips.new(type='KEYFRAME').channelbags.new(sl)
        for path,value in defaults.items():
            fc=bag.fcurves.new(path)
            for f in (1,2):fc.keyframe_points.insert(f,value).interpolation='CONSTANT'
        strip(base,1,sl,'HOLD')
    if old:
        extrap=ad.action_extrapolation
        ad.action=None
        strip(old,int(old.frame_range[0]),slot,extrap)
    strip(action,start,action.slots[0],'NOTHING')

def curve(act,obj,path,vals,constant=False):
    for idx,col in enumerate(zip(*vals)):
        fc=act.layers[0].strips[0].channelbags[0].fcurves.new(path,index=idx)
        fc.keyframe_points.add(len(col))
        for i,(k,v) in enumerate(zip(fc.keyframe_points,col)):
            k.co=(i+1,v)
            k.interpolation='CONSTANT' if constant else 'LINEAR'
        fc.update()

def rot_values(quats,mode):
    out=[]
    for q in quats:
        if mode=='QUATERNION':
            if out and out[-1].dot(q)<0:q.negate()
            out.append(q)
        elif mode=='AXIS_ANGLE':raise ValueError('暂不写入轴角控制器')
        else:out.append(q.to_euler(mode,out[-1]) if out else q.to_euler(mode))
    return out

def transfer(sc,root,obs,opt,undo,ratio=1.,setup=False):
    roles={o['ms174_role']:o for o in obs.values() if o.type=='ARMATURE'}
    selected=[k for k in sorted(roles) if getattr(opt,k.lower()) is not None]
    if not selected:raise ValueError('请至少选择一个目标骨架')
    targets=[getattr(opt,k.lower()) for k in selected]
    sources=[roles[k] for k in selected]
    if sc.is_nla_tweakmode:raise ValueError('请先退出 NLA 编辑')
    for r in targets:
        check(r)
        if r.name not in sc.objects:raise ValueError('目标不在当前场景')
    if len(set(targets))!=len(targets):raise ValueError('不同人物不能指定同一角色')
    n=int(min(o.animation_data.action.frame_range[1] for o in sources))
    a,b=(opt.first,opt.last or n) if opt.mode=='RANGE' else (1,n)
    start=max(map(end,targets))+1 if opt.mode=='APPEND' else opt.start
    from .clock174 import frames
    if not 1<=a<b<=n:raise ValueError('源帧段不在动作范围内')
    times=frames(a,b,ratio)
    cuts={frame for r in sources for frame in r.get('cuts180',[])}
    length=len(times)
    if start+length-1>1048574:raise ValueError('指定帧段超出动画范围')
    # Probe deform ankles on both sides of the write, including the adjacent frames.
    probe_frame=sc.frame_current
    def ankles():
        out={}
        for f in sorted({max(1,start-1),start+length,probe_frame,sc.frame_start,sc.frame_end}):
            if start<=f<start+length:continue
            sc.frame_set(f)
            for k,rig in enumerate(targets):
                for side in 'lr':
                    bone=rig.pose.bones.get('foot.'+side)
                    if bone:out[k,side,f]=rig.matrix_world@bone.head
        return out
    outside=ankles()
    sc.frame_set(max(1,start-1))
    ratios=[height(t)/height(s) for s,t in zip(sources,targets)]
    anchor=root_world(targets[0]).translation.copy()
    orient=targets[0].matrix_world.to_quaternion()
    sc.frame_set(a)
    origin=root_world(sources[0]).translation.copy()
    if opt.mode=='APPEND':
        q0=(root_world(sources[0]).to_quaternion()@sources[0].data.bones[ROOT].matrix_local.to_quaternion().inverted()@targets[0].data.bones[ROOT].matrix_local.to_quaternion())
        sc.frame_set(max(1,start-1))
        yaw=(root_world(targets[0]).to_quaternion()@q0.inverted()).to_euler('XYZ').z
        orient=Matrix.Rotation(yaw,3,'Z').to_quaternion()
    # Position both performers about one origin. Per-role strides use that role's leg length.
    sc.frame_set(a)
    origins=[root_world(o).translation.copy() for o in sources]
    reference=sum(ratios)/len(ratios)
    # Rest basis C = target^-1 source. Transport local FK rotation as C R C^-1.
    corrections=[]
    actors=[]
    props=[]
    for i,(src,t) in enumerate(zip(sources,targets)):
        controls=set(arp)
        controls.update(b.name for b in src.pose.bones if b.name in t.pose.bones and b.name.startswith(('c_thumb','c_middle','c_index','c_ring','c_pinky')))
        corrections.append({k:(t.data.bones[k].matrix_local.to_quaternion().inverted()@
                               src.data.bones[k].matrix_local.to_quaternion()).normalized() for k in controls})
        actors.append((sorted(controls),{k:[] for k in controls},[],[]))
        for name,p in obs.items():
            if opt.props and name.startswith(PROP) and p.type in {'CURVE','MESH'}:
                owner=0
                par=p.parent
                while par:
                    if par==obs.get('White | camera alignment'):owner=1
                    par=par.parent
                if 'ABCD'[owner]==selected[i]:props.append((p,i,[]))
    for f in times:
        if abs(f-round(f))<1.e-6:f=float(round(f))
        whole=math.floor(f)
        sc.frame_set(whole,subframe=0. if whole+1 in cuts else f-whole)
        for i,src in enumerate(sources):
            names,rot,points,rest=actors[i]
            m=root_world(src)
            points.append(anchor+orient@((origins[i]-origin)*reference+(m.translation-origins[i])*ratios[i]))
            rest.append(orient@m.to_quaternion()@corrections[i][ROOT].inverted())
            for name in names:
                if name!=ROOT:
                    axis=corrections[i][name]
                    rot[name].append(axis@src.pose.bones[name].matrix_basis.to_quaternion()@axis.inverted())
        for p,i,buf in props:
            src=sources[i]
            W=p.matrix_world.copy()
            loc=W.translation
            grip=p.parent
            while grip and not grip.name.startswith('MS Grip'):grip=grip.parent
            ref=grip.matrix_world.translation if grip else loc
            wrists=[(src.matrix_world@src.pose.bones['c_hand_fk.'+s].matrix) for s in 'lr']
            j=min(range(2),key=lambda j:(wrists[j].translation-ref).length)
            frame=grip.matrix_world.copy() if setup and grip else None
            buf.append((j,wrists[j].inverted()@W,p.hide_viewport,p.hide_render,
                        wrists[j].inverted()@frame if frame else None,frame.inverted()@W if frame else None))
    for i,t in enumerate(targets):
        names,rot,points,rest=actors[i]
        loc=[]
        pb=t.pose.bones[ROOT]
        for j,(point,q) in enumerate(zip(points,rest)):
            sc.frame_set(start+j)
            pose=t.matrix_world.inverted()@Matrix.LocRotScale(point,q,t.matrix_world.to_scale())
            local=t.convert_space(pose_bone=pb,matrix=pose,from_space='POSE',to_space='LOCAL')
            loc.append(local.translation.copy())
            rot[ROOT].append(local.to_quaternion())
        act=bpy.data.actions.new('MS174 | ' +selected[i]+' | '+str(start))
        act['leg_ratio']=ratios[i]
        from .clock174 import switch_frame
        act['cuts176']=sorted({1}|{switch_frame(int(v)-a+1,ratio) for v in cuts if a<=v<=b})
        slot=act.slots.new('OBJECT',t.name)
        act.layers.new('Pose').strips.new(type='KEYFRAME').channelbags.new(slot)
        curve(act,t,pb.path_from_id('location'),loc)
        for name in names:
            bone=t.pose.bones[name]
            mode=bone.rotation_mode
            curve(act,t,bone.path_from_id('rotation_quaternion' if mode=='QUATERNION' else 'rotation_euler'),rot_values(rot[name],mode))
        for bone in t.pose.bones:
            if 'ik_fk_switch' in bone and bone.name in sources[i].pose.bones:
                fc=act.layers[0].strips[0].channelbags[0].fcurves.new(bone.path_from_id('["ik_fk_switch"]'))
                fc.keyframe_points.insert(1,1.)
                fc.keyframe_points.insert(length,1.)
        place(t,act,start,undo)
        t.update_tag()
    # Bake each evaluated prop into the destination hand frame. No imported scene parents remain.
    result=bpy.data.collections.new('MotionSync · 写入 '+str(start))
    sc.collection.children.link(result)
    result['actors']=''.join(selected)
    result['ms175_first']=a
    result['ms175_last']=b
    if 'ms_auto174' in root:result['ms_auto174']=root['ms_auto174']
    result['leg_ratios']=ratios
    result['ms174_version']=root['ms174_version']
    result['target_range']=[start,start+length-1]
    anchors={}
    destinations=[]
    for p,i,buf in props:
        dst=p.copy()
        dst['ms175_source']=p.name
        dst['ms175_owner']=targets[i]
        dst.animation_data_clear()
        dst.parent=None
        dst.matrix_parent_inverse=Matrix.Identity(4)
        dst.constraints.clear()
        dst.rotation_mode='QUATERNION'
        result.objects.link(dst)
        if setup and buf[0][4] is not None:
            if i not in anchors:
                parent=bpy.data.objects.new('MS175 · 握点 '+selected[i],None)
                result.objects.link(parent)
                parent.rotation_mode='QUATERNION'
                parent.empty_display_size=.0001
                parent.hide_select=True
                anchors[i]=parent
            dst.parent=anchors[i]
        destinations.append(dst)
    prev={}
    last=[None]*len(props)
    for j in range(length):
        sc.frame_set(start+j)
        for i,t in enumerate(targets):
            if (root_world(t).translation-actors[i][2][j]).length>height(t)*.002:
                raise ValueError('目标根骨受其他约束影响，已取消写入')
        keyed=set()
        for idx,((p,i,buf),dst) in enumerate(zip(props,destinations)):
            hand,offset,hidden,no_render,anchor_local,relative=buf[j]
            t=targets[i]
            m=t.matrix_world@t.pose.bones['c_hand_fk.'+'lr'[hand]].matrix
            wrist_scale=m.to_scale().x
            base_scale=sources[i].matrix_world.to_scale().x
            hand_axis=corrections[i]['c_hand_fk.'+'lr'[hand]].to_matrix().to_4x4()
            rel=m@Matrix.Scale(ratios[i]*base_scale/wrist_scale,4)@hand_axis
            if dst.parent:
                if i not in keyed:
                    node=anchors[i]
                    node.matrix_basis=rel@anchor_local
                    if i in prev and node.rotation_quaternion.dot(prev[i])<0:node.rotation_quaternion.negate()
                    prev[i]=node.rotation_quaternion.copy()
                    for channel in ('location','rotation_quaternion','scale'):node.keyframe_insert(channel,frame=start+j)
                    keyed.add(i)
                dst.matrix_basis=relative
            else:dst.matrix_world=rel@offset
            q=dst.rotation_quaternion.copy()
            if last[idx] and q.dot(last[idx])<0:q.negate();dst.rotation_quaternion=q
            last[idx]=q
            dst.hide_viewport=hidden;dst.hide_render=no_render
            for prop in ('location','rotation_quaternion','scale','hide_viewport','hide_render'):
                dst.keyframe_insert(prop,frame=start+j)
    for dst in destinations+list(anchors.values()):
        for f in (() if dst.type=='EMPTY' else (start-1,start+length)):
            dst.hide_viewport=dst.hide_render=True
            for prop in ('hide_viewport','hide_render'):dst.keyframe_insert(prop,frame=f)
        for layer in dst.animation_data.action.layers:
            for st in layer.strips:
                for bag in st.channelbags:
                    for fc in bag.fcurves:
                        for pt in fc.keyframe_points:pt.interpolation='CONSTANT' if fc.data_path.startswith('hide_') else 'LINEAR'
    if outside:
        after=ankles()
        for key,point in outside.items():
            if key not in after or (point-after[key]).length>max(1.e-6,height(targets[key[0]])*.0001):
                raise ValueError(f'第 {key[2]} 帧区间外脚踝发生偏移，已取消写入')
    sc.collection.children.unlink(root)
    return result
