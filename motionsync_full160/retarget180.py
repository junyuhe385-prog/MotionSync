"""Transfer evaluated ARP motion in anatomical frames. Basis from 037d339."""
import math
from types import SimpleNamespace
import bpy
from mathutils import Matrix, Quaternion, Vector
from . import transfer174 as nla, mapping180 as maps
from .clock174 import frames


def _ortho_basis(primary: Vector, hint: Vector, fallback: Vector) -> Matrix:
    """Build a deterministic right-handed 3x3 basis with column Y aligned to primary."""
    y = primary.normalized() if primary.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    s = hint - y * hint.dot(y)
    if s.length < 1e-4:
        s = fallback - y * fallback.dot(y)
    if s.length < 1e-4:
        alt = Vector((1.0, 0.0, 0.0)) if abs(y.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        s = alt - y * alt.dot(y)
    z = s.normalized()
    x = y.cross(z).normalized()
    z = x.cross(y).normalized()
    mat = Matrix()
    mat.col[0] = x.to_4d()
    mat.col[1] = y.to_4d()
    mat.col[2] = z.to_4d()
    return mat.to_3x3()

SRC=dict(hips='c_root_master.x',spine='spine_01.x',chest='spine_03.x',
         neck='c_neck.x',head='head.x')
NEXT={}
for s in 'lr':
    for slot,base in zip(('upper_arm','forearm','hand','thigh','shin','foot'),
                         ('arm','forearm','hand','thigh','leg','foot')):
        SRC[slot+'_'+s]=base+'.'+s
    for a,b in [('upper_arm','forearm'),('forearm','hand'),('thigh','shin'),('shin','foot')]:
        NEXT[a+'_'+s]=b+'_'+s


def body(r,slots):
    bones=r.data.bones
    h={k:bones[v].head_local.copy() for k,v in slots.items() if v}
    left=h['thigh_l']-h['thigh_r']
    up=h['head']-(h['thigh_l']+h['thigh_r'])*.5
    if not up.length or not left.length or abs(left.normalized().dot(up.normalized()))>.9:
        raise ValueError(r.name+' · 无法确定人体朝向，请检查左右腿和头部映射')
    basis=_ortho_basis(up.normalized(),left.normalized(),Vector((1,0,0))).to_quaternion()
    vec={k:h[v]-h[k] for k,v in NEXT.items() if v in h}
    for k in NEXT.keys()-vec.keys():
        vec[k]=bones[slots[k]].vector.copy()
    if any(v.length<1e-8 for v in vec.values()):raise ValueError('关节重合，请核对骨骼映射')
    leg=sum((r.matrix_world.to_3x3()@vec[k]).length for k in vec if k.startswith(('thigh','shin')))/2
    return basis,leg,vec


def fingers(src,t):
    names=maps.lookup([b.name for b in t.data.bones])
    for s,prefix in [('l','Left'),('r','Right')]:
        for digit in ('index','middle','ring','pinky','thumb'):
            for i in range(1,4):
                n=str(i)
                key=digit+n+'_'+s
                cand=(prefix+'Hand'+digit+n,s+digit+n,digit+'_0'+n+'_'+s,
                      ('' if digit=='thumb' else 'f_')+digit+'.0'+n+'.'+s,
                      s+('mid' if digit=='middle' else digit)+n)
                name=next((names[x.lower()] for x in cand if x.lower() in names),None)
                base='c_'+digit+n+('_base' if digit=='thumb' and i==1 else '')+'.'+s
                if name and base in src.pose.bones:yield key,name,base


def check(sc,r):
    if r.library or r.mode!='OBJECT' or r.name not in sc.objects:
        raise ValueError('目标必须为当前场景本地骨架，请切至物体模式')
    scale=r.matrix_world.to_scale()
    if min(scale)<1e-7 or max(scale)>min(scale)*1.001 or r.matrix_world.to_3x3().determinant()<=0:
        raise ValueError('请应用非均匀或负缩放')
    ad=r.animation_data
    if ad and (not ad.use_nla or any(t.is_solo for t in ad.nla_tracks) or
               (ad.action and (not ad.action_slot or ad.action_influence!=1 or
                ad.action_blend_type!='REPLACE' or ad.action.frame_range[0]%1))):
        raise ValueError('请退出独奏，使用正常的替换混合与整数起点')


def bag(action,r):
    slot=action.slots.new('OBJECT',r.name)
    return action.layers.new('Pose').strips.new(type='KEYFRAME').channelbags.new(slot)


def place(r,act,start,undo):
    # NOTHING strips reset otherwise static channels to RNA defaults even
    # outside the clip. Preserve only missing components, never keyed ones.
    fresh=not r.animation_data
    ad=r.animation_data_create()
    old,slot=ad.action,ad.action_slot
    tracks=[]
    def restore():
        for tr in reversed(tracks):ad.nla_tracks.remove(tr)
        if old:ad.action=old;ad.action_slot=slot
        if fresh:r.animation_data_clear()
        r.update_tag()
    undo.append(restore)
    def paths(a,sl):
        if not a or not sl:return set()
        return {(fc.data_path,fc.array_index) for layer in a.layers for st in layer.strips
                for b in st.channelbags if b.slot_handle==sl.handle for fc in b.fcurves if not fc.mute}
    missing=paths(act,act.slots[0])-paths(old,slot)
    for track in ad.nla_tracks:
        if not track.mute:
            for st in track.strips:
                if not st.mute:missing-=paths(st.action,st.action_slot)
    missing.difference_update((fc.data_path,fc.array_index) for fc in ad.drivers)
    def strip(a,sl,at,extra):
        stack=ad.nla_tracks
        tr=stack.new(prev=stack[-1]) if stack else stack.new()
        tracks.append(tr)
        tr.name='MS180 | '+a.name
        st=tr.strips.new(a.name,int(at),a)
        st.action_slot=sl
        st.extrapolation=extra
        st.blend_type='REPLACE'
    if missing:
        base=bpy.data.actions.new('Static · '+r.name)
        channels=bag(base,r)
        for path,i in sorted(missing):
            x=r.path_resolve(path)
            value=float(x if isinstance(x,(float,int)) else x[i])
            fc=channels.fcurves.new(path,index=i)
            for f in (1,2):fc.keyframe_points.insert(f,value).interpolation='CONSTANT'
        strip(base,base.slots[0],1,'HOLD')
    if old:
        ext=ad.action_extrapolation
        ad.action=None
        strip(old,slot,old.frame_range[0],ext)
    strip(act,act.slots[0],start,'NOTHING')
    r.update_tag()


def parent_map(t,m,rigify):
    back={v:k for k,v in m.items()}
    parents={}
    for slot,name in m.items():
        parents[slot]=next((back[b.name] for b in t.data.bones[name].parent_recursive if b.name in back),None)
    if rigify:
        parents.update(chest='hips',neck='chest',head='neck')
        for s in 'lr':
            parents['upper_arm_'+s]='chest'
            parents['thigh_'+s]='hips'
            for a,b in NEXT.items():parents[b]=a
    return parents


def compact_torso(r, m):
    """Measure direct-shoulder deform rigs in joint space, independent of FBX tails."""
    bones = r.data.bones
    chest = bones[m['chest']]
    hip = bones[m['hips']]
    if (not r.get('ms_custom187') or
            any(bones[m['upper_arm_'+s]].parent != chest or
                bones[m['thigh_'+s]].parent != hip for s in 'lr') or
            hip not in chest.parent_recursive or chest not in bones[m['head']].parent_recursive):
        return None
    for begin, middle, end in (('hips','spine','chest'), ('chest','neck','head')):
        if middle in m:
            joint = bones[m[middle]]
            if bones[m[begin]] not in joint.parent_recursive or joint not in bones[m[end]].parent_recursive:
                return None
    # Generated ARP rigs already share the source's spine and head reference.
    if all(m.get(k) == SRC[k] for k in ('spine','chest','head')):
        return None
    h = {k:bones[v].head_local.copy() for k,v in m.items()}
    h['pelvis'] = (h['thigh_l'] + h['thigh_r']) * .5
    h['shoulders'] = (h['upper_arm_l'] + h['upper_arm_r']) * .5
    return h


def calibrate_torso(h, pose, world, delta):
    """Match evaluated torso inclination despite unequal spine counts and proportions."""
    def source(k):
        return pose[SRC[k]].head
    pelvis = (source('thigh_l') + source('thigh_r')) * .5
    shoulders = (source('upper_arm_l') + source('upper_arm_r')) * .5
    target = world @ (shoulders - pelvis)
    high = world @ (source('head') - shoulders)
    def aim(a, b, limit=30):
        if min(a.length, b.length) < 1e-7:
            return Quaternion()
        q = a.rotation_difference(b)
        return Quaternion().slerp(q, min(1., math.radians(limit) / max(q.angle, 1e-6)))
    def steer(key,a,b):
        delta[key] = aim(delta[key] @ a, b) @ delta[key]
    spine = 'spine' if 'spine' in h else 'chest'
    # Match the neck segment and the shoulder-to-head direction separately.
    # The rest vectors can differ considerably from the axes of their bones.
    if 'neck' in h:
        steer('neck', h['head']-h['neck'], world @ (source('head')-source('neck')))
        lower = h['neck'] - h['shoulders']
        upper = delta['neck'] @ (h['head'] - h['neck'])
        direction = high.normalized()
        side = upper - direction * direction.dot(upper)
        # Use the remaining radius to compensate for the neck's lateral
        # offset. Bound the swing when the chain cannot reach the ray.
        reach = math.sqrt(max(0., lower.length_squared - side.length_squared))
        q = aim(delta['chest'] @ lower, direction * reach - side, limit=20)
        delta['chest'] = q @ delta['chest']
    else:
        steer('chest', h['head'] - h['shoulders'], high)
    if 'spine' in h:
        # Resolve the body line from the sum of the rotated rest offsets,
        # retaining some source curvature between hip and lower back.
        up = h['shoulders']-h['pelvis']
        for k in ('hips','spine'):
            q = aim(delta[k] @ up, target)
            delta[k] = Quaternion().slerp(q, .9) @ delta[k]
    else:
        # No independent lumbar control. A long chest segment
        # couples shoulder and head position. Keep pelvic swing bounded.
        lower = h['chest'] - h['pelvis']
        upper = delta['chest'] @ (h['shoulders'] - h['chest'])
        axis = target.normalized()
        side = upper - axis * axis.dot(upper)
        wanted = axis * lower.length - side
        q = aim(delta['hips'] @ lower, wanted)
        delta['hips'] = Quaternion().slerp(q, .33) @ delta['hips']
    offset = (delta['hips'] @ (h[spine]-h['pelvis']) +
              delta[spine] @ (h['chest']-h[spine]) +
              delta['chest'] @ (h['shoulders']-h['chest']))
    fix = aim(offset, target)
    if 'spine' not in h:
        fix = Quaternion().slerp(fix, .75)
    for k in ('hips','spine','chest'):
        if k in h:
            delta[k] = fix @ delta[k]
    # Bring the head's neutral up vector into the source anatomical frame.
    up = (h['shoulders'] - h['pelvis']).normalized()
    steer('head', up, world @ (pose[SRC['head']].tail - source('head')))
    for s in 'lr':
        k = 'upper_arm_' + s
        arm = h['forearm_'+s]-h[k]
        rest = delta['chest'] @ arm
        swing = rest.rotation_difference(delta[k] @ arm) @ delta['chest']
        # Relax humeral twist towards the neutral shoulder swing without
        # altering elbow direction. Fade at the antipodal singularity.
        weight = .25 * swing.dot(delta[k]) ** 2 * (1. + rest.normalized().dot((delta[k] @ arm).normalized())) * .5
        delta[k] = delta[k].slerp(swing, min(.25, max(0., weight)))



class Actor:
    def __init__(self,role,src,t):
        self.role,self.src,self.t=role,src,t
        m=maps.mapping(t)
        maps.validate(t,m)
        self.rigify=maps.family(t)=='RIGIFY' and m['hips']=='torso'
        self.m=m={k:v for k,v in m.items() if v}
        self.torso=compact_torso(t,m)
        self.source=SRC.copy()
        for key,dst,base in fingers(src,t):
            self.source[key]=base
            m[key]=dst
        self.parent=parent_map(t,m,self.rigify)
        S,h,v=body(src,self.source)
        T,g,u=body(t,m)
        self.scale=g/h
        self.leg=g
        self.axis=T@S.inverted()
        self.align={}
        self.rest={}
        self.rot={k:[] for k in m}
        self.traj=[]
        self.weapons=[]
        self.probe=[]
        for k,name in m.items():
            self.rest[k]=t.data.bones[name].matrix_local.to_quaternion()
            B=src.data.bones[self.source[k]].matrix_local.to_quaternion()
            seg=k
            if k.startswith('hand_') or k not in SRC:seg='forearm_'+k[-1]
            if k.startswith('foot_'):seg='shin_'+k[-1]
            adj=(self.axis.inverted()@u[seg]).rotation_difference(v[seg]) if seg in v else Quaternion()
            # Rest axes including bone roll cancel. Align the actual joint-to-
            # joint vectors, even when FBX tails do not point to the child.
            self.align[k]=B.inverted()@adj@self.axis.inverted()

    def root(self):
        return self.t.matrix_world@self.t.pose.bones[self.m['hips']].matrix

    def ankle(self,s):
        name='ORG-foot.'+s.upper() if self.rigify else self.m['foot_'+s]
        return self.t.matrix_world@self.t.pose.bones[name].head

    def sample(self,origin,anchor,orient,mean):
        src=self.src
        mat=src.matrix_world
        world=mat.to_quaternion()
        pose=src.pose.bones
        point=nla.root_world(src).translation
        if not self.traj:self.origin=point.copy()
        self.traj.append(anchor+orient@((self.origin-origin)*mean+(point-self.origin)*self.scale))
        delta={k:orient@world@pose[self.source[k]].matrix.to_quaternion()@self.align[k] for k in self.m}
        if self.torso:
            calibrate_torso(self.torso, pose, orient@world, delta)
        # Rigify's inverted lower spine controls drive both thigh parents.
        # Let its MCH chain distribute flexion between torso and chest.
        if self.rigify and self.m.get('spine')=='spine_fk.001':
            delta['spine']=delta['hips']
        self.probe.append({k:(orient@mat.to_quaternion()@(pose[self.source[j]].head-pose[self.source[k]].head)).normalized()
                           for k,j in NEXT.items()})
        for k,D in self.rest.items():
            if k=='hips':q=delta[k]@D
            else:
                p=self.parent[k]
                prev=delta.get(p,self.t.matrix_world.to_quaternion())
                q=D.inverted()@prev.inverted()@delta[k]@D
            self.rot[k].append(q.normalized())
        for obj,buf in self.weapons:
            grip=obj.parent
            while grip and not grip.name.startswith('MS Grip'):grip=grip.parent
            pos=(grip or obj).matrix_world.translation
            key=min(('hand_l','hand_r'),key=lambda k:((mat@pose[self.source[k]].head)-pos).length)
            # Store evaluated offset and orientation in the desired target wrist frame.
            origin_hand=mat@pose[self.source[key]].head
            if key not in delta:raise ValueError('握持兵器需要映射对应手骨')
            inv=(delta[key]@self.rest[key]).inverted()
            W=obj.matrix_world
            buf.append((key,inv@orient@((W.translation-origin_hand)*self.scale),
                        inv@orient@W.to_quaternion(),W.to_scale()*self.scale,obj.hide_viewport,obj.hide_render))


def route(sc,root,obs,opt,undo,ratio,specs,folder):
    roles={o['ms174_role']:o for o in obs.values() if o.type=='ARMATURE'}
    targets={k:getattr(opt,k.lower()) for k in sorted(roles) if getattr(opt,k.lower())}
    generic={k:t for k,t in targets.items() if nla.ROOT not in t.pose.bones}
    if not generic:
        return nla.transfer(sc,root,obs,opt,undo,ratio,setup=bool(specs)),specs
    return retarget(sc,root,obs,opt,undo,ratio,specs,folder,roles,targets,generic)


def bake(sc,actor,start,times,breaks,undo,active=False):
    t=actor.t
    act=bpy.data.actions.new(f'MS180 | {actor.role} | {start}')
    act['leg_ratio']=actor.scale
    act['cuts176']=sorted(breaks)
    bag(act,t)
    hip=t.pose.bones[actor.m['hips']]
    points=[]
    for j,point in enumerate(actor.traj):
        sc.frame_set(start+j)
        m=t.matrix_world.inverted()@Matrix.LocRotScale(point,actor.rot['hips'][j],t.matrix_world.to_scale())
        basis=t.convert_space(pose_bone=hip,matrix=m,from_space='POSE',to_space='LOCAL')
        points.append(basis.translation.copy())
        actor.rot['hips'][j]=basis.to_quaternion()
    nla.curve(act,t,hip.path_from_id('location'),points)
    for slot,name in actor.m.items():
        bone=t.pose.bones[name]
        mode=bone.rotation_mode
        if mode=='AXIS_ANGLE':
            val=[(*q.to_axis_angle()[0],q.angle) for q in nla.rot_values(actor.rot[slot],'QUATERNION')]
            nla.curve(act,t,bone.path_from_id('rotation_axis_angle'),[(ang,x,y,z) for x,y,z,ang in val])
        else:
            channel='rotation_quaternion' if mode=='QUATERNION' else 'rotation_euler'
            nla.curve(act,t,bone.path_from_id(channel),nla.rot_values(actor.rot[slot],mode))
    if actor.rigify:
        for name in ('upper_arm_parent.L','upper_arm_parent.R','thigh_parent.L','thigh_parent.R','torso'):
            bone=t.pose.bones.get(name)
            if bone:
                for prop,value in [('IK_FK',1.),('FK_limb_follow',0.),('head_follow',1.),('neck_follow',1.)]:
                    if prop in bone:nla.curve(act,t,bone.path_from_id('["'+prop+'"]'),[(value,)]*len(times),True)
    for fc in act.layers[0].strips[0].channelbags[0].fcurves:
        for cut in breaks:
            if 1<cut<=len(times):fc.keyframe_points[cut-2].interpolation='CONSTANT'
    if active:
        ad=t.animation_data_create()
        ad.action=act
        ad.action_slot=act.slots[0]
        t.update_tag()
    else:
        place(t,act,start,undo)


def inspect_result(sc,result,actor,start,breaks):
    t=actor.t
    copies=[]
    for obj,buf in actor.weapons:
        dst=obj.copy()
        dst.animation_data_clear()
        dst.parent=None
        dst.matrix_parent_inverse=Matrix.Identity(4)
        dst.constraints.clear()
        dst.rotation_mode='QUATERNION'
        result.objects.link(dst)
        dst['ms180_target']=t
        dst['ms175_source']=obj.name
        copies.append((dst,buf))
    peak={}
    for j,point in enumerate(actor.traj):
        sc.frame_set(start+j)
        if (actor.root().translation-point).length>actor.leg*.002:
            raise ValueError(t.name+' · 目标根骨受约束，已取消写入')
        def joint(k):
            n=actor.m[k]
            if actor.rigify:n='ORG-'+n.replace('_fk.','.')
            return t.matrix_world@t.pose.bones[n].head
        for k,nxt in NEXT.items():
            if nxt not in actor.m:continue
            actual=joint(nxt)-joint(k)
            expected=actor.probe[j][k]
            angle=math.degrees(math.atan2(actual.cross(expected).length,actual.dot(expected))) if actual.length else 180.
            peak[k]=max(peak.get(k,0.),angle)
        for dst,buf in copies:
            key,offset,q,scale,hidden,render=buf[j]
            hand=t.matrix_world@t.pose.bones[actor.m[key]].matrix
            axis=hand.to_quaternion()
            rot=axis@q
            if j and rot.dot(dst.rotation_quaternion)<0:rot.negate()
            dst.location=hand.translation+axis@offset
            dst.rotation_quaternion=rot
            dst.scale=scale
            dst.hide_viewport=hidden
            dst.hide_render=render
            for path in ('location','rotation_quaternion','scale','hide_viewport','hide_render'):
                dst.keyframe_insert(path,frame=start+j)
    for dst,_ in copies:
        for f in (start-1,start+len(actor.traj)):
            dst.hide_render=dst.hide_viewport=True
            for path in ('hide_viewport','hide_render'):dst.keyframe_insert(path,frame=f)
        for fc in dst.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
            for pt in fc.keyframe_points:
                pt.interpolation='CONSTANT' if fc.data_path.startswith('hide') or round(pt.co.x)-start+2 in breaks else 'LINEAR'
    print('CHECK180',actor.role,t.name,peak,flush=True)
    result['axis_error_'+actor.role]=peak
    if max(peak.values())>10:raise ValueError(t.name+' · 实际骨链方向与输入偏差过大，请检查 FK 与骨骼映射')


def retarget(sc,root,obs,opt,undo,ratio,specs,folder,roles,targets,generic):
    from . import tools175, auto177
    from .assembly174 import PROP
    if sc.is_nla_tweakmode:raise ValueError('请先退出 NLA 编辑')
    if len(set(targets.values()))!=len(targets):raise ValueError('不同人物不能指定同一骨架')
    for r in generic.values():check(sc,r)
    n=int(min(roles[k].animation_data.action.frame_range[1] for k in targets))
    a,b=(opt.first,opt.last or n) if opt.mode=='RANGE' else (1,n)
    if not 1<=a<b<=n:raise ValueError('源帧段不在动作范围内')
    start=max(map(nla.end,targets.values()))+1 if opt.mode=='APPEND' else opt.start
    times=frames(a,b,ratio)
    stop=start+len(times)
    if stop>1048575:raise ValueError('目标帧范围过长')
    cuts={f for k in targets for f in roles[k].get('cuts180',[])}
    breaks={1}|{i+1 for i in range(1,len(times)) if any(times[i-1]+1e-6<k<=times[i]+1e-6 for k in cuts)}
    review=SimpleNamespace(mode='NEW')
    temp={k:v for k,v in specs.items() if k in generic}
    handles=tools175.configure(sc,root,obs,temp,review,1.) if temp else []
    if opt.grip177 and handles:
        auto177.apply(sc,root,handles,folder,review,1.,temporary=True)
    sc.frame_set(max(1,start-1))
    actors=[Actor(k,roles[k],r) for k,r in generic.items()]
    first=actors[0]
    anchor=first.root().translation.copy()
    orient=first.t.matrix_world.to_quaternion()@first.axis
    mean=sum(x.scale for x in actors)/len(actors)
    for x in actors:
        if opt.props:
            x.weapons=[(p,[]) for name,p in obs.items() if name.startswith(PROP) and p.users_collection
                       and p.type in {'CURVE','MESH'} and tools175.group(p,obs)==x.role]
    def ankles():
        out={}
        for f in sorted({sc.frame_start,sc.frame_end,start-1,stop}):
            if start<=f<stop:continue
            sc.frame_set(f)
            for x in actors:
                for s in 'lr':out[x,s,f]=x.ankle(s)
        return out
    before=ankles()
    arp_roles=[k for k in targets if k not in generic]
    if arp_roles:
        # A mixed selection must use the exact same origin as transfer174.
        k=arp_roles[0]
        ref,reference=roles[k],targets[k]
        anchor=nla.root_world(reference).translation.copy()
        orient=reference.matrix_world.to_quaternion()
        mean=sum(nla.height(targets[j])/nla.height(roles[j]) for j in arp_roles)/len(arp_roles)
        sc.frame_set(a)
        origin=nla.root_world(ref).translation.copy()
        if opt.mode=='APPEND':
            q0=(nla.root_world(ref).to_quaternion()@ref.data.bones[nla.ROOT].matrix_local.to_quaternion().inverted()
                @reference.data.bones[nla.ROOT].matrix_local.to_quaternion())
            sc.frame_set(max(1,start-1))
            orient=Quaternion((0,0,1),(nla.root_world(reference).to_quaternion()@q0.inverted()).to_euler('XYZ').z)
    else:
        sc.frame_set(a)
        origin=nla.root_world(first.src).translation.copy()
    if not arp_roles and opt.mode=='APPEND':
        incoming=orient@nla.root_world(first.src).to_quaternion()@first.align['hips']@first.rest['hips']
        sc.frame_set(start-1)
        yaw=(first.root().to_quaternion()@incoming.inverted()).to_euler('XYZ').z
        orient=Quaternion((0,0,1),yaw)@orient
    for f in times:
        whole=math.floor(f+1e-6)
        sc.frame_set(whole,subframe=0. if whole+1 in cuts else max(0.,f-whole))
        for x in actors:x.sample(origin,anchor,orient,mean)
    for x in actors:bake(sc,x,start,times,breaks,undo)
    remaining={k:v for k,v in specs.items() if k not in generic}
    if len(generic)<len(targets):
        arp=SimpleNamespace(mode='RANGE',start=start,first=a,last=b,props=opt.props)
        for k in roles:setattr(arp,k.lower(),None if k in generic else targets.get(k))
        result=nla.transfer(sc,root,obs,arp,undo,ratio,setup=bool(remaining))
    else:
        result=bpy.data.collections.new('MotionSync · 重定向 '+str(start))
        sc.collection.children.link(result)
        sc.collection.children.unlink(root)
    for k in ('ms_auto174','ms174_version','ms_source_fps'):
        if k in root:result[k]=root[k]
    if 'auto177' in root:result['source_grip180']=root['auto177']
    result['actors']=''.join(targets)
    result['target_range']=[start,stop-1]
    result['ms175_first']=a
    result['ms175_last']=b
    for x in actors:inspect_result(sc,result,x,start,breaks)
    after=ankles()
    for key,pos in before.items():
        if (pos-after[key]).length>max(1e-6,key[0].leg*1e-4):
            raise ValueError(f'第 {key[2]} 帧区间外脚踝有偏移，已取消写入')
    return result,remaining
