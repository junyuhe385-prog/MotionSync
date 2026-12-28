"""Blender 5.3 non-destructive take assembly and evaluated camera export."""
import bpy, math, json, hashlib, os, tempfile
from pathlib import Path
from mathutils import Matrix
from . import core

def ensure(ok,reason):
    if not ok:raise ValueError(reason)

def source(s):
    if s.append_file:
        return Path(bpy.path.abspath(s.append_file)).resolve()
    ensure(s.result,'先提取第二段视频或指定 actor.npz')
    root=Path(bpy.path.abspath(s.result)).resolve()
    ensure((root/'complete').is_file(),'提取尚未完成')
    return root/('take_'+(s.actor if s.dual else '0'))/'actor.npz'

def align(scene,obj,bone,action,end,count):
    ad=obj.animation_data
    scene.frame_set(end)
    last=bone.matrix.copy()
    old=ad.action
    slot=ad.action_slot
    nla=ad.use_nla
    try:
        ad.use_nla=False
        ad.action=action
        ad.action_slot=action.slots[0]
        scene.frame_set(1)
        first=bone.matrix.copy()
        rel=last.to_3x3()@first.to_3x3().transposed()
        yaw=math.atan2(rel[1][0]-rel[0][1],rel[0][0]+rel[1][1])
        move=Matrix.Translation(last.translation)@Matrix.Rotation(yaw,4,'Z')@Matrix.Translation(-first.translation)
        keys=[]
        for k in range(1,count+1):
            scene.frame_set(k)
            mat=bone.matrix.copy()
            base=mat@bone.matrix_basis.inverted()
            aligned=base.inverted()@move@mat
            q=aligned.to_quaternion()
            if keys and q.dot(keys[-1][1])<0:q.negate()
            keys.append((aligned.translation,q))
        channels=[bone.path_from_id(p) for p in ('location','rotation_quaternion')]
        seen=set()
        for f in action.layers[0].strips[0].channelbags[0].fcurves:
            if f.data_path not in channels:continue
            j=channels.index(f.data_path)
            seen.add((j,f.array_index))
            for p in f.keyframe_points:
                k=round(p.co.x)
                ensure(1<=k<=count,'根骨帧范围不匹配')
                delta=keys[k-1][j][f.array_index]-p.co.y
                p.co.y+=delta
                p.handle_left.y+=delta
                p.handle_right.y+=delta
            f.update()
        ensure(len(seen)==7,'动作缺少根骨位置或四元数通道')
    finally:
        ad.action=old
        if slot:ad.action_slot=slot
        ad.use_nla=nla
        scene.frame_set(end)

def append(c):
    sc=c.scene;s=sc.msfull160;obj=c.active_object
    ensure(obj and obj.type=='ARMATURE' and obj.mode=='OBJECT','请在物体模式选中已带动画的骨架')
    ad=obj.animation_data
    ensure(ad and ad.use_nla and not sc.is_nla_tweakmode,'需要已有动作并退出 NLA 编辑状态')
    first=not len(ad.nla_tracks)
    if first:
        ensure(ad.action and ad.action_slot,'缺少原动作')
        ensure(ad.action_blend_type=='REPLACE' and ad.action_influence==1,'暂不支持混合中的活动动作')
        end=math.ceil(ad.action.frame_range[1])
    else:
        ensure(not ad.action and all(t.name.startswith('MS160 | ') and not t.mute and not t.is_solo and len(t.strips)==1 for t in ad.nla_tracks),'存在其他 NLA 或活动动作，请先整理轨道')
        end=round(max(t.strips[0].frame_end for t in ad.nla_tracks))
    path=source(s)
    ensure(path.name=='actor.npz' and path.is_file(),'请选择完整提取结果中的 actor.npz')
    arp='c_root_master.x' in obj.pose.bones
    names=core.arp if arp else core.names+core.extra
    ensure(all(k in obj.pose.bones for k in names),'需要匹配的 MotionSync ARP 或 22 骨骨架')
    root=obj.pose.bones[names[0]]
    ensure(root.rotation_mode=='QUATERNION','根骨需要四元数模式')
    ensure(end>=1,'当前动作结束帧无效')
    files=[path]
    if arp:files.append(path.with_suffix('.blend'))
    for f in files:ensure(f.is_file(),'缺少 '+f.name)
    ready=path.parent/'ready'
    if ready.exists():
        manifest=json.loads(ready.read_text('utf8'))
        for f in files:ensure(hashlib.sha256(f.read_bytes()).hexdigest()==manifest[f.name],'结果校验失败 '+f.name)
    ir,fps,x,r=core.load(path)
    ensure(ir and len(x)>1,'需要有效的 IR 数据')
    scale=sc.render.fps/sc.render.fps_base/fps
    ensure(.0001<=scale<=1000 and end+1+scale*(len(x)-1)<1048574,'超出 Blender 帧范围')
    original,slot=ad.action,ad.action_slot
    frame,last=sc.frame_current,sc.frame_end
    tracks=[];action=None;done=False
    try:
        if arp:
            with bpy.data.libraries.load(str(files[1]),link=False) as (src,dst):
                clips=[k for k in src.actions if k.startswith('MotionSync ') and 'take_' in k]
                ensure(len(clips)==1,'未找到唯一的完整角色动作')
                dst.actions=clips
            action=dst.actions[0]
        else:
            ensure(all(obj.pose.bones[k].rotation_mode=='QUATERNION' for k in names),'独立骨架旋转模式已改变')
            action=bpy.data.actions.new('MS160 next')
            action.slots.new(id_type='OBJECT',name=obj.name)
            ad.action=action;ad.action_slot=action.slots[0]
            core.independent(obj,action,x,r)
            ad.action=original
            if slot:ad.action_slot=slot
        ensure(len(action.slots)==1 and tuple(action.frame_range)==(1.,float(len(x))),'源动作与数据帧数不一致')
        action.name='MS160 | '+str(end+1)+' | '+path.parent.name
        align(sc,obj,root,action,end,len(x))
        def add(clip,start,slot,label):
            track=ad.nla_tracks.new(prev=ad.nla_tracks[-1]) if len(ad.nla_tracks) else ad.nla_tracks.new()
            tracks.append(track);track.name='MS160 | '+label
            strip=track.strips.new(label,start,clip)
            strip.action_slot=slot
            strip.extrapolation='HOLD_FORWARD'
            return strip
        if first:
            ad.action=None
            add(original,int(original.frame_range[0]),slot,'Original')
        strip=add(action,end+1,action.slots[0],str(end+1))
        strip.scale=scale
        strip.blend_in=min(s.transition,max(0,strip.frame_end-strip.frame_start-1))
        sc.frame_end=max(last,round(strip.frame_end))
        sc.frame_set(end+1)
        action['ms160_bounds']=[strip.frame_start,strip.frame_end]
        action['ms160_old_end']=last
        done=True
        return f'追加 {end+1} 至 {round(strip.frame_end)} 帧，过渡 {strip.blend_in:g} 帧'
    finally:
        if not done:
            for tr in reversed(tracks):ad.nla_tracks.remove(tr)
            ad.action=original
            if slot:ad.action_slot=slot
            if action and not action.users:bpy.data.actions.remove(action)
            sc.frame_end=last;sc.frame_set(frame)

def camera(c,export):
    sc=c.scene;s=sc.msfull160
    src=s.source_cam or sc.camera
    ensure(src and src.type=='CAMERA','请先打开含反求相机的 actor.blend 并选用相机')
    ensure(src.data.type in ('PERSP','ORTHO'),'只支持透视和正交相机')
    if export:
        ensure(s.camera_file,'请选择输出 .blend 文件')
        path=Path(bpy.path.abspath(s.camera_file)).resolve()
        ensure(path.suffix.lower()=='.blend' and path.parent.is_dir(),'路径或后缀无效')
        ensure(not path.exists(),'已存在同名文件，请换新文件名')
    frame=sc.frame_current;sub=sc.frame_subframe
    dest=bpy.data.scenes.new('MotionSync Camera') if export else sc
    cam=bpy.data.objects.new('MS160 Solved',bpy.data.cameras.new('MS160 Lens'))
    dest.collection.objects.link(cam)
    ok=False
    try:
        if export:
            dest.camera=cam;dest.frame_start=sc.frame_start;dest.frame_end=sc.frame_end
            for prop in ('fps','fps_base','resolution_x','resolution_y','resolution_percentage','pixel_aspect_x','pixel_aspect_y'):
                setattr(dest.render,prop,getattr(sc.render,prop))
        cam.rotation_mode='QUATERNION'
        cam.data.type=src.data.type
        cam.data.sensor_fit=src.data.sensor_fit
        cam.data.display_size=src.data.display_size
        prev=None
        for k in range(sc.frame_start,sc.frame_end+1):
            sc.frame_set(k)
            ev=src.evaluated_get(c.evaluated_depsgraph_get())
            pos,q,size=ev.matrix_world.decompose()
            if prev and q.dot(prev)<0:q.negate()
            cam.location,cam.rotation_quaternion,cam.scale=pos,q,size
            prev=q
            for channel in ('location','rotation_quaternion','scale'):cam.keyframe_insert(data_path=channel,frame=k)
            for channel in ('lens','shift_x','shift_y','sensor_width','sensor_height','ortho_scale','clip_start','clip_end'):
                setattr(cam.data,channel,getattr(ev.data,channel))
                cam.data.keyframe_insert(data_path=channel,frame=k)
        if export:
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                tmp=Path(folder)/'camera.blend'
                bpy.data.libraries.write(str(tmp),{dest},fake_user=True,compress=True)
                os.link(tmp,path)
        if not export:s.preview_cam=cam
        ok=True
        return ('已导出独立相机文件' if export else '已克隆 '+cam.name)+f'，共 {sc.frame_end-sc.frame_start+1} 帧'
    finally:
        if export or not ok:
            data=cam.data
            actions=[x.animation_data.action.name for x in (cam,data) if x.animation_data and x.animation_data.action]
            bpy.data.objects.remove(cam,do_unlink=True)
            bpy.data.cameras.remove(data)
            for act in actions:
                if act in bpy.data.actions and not bpy.data.actions[act].users:bpy.data.actions.remove(bpy.data.actions[act])
        if export:bpy.data.scenes.remove(dest)
        sc.frame_set(frame,subframe=sub)

class MS160Sequence(bpy.types.Operator):
    bl_idname='msfull160.sequence'
    bl_label='动作与相机'
    bl_options={'UNDO'}
    task:bpy.props.EnumProperty(items=[('APPEND','追加',''),('CLONE','克隆',''),('EXPORT','导出','')])
    def execute(self,c):
        try:
            msg=append(c) if self.task=='APPEND' else camera(c,self.task=='EXPORT')
            self.report({'INFO'},msg)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}

