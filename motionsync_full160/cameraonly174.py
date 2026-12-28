"""Import isolated, shot-relative camera takes. No actor job or source camera required."""
from pathlib import Path
import json,subprocess,sys,tempfile
import bpy
from mathutils import Matrix
import numpy as np
from .clock174 import switch_frame

_child=None
def busy():
    return _child is not None and _child.poll() is None

def stop():
    if busy():
        if sys.platform=='win32':
            subprocess.run(['taskkill','/PID',str(_child.pid),'/T','/F'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=6)
        else:_child.terminate()

def write_action(ob,times,loc,rot):
    ad=ob.animation_data_create()
    act=bpy.data.actions.new(ob.name+' | Camera')
    ad.action=act
    ad.action_slot=act.slots.new(id_type='OBJECT',name=ob.name)
    for path,values in (('location',loc),('rotation_quaternion',rot)):
        for i,col in enumerate(np.asarray(values).T):
            fc=act.fcurve_ensure_for_datablock(ob,data_path=path,index=i)
            points=fc.keyframe_points
            points.add(len(times))
            points.foreach_set('co',np.column_stack([times,col]).astype('f').ravel())
            for kp in points:kp.interpolation='LINEAR'
            fc.update()


def build(sc,d,start,switch,depth):
    meta=json.loads((d/'shots174.json').read_text('utf8'))
    n=meta['frames']
    w,h=meta['dimensions']
    ratio=sc.render.fps/sc.render.fps_base/meta['fps']
    if not (.05<=ratio<=20 and n>0 and min(w,h)>0 and 0<depth<1.e6):raise ValueError('画幅、深度或帧率无效')
    with np.load(d/'motion174.npz',allow_pickle=False) as data:
        R,C=data['R'],data['center']
    if (R.shape!=(n,3,3) or C.shape!=(n,3) or not np.isfinite(C).all()
        or not np.isfinite(R).all() or np.max(abs(np.linalg.det(R)-1))>1e-4
        or np.max(abs(R@R.transpose(0,2,1)-np.eye(3)))>1.e-4):raise ValueError('相机外参损坏')
    rows=meta['shots']
    bounds=[start-1+switch_frame(s['first'],ratio) for s in rows]+[start-1+switch_frame(n+1,ratio)]
    if not rows or bounds[-1]-1>1048574 or any(a>=b for a,b in zip(bounds,bounds[1:])):
        raise ValueError('帧范围超限或目标帧率导致切点重叠')
    if switch and any(m.camera or m.frame in bounds[:-1] for m in sc.timeline_markers):
        raise ValueError('已有相机绑定或同帧标记，请取消自动切机或更换起点')
    if any(c.get('ms_camera_job')==str(d) for c in sc.collection.children):
        raise ValueError('该任务已导入')
    cam=sc.camera
    created=[];markers=[];actions=[];cameras=[]
    group=bpy.data.collections.new('MotionSync | '+Path(meta['video']).stem+' · 相机')
    try:
        group['ms_camera_job']=str(d)
        group['ms_source_fps']=meta['fps']
        group['ms_source_size']=[w,h]
        group['ms_depth_reference']=depth
        group['ms_scale']='per shot, non-metric'
        # Blender camera looks down -Z. CV axes are right/down/forward.
        basis=np.array([[1.,0,0],[0,0,1],[0,-1,0]])
        flip=np.diag([1.,-1.,-1.])
        previous=0
        for j,shot in enumerate(rows):
            lo,hi=shot['first']-1,shot['last']
            mm=36.*shot['focal_px']/max(w,h)
            if not (lo==previous and lo<hi<=n and 1<=mm<=5000):raise ValueError('分镜不连续或焦距异常')
            previous=hi
            name=f'MS {j+1:03} | {bounds[j]}–{bounds[j+1]-1} | {mm:.1f} mm'
            data=bpy.data.cameras.new(name)
            cameras.append(data)
            data.sensor_width=36.
            data.sensor_height=36.
            data.sensor_fit='VERTICAL' if h>w else 'HORIZONTAL'
            data.lens=mm
            data.display_size=.18
            ob=bpy.data.objects.new(name,data)
            created.append(ob)
            group.objects.link(ob)
            ob.rotation_mode='QUATERNION'
            ob['ms_camera174']=True
            ob['first']=bounds[j]
            ob['last']=bounds[j+1]-1
            for k,v in shot.items():ob['ms_'+k]=v
            rot=[]
            for r in R[lo:hi]:
                q=Matrix(basis@r.T@flip).to_quaternion()
                if rot and np.dot(q,rot[-1])<0:q.negate()
                rot.append(tuple(q))
            loc=C[lo:hi]@basis.T*depth
            times=start+np.arange(lo,hi)*ratio
            write_action(ob,times,loc,rot)
            actions.append(ob.animation_data.action)
        if previous!=n:raise ValueError('末镜缺失')
        sc.collection.children.link(group)
        if switch:
            for f,o in zip(bounds,created):
                marker=sc.timeline_markers.new(o.name,frame=f)
                markers.append(marker)
                marker.camera=o
            sc.camera=next((o for o in created if o['first']<=sc.frame_current<=o['last']),created[0])
        if h>w and switch and getattr(getattr(sc,'ms174',None),'portrait',True):
            sc.render.resolution_x,sc.render.resolution_y=int(w),int(h)
            sc.render.pixel_aspect_x=sc.render.pixel_aspect_y=1.
        return group
    except Exception:
        for m in markers:sc.timeline_markers.remove(m)
        for o in created:
            if o.animation_data and o.animation_data.action and o.animation_data.action not in actions:
                actions.append(o.animation_data.action)
            bpy.data.objects.remove(o,do_unlink=True)
        for obj in cameras:bpy.data.cameras.remove(obj)
        for act in actions:
            if not act.users:bpy.data.actions.remove(act)
        bpy.data.collections.remove(group)
        sc.camera=cam
        raise


class Extract(bpy.types.Operator):
    bl_idname='msfull160.cameraonly174'
    bl_label='仅提取摄像机与切镜'
    bl_description='分析视频并在当前场景新增独立镜头，逐镜相对坐标，不运行人物提取。Esc 停止'
    bl_options={'UNDO'}

    def execute(self,c):
        global _child
        from . import absolute,assembly174,review,proc
        if busy() or assembly174.scouting() or review.active() or (proc and proc.poll() is None):
            self.report({'ERROR'},'请先等待当前任务结束')
            return {'CANCELLED'}
        sc=c.scene
        s=sc.msfull160
        self.original=sc.as_pointer()
        self.video=absolute(s.video)
        engine=absolute(c.window_manager.msfull160_engine)
        py=engine.parent/'vision/env/Scripts/python.exe'
        worker=engine/'cameraonly174.py'
        self.camera_settings=(s.cam_start174,s.cam_switch174,s.cam_depth174)
        if not all(p.is_file() for p in (self.video,py,worker)):
            self.report({'ERROR'},'请选择本地视频并检查 R174.6 相机引擎')
            return {'CANCELLED'}
        if s.cam_switch174 and any(m.camera for m in sc.timeline_markers):
            self.report({'ERROR'},'已有相机绑定，请取消自动切机')
            return {'CANCELLED'}
        if s.calibrate172=='PIXELS' and s.focal172<=0:
            self.report({'ERROR'},'请输入已知焦距（像素）')
            return {'CANCELLED'}
        cfg=dict(calibrate172=s.calibrate172,focal172=s.focal172,geo173=s.cam_geo174)
        try:
            self.d=Path(tempfile.mkdtemp(prefix='camera_',dir=engine))
            with (self.d/'run.log').open('wb') as out:
                _child=self.child=subprocess.Popen([str(py),str(worker),str(self.d),str(self.video),json.dumps(cfg)],
                   stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except OSError as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        if bpy.app.background:
            self.child.wait()
            return self.finish(c)
        self.timer=c.window_manager.event_timer_add(.3,window=c.window)
        c.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self,c,e):
        if e.type=='ESC':
            self.cancel(c)
            return {'CANCELLED'}
        if e.type!='TIMER' or self.child.poll() is None:return {'PASS_THROUGH'}
        c.window_manager.event_timer_remove(self.timer)
        return self.finish(c)

    def cancel(self,c):
        if self.child is _child:stop()
        c.window_manager.event_timer_remove(self.timer)

    def finish(self,c):
        from . import absolute
        try:
            sc=c.scene
            s=sc.msfull160
            if self.child.returncode:raise ValueError('反求失败，查看 '+str(self.d/'run.log'))
            if self.original!=sc.as_pointer() or absolute(s.video)!=self.video:raise ValueError('场景或视频已换，未自动导入')
            meta=json.loads((self.d/'shots174.json').read_text('utf8'))
            group=build(sc,self.d,*self.camera_settings)
            s.cam_status174=f"{len(group.objects)} 镜 · {meta['fallback']} 镜估算回退 · {meta['seconds']:.1f} 秒"
            s.cam_log174=str(self.d)
            self.report({'INFO'},s.cam_status174)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}


def draw(b,s,enabled):
    box=b.box()
    box.label(text='独立反求 · 不提取人物',icon='CAMERA_DATA')
    box.prop(s,'video')
    box.prop(s,'calibrate172')
    if s.calibrate172=='PIXELS':box.prop(s,'focal172')
    if s.calibrate172=='AUTO':box.prop(s,'cam_geo174')
    box.prop(s,'cam_start174')
    box.prop(s,'cam_switch174')
    if s.cam_switch174:box.prop(bpy.context.scene.ms174,'portrait')
    if s.pro:box.prop(s,'cam_depth174')
    box.label(text='逐镜相对位移 · 无可靠视差时仅旋转')
    row=box.row()
    row.enabled=enabled and not busy()
    row.operator(Extract.bl_idname,icon='CAMERA_DATA')
    if busy():box.label(text='正在反求 · Esc 取消',icon='TIME')
    if s.cam_status174:
        box.label(text=s.cam_status174)
        box.operator('wm.path_open',text='打开分镜报告目录').filepath=s.cam_log174
