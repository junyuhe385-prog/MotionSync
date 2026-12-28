import bpy,json,subprocess,tempfile,os
from pathlib import Path
from mathutils import Quaternion
import numpy as np
def choose(r):
    hard=[];flag=[]
    for i in r['cuts']:
        hit,span,count=r['matches'].get(str(i),[0,0,0])
        v=r['delta'][i];other=[q for q in r['delta'][max(0,i-5):i]+r['delta'][i+1:i+6] if q>2]
        jump=v/max(8.,float(np.median(other or [1.])))
        if min(r['texture'][i-1:i+1])<5 or (hit>=12 and hit/max(1,count)>.045 and span>68):continue
        if sum(t>38 for t in r["delta"][max(0,i-4):i+6])>=7 and jump<2.3:continue
        if hit>=8 and v<50:continue
        if v>40 and (jump>1.48 or (hit<4 and jump>1.12)) or v>21 and jump>2.55 and hit<6:
            if hard and i-hard[-1]<max(4,int(.26*r['fps'])):continue
            hard.append(i)
            if jump<1.5 or hit>8:flag.append(i)
    return hard,flag

def build(c,report):
    sc=c.scene;settings=sc.msfull160;src=settings.source_cam or sc.camera
    if not src or src.type!='CAMERA' or src.data.type not in ('PERSP','ORTHO') or src.get('ms_cut176'):raise ValueError('请选择原始反求相机')
    if any(m.camera for m in sc.timeline_markers):raise ValueError('时间轴已有绑定相机，请先还原或在副本操作')
    start,end=sc.frame_start,sc.frame_end
    if len(report['delta'])!=end-start+1 or abs(report['fps']-sc.render.fps/sc.render.fps_base)>.025:raise ValueError('帧范围或帧率与视频不一致')
    cuts,flags=choose(report)
    manual=[m.frame-start for m in sc.timeline_markers if m.name.startswith('CUT+') and start<m.frame<=end]
    omit=[m.frame-start for m in sc.timeline_markers if m.name.startswith('CUT-')]
    cuts=sorted(set([0]+[n for n in cuts if all(abs(n-f)>1 for f in omit+manual)]+manual))
    old=sc.frame_current;sub=sc.frame_subframe;created=[];markers=[];summary=[]
    collection=bpy.data.collections.new('MotionSync | Shot Cameras')
    sc.collection.children.link(collection);collection['ms_cut176']=True
    try:
        for idx,(lo,hi) in enumerate(zip(cuts,cuts[1:]+[end-start+1]),1):
            name=f'MS{idx:03}  {lo+start}-{hi+start-1}'
            cam=bpy.data.objects.new(name,bpy.data.cameras.new(name));created.append(cam);collection.objects.link(cam)
            cam['ms_cut176']=True;cam['source']=src.name;cam['first']=int(start+lo);cam['last']=int(start+hi-1)
            cam.rotation_mode='QUATERNION';cam.data.display_size=.12
            last=None
            for t in range(start+lo,start+hi):
                sc.frame_set(t);ev=src.evaluated_get(c.evaluated_depsgraph_get())
                pos,q,scale=ev.matrix_world.decompose()
                if last and q.dot(last)<0:q.negate()
                last=q.copy();cam.location=pos;cam.rotation_quaternion=q;cam.scale=scale
                for field in ('location','rotation_quaternion','scale'):cam.keyframe_insert(data_path=field,frame=t)
                data=cam.data;data.type=ev.data.type;data.sensor_fit=ev.data.sensor_fit
                for field in ('lens','shift_x','shift_y','sensor_width','sensor_height','ortho_scale','clip_start','clip_end'):
                    setattr(data,field,getattr(ev.data,field));data.keyframe_insert(data_path=field,frame=t)
            for obj in (cam,cam.data):
                for layer in obj.animation_data.action.layers:
                    for strip in layer.strips:
                        for bag in strip.channelbags:
                            for curve in bag.fcurves:
                                for pt in curve.keyframe_points:pt.interpolation='LINEAR'
            summary.append([idx,int(lo+start),int(hi+start-1),name,lo in flags])
        for cam,row in zip(created,summary):
            mark=sc.timeline_markers.new(row[3]+(' ?' if row[-1] else ''),frame=row[1]);markers.append(mark);mark.camera=cam
        settings.source_cam=src;sc.camera=next((x for x in created if x['first']<=old<=x['last']),created[0])
        sc['shot_table176']=json.dumps(summary)
        return summary
    except Exception:
        for m in markers:sc.timeline_markers.remove(m)
        for ob in created:
            data=ob.data;bpy.data.objects.remove(ob,do_unlink=True);bpy.data.cameras.remove(data)
        bpy.data.collections.remove(collection);sc.camera=src
        raise
    finally:sc.frame_set(old,subframe=sub)

def export(c,path):
    sc=c.scene;cams=[m for m in sc.timeline_markers if m.camera and m.camera.get('ms_cut176')]
    if not cams:raise ValueError('请先生成分镜')
    if path.suffix.lower()!='.blend' or path.exists() or not path.parent.is_dir():raise ValueError('请选择未占用的 .blend 文件路径')
    dst=bpy.data.scenes.new('MotionSync Shots')
    try:
        dst.frame_start=sc.frame_start;dst.frame_end=sc.frame_end
        for field in ('fps','fps_base','resolution_x','resolution_y','resolution_percentage','pixel_aspect_x','pixel_aspect_y'):setattr(dst.render,field,getattr(sc.render,field))
        for m in sorted(cams,key=lambda x:x.frame):
            dst.collection.objects.link(m.camera);dst.timeline_markers.new(m.name,frame=m.frame).camera=m.camera
        dst.camera=min(cams,key=lambda x:x.frame).camera
        dst['shot_table176']=sc['shot_table176'];dst.frame_set(sc.frame_start)
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            out=Path(td)/'cams.blend';bpy.data.libraries.write(str(out),{dst},fake_user=True,compress=True);os.link(out,path)
    finally:bpy.data.scenes.remove(dst)


class ShotTools(bpy.types.Operator):
    bl_idname='msfull160.shots176'
    bl_label='MotionSync 分镜'
    bl_options={'REGISTER','UNDO'}
    task:bpy.props.EnumProperty(items=[('SCAN','识别分镜','从视频第一帧开始，场景时长不可超过视频'),('UNDO','解除分镜绑定','保留分镜相机与原始反求相机'),('EXPORT','导出分镜','导出独立时间轴及相机')])
    def execute(self,c):
        try:
            sc=c.scene;s=sc.msfull160
            if self.task=='EXPORT':export(c,Path(bpy.path.abspath(s.camera_file)).resolve())
            elif self.task=='UNDO':
                for m in list(sc.timeline_markers):
                    if m.camera and m.camera.get('ms_cut176'):sc.timeline_markers.remove(m)
                if s.source_cam:sc.camera=s.source_cam
                if 'shot_table176' in sc:del sc['shot_table176']
            else:
                from . import workspace
                if any(m.camera for m in sc.timeline_markers):raise ValueError('已存在相机绑定，先解除分镜或另存副本')
                clip=Path(bpy.path.abspath(s.video));py=Path(workspace.active()).parent/'vision/env/Scripts/python.exe'
                if not clip.is_file() or not py.is_file():raise ValueError('请确认原视频和本地完整引擎路径')
                if not (s.source_cam or sc.camera):raise ValueError('请指定反求相机')
                self.tmp=tempfile.TemporaryDirectory();self.out=Path(self.tmp.name)/'cuts.json'
                self.scene=sc;self.key=(s.video,sc.frame_start,sc.frame_end,s.source_cam or sc.camera)
                self.worker=subprocess.Popen([str(py),str(Path(__file__).with_name('shot_scan176.py')),str(clip),str(sc.frame_end-sc.frame_start+1),str(self.out)],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                self.timer=c.window_manager.event_timer_add(.6,window=c.window)
                c.window_manager.modal_handler_add(self);self.report({'INFO'},'正在分析相机切点，Esc 可终止')
                return {'RUNNING_MODAL'}
            return {'FINISHED'}
        except Exception as e:self.report({'ERROR'},str(e));return {'CANCELLED'}
    def cancel(self,c):
        if self.worker.poll() is None:self.worker.kill();self.worker.wait()
        c.window_manager.event_timer_remove(self.timer);self.tmp.cleanup()
    def modal(self,c,event):
        if event.type=='ESC':self.cancel(c);return {'CANCELLED'}
        if event.type!='TIMER' or self.worker.poll() is None:return {'PASS_THROUGH'}
        try:
            sc=c.scene;s=sc.msfull160
            if sc!=self.scene or self.key!=(s.video,sc.frame_start,sc.frame_end,s.source_cam or sc.camera):raise ValueError('输入已更改，请重新分析')
            if self.worker.returncode:raise ValueError('分镜分析失败，请检查视频时长和引擎环境')
            table=build(c,json.loads(self.out.read_text()))
            self.report({'INFO'},f'已生成 {len(table)} 台相机，时间轴 ? 表示建议复核')
            return {'FINISHED'}
        except Exception as e:self.report({'ERROR'},str(e));return {'CANCELLED'}
        finally:self.cancel(c)

