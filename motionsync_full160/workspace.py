import bpy,os,sys,subprocess
from pathlib import Path
home=Path.home()/'.motionsync/R160'
def active():
 try:return (home/'active.txt').read_text('utf8').strip()
 except OSError:return ''
def bundle():
 try:return (home/'bundle.txt').read_text('utf8').strip()
 except OSError:return ''
def source_frame(sc):
 s=sc.msfull160
 if not s.sync_rate or pair.get('scene')!=sc.as_pointer() or pair.get('path')!=s.video:return max(1,sc.frame_current)
 return max(1,1+round((sc.frame_current-s.origin)*s.sync_rate*sc.render.fps_base/sc.render.fps)+s.offset)
pair={}
views={}
def areas():
 return {a.as_pointer():a for w in bpy.context.window_manager.windows for a in w.screen.areas}
@bpy.app.handlers.persistent
def sync(sc,*args):
 if not pair or bpy.app.background or sc.as_pointer()!=pair['scene']:return
 a=areas().get(pair['left'])
 if not a or a.type!='IMAGE_EDITOR':return
 sp=a.spaces.active
 if not sp.image or sp.image.as_pointer()!=pair['image']:return
 u=sp.image_user
 n=pair['length']
 u.frame_start=sc.msfull160.origin
 u.frame_duration=n
 u.frame_offset=0
 u.frame_current=min(n,source_frame(sc))
 a.tag_redraw()
@bpy.app.handlers.persistent
def clear(*args):
 pair.clear();views.clear()
def view(a,cam=None):
 k=a.as_pointer();v=a.spaces.active;r=v.region_3d
 if cam:
  views.setdefault(k,(v.use_local_camera,v.camera,r.view_perspective,r.view_camera_zoom,tuple(r.view_camera_offset)))
  v.use_local_camera=True;v.camera=cam;r.view_perspective='CAMERA';r.view_camera_zoom=24;r.view_camera_offset=(.133,0)
 elif k in views:
  local,old,p,z,o=views.pop(k)
  v.use_local_camera=local
  if local:v.camera=old
  r.view_perspective=p;r.view_camera_zoom=z;r.view_camera_offset=o
 a.tag_redraw()
def override(c,a):
 return c.temp_override(area=a,region=next(r for r in a.regions if r.type=='WINDOW'))
def compare(c):
 sc=c.scene;s=sc.msfull160
 path=Path(bpy.path.abspath(s.video))
 if not path.is_file():raise ValueError('请选择原视频')
 clip=bpy.data.movieclips.load(str(path),check_existing=True)
 img=bpy.data.images.load(str(path),check_existing=True)
 if img.source!='MOVIE' or clip.fps<=0 or clip.frame_duration<=0:raise ValueError('无法解码，建议转为恒定帧率 MP4')
 a=c.area;screen=c.screen
 left=areas().get(pair.get('left'))
 if left and (left.type!='IMAGE_EDITOR' or pair.get('right')!=a.as_pointer() or not left.spaces.active.image or left.spaces.active.image.as_pointer()!=pair['image']):raise ValueError('请先在原对比视图退出')
 if not left:
  old={q.as_pointer() for q in screen.areas};k=a.as_pointer()
  if a.width<540:raise ValueError('请先放大 3D 窗口')
  with override(c,a):bpy.ops.screen.area_split(direction='VERTICAL',factor=.40)
  parts=sorted([q for q in screen.areas if q.as_pointer()==k or q.as_pointer() not in old],key=lambda q:q.x)
  if len(parts)!=2:raise ValueError('分屏失败')
  left,a=parts
  left.type='IMAGE_EDITOR'
 sp=left.spaces.active;sp.image=img;sp.image_user.use_auto_refresh=True
 s.sync_rate=clip.fps
 pair.update(path=s.video,left=left.as_pointer(),right=a.as_pointer(),scene=sc.as_pointer(),image=img.as_pointer(),length=clip.frame_duration)
 sync(sc)
 if s.preview_cam and s.preview_cam.name in sc.objects:view(a,s.preview_cam)
 def fit():
  l=areas().get(pair.get('left'))
  if l and l.type=='IMAGE_EDITOR':
   with override(bpy.context,l):bpy.ops.image.view_all(fit_view=True)
 bpy.app.timers.register(fit,first_interval=.3)
def close(c):
 left=areas().get(pair.get('left'))
 a=areas().get(pair.get('right'))
 if a and a.type=='VIEW_3D':view(a)
 if left and left.type=='IMAGE_EDITOR' and left.spaces.active.image and left.spaces.active.image.as_pointer()==pair['image']:
  with override(c,left):bpy.ops.screen.area_close()
 pair.clear()
def undo_take(c):
 obj=c.active_object;sc=c.scene
 ad=obj and obj.animation_data
 if not ad or ad.action or len(ad.nla_tracks)<2 or sc.is_nla_tweakmode:raise ValueError('请选择已追加的骨架')
 tracks=ad.nla_tracks
 if not all(t.name.startswith('MS160 | ') and len(t.strips)==1 for t in tracks):raise ValueError('存在其他轨道，已保护')
 tail=tracks[-1].strips[0];act=tail.action
 if not act or list(act.get('ms160_bounds',[]))!=[tail.frame_start,tail.frame_end] or tracks[0].name!='MS160 | Original':raise ValueError('轨道已编辑或未被标记')
 end=act['ms160_old_end'];current=round(tail.frame_end)
 tracks.remove(tracks[-1])
 if len(tracks)==1:
  original=tracks[0].strips[0]
  ad.action=original.action;ad.action_slot=original.action_slot
  tracks.remove(tracks[0])
 if sc.frame_end==current:sc.frame_end=end
 sc.frame_set(min(sc.frame_current,sc.frame_end))
class Tools(bpy.types.Operator):
 bl_idname='msfull160.tools'
 bl_label='对比与轨道管理'
 bl_options={'UNDO'}
 task:bpy.props.StringProperty()
 def execute(self,c):
  s=c.scene.msfull160
  try:
   if self.task=='OPEN':compare(c)
   elif self.task=='CLOSE':close(c)
   elif self.task=='UNDO':undo_take(c)
   elif self.task=='VIEW':
    cam=s.preview_cam or s.source_cam or c.scene.camera
    if not cam or cam.name not in c.scene.objects:raise ValueError('请指定当前场景中的相机')
    view(c.area,cam)
   elif self.task=='RESTORE':view(c.area)
   elif self.task=='ORIGIN':s.origin=c.scene.frame_current;sync(c.scene)
   return {'FINISHED'}
  except Exception as ex:
   self.report({'ERROR'},str(ex));return {'CANCELLED'}
installer=None
status=''
def progress():
 try:
  lines=(home/'install.log').read_text('utf8',errors='replace').splitlines()
  for line in reversed(lines):
   if line.startswith('Restoring '):return '正在恢复 '+line[10:]
   for tag,hint in [('Verifying','校验压缩包'),('Downloading','下载完整包'),('Installing','安装运行环境'),('Checking','检查模型及依赖'),('Updating','更新现有环境')]:
    if line.startswith(tag):return hint
 except OSError:pass
 return '准备中'
def poll():
 global status
 if installer.poll() is None:
  for a in areas().values():
   if a.type=='VIEW_3D':a.tag_redraw()
  return 1.
 if installer.returncode==0:
  bpy.context.window_manager.msfull160_engine=active()
  status='完整引擎及模型验证通过'
 else:status='部署失败，请查看安装日志'
 for a in areas().values():
  if a.type=='VIEW_3D':a.tag_redraw()
class Install(bpy.types.Operator):
 bl_idname='msfull160.install'
 bl_label='安装或修复个人评估引擎'
 repair:bpy.props.BoolProperty()
 def execute(self,c):
  global installer,status
  if getattr(sys.modules[__name__],"trial174",False) or not Path(__file__).with_name("models.json").exists():
   self.report({"ERROR"},"请用本地版配套脚本管理引擎");return {"CANCELLED"}
  from . import proc
  if any(p and p.poll() is None for p in (installer,proc)):return {'CANCELLED'}
  s=c.scene.msfull160
  path=Path(bpy.path.abspath(s.package or bundle())).resolve()
  url=c.window_manager.ms160_link.strip()
  if self.repair and not active():
   self.report({'ERROR'},'请先部署完整引擎');return {'CANCELLED'}
  if not self.repair and not path.is_file() and not url.startswith('https://'):
   self.report({'ERROR'},'请指定本机 Engine160.zip');return {'CANCELLED'}
  if not self.repair and not path.is_file():path=home/'Engine160.zip'
  home.mkdir(parents=True,exist_ok=True)
  py=Path(sys.prefix)/'bin/python.exe'
  env=os.environ.copy();env['MOTION_BUNDLE_URL']=url
  with (home/'install.log').open('wb') as log:
   installer=subprocess.Popen([str(py),'-I',str(Path(__file__).with_name('bootstrap.py')),str(home),str(path),'repair' if self.repair else 'install'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)

  status='正在校验和部署…'
  bpy.app.timers.register(poll,first_interval=1.)
  return {'FINISHED'}
def update(s,c):
 if c and c.scene:sync(c.scene)
def register():
 bpy.app.handlers.frame_change_post.append(sync)
 bpy.app.handlers.load_pre.append(clear)
def unregister():
 clear()
 for group,fn in [(bpy.app.handlers.frame_change_post,sync),(bpy.app.handlers.load_pre,clear)]:
  if fn in group:group.remove(fn)
 if bpy.app.timers.is_registered(poll):bpy.app.timers.unregister(poll)



