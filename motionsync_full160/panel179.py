import bpy,json,subprocess,hashlib,os
from pathlib import Path

def keyfile(video):
 p=Path(video).resolve()
 signature=[os.path.normcase(str(p)),p.stat().st_size,p.stat().st_mtime_ns]
 return Path.home()/'.motionsync'/'anchors179'/(hashlib.sha256(json.dumps(signature).encode()).hexdigest()+'.json')

def read(video):
 file=keyfile(video)
 return json.loads(file.read_text()) if file.exists() else []

class Edit(bpy.types.Operator):
 bl_idname='msfull160.stick179'
 bl_label='编辑火柴人和身份锚点'
 bl_description='使用此视频最新的双人提取结果。按 S 保存，再执行一次完整提取'
 def execute(self,c):
  s=c.scene.msfull160
  app=Path(bpy.path.abspath(c.window_manager.msfull160_engine))
  video=Path(bpy.path.abspath(s.video)).resolve()
  if video.is_file():
   for marker in sorted(app.glob('run_*/complete'),key=lambda x:x.stat().st_mtime,reverse=True):
    d=marker.parent
    if not all((d/f'take_{k}/stick178.npz').exists() for k in range(2)):continue
    try:cfg=json.loads((d/'config.json').read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):continue
    if Path(cfg['video']).resolve()!=video or marker.stat().st_mtime_ns<video.stat().st_mtime_ns:continue
    path=keyfile(video);path.parent.mkdir(exist_ok=True,parents=True)
    with (d/'editor179.log').open('w') as log:
     subprocess.Popen([str(app.parent/'vision/env/Scripts/python.exe'),str(app/'editor179.py'),str(d),str(path),str(max(1,c.scene.frame_current))],stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return {'FINISHED'}
  self.report({'ERROR'},'请先完成同一视频的双人分镜提取')
  return {'CANCELLED'}
