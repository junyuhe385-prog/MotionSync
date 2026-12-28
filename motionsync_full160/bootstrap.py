from pathlib import Path as P
import os,sys,hashlib,shutil,subprocess,tempfile,json,zipfile
base=P(__file__).resolve().parent
urls={'motion/gv.ckpt':'https://huggingface.co/ryanrudes/gvhmr/resolve/main/gvhmr/gvhmr_siga24_release.ckpt',
'face/face.task':'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
'app/masks.pth':'https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
def fetch(k,p,h):
 p.parent.mkdir(exist_ok=True,parents=True)
 with tempfile.TemporaryDirectory(dir=p.parent) as td:
  q=P(td)/'file'
  subprocess.run(['curl.exe','-q','--proto','=https','-fsSL','--max-time','600','--retry','2','-o',str(q),urls[k]],check=True)
  if sha(q)!=h:raise ValueError('checksum '+k)
  os.replace(q,p)
def main(home,archive,repair):
 home.mkdir(exist_ok=True,parents=True)
 active=home/'active.txt'
 manifest=json.loads((base/'models.json').read_text())
 stage=None
 try:
  if not repair:
   url=os.environ.get('MOTION_BUNDLE_URL','')
   if not archive.exists() and url.startswith('https://') and archive==home/'Engine160.zip':
    print('Downloading private Full archive',flush=True)
    if shutil.disk_usage(home).free<17_000_000_000:raise ValueError('Need 17 GB free')
    tmp=archive.with_suffix('.part')
    result=subprocess.run(['curl.exe','-q','--proto','=https','-fsSL','--retry','2','--max-time','7200','-o',str(tmp),url],stderr=subprocess.DEVNULL)
    if result.returncode or sha(tmp)!=(base/'sha').read_text().strip():
     tmp.unlink(missing_ok=True);raise ValueError('Download failed or wrong build')
    os.replace(tmp,archive)
   print('Verifying 7.22 GB',flush=True)
   if sha(archive)!=(base/'sha').read_text().strip():raise ValueError('Incorrect Engine160.zip')
   current=P(active.read_text('utf8')).parent.parent.resolve() if active.exists() else None
   if current and (current.parent!=home.resolve() or not current.name.startswith('full_')):raise ValueError('Unexpected active path')
   if current and current.is_dir():
    print('Updating existing installation',flush=True)
    target=current
   else:
    if shutil.disk_usage(home).free<9_000_000_000:raise ValueError('Need 9 GB free')
    stage=P(tempfile.mkdtemp(dir=home,prefix='full_'))
    target=stage
   print('Installing Python + GVHMR',flush=True)
   with zipfile.ZipFile(archive) as z:
    if stage:z.extractall(stage)
    else:
     # Only replace verified package files. Keep all run folders and caches.
     for entry in z.infolist():
      if entry.is_dir():continue
      path=target/entry.filename
      if not path.resolve().is_relative_to(target):raise ValueError('Invalid target')
      if path.name=='pyvenv.cfg':continue
      if path.is_file() and path.stat().st_size==entry.file_size:
       import zlib
       crc=0
       with path.open('rb') as f:
        while buf:=f.read(1048576):crc=zlib.crc32(buf,crc)
       if crc==entry.CRC:continue
      path.parent.mkdir(exist_ok=True,parents=True)
      with tempfile.TemporaryDirectory(dir=path.parent) as td:
       tmp=P(td)/'part'
       with z.open(entry) as src,tmp.open('wb') as dst:shutil.copyfileobj(src,dst,1048576)
       os.replace(tmp,path)
   e=target/'engine'
   for part in ('motion','vision'):
    (e/part/'env/pyvenv.cfg').write_text('home = '+str(target/'python')+'\ninclude-system-site-packages = false\nversion_info = 3.12\n',encoding='utf8')
  else:
   e=P(active.read_text('utf8')).parent
   if e.parent.parent.resolve()!=home.resolve() or e.name!='engine':raise ValueError('Invalid installation')
  print('Checking models',flush=True)
  checked=False
  for k,h in manifest.items():
   p=e/k
   if p.is_file() and sha(p)==h:continue
   print('Restoring '+k,flush=True)
   if k in urls:
    try:fetch(k,p,h);continue
    except Exception as ex:print(ex,flush=True)
   if not checked and sha(archive)!=(base/'sha').read_text().strip():raise ValueError('Need original Engine160.zip for '+k)
   checked=True
   p.parent.mkdir(parents=True,exist_ok=True)
   with tempfile.TemporaryDirectory(dir=p.parent) as td:
    with zipfile.ZipFile(archive) as z:q=P(z.extract('engine/'+k,td))
    if sha(q)!=h:raise ValueError(k)
    os.replace(q,p)
  for kind,code in [('vision','import numpy, cv2, onnxruntime'),('motion','import torch,cv2;assert torch.cuda.is_available(),"CUDA unavailable";print(torch.cuda.get_device_name(0))')]:
   subprocess.run([str(e/kind/'env/Scripts/python.exe'),'-I','-c',code],check=True,timeout=100)
  app=e/'app'
  for name in ('neural173.py','observe173.py','fusion173.py','cut173.py','runner173.py','cut178.py','identity178.py','parts178.py','runner178.py','edit179.py','editor179.py','cut179.py','identity179.py','runner179.py','split180.py','ownership180.py','cut180.py','runner180.py','base181.py','identity181.py','cut181.py','runner181.py','legs181.py','hybrid181.py','pair181.py','stance181.py','body181.py','rigid181.py','state181.py','wall181.py','ground181.py','short181.py','legs180.py','hybrid180.py','pair180.py','stance180.py','body180.py','rigid180.py','state180.py','legs179.py','hybrid179.py','pair179.py','stance179.py','body179.py','rigid179.py','hybrid178.py','legs178.py','pair173.py','guard174.py','lance174.py','rigid174.py','axes174.py','guard175.py','guard176.py','body176.py','rigid176.py','bake177.py','body177.py','camera177.py','cut177.py','flow177.py','fuse177.py','hybrid177.py','pair177.py','rigid177.py','scan177.py','shots177.py','flow177.txt','pair176.py','vision176.py','match176.py','prop176.pt','cut176.py','pair175.py','vision175.py','match175.py','body175.py','rigid175.py','prop175.pt','pair174.py','spear173.py','objects172.py','layers172.py','sword171.py','blade170.py','track169.py','bind169.py','prop168.py','bind168.py','support167.py','track166.py','facing163.py','duet160.py','space160.py','bg160.py','mesh135.py','contact160.py','pair.py','refine150.py','job.py'):
   shutil.copyfile(base/'engine1602'/name,app/(name+'.tmp'))
   os.replace(app/(name+'.tmp'),app/name)
  for name in ('preflight.py','pose_batch.py','review_sheet.py','stage_metrics.py','joint98.py','joint162.py','support162.py','repeat162.py','window_solver.py','window_io.py','head_cuda164.py','select164.py','support164.py','bake164.py','kinematics166.py','refine166.py','contact_field.py','field_capture.py','gates167.py','predict167.py','verify167.py','surface173.py','rigid173.py','choose173.py','preserve183.py','contact169.py','solve169.py','impulse169.py','anchors170.py','depth170.py','chain170.py','stage170.py','solve170.py','balance171.py','cohort171.py','inspection171.py','visual172.py','stability172.py','optics172.py','adaptive172.py','lensworld172.py','continuity173.py','geolens173.py','contact173.py','draft174.py','intent174.py','rebind174.py','worldbatch174.py','scout174.py','job.py','cache100.py','bake110.py'):
   shutil.copyfile(base/'engine1602'/name,app/(name+'.tmp'))
   os.replace(app/(name+'.tmp'),app/name)
  cam=app.parent/'world/camera_decouple.py'
  shutil.copyfile(base/'engine1602/camera_decouple.py',cam.with_suffix('.tmp'))
  os.replace(cam.with_suffix('.tmp'),cam)
  tmp=active.with_suffix('.new');tmp.write_text(str(app),encoding='utf8');os.replace(tmp,active)
  stage=None
  if not repair:(home/'bundle.txt').write_text(str(archive),encoding='utf8')
  print('READY',flush=True)
 finally:
  if stage:shutil.rmtree(stage,ignore_errors=True)
if __name__=='__main__':main(P(sys.argv[1]),P(sys.argv[2]),sys.argv[3]=='repair')
