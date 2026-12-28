"""Blender controls for optional shot review and non-destructive ID swaps."""
from pathlib import Path
import bpy,json,os,subprocess,tempfile
from . import panel179
from functools import lru_cache

@lru_cache(maxsize=3)
def read_index(path,mtime):
    return json.loads(path.read_text(encoding='utf8'))['shots']

process=None
def active():
    return process is not None and process.poll() is None

def paths(c):
    s=c.scene.msfull160
    return Path(bpy.path.abspath(c.window_manager.msfull160_engine)).resolve(),Path(bpy.path.abspath(s.video)).resolve()

def auto(s):
    return bool(s.guard171 and s.auto_pair171 and s.dual and s.count140==2 and s.fight173
                and not s.local140 and s.vision175 and s.joint176 and s.dual177 and s.id178
                and s.id179 and s.id180 and s.id181 and not s.target[2] and not s.partner[2])

def key(s,video):
    st=video.stat()
    return [os.path.normcase(str(video)),st.st_size,st.st_mtime_ns,s.start,list(s.target),list(s.partner),panel179.read(video),s.guard171,auto(s),s.inspect171,s.weaponA174,s.weaponB174,s.use_cuda_pose,s.bare171,s.guard172]

def load(c):
    s=c.scene.msfull160
    if not s.review_dir:return None
    app,video=paths(c)
    d=Path(s.review_dir).resolve()
    if d.parent!=app or not d.name.startswith('review_') or not (d/'ready.json').exists():return None
    try:
        if json.loads((d/'ui_key.json').read_text(encoding='utf8'))!=key(s,video):return None
        index=d/'review.json'
        return read_index(index,index.stat().st_mtime_ns)
    except (OSError,ValueError,KeyError):return None

def swap_ids(s):
    return set(json.loads(s.swap_shots))

def configure(c,cfg):
    s=c.scene.msfull160
    enabled=bool(s.guard171 and s.guard172)
    if enabled and s.calibrate172=='PIXELS' and s.focal172<=0:
        raise ValueError('请输入原视频像素焦距，或使用背景自动标定')
    cfg.update(quality=s.motion_quality,cuda_batch=s.use_cuda_pose,guard172=enabled,
               calibrate172=s.calibrate172,focal172=float(s.focal172),geo173=bool(enabled and (getattr(s,"fast_geo174",False) if s.motion_quality=="FAST" else s.geo173)))
    shots=load(c)
    if shots is None:
        if swap_ids(s):raise ValueError('预审输入已改变，请重新分析或清除预审纠正')
        return
    cfg['review_dir']=s.review_dir
    intervals=[]
    for idx in sorted(swap_ids(s)):
        if not 1<=idx<=len(shots):raise ValueError('镜头编号已失效，请清除预审纠正')
        shot=shots[idx-1]
        intervals.append([shot['first'],shot['last']])
    cfg['swap_intervals']=intervals

def refresh():
    for window in bpy.context.window_manager.windows:
        for a in window.screen.areas:
            if a.type=='VIEW_3D':a.tag_redraw()
    return 2.0 if active() else None

def overlap_frames(scene):
    return sorted({m.frame for m in scene.timeline_markers if m.name.startswith('Mesh overlap /')})

class Overlap(bpy.types.Operator):
    bl_idname='msfull160.overlap_jump'
    bl_label='跳转到网格相交区间起点'
    bl_description='仅定位到求解时的标记。正常接触也可能被标记，手工修帧后需要重新核查'
    back:bpy.props.BoolProperty(default=False)
    support:bpy.props.BoolProperty(default=False)
    def execute(self,c):
        frames=(sorted({m.frame for m in c.scene.timeline_markers if m.name.startswith('Support /')})
                if self.support else overlap_frames(c.scene))
        if not frames:return {'CANCELLED'}
        now=c.scene.frame_current
        if self.back:
            target=next((f for f in reversed(frames) if f<now),frames[-1])
        else:
            target=next((f for f in frames if f>now),frames[0])
        c.scene.frame_set(target)
        return {'FINISHED'}

class Review(bpy.types.Operator):
    bl_idname='msfull160.review_shots'
    bl_label='双人分镜预审'
    action:bpy.props.StringProperty(default='START')
    def execute(self,c):
        global process
        s=c.scene.msfull160
        app,video=paths(c)
        if self.action=='CLEAR':
            s.review_dir='';s.swap_shots='[]';return {'FINISHED'}
        if self.action=='START':
            if swap_ids(s):
                self.report({'ERROR'},'预审有未清除的交换，请先取消交换或清除预审引用');return {'CANCELLED'}
            if active() or not video.is_file() or not (app/'preflight.py').is_file():
                self.report({'ERROR'},'检查视频与引擎，或等待当前预审结束');return {'CANCELLED'}
            if not auto(s) and (not min(s.target[2],s.partner[2]) or list(s.target)==list(s.partner)):
                self.report({'ERROR'},'先在同一帧框选两个人物');return {'CANCELLED'}
            d=Path(tempfile.mkdtemp(prefix='review_',dir=app))
            cfg=dict(video=str(video),targets=[list(s.target),list(s.partner)],start=s.start,edits179=panel179.read(video),
                     guard171=s.guard171,guard172=s.guard172,auto_pair171=auto(s),inspect171=s.inspect171,dual177=True,id181=True,
                     weaponA174=s.weaponA174,weaponB174=s.weaponB174,cuda_batch=s.use_cuda_pose,swap_intervals=[])
            if s.bare171:cfg.update(weaponA174='NONE',weaponB174='NONE',bare171=True)
            if s.review_dir:cfg['review_dir']=s.review_dir
            (d/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            (d/'ui_key.json').write_text(json.dumps(key(s,video)),encoding='utf8')
            with (d/'review.log').open('wb') as log:
                process=subprocess.Popen([str(app.parent/'vision/env/Scripts/python.exe'),'-u',str(app/'review_sheet.py'),str(d),str(app)],cwd=app.parent,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            s.review_dir=str(d);s.review_index=1;s.swap_shots='[]'
            if not bpy.app.timers.is_registered(refresh):bpy.app.timers.register(refresh)
            return {'FINISHED'}
        shots=load(c)
        if not shots:return {'CANCELLED'}
        if self.action=='SHEET':
            return bpy.ops.wm.path_open(filepath=str(Path(s.review_dir)/'index.html'))
        idx=min(s.review_index,len(shots))
        if self.action=='NEXT':
            idx=next((j+1 for j in [*range(idx,len(shots)),*range(idx)] if shots[j]['risk']),idx)
        s.review_index=idx
        shot=shots[idx-1]
        if self.action=='SWAP':
            swaps=swap_ids(s);swaps.symmetric_difference_update({idx})
            s.swap_shots=json.dumps(sorted(swaps))
        elif self.action in ('JUMP','NEXT'):
            c.scene.frame_set((shot['first_risk'] if self.action=='NEXT' else 0) or shot['frame'])
        return {'FINISHED'}

def draw(b,c,running):
    s=c.scene.msfull160
    b.prop(s,'guard171')
    if s.guard171:
        b.prop(s,'guard172')
        if s.guard172:
            b.prop(s,'calibrate172')
            if s.calibrate172=='PIXELS':
                b.prop(s,'focal172')
                b.label(text='像素焦距 = 宽度 px × 焦距 mm / 感光宽 mm')
            elif s.calibrate172=='AUTO':
                b.prop(s,'fast_geo174' if s.motion_quality=='FAST' else 'geo173')
                b.label(text='背景不足时保留估值，请核对尺度')
            stored=c.scene.get('MS172_optics')
            if isinstance(stored,str):
                try:
                    m=json.loads(stored)
                    label={'geocalib':'GeoCalib','manual':'手动','background':'背景标定','fallback':'回退估算'}
                    rows=m.get('shots',[])
                    frame=c.scene.frame_current-c.scene.frame_start+1
                    item=next((v for v in rows if v['first']<=frame<=v['last']),m)
                    if rows:
                        unknown=sum(v.get('source')=='fallback' for v in rows)
                        b.label(text=f"回退镜头  {unknown} / {len(rows)}",icon='INFO' if unknown else 'CHECKMARK')
                    b.label(text=f"当前镜头  {label[item['source']]}  {float(item['focal_px']):.1f} px")
                except (KeyError,ValueError,TypeError,OverflowError,AttributeError):
                    b.label(text="本场景的标定记录不完整")
        b.prop(s,'auto_pair171')
        if auto(s):b.label(text='参考帧左侧为 A，右侧为 B')
        elif s.auto_pair171:b.label(text='已框选，优先使用手动目标')
    b.prop(s,'inspect171')
    b.prop(s,'motion_quality')
    if s.pro:b.prop(s,'use_cuda_pose')
    row=b.row();row.enabled=not running and not active() and not swap_ids(s)
    row.operator(Review.bl_idname,text='分镜与身份预审（可选）',icon='VIEWZOOM')
    if active():
        b.label(text='正在分析分镜和双人身份…',icon='TIME');return
    rows=load(c)
    if not rows:
        if s.review_dir:
            b.label(text='预审未完成或输入已变更',icon='INFO')
            b.operator(Review.bl_idname,text='清除预审引用').action='CLEAR'
            b.operator('wm.path_open',text='查看预审日志').filepath=str(Path(s.review_dir)/'review.log')
        return
    n=min(s.review_index,len(rows));shot=rows[n-1]
    b.operator(Review.bl_idname,text=f'查看 {len(rows)} 个镜头缩略图').action='SHEET'
    b.prop(s,'review_index')
    b.label(text=f"#{n}   {shot['first']}–{shot['last']}   身份待核 {shot['risk']} 帧")
    row=b.row(align=True)
    row.operator(Review.bl_idname,text='跳转源帧').action='JUMP'
    row.operator(Review.bl_idname,text='下一待核镜头').action='NEXT'
    swaps=swap_ids(s)
    b.operator(Review.bl_idname,text='撤销本镜交换' if n in swaps else '本镜交换 A / B',depress=n in swaps).action='SWAP'
    b.label(text=f'已标记 {len(swaps)} 镜，下次提取生效')
    b.operator(Review.bl_idname,text='清除预审引用及交换').action='CLEAR'
