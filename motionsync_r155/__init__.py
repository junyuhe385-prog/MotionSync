bl_info = {
    "name": "MotionSync R155 · 视频动捕",
    "version": (0, 155, 0),
    "blender": (5, 3, 1),
    "category": "Animation",
    "location": "3D View > N > MotionSync R155",
}
import sys
import subprocess
import tempfile
from pathlib import Path
import bpy
from bpy.props import BoolProperty, IntVectorProperty, PointerProperty, StringProperty
from . import core

proc = None


def absolute(path):
    return Path(bpy.path.abspath(path)).resolve()


def _kill_proc():
    global proc
    if proc is not None and proc.poll() is None:
        try:
            if sys.platform=="win32":
                subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],creationflags=subprocess.CREATE_NO_WINDOW,timeout=6)
            else:proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass



import json
def crowd_events(path):
    import numpy as np
    track=path.parent/'track.npz'
    if path.name!='actor.npz' or not track.exists():return []
    with np.load(track,allow_pickle=False) as t:
        if not {'track_state','reid_sim','crowd_iou'}<=set(t.files):return []
        st=t['track_state'];sim=t['reid_sim'];crowd=t['crowd_iou']
        fps=float(t['fps'])
    # A detector lock does not ensure that limbs in a crop belong to the selected dancer.
    risk=((st==1)&((sim<.64)|(crowd>.18)))|(st==2)
    hot=np.flatnonzero(risk)
    rows=[]
    if len(hot):
        for segment in np.split(hot,np.flatnonzero(np.diff(hot)>max(2,int(.25*fps)))+1):
            rows.append([int(segment[0])+1,int(segment[-1])+1,'多人重叠 · 核对目标'])
    return rows


def events(c):
    ad=getattr(c.active_object,'animation_data',None)
    try:
        rows=json.loads(ad.action.get('ms155_events','[]')) if ad and ad.action else []
        if not isinstance(rows,list):return []
        return [v for v in rows if isinstance(v,list) and len(v)==3 and type(v[0])==type(v[1])==int and 0<v[0]<=v[1]<=1048574 and isinstance(v[2],str)]
    except (TypeError,ValueError):return []

class MS155Jump(bpy.types.Operator):
    bl_idname='ms155.jump'
    bl_label='定位到异常区间'
    idx:bpy.props.IntProperty()
    def execute(self,c):
        items=events(c)
        if not items:return {'CANCELLED'}
        i=self.idx%len(items)
        c.scene.ms155.event_index=i
        c.scene.frame_set(items[i][0])
        return {'FINISHED'}

def overlay():
    c=bpy.context
    if not c.area or c.area.ui_type!='TIMELINE' or not c.scene.ms155.show_issues:return
    import gpu
    from gpu_extras.batch import batch_for_shader
    v=c.region.view2d
    shader=gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.bind()
    for a,b,label in events(c):
        x=v.view_to_region(a,0,clip=False)[0]
        z=max(x+2,v.view_to_region(b+1,0,clip=False)[0])
        if z<0 or x>c.region.width:continue
        shader.uniform_float('color',(1,.1,.06,1) if '保持' in label else (1,.6,.05,1))
        batch_for_shader(shader,'TRI_FAN',{'pos':[(x,2,0),(z,2,0),(z,7,0),(x,7,0)]}).draw(shader)
def redraw(self,c):
    for area in c.screen.areas:area.tag_redraw()

import json
from bpy.props import IntProperty, EnumProperty

def reset95(s,c):
    s.target=(0,0,0);s.partner=(0,0,0);s.third=(0,0,0);s.fourth=(0,0,0);s.edits='[]';s.start=1;s.result='';s.previous=''
def actor_dir(s,idx=None):
    if idx is None:idx=int(s.actor) if s.dual else 0
    return absolute(s.result)/('take_'+str(idx))

def record(s,mode,actor,frame,value,joint=0):
    if mode=='select':
        if frame!=s.start:
            s.partner=(0,0,0);s.third=(0,0,0);s.fourth=(0,0,0);s.target=(0,0,0)
        s.start=frame
        if actor:setattr(s,['target','partner','third','fourth'][actor],value)
        else:s.target=value
        return
    edit=dict(mode=mode,actor=actor,frame=frame)
    if mode=='gallery':
        edit['view']=s.view140
    if mode=='point':edit.update(joint=joint,xy=value)
    elif mode in ('box','gallery'):edit.update(box=value)
    else:edit.update(end=frame+s.span-1)
    s.edits=json.dumps(json.loads(s.edits)+[edit])

class MS155Edit(bpy.types.Operator):
    bl_idname='ms155.edit95'
    bl_label='选择或修正人物'
    mode:StringProperty()
    def execute(self,c):
        global proc
        s=c.scene.ms155
        if proc and proc.poll() is None:return {'CANCELLED'}
        idx=int(s.actor) if s.dual else 0
        f=max(1,c.scene.frame_current)
        if self.mode=='undo':
            s.edits=json.dumps(json.loads(s.edits)[:-1]);return {'FINISHED'}
        if self.mode=='swap':
            if s.previous:s.previous,s.result=s.result,s.previous
            return {'FINISHED'}
        if self.mode=='reset':
            s.target=(0,0,0);s.partner=(0,0,0);s.third=(0,0,0);s.fourth=(0,0,0);s.edits='[]';s.start=1;return {'FINISHED'}
        if self.mode=='reject':
            record(s,'reject',idx,f,None);return {'FINISHED'}
        d=absolute(c.window_manager.ms155_engine);video=absolute(s.video)
        py=d.parent/'vision/env/Scripts/python.exe'
        if not c.window_manager.ms155_engine or not video.is_file() or not py.exists() or not (d/'pick100.py').exists():
            self.report({'ERROR'},'检查视频与 R150 引擎路径');return {'CANCELLED'}
        if self.mode=='select' and s.dual and (s.partner[2] if not idx else s.target[2]) and f!=s.start:
            self.report({'ERROR'},'双人初选须使用同一帧，后续改用重新锁定');return {'CANCELLED'}
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'point.json'
        self.values=(self.mode,idx,f,int(s.joint),str(video))
        proc=subprocess.Popen([str(py),str(d/'pick100.py'),str(video),str(f),self.mode,str(self.path),'ABCD'[idx],str(actor_dir(s)) if s.result else '',s.joint],creationflags=subprocess.CREATE_NO_WINDOW)
        self.child=proc
        self.timer=c.window_manager.event_timer_add(.2,window=c.window)
        c.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def modal(self,c,e):
        if e.type=='ESC' and self.child.poll() is None:self.child.terminate()
        if e.type!='TIMER' or self.child.poll() is None:return {'PASS_THROUGH'}
        c.window_manager.event_timer_remove(self.timer)
        mode,idx,f,j,video=self.values
        s=c.scene.ms155
        try:
            if str(absolute(s.video))!=video:return {'CANCELLED'}
            if self.child.returncode:
                self.report({'WARNING'},'选取中止或帧超出视频范围');return {'CANCELLED'}
            if not self.path.exists():return {'CANCELLED'}
            record(s,mode,idx,f,json.loads(self.path.read_text()),j)
            c.area.tag_redraw()
            return {'FINISHED'}
        finally:self.tmp.cleanup()

def draw95(b,s,c):
    b.prop(s,'masks')
    b.prop(s,'dense100')
    b.prop(s,'dual')
    if s.dual:
        b.prop(s,'count140')
        b.prop(s,'actor',expand=True)
        if s.count140>=3:b.prop(s,'third')
        if s.count140>=4:b.prop(s,'fourth')
    b.prop(s,'head145')
    b.prop(s,'phase140')
    b.prop(s,'history140')
    b.prop(s,'repair150')
    b.prop(s,'flow150')
    b.prop(s,'neural150')
    if s.dual and s.count140>=3:b.label(text='多人合成工程见 Group.blend')
    b.prop(s,'dualpass145')
    if s.dualpass145:b.label(text='额外完整提取一次，耗时及磁盘占用增加')
    b.label(text=f'视频第 {max(1,c.scene.frame_current)} 帧 · 初选第 {s.start} 帧')
    row=b.row(align=True)
    row.operator('ms155.edit95',text='当前帧框选人物').mode='select'
    row.operator('ms155.edit95',text='重置选人和修正').mode='reset'
    b.prop(s,'target',text='A')
    g=b.box()
    refs=[e for e in json.loads(s.edits) if e['mode']=='gallery' and e['actor']==(int(s.actor) if s.dual else 0)]
    g.label(text=f'身份参考图库 · {len(refs)} 张')
    g.prop(s,'view140')
    g.operator('ms155.edit95',text='框选当前帧加入图库').mode='gallery'
    for ref in refs:
        g.label(text=f"第 {ref['frame']} 帧  {ref.get('view','')}  {ref['box']}")
    g.prop(s,'local140')
    if s.local140:
        line=g.row();line.prop(s,'first140');line.prop(s,'last140')
        g.label(text='精修当前人物 · 保护搭档与区间外关键帧')
    if s.dual:b.prop(s,'partner',text='B')
    b.label(text='中心 X / Y / 高度 · 原视频像素')
    row=b.row(align=True)
    row.operator('ms155.edit95',text='从当前帧重新锁定').mode='box'
    row.prop(s,'span')
    row.operator('ms155.edit95',text='排除错帧').mode='reject'
    row=b.row(align=True);row.prop(s,'joint',text='')
    row.operator('ms155.edit95',text='点选关节位置').mode='point'
    edits=json.loads(s.edits)
    for e in edits[-3:]:
        b.label(text='ABCD'[e['actor']]+'   F'+str(e['frame'])+'   '+str(e.get('xy',e.get('box','排除至 '+str(e.get('end'))))))
    b.operator('ms155.edit95',text=f'撤销最后一项修正（共 {len(edits)} 项）').mode='undo'
    if s.previous:b.operator('ms155.edit95',text='交换当前和上次结果目录').mode='swap'
    if s.dual and s.count140==2:b.label(text='双人合成工程见结果目录 Duel.blend')


class MS155Settings(bpy.types.PropertyGroup):
    model_variant:EnumProperty(
        name='动作模型版本',
        description='自行选择 MediaPipe Pose Landmarker 权重版本（切换版本自动复用已装 18 个依赖，仅补下对应权重）',
        items=[
            ('lite','轻量版 Lite（~5.8 MB · 速度最快）','pose_landmarker_lite.task (float16, 5.78 MB)，低配 CPU 快速预览'),
            ('full','标准版 Full（~9.4 MB · 均衡推荐）','pose_landmarker_full.task (float16, 9.40 MB)，精度与速度均衡（默认）'),
            ('heavy','高精度版 Heavy（~30.7 MB · 精度最高）','pose_landmarker_heavy.task (float16, 30.66 MB)，复杂动作与遮挡表现更稳'),
        ],
        default='full',
    )
    people:bpy.props.IntProperty(name='最多人数',min=1,max=4,default=1)
    research:BoolProperty(name='高级 / 外接 R150 研究引擎')
    view140:bpy.props.EnumProperty(name="参考方向",items=[(i,i,"") for i in ("正面","左侧","右侧","背面","其他")])
    local140:BoolProperty(name="局部重新提取与精修",default=False)
    first140:bpy.props.IntProperty(name="起始",min=1,default=1)
    last140:bpy.props.IntProperty(name="结束",min=1,default=24)
    show_issues: BoolProperty(name="时间轴异常提示", default=True, update=redraw)
    event_index: bpy.props.IntProperty(default=0)
    folder: StringProperty(name="R150 引擎目录", subtype="DIR_PATH", default="", options={"SKIP_SAVE"})
    video: StringProperty(name="视频", subtype="FILE_PATH",update=reset95)
    edits:StringProperty(default='[]')
    start:IntProperty(default=1,min=1)
    span:IntProperty(name='帧数',default=1,min=1)
    dense100:BoolProperty(name="额外面部朝向拟合（实验）",default=False)
    masks:BoolProperty(name='实例分割与双向身份检查',default=True)
    dual:BoolProperty(name='多人联合检查')
    actor:EnumProperty(items=[('0','人物 A',''),('1','人物 B',''),('2','人物 C',''),('3','人物 D','')])
    count140:IntProperty(name='目标人数',min=2,max=4,default=2)
    third:IntVectorProperty(name='人物 C',min=0,size=3)
    fourth:IntVectorProperty(name='人物 D',min=0,size=3)
    head145:BoolProperty(name='三维头部模板精修（实验）',default=False)
    phase140:BoolProperty(name='快速动作相位精修（实验）',default=False)
    repair150:BoolProperty(name='自动局部复检（双裁剪）',default=False)
    flow150:BoolProperty(name='光流时间精修（实验）',default=False)
    neural150:BoolProperty(name='独立头姿精修（实验）',default=False)
    dualpass145:BoolProperty(name='双轮自动精修（严格跟踪对照）',default=False)
    history140:BoolProperty(name='自动融合最近三次同目标结果',default=False)
    partner:IntVectorProperty(name='人物 B',min=0,size=3)
    previous:StringProperty()
    joint:EnumProperty(items=[(str(i),v,'') for i,v in enumerate('鼻尖 左眼 右眼 左耳 右耳 左肩 右肩 左肘 右肘 左腕 右腕 左髋 右髋 左膝 右膝 左踝 右踝'.split())],default='9')
    target: IntVectorProperty(name="人物中心与身高", min=0, size=3)
    cpu: BoolProperty(name="跟踪使用 CPU（兼容模式）", default=False)
    use_reid: BoolProperty(name="多人 ReID 身份锁定", default=True)
    strict: BoolProperty(name="高拥挤加强保护", default=False)
    use_bridge: BoolProperty(name="遮挡动作补全", default=True)
    use_timing: BoolProperty(name="快速动作时序校正", default=True)
    flat: BoolProperty(name="脚掌贴地", default=True)
    filtering: BoolProperty(name="自适应滤波", default=True)
    result: StringProperty(name="结果目录", subtype="DIR_PATH")
    file: StringProperty(name="动作 NPZ", subtype="FILE_PATH")
    new: BoolProperty(name="独立 22 骨模式", default=True)


def refresh():
    if proc and proc.poll() is None:
        return 1.0
    for w in bpy.context.window_manager.windows:
        for area in w.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None


class MS155Demo(bpy.types.Operator):
    bl_idname='ms155.demo'
    bl_label='原创骨架演示 / Load sample'
    bl_options={'REGISTER','UNDO'}
    def execute(self,c):
        from .demo import sample
        if c.mode!='OBJECT':
            self.report({'ERROR'},'请先切换到物体模式')
            return {'CANCELLED'}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'Reach.npz'
            sample(p,core.names)
            obj=core.apply(c,p,True)
            obj.animation_data.action['ms155_events']=json.dumps([[28,39,'Demo · Left reach'],[100,111,'Demo · Right reach']])
            c.scene.frame_set(1)
        return {'FINISHED'}

class MS155Start(bpy.types.Operator):
    bl_idname = "ms155.start"
    bl_label = "开始提取与角色烘焙"

    def execute(self, c):
        global proc
        s = c.scene.ms155
        d = absolute(c.window_manager.ms155_engine)
        py = d.parent / "vision/env/Scripts/python.exe"
        if not c.window_manager.ms155_engine or (proc and proc.poll() is None) or not absolute(s.video).is_file() or not py.is_file() or not (d / "job.py").is_file():
            self.report({"ERROR"}, "请检查视频、引擎目录和运行中的任务")
            return {"CANCELLED"}
        targets=[list(s.target)]
        if s.dual:
            targets.append(list(s.partner))
            if s.count140>=3:targets.append(list(s.third))
            if s.count140>=4:targets.append(list(s.fourth))
            if int(s.actor)>=s.count140 or (s.count140>2 and (s.local140 or not s.use_reid)):
                self.report({'ERROR'},'请检查人物编号，三人以上需启用 ReID 并关闭局部重提取');return {'CANCELLED'}
            if not all(t[2] for t in targets) or len(set(map(tuple,targets)))!=len(targets):
                self.report({'ERROR'},'请在同一帧框选所有不同人物')
                return {'CANCELLED'}
        if s.local140 and (s.last140-s.first140<5 or not s.result or not (absolute(s.result)/'complete').exists()):
            self.report({'ERROR'},'须有同一组选人的完整结果，帧范围至少 6 帧');return {'CANCELLED'}
        dest=Path(tempfile.mkdtemp(prefix='run_',dir=d))
        cmd=[str(py),str(d/'job.py'),str(dest),bpy.app.binary_path]
        if s.dense100:cmd.append('--dense100')
        if not s.use_reid:
            cmd.append("--no-reid")
        if s.strict:
            cmd.append("--guard")
        if not s.use_bridge:
            cmd.append("--no-bridge")
        if not s.use_timing:
            cmd.append("--no-timing")
        if not s.flat:
            cmd.append("--no-flat")
        if not s.filtering:
            cmd.append("--no-filter")
        if s.dualpass145 and s.local140:
            self.report({'ERROR'},'双轮只支持完整提取');return {'CANCELLED'}
        cfg=dict(repair150=s.repair150,flow150=s.flow150,neural150=s.neural150,head145=s.head145,dualpass145=s.dualpass145,phase140=s.phase140,history140=s.history140,masks=s.masks,video=str(absolute(s.video)),targets=targets,start=s.start,edits=[e for e in json.loads(s.edits) if e['actor']<len(targets)],flags=cmd[4:])
        if s.local140:cfg['edit_actor']=int(s.actor) if s.dual else 0;cfg['local130']=[str(absolute(s.result)),s.first140,s.last140]
        (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False),encoding='utf8')
        cmd=cmd[:4]
        if s.result and (absolute(s.result)/'complete').is_file():s.previous=s.result
        s.result=str(dest)
        with (dest / "run.log").open("wb") as log:
            import os
            env=os.environ.copy()
            env["MS_FLOW150"]="1" if s.flow150 else "0"
            env["MS_NEURAL150"]="1" if s.neural150 else "0"
            env["MS_HEAD145"]="1" if s.head145 else "0"
            env["MS_PHASE_EXPERIMENT"]="r140" if s.phase140 else "0"
            if s.cpu:env["MS_DEVICE"]="cpu"
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        if not bpy.app.timers.is_registered(refresh):
            bpy.app.timers.register(refresh, persistent=True)
        return {"FINISHED"}


class MS155Cancel(bpy.types.Operator):
    bl_idname = "ms155.cancel"
    bl_label = "安全中止任务"

    def execute(self, c):
        if proc and proc.poll() is None:
            _kill_proc()
            self.report({"WARNING"}, "已中止当前后台任务")
            return {"FINISHED"}
        self.report({"INFO"}, "当前没有运行中的任务")
        return {"CANCELLED"}


class MS155Apply(bpy.types.Operator):
    bl_idname = "ms155.apply"
    bl_label = "导入动作"
    bl_options = {"REGISTER", "UNDO"}
    result: BoolProperty(default=False)

    def execute(self, c):
        s = c.scene.ms155
        path = actor_dir(s) / "actor.npz" if self.result else absolute(s.file)
        try:
            if self.result and not (path.parent / "ready").is_file():
                raise ValueError("尚未完成，查看 run.log")
            if self.result:
                import hashlib,json
                if json.loads((path.parent/'ready').read_text())['actor.npz']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Invalid take hash')
            import numpy as np,json
            with np.load(path,allow_pickle=False) as data:
                rows=json.loads(str(data['issues'])) if 'issues' in data else []
                if not isinstance(rows,list) or not all(isinstance(r,list) and len(r)==3 and type(r[0])==type(r[1])==int and 1<=r[0]<=r[1]<=1048574 and isinstance(r[2],str) for r in rows):raise ValueError("异常区间数据损坏")
            risks=crowd_events(path)
            if path.name=="actor.npz" and (path.parent/"track.npz").exists():
                from .alerts import review
                with np.load(path,allow_pickle=False) as a,np.load(path.parent/"track.npz",allow_pickle=False) as t:
                    if "world_rots" in a and "fps" in a:
                        rows.extend(review(a["world_rots"],t,float(a["fps"])))
            rows=[list(v) for v in sorted(set(map(tuple,rows+risks)))]
            ob = core.apply(c, path, s.new)
            if risks:self.report({'WARNING'},f'检测到 {len(risks)} 段多人重叠，请核对目标')
            ob.animation_data.action["ms155_events"]=json.dumps(rows,ensure_ascii=False)
            s.event_index=0
            self.report({"INFO"}, ob.name + " 已写入 " + str(c.scene.frame_end) + " 帧")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class MS155Restore(bpy.types.Operator):
    bl_idname = "ms155.restore"
    bl_label = "恢复前一动作和时间设置"
    bl_options = {"UNDO"}

    def execute(self, c):
        try:
            core.restore(c)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


MODEL_META={'lite':('Lite','5.8 MB'),'full':('Full','9.4 MB'),'heavy':('Heavy','30.7 MB')}

def _installed_variants(root):
    active=root/'active'
    if not active.is_file():return []
    env=root/active.read_text().strip()
    if not env.is_dir():return []
    out=[]
    for v in ('lite','full','heavy'):
        if (env/f'pose_{v}.task').is_file() or (v=='full' and (env/'pose.task').is_file()):
            out.append(v)
    return out

def base():
    return Path(bpy.utils.user_resource('CONFIG'))/'MotionSync155'

take=None
status=''
logpath=None

class MS155Run(bpy.types.Operator):
    bl_idname="ms155.local"
    bl_label="MotionSync CPU"
    mode:bpy.props.EnumProperty(items=[(k,k,'') for k in ['install','verify','extract']])
    consent:BoolProperty(name="已阅读并接受适用条款，仅用于个人非商业评估",options={'SKIP_SAVE'})

    def invoke(self,c,event):
        if self.mode=='install':
            self.consent=False
            return c.window_manager.invoke_props_dialog(self,width=500)
        return self.execute(c)

    def draw(self,c):
        l=self.layout
        v=c.scene.ms155.model_variant
        label,sz=MODEL_META.get(v,('Full','9.4 MB'))
        if (base()/'active').is_file():
            l.label(text=f'已检测到隔离依赖环境，本次仅补下 {label} 模型约 {sz}（复用已装 18 个依赖）')
        else:
            l.label(text=f'首次安装从 PyPI 与 Google 下载：18 个依赖 (~86 MB) + {label} 模型 ({sz})，预留 1 GB 磁盘')
        l.operator('wm.url_open',text='MediaPipe Pose Landmarker / 模型卡').url='https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker'
        l.label(text='仅安装 CPU 版，不含 GVHMR 或 SMPL')
        l.prop(self,'consent')

    def execute(self,c):
        global proc,take,status,logpath
        if proc and proc.poll() is None:return {'CANCELLED'}
        if self.mode=='install' and not self.consent:return {'CANCELLED'}
        s=c.scene.ms155
        try:
            py=Path(sys.prefix)/'bin/python.exe'
            if not py.is_file() or sys.version_info[:2]!=(3,13):raise RuntimeError('Requires Windows Blender 5.3.1 x64')
            root=base();root.mkdir(exist_ok=True,parents=True)
            v=s.model_variant
            args=[str(py),'-I',str(Path(__file__).with_name('runtime.py')),self.mode,str(root)]
            if self.mode in ('install','verify'):
                args.append(v)
            elif self.mode=='extract':
                if v not in _installed_variants(root):
                    raise ValueError(f'当前所选 {v.upper()} 模型尚未下载，请先点击下载/安装该版本')
                if not s.video or not absolute(s.video).is_file():raise ValueError('请先选择视频')
                take=Path(tempfile.mkdtemp(prefix='take-',dir=root))
                args.extend([str(absolute(s.video)),str(take),str(s.people),v])
            logpath=root/'latest.log'
            with logpath.open('wb') as f:
                proc=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            status=f'{self.mode} ({v.upper()})'
            if not bpy.app.timers.is_registered(refresh):bpy.app.timers.register(refresh)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},str(e));return {'CANCELLED'}

class MS155Import(bpy.types.Operator):
    bl_idname="ms155.person"
    bl_label="导入至独立骨架"
    bl_options={'UNDO'}
    person:bpy.props.IntProperty(min=1,max=4)
    def execute(self,c):
        if not take or not (take/'done.json').exists():return {'CANCELLED'}
        s=c.scene.ms155
        old=(s.new,s.file)
        try:
            s.new=True;s.file=str(take/f'person{self.person}.npz')
            return bpy.ops.ms155.apply(result=False)
        finally:s.new,s.file=old

def lite(b,s):
    running=proc is not None and proc.poll() is None
    root=base()
    env_ok=(root/'active').is_file()
    have=_installed_variants(root)
    v=s.model_variant
    v_ok=v in have
    have_txt='/'.join(x.upper() for x in have) if have else '无'
    b.prop(s,'model_variant')
    if v_ok:
        b.label(text=f'CPU / MediaPipe {v.upper()} · 已就绪（已装: {have_txt}）',icon='CHECKMARK')
    elif env_ok:
        b.label(text=f'当前 {v.upper()} 未下载（已装: {have_txt}，切换复用依赖）',icon='IMPORT')
    else:
        b.label(text=f'CPU / MediaPipe {v.upper()} · 待安装',icon='IMPORT')
    row=b.row(align=True);row.enabled=not running
    inst_txt='一键安装（依赖 + 模型）' if not env_ok else (f'下载并切换 {v.upper()} 模型' if not v_ok else '校验 / 修复当前版本')
    row.operator('ms155.local',text=inst_txt).mode='install'
    if env_ok and v_ok:row.operator('ms155.local',text='检测依赖').mode='verify'
    b.prop(s,'video');b.prop(s,'people')
    row=b.row();row.enabled=env_ok and v_ok and not running
    row.operator('ms155.local',text='提取动作',icon='PLAY').mode='extract'
    if running:b.operator('ms155.cancel')
    if status and proc:
        b.label(text=status+' · '+('运行中' if running else '成功' if proc.returncode==0 else '失败，请检查日志'))
        b.operator('wm.path_open',text='打开日志目录').filepath=str(root)
    if take and (take/'done.json').exists():
        for i in range(1,5):
            if (take/f'person{i}.npz').exists():b.operator('ms155.person',text=f'人物 {i}  →  新骨架',icon='ARMATURE_DATA').person=i
    b.operator('ms155.restore')


class MS155Panel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionSync R155"
    bl_label = "视频动捕 · 个人评估"
    bl_idname = "MS155_PT_panel"

    def draw(self, c):
        s = c.scene.ms155
        l = self.layout
        b = l.box()
        b.operator('ms155.demo',icon='ARMATURE_DATA')
        b.prop(s,'research')
        if not s.research:lite(b,s)
        else:
            b.label(text='视频提取需要独立本地引擎')
            b.prop(c.window_manager, "ms155_engine")
            b.prop(s, "video")
            draw95(b,s,c)
            b.prop(s, "cpu")
            b.prop(s, "use_reid")
            if s.use_reid:
                b.prop(s, "strict")
            b.prop(s, "use_bridge")
            b.prop(s, "use_timing")
            b.prop(s, "flat")
            b.prop(s, "filtering")
            running = proc is not None and proc.poll() is None
            row = b.row(align=True)
            r1 = row.row()
            r1.enabled = not running and bool(c.window_manager.ms155_engine)
            r1.operator("ms155.start",text="按修正再次精修" if s.edits!="[]" else "开始提取")
            r2 = row.row()
            r2.enabled = running
            r2.operator("ms155.cancel", icon="CANCEL")
            if proc and s.result and (absolute(s.result)/"run.log").exists():
                b.label(text="计算中..." if running else ("完成" if (absolute(s.result)/"complete").is_file() else "已中止/失败，查看 run.log"))
            b.prop(s, "result")
            l.prop(s, "new")
            l.label(text="关闭后写入匹配的 ARP 角色")
            l.operator("ms155.apply", text="导入烘焙结果").result = True
            l.separator()
            l.prop(s, "file")
            l.operator("ms155.apply", text="导入指定 IR 或 World 文件")
            l.operator("ms155.restore")
        box=l.box()
        items=events(c)
        box.label(text=f"动作质量 · {len(items)} 个待复查区间")
        box.prop(s,'show_issues')
        if items:
            i=s.event_index%len(items)
            row=box.row()
            row.operator('ms155.jump',text='上一处').idx=i-1
            row.operator('ms155.jump',text='下一处').idx=i+1
            for j in range(max(0,i-2),min(i+5,len(items))):
                a,b,kind=items[j]
                box.operator('ms155.jump',text=f'{a}–{b}  {kind}',depress=i==j).idx=j


classes = [MS155Settings, MS155Run, MS155Import, MS155Demo, MS155Edit, MS155Jump, MS155Start, MS155Cancel, MS155Apply, MS155Restore, MS155Panel]


def register():
    global handle
    handle=bpy.types.SpaceDopeSheetEditor.draw_handler_add(overlay,(),'WINDOW','POST_PIXEL') if not bpy.app.background else None
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.ms155_engine=StringProperty(name='R150 引擎目录',subtype='DIR_PATH',options={'SKIP_SAVE'})
    bpy.types.Scene.ms155 = PointerProperty(type=MS155Settings)


def unregister():
    if handle is not None:bpy.types.SpaceDopeSheetEditor.draw_handler_remove(handle,'WINDOW')
    _kill_proc()
    if bpy.app.timers.is_registered(refresh):
        bpy.app.timers.unregister(refresh)
    del bpy.types.WindowManager.ms155_engine
    del bpy.types.Scene.ms155
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
