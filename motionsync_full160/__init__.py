bl_info = {
    "name": "MotionSync R187.1 · 视频动捕",
    "version": (0, 187, 1),
    "blender": (5, 3, 1),
    "category": "Animation",
    "location": "3D View > N > MotionSync",
}
import sys
import subprocess
import tempfile
from pathlib import Path
import bpy
from bpy.props import BoolProperty, IntVectorProperty, PointerProperty, StringProperty
from . import core, sequence, workspace, shots176, review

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
        rows=json.loads(ad.action.get('msfull160_events','[]')) if ad and ad.action else []
        if not isinstance(rows,list):return []
        return [v for v in rows if isinstance(v,list) and len(v)==3 and type(v[0])==type(v[1])==int and 0<v[0]<=v[1]<=1048574 and isinstance(v[2],str)]
    except (TypeError,ValueError):return []

class MSFULL160Jump(bpy.types.Operator):
    bl_idname='msfull160.jump'
    bl_label='定位到异常区间'
    idx:bpy.props.IntProperty()
    def execute(self,c):
        items=events(c)
        if not items:return {'CANCELLED'}
        i=self.idx%len(items)
        c.scene.msfull160.event_index=i
        c.scene.frame_set(items[i][0])
        return {'FINISHED'}

def overlay():
    c=bpy.context
    if not c.area or c.area.ui_type!='TIMELINE' or not c.scene.msfull160.show_issues:return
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
    for a,b,k,_ in issues176.rows(c.scene):
        x=v.view_to_region(a,0,clip=False)[0]
        z=max(x+2,v.view_to_region(b+1,0,clip=False)[0])
        if z<0 or x>c.region.width:continue
        y=8+5*k
        shader.uniform_float('color',issues176.COLORS[k])
        batch_for_shader(shader,'TRI_FAN',{'pos':[(x,y,0),(z,y,0),(z,y+4,0),(x,y+4,0)]}).draw(shader)

def redraw(self,c):
    for area in c.screen.areas:area.tag_redraw()

import json
from bpy.props import IntProperty, EnumProperty

def reset95(s,c):
    if workspace.pair.get('scene')==c.scene.as_pointer():
        workspace.pair['path']=''
    s.cam_status174='';s.cam_log174=''
    s.review_dir='';s.swap_shots='[]'
    s.sync_rate=0;s.origin=1;s.offset=0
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
    if mode=='pin166':edit.update(xy=value)
    elif mode=='point':edit.update(joint=joint,xy=value)
    elif mode in ('box','gallery'):edit.update(box=value)
    else:edit.update(end=frame+s.span-1)
    s.edits=json.dumps(json.loads(s.edits)+[edit])

class MSFULL160Edit(bpy.types.Operator):
    bl_idname='msfull160.edit95'
    bl_label='选择或修正人物'
    mode:StringProperty()
    def execute(self,c):
        global proc
        s=c.scene.msfull160
        if proc and proc.poll() is None:return {'CANCELLED'}
        idx=int(s.actor) if s.dual else 0
        f=workspace.source_frame(c.scene)
        if self.mode=='undo':
            s.edits=json.dumps(json.loads(s.edits)[:-1]);return {'FINISHED'}
        if self.mode=='swap':
            if s.previous:s.previous,s.result=s.result,s.previous;c.scene.ms174.allow=False
            return {'FINISHED'}
        if self.mode=='reset':
            s.target=(0,0,0);s.partner=(0,0,0);s.third=(0,0,0);s.fourth=(0,0,0);s.edits='[]';s.start=1;return {'FINISHED'}
        if self.mode=='reject':
            record(s,'reject',idx,f,None);return {'FINISHED'}
        d=absolute(c.window_manager.msfull160_engine);video=absolute(s.video)
        py=d.parent/'vision/env/Scripts/python.exe'
        if (workspace.installer and workspace.installer.poll() is None) or not c.window_manager.msfull160_engine or not video.is_file() or not py.exists() or not (d/'pick100.py').exists():
            self.report({'ERROR'},'检查视频与 完整引擎路径');return {'CANCELLED'}
        if self.mode=='select' and s.dual and (s.partner[2] if not idx else s.target[2]) and f!=s.start:
            self.report({'ERROR'},'双人初选须使用同一帧，后续改用重新锁定');return {'CANCELLED'}
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'point.json'
        self.values=(self.mode,idx,f,int(s.joint),str(video))
        proc=subprocess.Popen([str(py),str(d/'pick100.py'),str(video),str(f),'point' if self.mode=='pin166' else self.mode,str(self.path),'ABCD'[idx],str(actor_dir(s)) if s.result else '',s.joint],creationflags=subprocess.CREATE_NO_WINDOW)
        self.child=proc
        self.timer=c.window_manager.event_timer_add(.2,window=c.window)
        c.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def modal(self,c,e):
        if e.type=='ESC' and self.child.poll() is None:self.child.terminate()
        if e.type!='TIMER' or self.child.poll() is None:return {'PASS_THROUGH'}
        c.window_manager.event_timer_remove(self.timer)
        mode,idx,f,j,video=self.values
        s=c.scene.msfull160
        try:
            if str(absolute(s.video))!=video:return {'CANCELLED'}
            if self.child.returncode:
                self.report({'WARNING'},'选取中止或帧超出视频范围');return {'CANCELLED'}
            if not self.path.exists():return {'CANCELLED'}
            record(s,mode,idx,f,json.loads(self.path.read_text()),j)
            c.area.tag_redraw()
            return {'FINISHED'}
        finally:self.tmp.cleanup()

def disclosure185(layout, settings, key):
    opened = getattr(settings, key)
    layout.prop(settings, key, icon='TRIA_DOWN' if opened else 'TRIA_RIGHT', emboss=False)
    return opened


_REVIEW_FLAGS = ('vision175','joint176','dual177','id178','id179','id180','id181')


def legacy185(layout, s, running):
    b = layout.box()
    if not disclosure185(b, s, 'legacy185'):
        return
    b.label(text='折叠不会重置工程设置',icon='INFO')
    b.label(text='双人求解')
    for key in ('joint162','joint167','joint183','physics169','depth170','scene181','short181'):
        b.prop(s,key)
    b.label(text='追踪与身份')
    for key in _REVIEW_FLAGS:
        b.prop(s,key)
    if s.dual and s.count140==2:
        b.prop(s,'support167')
        if s.support167 and s.pro:
            b.prop(s,'seat167')
            b.prop(s,'pulse167')
        ar=b.row();ar.enabled=s.masks and s.use_reid and not s.local140;ar.prop(s,'anchors165')
        if not s.masks or not s.use_reid:b.label(text='请在专业模式开启实例分割与 ReID',icon='INFO')
        elif s.local140:b.label(text='多点追踪仅用于完整提取',icon='INFO')
    b.label(text='旧版单独道具提取')
    b.prop(s,'prop168')
    if s.prop168:
        b.prop(s,'layers172')
        b.prop(s,'sword169')
        if s.layers172 and s.sword169:b.prop(s,'assist172')
        b.prop(s,'hand168')
        b.prop(s,'marker168')
        if s.local140:b.label(text='局部重提取不生成道具',icon='INFO')
        b.label(text='每人每镜头最多一件，单人结果单独保存')
        if s.result:
            d168=actor_dir(s)
            if (d168/'fallback172.txt').exists():b.label(text='分层不可用，已沿用原追踪',icon='ERROR')
            if (d168/'metrics170.json').exists() or (d168/'layers172.json').exists():b.operator('msfull160.points170')
            if (d168/'layers172.json').exists():b.label(text='0 全部  1 主角  2 其他人  3 物体  4 剑身')
            if (d168/'prop_error.txt').exists():b.label(text='道具处理失败，请查看 prop_error.txt',icon='ERROR')
            elif (d168/'Props.blend').exists():
                b.operator('wm.path_open',text='打开道具工程所在目录',icon='FILE_FOLDER').filepath=str(d168)
            elif not running and ((d168/'prop168.json').exists() or (d168/'prop169.json').exists()):b.label(text='方向依据不足，未生成道具')


def draw95(b,s,c):
    b.prop(s,'dual')
    if s.dual:
        b.prop(s,'count140')
        b.prop(s,'actor',expand=True)
        if s.count140>=3:b.prop(s,'third')
        if s.count140>=4:b.prop(s,'fourth')
    if not disclosure185(b,s,'corrections185'):
        if s.local140 or s.edits!='[]':b.label(text='已启用局部范围或人物修正',icon='INFO')
        return
    b.label(text=f'视频第 {workspace.source_frame(c.scene)} 帧 · 初选第 {s.start} 帧')
    row=b.row(align=True)
    row.operator('msfull160.edit95',text='当前帧框选人物').mode='select'
    row.operator('msfull160.edit95',text='重置选人和修正').mode='reset'
    b.prop(s,'target',text='A')
    g=b.box()
    refs=[e for e in json.loads(s.edits) if e['mode']=='gallery' and e['actor']==(int(s.actor) if s.dual else 0)]
    g.label(text=f'身份参考图库 · {len(refs)} 张')
    g.prop(s,'view140')
    g.operator('msfull160.edit95',text='框选当前帧加入图库').mode='gallery'
    for ref in refs:
        g.label(text=f"第 {ref['frame']} 帧  {ref.get('view','')}  {ref['box']}")
    g.prop(s,'local140')
    if s.local140:
        line=g.row();line.prop(s,'first140');line.prop(s,'last140')
        g.label(text='精修当前人物 · 保护搭档与区间外关键帧')
    if s.dual:b.prop(s,'partner',text='B')
    b.label(text='中心 X / Y / 高度 · 原视频像素')
    row=b.row(align=True)
    row.operator('msfull160.edit95',text='从当前帧重新锁定').mode='box'
    row.prop(s,'span')
    row.operator('msfull160.edit95',text='排除错帧').mode='reject'
    row=b.row(align=True);row.prop(s,'joint',text='')
    row.operator('msfull160.edit95',text='点选关节位置').mode='point'
    if s.dual and s.count140==2 and s.anchors165 and not s.local140:
        b.operator('msfull160.edit95',text='点选身份锚点 · 衣物内部',icon='PINNED').mode='pin166'
        b.label(text='点击后按 Enter 确认，Esc 取消')
    edits=json.loads(s.edits)
    for e in edits[-3:]:
        b.label(text='ABCD'[e['actor']]+(' 锚点' if e['mode']=='pin166' else '')+'   F'+str(e['frame'])+'   '+str(e.get('xy',e.get('box','排除至 '+str(e.get('end'))))))
    b.operator('msfull160.edit95',text=f'撤销最后一项修正（共 {len(edits)} 项）').mode='undo'
    if s.previous:b.operator('msfull160.edit95',text='交换当前和上次结果目录').mode='swap'
    if s.dual and s.count140==2:b.label(text='双人合成工程见结果目录 Duel.blend')


class MSView166(bpy.types.Operator):
    bl_idname='msfull160.points166'
    bl_label='查看追踪点 · 空格播放 / 方向键逐帧'
    def execute(self,c):
        d=absolute(c.window_manager.msfull160_engine)
        s=c.scene.msfull160
        subprocess.Popen([str(d.parent/'vision/env/Scripts/python.exe'),str(d/'track166.py'),str(absolute(s.result)),str(workspace.source_frame(c.scene))],creationflags=subprocess.CREATE_NO_WINDOW)
        return {'FINISHED'}

class MSView170(bpy.types.Operator):
    bl_idname='msfull160.points170'
    bl_label='分层预览 · 0–4 切换 / 空格播放'
    def execute(self,c):
        d=absolute(c.window_manager.msfull160_engine)
        s=c.scene.msfull160
        subprocess.Popen([str(d.parent/'vision/env/Scripts/python.exe'),str(d/'blade170.py'),'--view',str(actor_dir(s)),str(workspace.source_frame(c.scene))],creationflags=subprocess.CREATE_NO_WINDOW)
        return {'FINISHED'}


class MSFULL160Settings(bpy.types.PropertyGroup):
    legacy185:BoolProperty(name='旧版兼容开关（高级）',options={'SKIP_SAVE'},default=False)
    corrections185:BoolProperty(name='人物框选与局部纠正',options={'SKIP_SAVE'},default=False)
    solver185:BoolProperty(name='求解与稳定',options={'SKIP_SAVE'},default=False)
    species_mode:bpy.props.EnumProperty(name='主体',items=[('HUMAN','人体 R187.1',''),('QUADRUPED','四足动物',''),('AVIAN','鸟类','')],default='HUMAN')
    expand:BoolProperty(default=True)
    append_file:StringProperty(name='动作 NPZ',subtype='FILE_PATH')
    transition:IntProperty(name='混合帧数',default=6,min=0,max=120)
    camera_file:StringProperty(name='导出路径',subtype='FILE_PATH')
    pro:BoolProperty(name='专业模式')
    page:EnumProperty(items=[('CAP','提取',''),('SYNC','对比',''),('ADD','追加',''),('CAM','相机',''),('ENV','引擎','')])
    package:StringProperty(name='引擎包',subtype='FILE_PATH',options={'SKIP_SAVE'})
    origin:IntProperty(name='视频起始帧',default=1,update=workspace.update)
    offset:IntProperty(name='源帧偏移',default=0,update=workspace.update)
    sync_rate:bpy.props.FloatProperty(options={'SKIP_SAVE'})
    source_cam:PointerProperty(type=bpy.types.Object,name='反求源',poll=lambda self,o:o.type=='CAMERA')
    preview_cam:PointerProperty(type=bpy.types.Object,name='预览相机',poll=lambda self,o:o.type=='CAMERA')
    view140:bpy.props.EnumProperty(name="参考方向",items=[(i,i,"") for i in ("正面","左侧","右侧","背面","其他")])
    local140:BoolProperty(name="局部重新提取与精修",default=False)
    first140:bpy.props.IntProperty(name="起始",min=1,default=1)
    last140:bpy.props.IntProperty(name="结束",min=1,default=24)
    show_issues: BoolProperty(name="时间轴异常提示", default=True, update=redraw)
    event_index: bpy.props.IntProperty(default=0)
    folder: StringProperty(name="完整引擎目录", subtype="DIR_PATH", default="", options={"SKIP_SAVE"})
    video: StringProperty(name="视频", subtype="FILE_PATH",update=reset95)
    edits:StringProperty(default='[]')
    start:IntProperty(default=1,min=1)
    span:IntProperty(name='帧数',default=1,min=1)
    dense100:BoolProperty(name="快速 / 常规档额外保留人脸观测",default=False)
    review_dir:StringProperty(default='')
    review_index:bpy.props.IntProperty(name='镜头编号',min=1,default=1)
    swap_shots:StringProperty(default='[]')
    motion_quality:bpy.props.EnumProperty(name='动作求解',items=[('FULL','精修 · 双模型','GVHMR 和可用的 FlowHMR'),('FAST','快速草稿 · GVHMR','跳过 FlowHMR 及多轮变形网格复算，保留轻量躯干保护'),('AUTO','自适应 · 按需双模型','仅在具备有效观测的疑难镜头窗口调用 FlowHMR')],default='AUTO')
    fast_geo174:BoolProperty(name="快速档也启用 GeoCalib",default=False,description="只复查背景标定失败的镜头，额外加载标定模型")
    geo173:BoolProperty(name='GeoCalib 多帧复核',default=True,description='需要独立标定模型。只复查背景几何未通过的分镜，可信度不足时保留画幅对角线估值')
    guard172:BoolProperty(name='独立相机与单人修复',default=True,description='分离相机标定和个人朝向修复，并复查近身遮挡与近重复帧。关闭独立相机重建。切镜保护仍保留')
    cam_start174:bpy.props.IntProperty(name='相机写入起点',default=1,min=1,max=1048574)
    cam_depth174:bpy.props.FloatProperty(name='场景参考深度',default=5.,min=.001,max=100000,description='按近似背景深度将相对位移换算为场景单位，不能恢复绝对尺度')
    cam_switch174:BoolProperty(name='同时启用时间轴切机',default=False,description='已有绑定或切点同帧有标记时不写入')
    cam_geo174:BoolProperty(name='弱证据镜头再用 GeoCalib',default=False)
    cam_log174:StringProperty(options={'SKIP_SAVE'})
    cam_status174:StringProperty(options={'SKIP_SAVE'})
    calibrate172:bpy.props.EnumProperty(name='相机内参',items=[('AUTO','背景自动标定','逐镜估计像素焦距。仅对证据不足或超出范围的镜头回退到画幅对角线估计'),('PIXELS','已知像素焦距','适用于固定焦距视频，按原始视频宽高输入像素单位的焦距'),('DEFAULT','画幅对角线估算','使用原始估算焦距')],default='AUTO')
    focal172:bpy.props.FloatProperty(name='焦距 (px)',default=0,min=0,precision=2,description='原始视频像素焦距。横向适配且未裁切时，视频宽度乘以镜头焦距再除以传感器宽度')
    use_cuda_pose:BoolProperty(name='CUDA 批推理（自动降批）',default=True)
    id181:BoolProperty(name='场景与双人联合求解',default=True)
    scene181:BoolProperty(name='背景三角化与地面位移参考',default=True)
    bare171:BoolProperty(name='双人徒手（不绑定兵器）',default=False,description='柔道、拳击或舞蹈可开启。保留通用骨架接口，跳过兵器绑定、兵器视觉细化与握持约束')
    guard171:BoolProperty(name='双人归属与旋转保护',default=True,description='局部复查异常大框，按两人分别评估相机校正。关闭后使用原有识别与分镜旋转')
    auto_pair171:BoolProperty(name='未框选时自动选两位主角',default=False,description='仅在起始镜头寻找清晰的前景双人，参考帧左侧为蓝方。手动框选优先')
    inspect171:BoolProperty(name='预审时检查二维骨架',default=False,description='增加一次二维推理，生成可切换的本地骨架对照。输入和设置一致时正式提取可复用')
    depth170:BoolProperty(name='R170 分镜深度与全身接触',default=True,description='修正镜头空间突跳，联合处理双人表面、枪杆掌心和足底接地。关闭保留 R169')
    physics169:BoolProperty(name='R169 支撑与接触修正',default=True,description='双腿 IK、双人避让、长枪双手滑杆与重开检查。增加求解时间，关闭使用 R168.3')
    joint183:BoolProperty(name='R168.3 支撑与兵器择优',default=True,description='复核双脚支撑、枪剑交锋和穿入深度，增加网格检测时间。关闭保留 R167.3')
    joint167:BoolProperty(name='双人联合约束 R167.3 动态网格',default=True,description='按角色、左右臂及兵器分别验收，保留 R166 支撑。关闭可使用 R166 基线')
    joint162:BoolProperty(name='多版本连续求解（关闭用 R162）',default=True,description='在双人合并后联合处理地面支撑、接触与相对位移，异常时保留原求解')
    short181:BoolProperty(name='双短兵器 · 仅双方均为剑时启用',default=False)
    id180:BoolProperty(name='分镜状态与兵器联合求解 · R160.20',default=True)
    id179:BoolProperty(name='火柴人修正与分镜身份 · R160.19',default=True)
    id178:BoolProperty(name='分区追踪与半身补全 · R160.18',default=True,description='双人兵器模式，在同一镜头内用可靠腿部参照补全，缺少参照时限制异常屈膝。关闭可回退至 R160.17 算法')
    dual177:BoolProperty(name='分镜相机与双模型择优',default=True,description='双人兵器模式。以 GVHMR 为基准，按关节投影和时序选择 FlowHMR 旋转。未配置外部模型时保留 GVHMR')
    joint176:BoolProperty(name='尖端追踪与联合握持 · R160.16',default=True,description='启用跨镜头外观记忆、枪剑接触响应、腾空修正及迭代握持。关闭后使用 R160.15')
    vision175:BoolProperty(name='独立兵器分割 · PropNet',default=True,description='按指定兵器类型联合求解双人交锋与握持。关闭可使用上一版求解器')
    weaponA174:EnumProperty(name='蓝方兵器',items=[('SPEAR','红缨枪','枪头追踪与双手滑杆'),('SWORD','剑','单手短兵器'),('AUTO','自动识别','基于分割和连续手部运动，证据不足不绑定'),('NONE','徒手','不绑定'),('PISTOL','手枪','导入时绑定'),('RIFLE','步枪 / 长枪械','导入时绑定')],default='AUTO')
    weaponB174:EnumProperty(name='金方兵器',items=[('SWORD','剑','单手短兵器'),('SPEAR','红缨枪','枪头追踪与双手滑杆'),('AUTO','自动识别','基于分割和连续手部运动，证据不足不绑定'),('NONE','徒手','不绑定'),('PISTOL','手枪','导入时绑定'),('RIFLE','步枪 / 长枪械','导入时绑定')],default='AUTO')
    blue_spear173:BoolProperty(name='蓝方红缨枪 · 金方剑',default=False,description='使用蓝方握点和方向绑定长枪，红缨随枪头运动。关闭时两人均持剑')
    fight173:BoolProperty(name='双人互动 · 兵器 / 徒手 · SAM 2.1 + CoTracker3',default=False,description='实验模式，仅供个人非商业评估。须安装外置模型。优先在同一帧框选两人，也可在未框选时开启自动选人。徒手素材请勾选双人徒手。不支持局部精修及手动锚点')
    prop168:BoolProperty(name='识别手持长道具 · 实验',default=False,description='完整提取后单独输出每位人物的 Props.blend，保留原动作')
    assist172:BoolProperty(name='分层参与剑身纠偏',default=True,description='关闭后只显示分层，沿用 R160.11 的动作和道具解算')
    layers172:BoolProperty(name='人物与物体分层追踪',default=True,description='分割人物与常见物体，按接触和遮挡证据复核剑身，启用时会增加计算时间')
    sword169:BoolProperty(name='表演剑 · 三点追踪与联合 IK',default=True,description='生成银色表演剑与红穗，按双手位置复核交接时机，另存独立动作。关闭后使用旧版直杆代理')
    hand168:EnumProperty(name='握持手',items=[('AUTO','自动','表演剑模式下允许镜头内换手'),('L','角色左手',''),('R','角色右手','')])
    marker168:BoolProperty(name='红紫色尾穗辅助',description='仅适合带红紫色尾穗的道具，甩动时可能有延迟')
    support167:BoolProperty(name='双人接地与出画补全',default=True,description='双人合成时处理遮挡、脚底滑移和共用地面')
    seat167:BoolProperty(name='自动估计坐姿支撑面',default=True,description='根据大腿角度及髋部稳定性估计水平座面，不生成道具')
    pulse167:BoolProperty(name='快速动作峰值保护',default=True)
    anchors165:BoolProperty(name='双人多点追踪',description='用局部光流和双向校验辅助双人身份恢复。仅完整提取且启用实例分割时生效',default=True)
    shared_tracks174:BoolProperty(name='多人共享 SAM 2.1 与 CoTracker3',default=True)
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


class MSFULL160Demo(bpy.types.Operator):
    bl_idname='msfull160.demo'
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
            obj.animation_data.action['msfull160_events']=json.dumps([[28,39,'Demo · Left reach'],[100,111,'Demo · Right reach']])
            c.scene.frame_set(1)
        return {'FINISHED'}

def check155(d):
    missing=[p for p in ('vision/env/Scripts/python.exe','motion/env/Scripts/python.exe','motion/gv.ckpt','motion/vision16.ckpt','app/job.py','app/masks.pth','face/head146.onnx','face/face.task','vision/model.onnx','detector/yolox.onnx','rig/MotionSync_R15.blend','motion/GVHMR/hmr4d/network/gvhmr/relative_transformer.py') if not (d.parent/p).is_file()]
    return missing

class MSFULL160Start(bpy.types.Operator):
    bl_idname = "msfull160.start"
    bl_label = "开始提取与角色烘焙"

    def execute(self, c):
        global proc
        s = c.scene.msfull160
        d = absolute(c.window_manager.msfull160_engine)
        py = d.parent / "vision/env/Scripts/python.exe"
        if review.active() or assembly174.scouting() or cameraonly174.busy():
            self.report({'ERROR'},'请等待人物或分镜预审结束');return {'CANCELLED'}
        if (workspace.installer and workspace.installer.poll() is None) or not c.window_manager.msfull160_engine or (proc and proc.poll() is None) or not absolute(s.video).is_file() or not py.is_file() or not (d / "job.py").is_file():
            self.report({"ERROR"}, "请检查视频、引擎目录和运行中的任务")
            return {"CANCELLED"}
        missing=check155(d)
        if not (d/'worldbatch174.py').is_file():missing.append('R174.6 / worldbatch174.py')
        if missing:
            self.report({'ERROR'},'缺失文件 '+', '.join(missing));return {'CANCELLED'}
        if s.fight173 and s.dual and s.count140==2:
            if s.local140:
                self.report({'ERROR'},'双人合场不支持局部重提取，请先退出双人互动模式')
                return {'CANCELLED'}
            if not all((d/name).exists() for name in ('draft174.py','intent174.py')):
                self.report({'ERROR'},'请选择配套 R174.6 引擎，未启动旧引擎')
                return {'CANCELLED'}
            if not all(getattr(s,key) for key in ('vision175','joint176','dual177','id178','id179','id180','id181')):
                self.report({'ERROR'},'请使用智能双人预设启用完整管线')
                return {'CANCELLED'}
        targets=[list(s.target)]
        if s.dual:
            targets.append(list(s.partner))
            if s.count140>=3:targets.append(list(s.third))
            if s.count140>=4:targets.append(list(s.fourth))
            if int(s.actor)>=s.count140 or (s.count140>2 and (s.local140 or not s.use_reid)):
                self.report({'ERROR'},'请检查人物编号，三人以上需启用 ReID 并关闭局部重提取');return {'CANCELLED'}
            if not review.auto(s) and (not all(t[2] for t in targets) or len(set(map(tuple,targets)))!=len(targets)):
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
        cfg=dict(shared_tracks174=s.shared_tracks174 and s.masks,anchors165=bool(s.anchors165 and s.dual and s.count140==2 and s.masks and s.use_reid and not s.local140),repair150=s.repair150,flow150=s.flow150,neural150=s.neural150,head145=s.head145,dualpass145=s.dualpass145,phase140=s.phase140,history140=s.history140,masks=s.masks,video=str(absolute(s.video)),targets=targets,start=s.start,edits=[e for e in json.loads(s.edits) if e['actor']<len(targets)],flags=cmd[4:])
        cfg['quality']=s.motion_quality
        cfg['fight173']=bool(s.fight173 and s.dual and s.count140==2 and not s.local140)
        cfg.update(assist172=s.assist172,layers172=s.layers172,prop168=s.prop168 and not s.local140,hand168=('WUSHU:'+s.hand168 if s.sword169 else s.hand168),marker168=s.marker168)
        if cfg['fight173']:cfg.update(id181=s.id181,scene181=s.scene181,short181=s.short181,id180=s.id180,id179=s.id179,edits179=panel179.read(cfg['video']) if s.id179 and s.id178 and s.dual177 else [],id178=s.id178,dual177=s.vision175 and s.joint176 and s.dual177,joint176=s.vision175 and s.joint176,vision175=s.vision175,weaponA174=s.weaponA174,weaponB174=s.weaponB174,prop168=True,hand168='WUSHU:'+s.hand168,layers172=True,dualpass145=False)
        if cfg['fight173']:cfg.update(guard171=s.guard171,auto_pair171=review.auto(s),joint162=True,joint163=s.joint162,joint164=s.joint162,joint166=s.joint162,joint167=s.joint162 and s.joint167,joint183=s.joint162 and s.joint167 and s.joint183,depth170=s.depth170 and s.physics169 and s.joint183 and s.joint167 and s.joint162,physics169=s.physics169 and s.joint183 and s.joint167 and s.joint162)
        if cfg['fight173'] and all(cfg.get(k) for k in ('id181','id180','id179','id178','dual177')):
            cfg.update(intent174=True,draft174=s.motion_quality=='FAST')
            if s.bare171:cfg.update(bare171=True,weaponA174='NONE',weaponB174='NONE',short181=False)
            try:review.configure(c,cfg)
            except ValueError as e:
                self.report({'ERROR'},str(e));return {'CANCELLED'}
        firearm186.configure(cfg,s)
        cfg.update(support167=s.support167,seat167=s.seat167,pulse167=s.pulse167)
        cfg['pins166']=[e for e in cfg['edits'] if e['mode']=='pin166']
        cfg['edits']=[e for e in cfg['edits'] if e['mode']!='pin166']
        if cfg['pins166'] and not cfg['anchors165']:
            self.report({'ERROR'},'手动锚点需要双人完整提取、实例分割和 ReID');return {'CANCELLED'}
        if s.local140:cfg['edit_actor']=int(s.actor) if s.dual else 0;cfg['local130']=[str(absolute(s.result)),s.first140,s.last140]
        (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False),encoding='utf8')
        cmd=cmd[:4]
        if s.result and (absolute(s.result)/'complete').is_file():s.previous=s.result
        c.scene.ms174.allow=False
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


class MSRebind174(bpy.types.Operator):
    bl_idname='msfull160.rebind174'
    bl_label='仅重算握持与快速合场'
    bl_description='按当前 A/B 兵器设置从原烘焙重算，保留上次结果'
    def execute(self,c):
        global proc
        s=c.scene.msfull160
        engine=absolute(c.window_manager.msfull160_engine)
        code=engine/'rebind174.py'
        src=absolute(s.result)
        if (proc and proc.poll() is None) or review.active() or not code.exists() or not (src/'complete').exists():
            self.report({'ERROR'},'请检查 R174.6 引擎和完整双人结果，或等待当前任务完成')
            return {'CANCELLED'}
        if not (src/'result174.json').exists() or not (src/'source.sha').exists():
            self.report({'ERROR'},'需要本版从原视频生成的完整任务')
            return {'CANCELLED'}
        choices=['NONE','NONE'] if s.bare171 else [s.weaponA174,s.weaponB174]
        choices=['NONE' if v in firearm186.KINDS else v for v in choices]
        for i,choice in enumerate(choices):
            if choice=='AUTO' and (src/f'take_{i}/bare174.json').exists():
                self.report({'WARNING'},'未追踪的角色沿用徒手，改为持械请指定类型或重新提取')
        try:
            dest=Path(tempfile.mkdtemp(prefix='run_',dir=engine))
            cmd=[str(engine.parent/'vision/env/Scripts/python.exe'),str(code),str(src),str(dest),bpy.app.binary_path,*choices]
            with (dest/'run.log').open('wb') as log:
                proc=subprocess.Popen(cmd,env=dict(__import__('os').environ,PYTHONUTF8='1'),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            s.previous=str(src);s.result=str(dest)
            c.scene.ms174.allow=False
            if not bpy.app.timers.is_registered(refresh):bpy.app.timers.register(refresh,persistent=True)
            return {'FINISHED'}
        except OSError as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}

class MSFULL160Cancel(bpy.types.Operator):
    bl_idname = "msfull160.cancel"
    bl_label = "安全中止任务"

    def execute(self, c):
        if proc and proc.poll() is None:
            _kill_proc()
            self.report({"WARNING"}, "已中止当前后台任务")
            return {"FINISHED"}
        self.report({"INFO"}, "当前没有运行中的任务")
        return {"CANCELLED"}


class MSFULL160Apply(bpy.types.Operator):
    bl_idname = "msfull160.apply"
    bl_label = "导入动作"
    bl_options = {"REGISTER", "UNDO"}
    result: BoolProperty(default=False)

    def execute(self, c):
        s = c.scene.msfull160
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
            ob.animation_data.action["msfull160_events"]=json.dumps(rows,ensure_ascii=False)
            s.event_index=0
            self.report({"INFO"}, ob.name + " 已写入 " + str(c.scene.frame_end) + " 帧")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class MSFULL160Restore(bpy.types.Operator):
    bl_idname = "msfull160.restore"
    bl_label = "恢复前一动作和时间设置"
    bl_options = {"UNDO"}

    def execute(self, c):
        try:
            core.restore(c)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class MSFULL160Panel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionSync"
    bl_label = "MotionSync R187.1"
    bl_idname = "MSFULL160_PT_panel"

    def draw(self, c):
        s = c.scene.msfull160
        l = self.layout
        l.row(align=True).prop(s,'species_mode',expand=True)
        export185.draw(l,c)
        if s.species_mode!='HUMAN':
            ui181.draw(l,c,s.species_mode)
            return
        row=l.row(align=True)
        row.prop(s,'pro',text='专业模式' if s.pro else '基础模式',toggle=True,icon='PREFERENCES')
        row.label(text='GVHMR  /  CD29')
        l.row(align=True).prop(s,'page',expand=True)
        b=l.box()
        running=proc is not None and proc.poll() is None
        missing=check155(absolute(c.window_manager.msfull160_engine))
        def tool(key,text,icon='NONE'):
            b.operator('msfull160.tools',text=text,icon=icon).task=key
        if running:b.operator('msfull160.cancel',text='正在计算 · 停止提取',icon='CANCEL')
        if s.page=='ENV' and getattr(workspace,'trial174',False):
            b.label(text='独立测试环境 · 不更新日用安装')
            b.label(text='本次会话加载 R174.6 引擎')
            return
        if s.page=='ENV' and not Path(__file__).with_name('models.json').exists():
            b.label(text='插件 R187.1 · 引擎 R174.6')
            b.prop(c.window_manager,'msfull160_engine')
            b.label(text='缺失 '+missing[0] if missing else '已找到引擎文件')
            return
        if s.page=='ENV':
            b.label(text='Windows · NVIDIA CUDA · 个人评估')
            b.prop(c.window_manager,'msfull160_engine')
            b.label(text='缺失 '+missing[0] if missing else '已找到引擎文件',icon='ERROR' if missing else 'CHECKMARK')
            b.prop(s,'package')
            if s.pro:b.prop(c.window_manager,'ms160_link')
            b.label(text='请选择 Engine160.zip，预留 9 GB')
            busy=workspace.installer is not None and workspace.installer.poll() is None
            controls=b.column(align=True)
            controls.enabled=not busy and not running
            controls.operator('msfull160.install',text='原位更新完整引擎' if workspace.active() else '一键部署完整版',icon='IMPORT')
            controls.operator('msfull160.install',text='校验模型并自动修复',icon='FILE_REFRESH').repair=True
            if workspace.status:b.label(text=workspace.status)
            if busy:b.label(text=workspace.progress(),icon='TIME')
            if (workspace.home/'install.log').exists():b.operator('wm.path_open',text='查看安装日志').filepath=str(workspace.home/'install.log')
            return
        if s.page=='CAP':
            if missing:b.label(text='请先在引擎页完成部署',icon='ERROR')
            b.prop(s,'video')
            cd29.draw(b,c,s.count140 if s.dual else 1)
            firearm186.selection(b,c)
            shortcut=b.row()
            shortcut.enabled=not running and not assembly174.scouting() and not review.active()
            shortcut.enabled=shortcut.enabled and not cameraonly174.busy()
            shortcut.operator('msfull160.cast174',icon='VIEWZOOM')
            shortcut.operator('msfull160.cameraonly174',text='仅镜头',icon='CAMERA_DATA')
            b.label(text='初步候选 · 点选人物 · A/D 换帧 · 回车确认')
            if s.target[2]:
                b.label(text=f'第 {s.start} 帧 · {s.count140 if s.dual else 1} 人 · 已设参考框')
            if not s.pro:
                if s.dual and s.count140==2 and s.fight173:
                    b.prop(s,'bare171')
                    if not s.bare171:
                        b.prop(s,'weaponA174',text='A · 道具')
                        b.prop(s,'weaponB174',text='B · 道具')
                    b.prop(s,'motion_quality')
                    if review.active():b.label(text='全片分镜预审中',icon='TIME')
                    elif review.load(c):b.label(text='全片分镜已分析 · 专业页复核身份',icon='CHECKMARK')
                    elif s.target[2] and s.partner[2]:
                        r=b.row();r.enabled=not running
                        r.operator('msfull160.review_shots',text='后台预审全部分镜').action='START'
                else:
                    b.prop(s,'motion_quality',text='求解档位')
                    b.label(text='标准角色流程 · 专业模式可单独提取道具')
            else:
                if s.dual and s.count140>2 and s.masks:b.prop(s,'shared_tracks174')
                if not (s.dual and s.count140==2 and s.fight173):b.prop(s,'motion_quality',text='头部精修档位')
                b.operator('msfull160.smart174',icon='AUTO')
                if s.dual and s.count140==2 and not s.local140:
                    b.prop(s,'fight173')
                    if s.fight173:
                        ready=all(getattr(s,k) for k in _REVIEW_FLAGS)
                        if ready:
                            review.draw(b,c,running)
                            b.prop(s,'bare171')
                            b.operator('msfull160.stick179')
                        else:
                            b.label(text='预审未启用，请检查旧版兼容开关',icon='INFO')
                        if not (s.bare171 and ready):
                            b.prop(s,'weaponA174')
                            b.prop(s,'weaponB174')
            if s.pro:
                draw95(b,s,c)
                advanced=l.box()
                if disclosure185(advanced,s,'solver185'):
                    for key in ('masks','dense100','head145','phase140','history140','repair150','flow150','neural150','dualpass145',
                                'cpu','use_reid','strict','use_bridge','use_timing','flat','filtering'):
                        advanced.prop(s,key)
                if s.dualpass145:advanced.label(text='额外完整提取一次，耗时及磁盘占用增加',icon='INFO')
                if s.dual and s.count140>=3:advanced.label(text='多人合成工程见 Group.blend')
                legacy185(l,s,running)
                if s.prop168 and not s.legacy185:
                    l.label(text='已启用旧版单独道具提取',icon='INFO')
                b=l.box()
            else:
                if s.target[2]:b.operator('msfull160.edit95',text='重置选人和修正').mode='reset'
                if s.local140 or s.edits!='[]':b.label(text='已启用专业修正，请核对范围',icon='INFO')
            row=b.row();row.enabled=not running and not missing and bool(s.video)
            row.operator('msfull160.start',text='开始提取' if s.edits=='[]' else '按修正精修',icon='PLAY')
            if s.result or s.pro:
                b=l.box();b.prop(s,'result')
                if not running and s.previous:b.operator('msfull160.edit95',text='切换至上次结果').mode='swap'
                done=bool(s.result and (absolute(s.result)/'complete').is_file())
                assembled=done and assembly174.draw(b,c,absolute(s.result))
                if not assembled or s.pro:
                    b.prop(s,'new')
                    b.label(text='中间动作会调整全局帧率与范围',icon='INFO')
                    row=b.row();row.enabled=done
                    row.operator('msfull160.apply',text=('中间动作 · 不含合场' if assembled else '单角色导入') if done else '等待完整结果').result=True
                if done and (absolute(s.result)/'points166.npz').is_file():b.operator('msfull160.points166',icon='HIDE_OFF')
                if s.result and (absolute(s.result)/'anchors165.json').is_file():
                    b.operator('wm.path_open',text='查看双人多点追踪报告',icon='FILE_TEXT').filepath=str(absolute(s.result)/'anchors165.json')
                if s.result and (absolute(s.result)/'run.log').is_file():b.operator('wm.path_open',text='查看提取日志').filepath=str(absolute(s.result)/'run.log')
            if s.pro:
                b.prop(s,'file');b.operator('msfull160.apply',text='导入指定 IR / World')
                b.operator('msfull160.restore')
            l.operator('msfull160.demo',icon='ARMATURE_DATA')
            return
        if s.page=='ADD':
            b.label(text='物体模式 · 选中带动画的骨架')
            b.prop(s,'append_file')
            b.label(text='留空使用本次结果，指定文件优先')
            if s.dual:b.prop(s,'actor')
            b.prop(s,'transition')
            b.operator('msfull160.sequence',text='追加到动作末尾',icon='NLA').task='APPEND'
            obj=c.active_object
            if obj and obj.animation_data:
                for t in obj.animation_data.nla_tracks:
                    if t.name.startswith('MS160 | ') and len(t.strips)==1:
                        strip=t.strips[0];b.label(text=f'{strip.name}    {strip.frame_start:g} – {strip.frame_end:g}')
            tool('UNDO','撤回最后一段','LOOP_BACK')
            return
        if s.page=='CAM':
            cameraonly174.draw(b,s,not running and not assembly174.scouting() and not review.active())
            b.label(text='反求源留空时用场景相机')
            b.prop(s,'source_cam')
            b.operator('msfull160.sequence',text='克隆无背景相机',icon='CAMERA_DATA').task='CLONE'
            b.prop(s,'preview_cam')
            tool('VIEW','仅在当前视口预览')
            tool('RESTORE','还原原视角')
            b.separator()
            b.label(text='分镜相机 · 视频首帧对齐场景起点')
            b.prop(s,'video')
            b.operator('msfull160.shots176',text='分析切镜并绑定独立相机',icon='CAMERA_DATA').task='SCAN'
            b.label(text='时间轴 CUT+ 添加 / CUT- 排除')
            b.operator('msfull160.shots176',text='解除绑定，保留相机').task='UNDO'
            b.prop(s,'camera_file')
            b.operator('msfull160.shots176',text='导出分镜相机 .blend').task='EXPORT'
            b.operator('msfull160.sequence',text='导出反求源 .blend',icon='EXPORT').task='EXPORT'
            return
        b.prop(s,'video');b.prop(s,'preview_cam')
        if not s.preview_cam and (s.source_cam or c.scene.camera):
            b.operator('msfull160.sequence',text='生成无背景预览相机').task='CLONE'
        tool('OPEN','打开 / 更新同步分屏','IMAGE_DATA')
        b.prop(s,'origin');b.prop(s,'offset')
        tool('ORIGIN','以当前帧为起点')
        if workspace.pair:
            b.label(text=f'{s.sync_rate:.3f} fps    源帧 {min(workspace.pair["length"],workspace.source_frame(c.scene))}')
            tool('CLOSE','退出对比')
        box=l.box()
        items=events(c)
        box.label(text=f"动作质量 · {len(items)} 个待复查区间")
        box.prop(s,'show_issues')
        if items:
            i=s.event_index%len(items)
            row=box.row()
            row.operator('msfull160.jump',text='上一处').idx=i-1
            row.operator('msfull160.jump',text='下一处').idx=i+1
            for j in range(max(0,i-2),min(i+5,len(items))):
                a,b,kind=items[j]
                box.operator('msfull160.jump',text=f'{a}–{b}  {kind}',depress=i==j).idx=j


class MSReplace168(bpy.types.Operator):
    bl_idname='msfull160.replace168'
    bl_label='替换手持道具'
    bl_description='先选代理，最后选自备网格。有 Grip_Main 与 Muzzle 槽时自动对齐，否则使用原点握把、+Z 远端（先应用旋转与缩放）'
    bl_options={'REGISTER','UNDO'}
    def execute(self,c):
        return socket185.replace(self,c)

from . import panel179, export185, socket185, firearm186
from . import tools175, local180, assembly174, cameraonly174, cd29, skinreview
from . import quick176, issues176, gesture185
from . import mapping180, curves180, rigid180


class MSFULL160_PT_sockets185(bpy.types.Panel):
    bl_label='MotionSync · 道具槽位与替换'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MotionSync'
    bl_options={'DEFAULT_CLOSED'}

    def draw(self,c):
        socket185.draw(self.layout,c)


class MSFULL160_PT_rigid180(bpy.types.Panel):
    bl_label='MotionSync · 独立刚体追踪'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MotionSync'
    bl_options={'DEFAULT_CLOSED'}

    def draw(self,c):
        rigid180.draw(self.layout,c)


from . import library187
scene_options = {**library187.OPTIONS, **quick176.OPTIONS, **curves180.OPTIONS, **rigid180.OPTIONS}
classes = [*mapping180.classes, *library187.classes, *curves180.classes, *rigid180.classes, *tools175.classes,quick176.Target,quick176.Action,issues176.Navigate,quick176.Panel,cd29.Add,cd29.Pick,cd29.Edit,cd29.Check,cd29.FixWeights,skinreview.ReviewSkin,skinreview.SeekSkin,skinreview.CycleActor,skinreview.ShowGap,cameraonly174.Extract,MSRebind174,assembly174.Cast,assembly174.Options,assembly174.Smart,assembly174.Import,panel179.Edit, shots176.ShotTools, MSView170, MSReplace168, MSView166, MSFULL160Settings, workspace.Tools, workspace.Install, sequence.MS160Sequence, MSFULL160Demo, MSFULL160Edit, MSFULL160Jump, MSFULL160Start, MSFULL160Cancel, MSFULL160Apply, MSFULL160Restore, MSFULL160Panel, MSFULL160_PT_sockets185, MSFULL160_PT_rigid180]


from .species181 import ui181

def register():
    bpy.utils.register_class(review.Overlap)
    bpy.utils.register_class(review.Review)
    local180.props()
    for name,prop in scene_options.items():setattr(bpy.types.Scene,name,prop)
    global handle
    workspace.register()
    handle=bpy.types.SpaceDopeSheetEditor.draw_handler_add(overlay,(),'WINDOW','POST_PIXEL') if not bpy.app.background else None
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.ms160_link=StringProperty(name='私有 HTTPS 地址',options={'SKIP_SAVE'},subtype='PASSWORD')
    bpy.types.WindowManager.msfull160_engine=StringProperty(name='完整引擎',default=workspace.active(),subtype='DIR_PATH',options={'SKIP_SAVE'})
    bpy.types.WindowManager.ms_cd29_area=StringProperty(options={"SKIP_SAVE"})
    bpy.types.Scene.ms174=PointerProperty(type=assembly174.Options)
    bpy.types.Scene.msfull160 = PointerProperty(type=MSFULL160Settings)
    ui181.register()
    socket185.register()
    export185.register()
    gesture185.register()
    firearm186.register()


def unregister():
    firearm186.unregister()
    gesture185.unregister()
    export185.unregister()
    socket185.unregister()
    ui181.unregister()
    if bpy.app.timers.is_registered(review.refresh):bpy.app.timers.unregister(review.refresh)
    bpy.utils.unregister_class(review.Review)
    bpy.utils.unregister_class(review.Overlap)
    rigid180.shutdown()
    local180.cleanup()
    for name in scene_options:delattr(bpy.types.Scene,name)
    if handle is not None:bpy.types.SpaceDopeSheetEditor.draw_handler_remove(handle,'WINDOW')
    workspace.unregister()
    _kill_proc()
    cameraonly174.stop()
    assembly174.stop_scout()
    if bpy.app.timers.is_registered(refresh):
        bpy.app.timers.unregister(refresh)
    del bpy.types.WindowManager.ms160_link
    del bpy.types.WindowManager.msfull160_engine
    del bpy.types.WindowManager.ms_cd29_area
    del bpy.types.Scene.ms174
    del bpy.types.Scene.msfull160
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
