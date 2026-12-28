"""Isolated animal import panel. Blender never imports torch or OpenCV."""
from pathlib import Path
import json, subprocess, tempfile, bpy, functools
from bpy.props import StringProperty, IntProperty, BoolProperty, EnumProperty
from . import rig181,patch181,retarget183,workflow184
ROOT=Path(__file__).resolve().parent
_task=None

def path(s):
    return Path(bpy.path.abspath(s)).resolve()

def read(fn):
    return json.loads(Path(fn).read_text('utf-8-sig'))

def target(sc,kind):
    active=bpy.context.active_object
    generic=retarget183.find(sc,kind)
    if generic is not None and active==generic:
        return generic,retarget183
    try:
        native=rig181.find(sc,kind)
    except ValueError:
        if generic is None:raise
        if any(o.type=='ARMATURE' and 'CTR_gravity_f' in o.pose.bones for o in sc.objects):
            raise ValueError('请选择目标骨架')
        return generic,retarget183
    if generic is not None and active!=native:raise ValueError('请选择目标骨架')
    return native,rig181

def live(sc,kind):
    rig,adapter=target(sc,kind)
    if adapter is retarget183:return rig,adapter.extract(rig,kind)
    profile=rig181.extract(rig,kind)
    profile['envelopes']=rig181.profile(kind)['envelopes']
    return rig,profile

@functools.lru_cache(maxsize=2)
def template_summary(kind):
    return rig181.profile(kind)

class Settings(bpy.types.PropertyGroup):
    video:StringProperty(name='动物视频',subtype='FILE_PATH')
    calibration:StringProperty(name='正交相机 JSON（可选）',subtype='FILE_PATH')
    first:IntProperty(name='起始帧',default=1,min=1)
    last:IntProperty(name='结束 · 0 到末尾',default=0,min=0)
    confirm:BoolProperty(name='预检选角 · 可框选 1–4 只',default=True)
    count:IntProperty(name='自动选角上限',default=1,min=1,max=4)
    stage_group:BoolProperty(name='同镜相对站位（估算）',default=False,
        description='供同体型、同原点的多只四足动物使用。按共同可见帧定位，不改变原始步幅。前后距离仅为估计')
    template:StringProperty(name='模板 JSON',subtype='FILE_PATH')
    result:StringProperty(name='动作 JSON',subtype='FILE_PATH')
    mode:EnumProperty(name='写入方式',items=[('NEW','新建动作','原动作留存'),('WRITE','区间叠加','独立 NLA'),('APPEND','末尾追加','独立 NLA'),('RANGE','截取后替换','指定源动作范围，独立 NLA')])
    start:IntProperty(name='场景起点',default=1)
    lo:IntProperty(name='动作首帧',default=1,min=1)
    hi:IntProperty(name='动作末帧 · 0 到末尾',default=0,min=0)
    structure:EnumProperty(name='四足结构',items=[('AUTO','自动按绑定','名称不明时按爪行'),
        ('PAW','猫犬 · 爪行','保留原有足掌运动'),('HOOF','马鹿 · 蹄行','限制负重蹄角与摆动外撇')])
    sparse:BoolProperty(name='稀疏贝塞尔 · 保护滑块及切镜')
    details:BoolProperty(name='显示控制骨与滑块')
    target:IntProperty(name='选角编号 A＝1',min=1,max=4,default=1)
    status:StringProperty(default='',options={'SKIP_SAVE'})

class Pick(bpy.types.Operator):
    bl_idname='ms181.video'
    bl_label='打开视频'
    filepath:StringProperty(subtype='FILE_PATH')
    filter_glob:StringProperty(default='*.m4s;*.mp4;*.mov;*.mkv;*.avi;*.webm;*.m4v',options={'HIDDEN'})
    def invoke(self,c,event):
        c.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}
    def execute(self,c):
        c.scene.ms181.video=self.filepath
        return {'FINISHED'}

def launch():
    q=_task
    script=ROOT/('track181.py' if q['stage']==0 else 'worker181.py')
    exe=q['engine']/('vision' if not q['stage'] else 'motion')/'env/Scripts/python.exe'
    with q['log'].open('ab') as log:
        q['proc']=subprocess.Popen([str(exe),'-u',str(script),str(q['engine']),str(q['file'])],
            cwd=q['file'].parent,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def progress():
    global _task
    if not _task:return
    q=_task
    try:
        opts=q['scene'].ms181
        rc=q['proc'].poll()
        if rc is None:return .5
        if rc:
            opts.status='已取消选角' if rc==2 and not q['stage'] else '失败 · '+str(q['log'])
        elif not q['stage']:
            q['stage']=1
            opts.status='分割、关键点与三维求解中'
            launch()
            return .5
        else:
            opts.result=str(q['file'].with_suffix('.motion.json'))
            opts.target=1
            opts.status='已生成 %d 条轨迹 · 按编号单写或多选批量写入'%len(read(q['file'])['tracks'])
        for area in bpy.context.screen.areas if bpy.context.screen else []:area.tag_redraw()
    except Exception as exc:
        print('MotionSync R187.1',exc)
        if q['proc'].poll() is None:q['proc'].terminate()
        try:q['scene'].ms181.status=str(exc)
        except ReferenceError:pass
    _task=None

def stop():
    global _task
    if bpy.app.timers.is_registered(progress):bpy.app.timers.unregister(progress)
    if _task and _task.get('proc') and _task['proc'].poll() is None:_task['proc'].terminate()
    _task=None

class Command(bpy.types.Operator):
    bl_idname='ms181.run'
    bl_label='生物动捕'
    bl_options={'UNDO'}
    op:StringProperty()
    def execute(self,c):
        global _task
        sc=c.scene;s=sc.ms181;k=sc.msfull160.species_mode
        try:
            if self.op=='stop':
                stop();s.status='已停止'
            elif self.op=='export':
                _,pr=live(sc,k)
                dest=path(s.template)
                if dest.suffix.lower()!='.json' or dest.exists():raise ValueError('请选择未占用的 .json 路径')
                with dest.open('x',encoding='utf8') as f:json.dump(pr,f,ensure_ascii=False,indent=2)
                s.status='已保存 '+pr['id']
            elif self.op=='start':
                if _task:raise ValueError('另一个提取任务正在进行')
                if not path(s.video).is_file() or (s.last and s.last<s.first):raise ValueError('请检查视频与帧段')
                if s.template:pr=read(path(s.template))
                else:
                    try:_,pr=live(sc,k)
                    except ValueError:pr=rig181.profile(k)
                if pr.get('schema')==183:
                    if pr.get('species')!=k or not pr.get('slots'):raise ValueError('模板与物种不匹配')
                    # Vision and 3D fitting use the canonical anatomical proxy.
                    # Resolve rest matrices on the actual target only at write time.
                    pr=rig181.profile(k)
                if pr.get('schema')!=181 or pr.get('species')!=k or set(pr['bones'])!=set(rig181.profile(k)['bones']):
                    raise ValueError('模板与物种不匹配')
                calibration={}
                if s.calibration:
                    raw=read(path(s.calibration))
                    for field in ('camera','camera_centers','ortho_scale'):calibration[field]=raw[field]
                    if calibration['ortho_scale']<=0 or len(calibration['camera'])!=3:
                        raise ValueError('正交相机参数无效')
                base=Path.home()/'.motionsync'/'R184'/'jobs'
                base.mkdir(exist_ok=True,parents=True)
                job=Path(tempfile.mkdtemp(dir=base))/'take.json'
                job.write_text(json.dumps(dict(species=k,source=str(path(s.video)),first=s.first,last=s.last,
                    confirm=s.confirm,count=s.count,profile=pr,calibration=calibration)),encoding='utf8')
                root=path(c.window_manager.msfull160_engine)
                if root.name=='app':root=root.parent
                _task=dict(scene=sc,file=job,engine=root,stage=0,log=job.with_suffix('.log'))
                try:launch()
                except Exception:
                    stop();raise
                bpy.app.timers.register(progress,first_interval=.5)
                s.status='检测中 · 请留意弹出的选角窗口'
            elif self.op in ('write','batch'):
                single=target(sc,k)[0] if self.op=='write' else None
                actions=workflow184.write(c,path(s.result),single)
                active=c.active_object if not single else single
                if active and active.type=='ARMATURE':
                    data=retarget183._slots(active)
                    if data and sc.ms184_bone not in retarget183._names(data[2]):
                        sc.ms184_bone=data[2]['root']
                a,b=actions[0]['range181']
                gaps=sum(len(act.get('gaps184',()))//2 for act in actions)
                s.status=f'{len(actions)} 只 · F{a}–{b} · {gaps} 段缺失观测'
                if s.sparse:
                    fits=[a.get('fit181') for a in actions if 'fit181' in a]
                    if fits:s.status+=f' · 键 {sum(int(x[0]) for x in fits)} → {sum(int(x[1]) for x in fits)}'
            elif self.op in ('prev_gap','next_gap','bone'):
                rig,_=target(sc,k)
                if self.op=='bone':
                    if not c.active_pose_bone or c.active_object!=rig:raise ValueError('请在姿态模式选择控制骨')
                    sc.ms184_bone=c.active_pose_bone.name
                else:
                    s.status=patch181.jump(sc,rig,1 if self.op=='next_gap' else -1)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}

def draw(l,c,k):
    s=c.scene.ms181
    p=template_summary(k)
    b=l.box()
    adapter=None
    try:
        rig,adapter=target(c.scene,k)
        if adapter is retarget183:p=adapter.extract(rig,k)
        b.label(text=rig.name,icon='ARMATURE_DATA')
    except ValueError:b.label(text='打开对应绑定并选择骨架以写回',icon='INFO')
    b.label(text=p['id'])
    b.prop(s,'details',text=f"{len(p['bones'])} 槽位 · {len(p['sliders'])} 滑块",toggle=True)
    if s.details:
        for name in p['bones']:b.label(text=name)
        for name in p['sliders']:b.label(text=name,icon='DRIVER')
    for name in p.get('protected_actions',[]):b.label(text=name,icon='LOCKED')
    b.prop(s,'template')
    b.operator('ms181.run',text='保存当前绑定模板到新文件').op='export'
    b=l.box()
    h=b.row(align=True);h.prop(s,'video');h.operator('ms181.video',text='',icon='FILE_MOVIE')
    h=b.row(align=True);h.prop(s,'first');h.prop(s,'last')
    b.prop(s,'calibration')
    b.prop(s,'confirm')
    if s.confirm:
        b.label(text='拖框或单击 · A/D 换帧 · 回车确认')
        b.label(text='跨镜按空格逐镜记录 · 保持 A–D 顺序')
    else:
        b.prop(s,'count')
        b.label(text='按最佳同框从左至右编号，限当前镜头')
    b.label(text='未选镜头写入静置姿态 · 建议按镜头截取',icon='INFO')
    b.operator('ms181.run',text='停止' if _task else '检测并提取').op='stop' if _task else 'start'
    if s.status:b.label(text=s.status)
    b=l.box();b.prop(s,'result');b.prop(s,'target');b.prop(s,'mode')
    if s.mode!='APPEND':b.prop(s,'start')
    if s.mode=='RANGE':
        b.prop(s,'lo');b.prop(s,'hi')
    if k=='QUADRUPED':
        b.prop(s,'structure')
        b.prop(s,'stage_group',text='同框站位及纵深避让')
        if s.stage_group:b.label(text='同体型 · 骨架原点对齐 · 深度仅供参考',icon='INFO')
    b.prop(s,'sparse')
    b.operator('ms181.run',text='写入活动角色').op='write'
    rigs=workflow184.selected(c)
    if 2<=len(rigs)<=4:
        for tag,r in zip('ABCD',rigs):b.label(text=f'{tag} → {r.name}')
        b.operator('ms181.run',text='批量写入 · 从 A 开始').op='batch'
    if adapter:
        row=b.row(align=True)
        row.operator('ms181.run',text='上一缺失段').op='prev_gap'
        row.operator('ms181.run',text='下一缺失段').op='next_gap'
        patch181.draw(l,c,k)

classes=(Settings,Pick,Command)
def register():
    for cls in classes:bpy.utils.register_class(cls)
    bpy.types.Scene.ms181=bpy.props.PointerProperty(type=Settings)
    patch181.register()
def unregister():
    stop();patch181.unregister()
    del bpy.types.Scene.ms181
    for cls in reversed(classes):bpy.utils.unregister_class(cls)
