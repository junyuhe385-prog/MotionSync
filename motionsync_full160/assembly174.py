"""Append only the dependency graph of a MotionSync take, preserving artist data."""
import bpy, json, hashlib, re
from pathlib import Path
from . import cd29
from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty, StringProperty

PROP=('MS_Prop','MS_Silk','Butt |','Socket |','Leaf |')
ACTOR=('VM_Basemesh','Eyes_Female')
def rig_poll(self,o):
    return o.type=='ARMATURE'

def _model_items_callback(self, context):
    from .library187 import items
    return items()


class Options(bpy.types.PropertyGroup):
    mode: EnumProperty(name='导入方式',items=[('NEW','新增到当前工程','独立集合'),('WRITE','写入已有角色','使用新动作层'),('APPEND','末尾追加','以所有目标的最晚结束帧为准'),('RANGE','替换指定区间','只叠加指定帧段')])
    continuity: BoolProperty(name="自动动作复核",description="转写采样前自动核对转向、肢体投影和遮挡恢复。取消可导入原始结果",default=True)
    grip177: BoolProperty(name='智能握持与可逆吸合',description='复用缓存中的手腕与兵器观测。低置信度保留底稿，已修复区间可在局部快修中清除',default=True)
    show_cd29: BoolProperty(default=False)
    model_a: EnumProperty(items=_model_items_callback,default=0)
    model_b: EnumProperty(items=_model_items_callback,default=0)
    model_c: EnumProperty(items=_model_items_callback,default=0)
    model_d: EnumProperty(items=_model_items_callback,default=0)
    actors: BoolProperty(name='角色动作',default=True)
    props: BoolProperty(name='兵器与道具',default=True)
    cameras: BoolProperty(name='分镜相机',default=True)
    portrait: BoolProperty(name='竖屏相机匹配原片画幅',default=True,description='新增竖屏相机时同步场景输出宽高和方形像素，关闭后保留当前画幅')
    switch: BoolProperty(name='启用时间轴切机',default=False)
    a: PointerProperty(name='人物 A',type=bpy.types.Object,poll=rig_poll)
    b: PointerProperty(name='人物 B',type=bpy.types.Object,poll=rig_poll)
    c: PointerProperty(name='人物 C',type=bpy.types.Object,poll=rig_poll)
    d: PointerProperty(name='人物 D',type=bpy.types.Object,poll=rig_poll)
    start: IntProperty(name='目标起始帧',default=1,min=1,max=1048574)
    first: IntProperty(name='源起始帧',default=1,min=1)
    last: IntProperty(name='源结束帧 · 0 到末尾',default=0,min=0)
    conform: BoolProperty(name='按当前帧率保持时长',default=True)
    status: StringProperty(name='最近导入')
    allow: BoolProperty(name='确认导入草稿、旧版或回退结果',default=False,options={'SKIP_SAVE'})

def result(root):
    supported=('Duel.blend','Group.blend','take_0/actor.blend','take_0/Props.blend')
    p=root/'result174.json'
    if p.is_file():
        info=json.loads(p.read_text('utf8'))
        if info['file'] not in supported:raise ValueError('成品类型不匹配')
        return info
    if not (root/'Duel.blend').exists():
        if (root/'take_1').exists() and not (root/'Group.blend').is_file():raise ValueError('多人合场文件缺失')
        for name in ('Group.blend','take_0/Props.blend','take_0/actor.blend'):
            if (root/name).is_file():
                return dict(file=name,review=True,effective='旧任务',reason='缺少成品校验',
                            count=1 if '/' in name else len(list(root.glob('take_*/actor.blend'))))
        raise ValueError('尚未生成合场文件')
    f=root/'measure171.json'
    v=json.loads(f.read_text('utf-8-sig')).get('Duel',{}).get('version') if f.exists() else None
    return dict(effective=v or '未记录',review=True,reason='旧任务，缺少成品校验',file='Duel.blend')

def load_stage(sc,path,opt,count=2):
    with bpy.data.libraries.load(str(path),link=False) as (src,tmp):
        cameras={n for n in src.objects if re.match(r'MS\d+\s',n)} or ({'R6_Background_Reference'} if 'R6_Background_Reference' in src.objects else {'AG_FixedCam'})
        names=[n for n in src.objects if n.startswith(ACTOR+('B | common camera','C | common camera','D | common camera','rig','char_grp','cs_','MS Grip','MS174 |','MotionSync |','White | camera','MS181 |','Grip Socket','MS170 |')) or
               (opt.props and n.startswith(PROP)) or ((opt.cameras if opt.mode=='NEW' else getattr(opt,'continuity',False)) and n in cameras)]
        tmp.objects=list(names)
    obs=dict(zip(names,tmp.objects))
    root=bpy.data.collections.new('MotionSync · '+path.parent.name)
    sc.collection.children.link(root)
    groups={}
    def group(key):
        if key not in groups:
            col=bpy.data.collections.new('MS · '+key)
            root.children.link(col)
            groups[key]=col
        return groups[key]
    if not all(obs.values()):raise ValueError('缺失源对象')
    rigs=[o for name,o in sorted(obs.items()) if o.type=='ARMATURE']
    if len(rigs)!=count or not 1<=count<=4:raise ValueError('成品角色数量与清单不一致')
    for k,r in enumerate(rigs):r['ms174_role']='ABCD'[k]
    for name in ('AG_FixedCam','R6_Background_Reference'):
        if name in obs:obs[name]['first']=1
    shapes={p.custom_shape for o in rigs for p in o.pose.bones if p.custom_shape}
    if opt.mode=='NEW' and not opt.actors:
        keep=set()
        for o in obs.values():
            if o.type=='CAMERA':
                while o:keep.add(o);o=o.parent
        obs={n:o for n,o in obs.items() if o in keep}
    weapons=path.parent/'weapons174.json'
    if weapons.exists():
        spec=json.loads(weapons.read_text())
        def include(k,obj):
            if not k.startswith(PROP):return True
            role=0
            while obj:
                if obj==obs.get('White | camera alignment'):role=1
                obj=obj.parent
            return spec[role]['kind'] in ('SPEAR','SWORD','SHORT')
        obs={k:v for k,v in obs.items() if include(k,v)}
    for name,o in obs.items():
        if o in shapes or name.startswith('cs_'):key='内部 · 控制器形状'
        elif o.type=='ARMATURE' or name.startswith(ACTOR):key='角色'
        elif name.startswith(PROP):key='兵器'
        elif o.type=='CAMERA':key='分镜相机'
        else:key='内部 · 对齐与握点'
        col=group(key)
        col.objects.link(o)
        if key.startswith('内部'):
            col.hide_render=True
            o.hide_select=True
            if key.endswith('形状'):col.hide_viewport=True
            elif o.type=='EMPTY':o.empty_display_size=.00001
    bpy.context.view_layer.update()
    for o in obs.values():
        if o.type=='EMPTY':o.hide_set(True)
    cams=sorted([(int(o['first']),o) for o in obs.values() if o.type=='CAMERA' and 'first' in o],key=lambda x:x[0])
    if opt.mode=='NEW' and opt.cameras and not cams:raise ValueError('没有可用的分镜机位')
    return root,obs,cams

def snapshot():
    return {o.as_pointer() for o in bpy.data.user_map()}

def cleanup(old,keep=()):
    # Remove only newly loaded IDs. Preserve dependencies referenced by retained IDs.
    users=bpy.data.user_map()
    doomed={o for o in users if o.as_pointer() not in old and o not in keep}
    while True:
        next_set={o for o in doomed if not (users[o]-doomed)}
        if len(next_set)==len(doomed):break
        doomed=next_set
    if doomed:bpy.data.batch_remove(ids=list(doomed))

def apply(c,folder,opt):
    sc=c.scene
    info=result(folder)
    path=folder/info['file']
    if bpy.data.filepath and path.resolve()==Path(bpy.data.filepath).resolve():raise ValueError('该成品已经打开，请在目标工程中导入')
    if not (folder/'complete').is_file() or not path.is_file():raise ValueError('动作成品尚未完成')
    if info.get('review') and not opt.allow:raise ValueError('请先核对生效版本和回退提示')
    if info.get('sha256') and hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:
        raise ValueError('成品已被修改，文件校验不符')
    if opt.mode=='NEW' and not opt.actors and (not opt.cameras or opt.props):raise ValueError('兵器需要角色握点。仅镜头请取消兵器')

    time=sc.frame_current,sc.frame_subframe
    restore_camera=sc.camera
    old=snapshot()
    markers=[]
    roots=set(sc.collection.children)
    undo=[]
    try:
        root,obs,cams=load_stage(sc,path,opt,info.get('count',2))
        version=info.get('effective','?')
        root['ms174_version']=version
        fps=sc.render.fps/sc.render.fps_base
        source=info.get('fps')
        if not source:
            import numpy as np
            with np.load(folder/'take_0/actor.npz',allow_pickle=False) as a:source=float(a['fps'])
        if abs(fps-source)>1e-4 and not opt.conform:raise ValueError('帧率不一致，请启用保持时长')
        from .clock174 import timeline
        ratio=fps/source
        root['ms_source_fps']=float(source)
        report=None
        if getattr(opt,'continuity',False) and (opt.mode!='NEW' or opt.actors) and cams:
            from .continuity174 import process
            report=process(sc,obs,cams,folder,info,source,old,(opt.first,opt.last) if opt.mode=='RANGE' else None)
            root['ms_auto174']=json.dumps(report,ensure_ascii=False)
            print('AUTO175',report,flush=True)
        from . import tools175
        specs=tools175.identify(folder,info,obs) if opt.props else {}
        if opt.actors or opt.mode!="NEW":tools175.merge_cuts(folder,obs)
        if opt.mode=='NEW':
            cams=timeline(obs,cams,ratio,old)
            if opt.actors:
                cd29.dress(root,obs,opt)
                from .skinreview import annotate
                annotate(obs.values(),folder,ratio)
        if opt.mode!='NEW':
            from .retarget180 import route
            root,specs=route(sc,root,obs,opt,undo,ratio,specs,folder)
        handles=tools175.configure(sc,root,obs,specs,opt,ratio) if specs else []
        if report:tools175.mark(sc,root,report,opt,ratio,markers)
        if opt.mode=='NEW' and opt.cameras and opt.switch:
            used={m.frame for m in sc.timeline_markers if m.camera}
            if any(f in used for f,_ in cams):raise ValueError('已有同帧标记，取消启用切机后重试')
            for f,o in cams:
                m=sc.timeline_markers.new('MS174 | '+o.name,frame=f)
                markers.append(m)
                m.camera=o
        if opt.mode=='NEW' and cams and getattr(opt,'portrait',True):
            track=folder/'take_0/track.npz'
            if track.is_file():
                import numpy as np
                with np.load(track,allow_pickle=False) as data:
                    w,h=map(int,data['size'])
                if 4<=w<h<=65536:
                    render=sc.render
                    attrs=('resolution_x','resolution_y','pixel_aspect_x','pixel_aspect_y')
                    saved={k:getattr(render,k) for k in attrs}
                    undo.append(lambda: [setattr(render,k,v) for k,v in saved.items()])
                    render.resolution_x,render.resolution_y=w,h
                    render.pixel_aspect_x=render.pixel_aspect_y=1.
        c.view_layer.update()
        opt.status='已导入 '+version+' · '+str(len(cams) if opt.mode=='NEW' else 0)+' 个机位'
        if report is not None:
            opt.status+=' · '+('自动复核完成' if 'A' in report else '未复核 · 保留原动作')
        if handles and getattr(opt,'grip177',True):
            from . import auto177
            opt.status+=' · '+auto177.apply(sc,root,handles,folder,opt,ratio)
        if opt.mode!='NEW' or opt.actors:
            if opt.mode=='NEW':
                from .library187 import replace_roles
                replace_roles(sc,root,obs,opt,ratio)
            from . import gesture185
            opt.status+=gesture185.imported(sc,root,obs,folder,opt,ratio,handles,undo)
            from . import firearm186
            opt.status+=firearm186.imported(sc,root,obs,folder,opt,ratio,undo)
        opt.allow=False
        # Restore the frame first: Blender may activate a timeline camera on seek.
        # Only adopt an imported camera after the entire import has succeeded.
        if restore_camera is None and opt.mode=='NEW' and opt.cameras and cams:
            restore_camera=cams[0][1]
    except Exception:
        for fn in reversed(undo):fn()
        for m in markers:sc.timeline_markers.remove(m)
        for col in list(sc.collection.children):
            if col not in roots:sc.collection.children.unlink(col)
        c.view_layer.update()
        cleanup(old)
        raise
    finally:
        sc.frame_set(time[0],subframe=time[1])
        sc.camera=restore_camera
    cleanup(old)
    return root

def assign_cast(s,data):
    boxes=data['targets']
    if not 1<=len(boxes)<=4 or data['start']<1 or any(len(b)!=3 or min(b)<0 or b[2]<1 for b in boxes):
        raise ValueError('人物框无效')
    if s.local140 or s.edits!='[]' or s.swap_shots!='[]':raise ValueError('请先退出局部编辑并处理手动修正')
    if len(set(map(tuple,boxes)))!=len(boxes):raise ValueError('重复人物框')
    s.review_dir=''
    s.dual=len(boxes)>1
    s.count140=max(2,len(boxes))
    s.start=data['start']
    s.actor='0'
    s.fight173=len(boxes)==2
    s.use_reid=True
    s.masks=True
    s.prop168=False
    s.bare171=False
    s.weaponA174=s.weaponB174='AUTO'
    for k in ('vision175','joint176','dual177','id178','id179','id180','id181','guard171','guard172'):
        setattr(s,k,True)
    for i,key in enumerate(('target','partner','third','fourth')):
        setattr(s,key,boxes[i] if i<len(boxes) else (0,0,0))

_scout=None
def scouting():
    return _scout is not None and _scout.poll() is None

def stop_scout():
    if scouting():_scout.terminate()

class Cast(bpy.types.Operator):
    bl_idname='msfull160.cast174'
    bl_label='智能预检 · 1–4 人'
    bl_description='点击候选框勾选或移除，A/D 切样本，R 清空，回车确认，Esc 取消'
    bl_options={'UNDO'}
    def execute(self,c):
        global _scout
        import tempfile,subprocess
        from . import absolute,review,proc
        from . import cameraonly174
        if cameraonly174.busy() or scouting() or review.active() or (proc and proc.poll() is None):
            self.report({'ERROR'},'已有任务运行中')
            return {'CANCELLED'}
        s=c.scene.msfull160
        self.video=absolute(s.video)
        d=absolute(c.window_manager.msfull160_engine)
        if s.edits!='[]' or s.local140 or not self.video.is_file() or not (d/'scout174.py').is_file():
            self.report({'ERROR'},'请检查视频和 R174.6 引擎，并退出局部修正')
            return {'CANCELLED'}
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'cast.json'
        self.child=subprocess.Popen([str(d.parent/'vision/env/Scripts/python.exe'),str(d/'scout174.py'),str(self.video),str(self.path)],creationflags=subprocess.CREATE_NO_WINDOW)
        # Grant the newly launched picker (only this PID) foreground activation.
        if __import__('sys').platform=='win32':
            import ctypes
            ctypes.windll.user32.AllowSetForegroundWindow(self.child.pid)
        _scout=self.child
        self.timer=c.window_manager.event_timer_add(.2,window=c.window)
        c.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def modal(self,c,e):
        from . import absolute
        if e.type=='ESC' and self.child.poll() is None:self.child.terminate()
        if e.type!='TIMER' or self.child.poll() is None:return {'PASS_THROUGH'}
        c.window_manager.event_timer_remove(self.timer)
        try:
            s=c.scene.msfull160
            if absolute(s.video)!=self.video:raise ValueError('视频已变更，请重新预检')
            if not self.path.exists():
                if self.child.returncode:self.report({'WARNING'},'未取得有效候选，请手动框选')
                return {'CANCELLED'}
            data=json.loads(self.path.read_text('utf8'))
            assign_cast(s,data)
            self.report({'INFO'},f"已确认 {len(data['targets'])} 人 · 第 {s.start} 帧")
            return {'FINISHED'}
        except (ValueError,OSError) as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        finally:self.tmp.cleanup()

class Smart(bpy.types.Operator):
    bl_idname='msfull160.smart174'
    bl_label='智能双人 · 自动选人和兵器'
    bl_options={'UNDO'}
    def execute(self,c):
        s=c.scene.msfull160
        if s.local140 or s.edits!='[]':
            self.report({'ERROR'},'请先完成局部编辑或取消局部模式')
            return {'CANCELLED'}
        s.count140=2
        for key in ('dual','fight173','vision175','joint176','dual177','id178','id179','id180','id181','guard171','guard172','auto_pair171','use_reid','support167','masks'):
            setattr(s,key,True)
        s.bare171=False
        s.weaponA174=s.weaponB174='AUTO'
        # Keep the selected extraction quality, including the AUTO default.
        if s.target[2] or s.partner[2]:self.report({'INFO'},'保留已有目标框，手选优先')
        return {'FINISHED'}

class Import(bpy.types.Operator):
    bl_idname='msfull160.assemble174'
    bl_label='导入动作成品'
    bl_options={'REGISTER','UNDO'}
    def execute(self,c):
        try:apply(c,Path(bpy.path.abspath(c.scene.msfull160.result)),c.scene.ms174)
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        return {'FINISHED'}

def draw(box,c,folder):
    opt=c.scene.ms174
    if not any((folder/f).is_file() for f in ('result174.json','Duel.blend','Group.blend','take_0/actor.blend')):return False
    b=box.box()
    try:info=result(folder)
    except Exception:
        b.label(text='成品清单无法读取',icon='ERROR')
        return True
    b.label(text='生效版本 · '+info['effective'])
    if info.get('mixed'):b.label(text='单方持械 · 当前采用草稿合场',icon='INFO')
    if (folder/'weapons174.json').exists():
        try:
            for role,item in zip('AB',json.loads((folder/'weapons174.json').read_text())):
                b.label(text=role+' · '+{'SWORD':'短兵器','SPEAR':'长杆','UNKNOWN':'待确认 · 未绑定','NONE':'徒手'}[item['kind']])
        except (OSError,ValueError,KeyError):b.label(text='兵器记录异常',icon='ERROR')
    if info.get('review'):
        b.label(text={'draft':'快速草稿 · 未执行全网格验收','stage_failure':'阶段异常，已回退','candidate_not_applied':'候选未采用'}.get(info['reason'],info['reason']),icon='INFO')
        for e in info.get('errors',[]):b.label(text=e)
        b.prop(opt,'allow')
    if info['file']=='Duel.blend' and info.get('engine')!='standard' and (folder/'source.sha').exists() and (folder/'result174.json').exists():
        adjust=b.box()
        adjust.label(text='纠正持械 · 保留原动作文件')
        s=c.scene.msfull160
        adjust.prop(s,'bare171')
        if not s.bare171:
            adjust.prop(s,'weaponA174');adjust.prop(s,'weaponB174')
        adjust.operator('msfull160.rebind174')
    b.prop(opt,'mode')
    b.prop(opt,'conform')
    if opt.mode=='NEW':
        for k in ('actors','props','cameras'):b.prop(opt,k)
        if opt.actors and opt.cameras and info.get('count',2)<=2:b.prop(opt,'continuity')
        if opt.actors:cd29.choices(b,opt,info.get('count',2))
        if opt.cameras:
            b.prop(opt,'switch')
            b.prop(opt,'portrait')
    else:
        if info.get('count',2)<=2:b.prop(opt,'continuity')
        b.label(text='留空即跳过 · 至少指定一个目标')
        from . import mapping180
        for role in 'abcd'[:info.get('count',2)]:mapping180.draw(b,opt,role)
        b.prop(opt,'props')
        if opt.mode!='APPEND':b.prop(opt,'start')
        if opt.mode=='RANGE':b.prop(opt,'first');b.prop(opt,'last')
        b.label(text='ARP 原生 / 通用 FK · 新建 NLA 层')
    if opt.props and info.get('count',2)<=2:b.prop(opt,'grip177')
    b.operator(Import.bl_idname,icon='IMPORT')
    if opt.status:b.label(text=opt.status)
    return True
