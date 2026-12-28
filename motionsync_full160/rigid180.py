"""Object-only tracking. OpenCV runs in the existing vision environment."""
from pathlib import Path
import json
import subprocess
import tempfile

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Quaternion, Vector
import numpy as np
if __package__:
    from . import layer187,projection187
else:
    import layer187,projection187



OPTIONS = dict(
    rigid180_mode=EnumProperty(name='空间',items=[('PLANE','2.5D 平面',''),('CAM','相机透视 3D','起始帧确定深度与中心偏移')]),
    rigid180_ground=BoolProperty(name='水平地面 · 固定起始高度'),
    rigid180_follow=BoolProperty(name='车头跟随轨迹',default=True),
    rigid180_bg=BoolProperty(name='补偿背景运镜',default=True),
    rigid180_bg_mode=EnumProperty(name='补偿模式', items=[
        ('AUTO','自动保护','低纹理或补偿突跳时降级为仅去抖或原始轨迹'),
        ('HIGHPASS','仅高通去抖','消除短周期抖动，保留镜头长距离移动'),
        ('FULL','完整背景补偿','按背景变换反算轨迹。低纹理和视差可能导致累积漂移')],default='AUTO'),
    rigid180_multi=BoolProperty(name='批量 · 按选中物体'),
    rigid180_angle=FloatProperty(name='角度容差 °',default=1.,min=.01),
    rigid180_pos=FloatProperty(name='位置容差 %',default=.3,min=.001),
    rigid180_radius=IntProperty(name='羽化半径',default=6,min=1,max=200),
    rigid180_move=bpy.props.FloatVectorProperty(name='局部位移',subtype='TRANSLATION'),
    rigid180_turn=bpy.props.FloatVectorProperty(name='局部旋转',subtype='EULER'),
    rigid180_push=FloatProperty(name='沿视线推移',unit='LENGTH'),
    rigid180_video=StringProperty(name='刚体视频', subtype='FILE_PATH', description='留空沿用主面板视频'),
    rigid180_method=EnumProperty(name='跟踪', items=[
        ('LK_AFFINE','光流仿射','双向光流与 RANSAC，适合纹理丰富的物体'),
        ('SAM','SAM 2.1 + CoTracker3','使用现有 CUDA 环境，支持前景遮挡恢复'),
        ('TEMPLATE','模板匹配','首帧模板匹配，相关性足够时细化旋转与缩放')]),
    rigid180_first=IntProperty(name='视频起帧', default=1, min=1),
    rigid180_last=IntProperty(name='止帧', default=0, min=0, description='0 表示视频末尾'),
    rigid180_start=IntProperty(name='烘焙起帧', default=1, min=-1048574, max=1048574),
    rigid180_plane=EnumProperty(name='平面', items=[('XZ','正视 XZ','父空间，朝向 -Y'), ('XY','顶视 XY','父空间，朝向 +Z')]),
    rigid180_height=FloatProperty(name='画面高度', default=2, min=.0001, unit='LENGTH'),
    rigid180_depth=FloatProperty(name='纵深系数', default=0., unit='LENGTH',
                                  description='沿朝向移动 (相对尺寸 - 1) × 系数，非实测深度'),
    rigid180_scale=BoolProperty(name='等比缩放', default=True),
    rigid180_smooth=BoolProperty(name='One-Euro 平滑', default=True),
    rigid180_cutoff=FloatProperty(name='截止 Hz', min=.01, default=1.5),
    rigid180_beta=FloatProperty(name='响应 β', min=0., default=.03, precision=3),
)
_KEY = 'ms_rigid180_backup'
_job = None


def _rotation(ob):
    if ob.rotation_mode == 'QUATERNION':
        return 'rotation_quaternion'
    if ob.rotation_mode == 'AXIS_ANGLE':
        return 'rotation_axis_angle'
    return 'rotation_euler'


def _check(ob):
    if not ob or not ob.select_get() or ob.mode != 'OBJECT' or not ob.is_editable:
        raise ValueError('请在物体模式选中可编辑的活动物体')
    ad = ob.animation_data
    if (ad and (ad.use_tweak_mode or any(t.is_solo for t in ad.nla_tracks) or (not ad.use_nla and len(ad.nla_tracks))
            or any(d.data_path in ('location','scale',_rotation(ob)) for d in ad.drivers)
            or ad.action_influence != 1 or ad.action_blend_type != 'REPLACE'
            or (ad.action and (not ad.action_slot or ad.action.library)))):
        raise ValueError('请使用本地动作，先停用 NLA、混合或变换驱动')
    if _KEY in ob:
        raise ValueError('此物体已有刚体烘焙，请先还原')


def _restore(sc, ob, state):
    ad = ob.animation_data
    old = state.get('old')
    if old:
        slot = next((s for s in old.slots if s.identifier == state['slot']), None)
        if not slot:
            raise ValueError('原动作插槽已变更')
        ad.action = old
        ad.action_slot = slot
    elif state['had_action']:
        raise ValueError('原动作已被移除')
    elif state['had_data']:
        ad.action = None
    else:
        ob.animation_data_clear()
    ob.rotation_mode = state['mode']
    for path in ('location','scale',_rotation(ob)):
        setattr(ob, path, state[path])
    sc.frame_set(sc.frame_current, subframe=sc.frame_subframe)


def restore(sc, ob):
    state = ob.get(_KEY) if ob else None
    if state and 'track' in state:
        layer187.detach(ob)
    elif not state or not ob.animation_data or not ob.animation_data.action or ob.animation_data.action != state.get('take'):
        raise ValueError('活动物体没有可还原的刚体动作，或当前动作已切换')
    _restore(sc, ob, state)
    del ob[_KEY]


def _rotation_rows(ob, axis, angles):
    mode = ob.rotation_mode
    if mode == 'AXIS_ANGLE':
        a, *v = ob.rotation_axis_angle
        base = Quaternion(v, a)
    elif mode == 'QUATERNION':
        base = ob.rotation_quaternion.normalized()
    else:
        prev = ob.rotation_euler.copy()
        base = prev.to_quaternion()
    rows = []
    for angle in angles:
        q = Quaternion(axis, -float(angle)) @ base
        if mode == 'QUATERNION':
            if rows and q.dot(rows[-1]) < 0:
                q.negate()
            rows.append(q)
        elif mode == 'AXIS_ANGLE':
            v, a = q.to_axis_angle()
            rows.append((a, *v))
        else:
            prev = q.to_euler(mode, prev)
            rows.append(tuple(prev))
    return rows


def bake(sc, ob, result):
    _check(ob)
    poses = np.asarray(result['poses'], dtype=float)
    start = sc.rigid180_start
    cuts=[]
    ratio=sc.render.fps/sc.render.fps_base/result['fps']
    times=start+np.arange(len(poses))*(1. if abs(ratio-1.)<1e-6 else ratio)
    times=np.where(np.abs(times-np.round(times))<1e-5,np.round(times),times)
    if (len(poses)<2 or not np.isfinite(poses).all() or not np.isfinite(times).all()
            or times[-1]>1048574 or np.min(np.diff(times.astype('f'))) <= .001):
        raise ValueError('运动数据或帧范围无效')
    ad = ob.animation_data
    old = ad.action if ad else None
    rot = _rotation(ob)
    state = dict(use_nla=ad.use_nla if ad else True, extrap=ad.action_extrapolation if ad else 'HOLD',mode=ob.rotation_mode, had_data=bool(ad), had_action=bool(old),
                 location=list(ob.location), scale=list(ob.scale))
    state[rot] = list(getattr(ob,rot))
    if old:
        state.update(old=old, slot=ad.action_slot.identifier)
    frame, sub = sc.frame_current, sc.frame_subframe
    try:
        sc.frame_set(start)
        axis = Vector((0,-1,0) if sc.rigid180_plane=='XZ' else (0,0,1))
        up = 2 if sc.rigid180_plane=='XZ' else 1
        loc = np.tile(np.array(ob.location, dtype=float), (len(poses),1))
        unit = sc.rigid180_height/result['height']
        loc[:,0] += unit*(poses[:,0]-poses[0,0])
        loc[:,up] -= unit*(poses[:,1]-poses[0,1])
        loc += (poses[:,2:3]-1)*sc.rigid180_depth*np.array(axis)
        tracks = {'location':loc, rot:_rotation_rows(ob, axis, poses[:,3])}
        if sc.rigid180_mode=='CAM':
            camera=sc.camera
            try:xyz,qs,cuts=projection187.project(sc,ob,result,times)
            finally:sc.camera=camera
            rows=[]
            prev=ob.rotation_euler.copy()
            for q in qs:
                if rot=='rotation_euler':
                    prev=q.to_euler(ob.rotation_mode,prev)
                    rows.append(tuple(prev))
                elif rot=='rotation_axis_angle':rows.append((q.angle,*q.axis))
                else:rows.append(tuple(q))
            tracks={'location':xyz,rot:rows}
        elif sc.rigid180_scale:
            tracks['scale'] = np.array(ob.scale)*poses[:,2:3]
    finally:
        sc.frame_set(frame, subframe=sub)
    act=bpy.data.actions.new(ob.name+' | 刚体')
    try:
        ad=ob.animation_data_create()
        ad.use_nla=True
        ad.action=act
        ad.action_slot=act.slots.new(id_type='OBJECT',name=ob.name)
        for path, rows in tracks.items():
            for i, values in enumerate(np.asarray(rows).T):
                fc = act.fcurve_ensure_for_datablock(ob, data_path=path, index=i)
                keys = fc.keyframe_points
                keys.add(len(times))
                keys.foreach_set('co',np.column_stack((times,values)).astype('f').ravel())
                for key in keys:
                    key.interpolation='CONSTANT' if round(key.co.x)+1 in cuts else 'LINEAR'
                fc.update()
        sc.frame_set(frame, subframe=sub)
        layer187.mount(sc,ob,state,act,times,result,cuts)
    except Exception:
        _restore(sc, ob, state)
        if not act.users:
            bpy.data.actions.remove(act)
        raise
    return times[-1]


def _config(sc):
    video = sc.rigid180_video or sc.msfull160.video
    if not video or not Path(bpy.path.abspath(video)).is_file():
        raise ValueError('请选择有效视频')
    return dict(video=str(Path(bpy.path.abspath(video)).resolve()), start=sc.rigid180_first,
                end=sc.rigid180_last, method=sc.rigid180_method, smooth=sc.rigid180_smooth,
                cutoff=sc.rigid180_cutoff, beta=sc.rigid180_beta,stabilize=sc.rigid180_bg,bg_mode=sc.rigid180_bg_mode,mode=sc.rigid180_mode)


def shutdown():
    global _job
    if _job is not None:
        job, _job = _job, None
        bpy.context.window_manager.event_timer_remove(job.timer)
        if job.proc.poll() is None:
            # Windows venv python.exe may be a launcher with a second interpreter.
            if hasattr(subprocess, 'CREATE_NO_WINDOW'):
                subprocess.run(['taskkill','/PID',str(job.proc.pid),'/T','/F'],
                               creationflags=subprocess.CREATE_NO_WINDOW, timeout=5)
            if job.proc.poll() is None:
                job.proc.kill()
            job.proc.wait(timeout=4)
        job.tmp.cleanup()


class MSFULL160Rigid180(bpy.types.Operator):
    bl_idname='msfull160.rigid180'
    bl_label='框选物体并烘焙'
    bl_options={'UNDO'}

    def execute(self,c):
        global _job
        if _job is not None:
            return {'CANCELLED'}
        try:
            _check(c.active_object)
            self.cfg = _config(c.scene)
            engine = Path(bpy.path.abspath(c.window_manager.msfull160_engine))
            py = engine.parent/('motion' if self.cfg['method']=='SAM' else 'vision')/'env/Scripts/python.exe'
            self.targets=_targets(c)
            if not 1<=len(self.targets)<=4:raise ValueError('请选中 1–4 个刚体')
            for o in self.targets:_check(o)
            if not c.window_manager.msfull160_engine or not py.is_file():
                raise ValueError('请在主面板设置完整引擎路径')
            self.target = c.active_object
            self.scene = c.scene
            self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            root = Path(self.tmp.name)
            (root/'input.json').write_text(json.dumps(dict(self.cfg,engine=str(engine.resolve()),targets=[o.name for o in self.targets])),encoding='utf8')
            with (root/'log.txt').open('wb') as out:
                self.proc = subprocess.Popen([str(py),'-I','-B',str(Path(__file__).with_name('rigid_worker180.py')),str(root)],
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdout=out,stderr=out)
            self.timer = c.window_manager.event_timer_add(.25, window=c.window)
            _job = self
            c.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            self.cancel(c)
            return {'CANCELLED'}

    def cancel(self,c):
        if _job is self:
            shutdown()

    def modal(self,c,event):
        if _job is not self or event.type=='ESC':
            self.cancel(c)
            return {'CANCELLED'}
        if event.type!='TIMER' or self.proc.poll() is None:
            return {'PASS_THROUGH'}
        try:
            root = Path(self.tmp.name)
            if self.proc.returncode or not (root/'output.json').exists():
                log = (root/'log.txt').read_text('utf8',errors='replace')
                raise ValueError('视觉引擎运行失败 '+log[-180:])
            result = json.loads((root/'output.json').read_text('utf8'))
            if result.get('cancelled'):
                return {'CANCELLED'}
            if 'error' in result:
                raise ValueError(result['error'])
            if c.scene != self.scene or c.active_object != self.target or _config(c.scene)!=self.cfg:
                raise ValueError('场景、物体或视频设置已变更，已取消写入')
            if self.targets!=_targets(c) or len(result['targets'])!=len(self.targets):raise ValueError('目标集合已变化')
            done=[];lost=0
            try:
                for o,row in zip(self.targets,result['targets']):
                    last=bake(c.scene,o,row)
                    lost+=len(row['lost']);done.append(o)
            except Exception:
                for ob in reversed(done):restore(c.scene,ob)
                raise
            self.report({'WARNING' if lost else 'INFO'},
                        f"烘焙至 {last:.2f} 帧，{lost} 帧待复核")
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        finally:
            self.cancel(c)


class MSFULL160RigidRestore180(bpy.types.Operator):
    bl_idname='msfull160.rigid_restore180'
    bl_label='还原刚体烘焙前的动画'
    bl_options={'UNDO'}

    def execute(self,c):
        try:
            restore(c.scene,c.active_object)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


def _targets(c):
    active=c.active_object
    return [active]+(sorted([o for o in c.selected_objects if o!=active],key=lambda o:o.name) if c.scene.rigid180_multi else [])


class Edit187(bpy.types.Operator):
    bl_idname='msfull160.rigid187_edit'
    bl_label='刚体轨道'
    bl_options={'UNDO'}
    cmd:StringProperty()
    def execute(self,c):
        try:layer187.edit(c.scene,c.active_object,self.cmd)
        except Exception as e:
            self.report({'ERROR'},str(e));return {'CANCELLED'}
        return {'FINISHED'}


classes=[MSFULL160Rigid180, MSFULL160RigidRestore180,Edit187]


def draw(layout,c):
    sc, ob = c.scene, c.active_object
    layout.label(text='活动物体 · '+(ob.name if ob else '未选中'))
    col = layout.column(align=True)
    col.enabled = _job is None
    def fields(*names):
        row = col.row(align=True)
        for name in names:
            row.prop(sc,'rigid180_'+name)
    fields('video')
    if not sc.rigid180_video:
        col.label(text='沿用主面板视频')
    fields('first','last')
    fields('method')
    fields('start')
    fields('mode')
    if sc.rigid180_mode=='PLANE':
        fields('plane')
        fields('height')
        fields('depth')
        fields('scale')
        if sc.rigid180_method=='SAM':
            fields('bg')
            if sc.rigid180_bg:fields('bg_mode')
    else:
        fields('ground')
        if sc.rigid180_ground:fields('follow')
        col.label(text='首帧对齐位置与深度')
    if sc.rigid180_method=='SAM':col.prop(sc,'rigid180_smooth',text='平滑中心与尺度')
    else:
        fields('smooth')
        if sc.rigid180_smooth:fields('cutoff','beta')
    fields('multi')
    if ob and sc.rigid180_multi:
        for i,o in enumerate(_targets(c)):col.prop(o,'name',text=str(i+1))
    col.label(text='A/D 切帧 · 1–4 切换目标')
    col.label(text='M 补锚 · R 重置 · 回车确认')
    col.operator('msfull160.rigid180',icon='TRACKER')
    if ob and _KEY in ob:
        if 'track' in ob[_KEY]:
            def button(row,key,title):row.operator(Edit187.bl_idname,text=title).cmd=key
            button(col,'MUTE','停用 / 启用刚体层')
            row=col.row(align=True)
            button(row,'PREV','上段失追');button(row,'NEXT','下段失追')
            fields('move');fields('turn');fields('push');fields('radius')
            button(col,'PATCH','在当前帧羽化修正')
            fields('angle');fields('pos')
            button(col,'THIN','稀疏贝塞尔抽稀')
            button(col,'UNDO','撤回上一次调整')
            col.operator('msfull160.clean_export185',text='干净导出')
        col.operator('msfull160.rigid_restore180',icon='LOOP_BACK')
    if _job is not None:
        layout.label(text='框选或追踪中…')
