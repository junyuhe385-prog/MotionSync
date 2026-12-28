"""MotionSync CD29: inspect evaluated skin over time without rewriting animation."""
import json
import time
import bpy
import numpy as np
from .weights187 import actor as controller, active, binding, broken_modifiers, check_links, deform

KEY = 'ms_cd29_motion_review'
_active = None


def coords(data):
    xyz = np.empty(len(data.vertices)*3, dtype=np.float32)
    data.vertices.foreach_get('co', xyz)
    return xyz.reshape(-1, 3)


def lengths(xyz, edges):
    d = xyz[edges[:, 0]]-xyz[edges[:, 1]]
    return np.sqrt(np.einsum('ij,ij->i', d, d))


def mark(ranges, frame):
    if ranges and ranges[-1][1]+1 == frame:
        ranges[-1][1] = frame
    else:
        ranges.append([frame, frame])


def action_stamp(rig):
    ad = rig.animation_data
    return ad.action.name if ad and ad.action else 'NLA / Pose'


def summary():
    return dict(visible=0, peak=0., p99=0., peak_frame=None, group='', anchor=0.,
                risk=[], hidden=[], flagged=0, broken=[], scale=[], nonfinite=[])


def bad_scale(obj):
    sizes = np.asarray(obj.matrix_world.to_scale())
    sizes = np.abs(sizes)
    return not np.isfinite(sizes).all() or (sizes < 1e-7).any() or (sizes > 1e5).any() or sizes.max() > 100*sizes.min()


def dominant(mesh, edge, valid):
    influence = {}
    for idx in edge:
        for g in mesh.data.vertices[int(idx)].groups:
            if g.group in valid and np.isfinite(g.weight) and g.weight > 0:
                influence[g.group] = influence.get(g.group, 0.) + g.weight
    return valid[max(influence, key=lambda i:(influence[i], -i))] if influence else '未绑定'


def measure(data, f, ratio, err):
    i, k = int(ratio.argmax()), int(.99 * len(ratio))
    peak, p99 = float(ratio[i]), float(np.partition(ratio,k)[k])
    data['visible'] += 1
    data['p99'] = max(p99, data['p99'])
    data['anchor'] = max(err, data['anchor'])
    if peak > data['peak'] or data['peak_frame'] is None:
        data.update(peak=peak, peak_frame=f)
    return i, bool(peak >= 3 or p99 >= 1.5 or (ratio>2).mean() >= .001 or err > .0001)


class Scan:
    """Use a frame-wide edge distribution, with independent per-mesh risk ranges."""
    def __init__(self, ctx, rig):
        self.sc = sc = ctx.scene
        self.saved = sc.frame_current, sc.frame_subframe, sc.camera
        self.rig = rig
        self.skin, meshes = binding(rig)
        if check_links(rig, self.skin):
            raise ValueError('请先检查 CD29 骨骼连接')
        self.links = [(k, v[0]) for k,v in json.loads(self.skin.get('cd29_map','{}')).items() if not v[1]]
        self.start, self.stop = (sc.frame_preview_start, sc.frame_preview_end) if sc.use_preview_range else (sc.frame_start, sc.frame_end)
        self.frame = self.start
        self.out = dict(summary(),start=self.start, end=self.stop, action=action_stamp(rig),
                        meshes={}, peak_mesh='', version=1)
        self.parts = []
        for obj in meshes:
            if obj.name not in ctx.view_layer.objects or obj.hide_get():
                continue
            mesh = obj.data
            edge = np.empty(len(mesh.edges)*2, np.int32)
            mesh.edges.foreach_get('vertices', edge)
            edge = edge.reshape(-1, 2)
            base = lengths(coords(mesh), edge)
            keep = base > (.00015 if self.links else 1.e-10)
            row = summary()
            self.out['meshes'][obj.name] = row
            self.parts.append((obj,edge[keep],base[keep],deform(obj,self.skin),row))
        if not self.parts:
            raise ValueError('请在当前视图层显示该角色')

    def step(self, ctx):
        if self.sc != ctx.scene or action_stamp(self.rig) != self.out['action']:
            raise ValueError('场景或动作已切换，已停止检查')
        f = self.frame
        self.sc.frame_set(f)
        dg = ctx.evaluated_depsgraph_get()
        out = self.out
        self.frame += 1
        skin = self.skin.evaluated_get(dg)
        rig = self.rig.evaluated_get(dg)
        err = 0.
        if self.links:
            align = rig.matrix_world.inverted_safe() @ skin.matrix_world
            err = max((align @ skin.pose.bones[b].head - rig.pose.bones[a].head).length for b,a in self.links)
        ratios, issues = [], set()
        flagged = False
        winner = None
        for obj, edges, base, valid, row in self.parts:
            mesh = obj.evaluated_get(dg)
            if mesh.hide_viewport or mesh.hide_render or not obj.visible_get(view_layer=ctx.view_layer):
                mark(row['hidden'], f)
                continue
            faults = []
            if broken_modifiers(mesh, skin):
                faults.append('broken')
            if bad_scale(mesh) or bad_scale(skin):
                faults.append('scale')
            data = mesh.data
            xyz = coords(data)
            if not np.isfinite(xyz).all():
                faults.append('nonfinite')
            for fault in faults:
                mark(row[fault], f)
                issues.add(fault)
            risk = bool(faults)
            if any(active(m,skin) for m in mesh.modifiers) and 'nonfinite' not in faults:
                if len(data.vertices) != len(obj.data.vertices) or len(data.edges) != len(obj.data.edges):
                    raise ValueError(obj.name + ' · 请暂时关闭改变拓扑的修改器')
                if not len(base):
                    raise ValueError(obj.name + ' · 没有可测量的网格边')
                ratio = lengths(xyz, edges)/base
                if not np.isfinite(ratio).all():
                    raise ValueError(f'{obj.name} · 第 {f} 帧边长无效')
                ratios.append(ratio)
                i, stretched = measure(row, f, ratio, err)
                risk |= stretched
                if row['peak_frame'] == f:
                    row['group'] = dominant(obj, edges[i], valid)
                    if winner is None or row['peak'] > winner[1]['peak']:
                        winner = obj.name,row
            if risk:
                row['flagged'] += 1
                mark(row['risk'], f)
                flagged = True
        for fault in issues:
            mark(out[fault], f)
        if ratios:
            _, global_risk = measure(out, f, np.concatenate(ratios), err)
            flagged |= global_risk
            if out['peak_frame'] == f:
                out.update(peak_mesh=winner[0],group=winner[1]['group'])
        elif not issues:
            mark(out['hidden'], f)
        if flagged:
            out['flagged'] += 1
            mark(out['risk'], f)

    def restore(self):
        frame, sub, camera = self.saved
        self.sc.frame_set(frame, subframe=sub)
        if self.sc.camera != camera:
            self.sc.camera = camera


class CycleActor(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_cycle'
    bl_label = '切换场景角色'
    bl_description = '在当前视图层按人物编号轮换控制器，保留时间轴位置'

    def execute(self, ctx):
        if _active or ctx.mode not in {'OBJECT','POSE'} or ctx.scene.is_nla_tweakmode:
            self.report({'WARNING'}, '请先退出编辑、NLA 微调或蒙皮检查')
            return {'CANCELLED'}
        roles = sorted([o for o in ctx.view_layer.objects if o.type == 'ARMATURE'
                        and ('ms_cd29' in o or 'ms_custom187' in o or ('ms174_role' in o and 'c_root_master.x' in o.pose.bones)) and not o.library and not o.hide_select
                        and not o.hide_viewport and o.visible_get()],
                        key=lambda o: (o.get('ms174_role',''),o.name))
        if not roles:
            self.report({'INFO'}, '当前视图层没有可选角色')
            return {'CANCELLED'}
        curr = controller(ctx.object)
        nxt = roles[(roles.index(curr)+1)%len(roles)] if curr in roles else roles[0]
        pose = ctx.mode == 'POSE'
        from .cd29 import activate
        activate(ctx,nxt)
        if pose:
            bpy.ops.object.mode_set(mode='POSE')
        self.report({'INFO'}, nxt.name)
        return {'FINISHED'}


class ReviewSkin(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_scan'
    bl_label = '逐帧检查动作蒙皮'
    bl_description = '使用预览范围或场景范围，跳过隐藏帧。Esc 取消。拉伸提示用于定位复查，不自动改权重或动画'
    _timer = None

    def execute(self, ctx):
        global _active
        rig = controller(ctx.object)
        if _active or not rig or rig.library or ctx.mode not in {'OBJECT','POSE'} or (ctx.screen and ctx.screen.is_animation_playing):
            self.report({'WARNING'}, '请停止播放并选中本地角色')
            return {'CANCELLED'}
        try:
            self.scan = Scan(ctx, rig)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        _active = self.scan
        try:
            if bpy.app.background:
                while self.scan.frame <= self.scan.stop:
                    self.scan.step(ctx)
                return self.finish(ctx, True)
            self._timer = ctx.window_manager.event_timer_add(.02, window=ctx.window)
            ctx.window_manager.progress_begin(0, self.scan.stop-self.scan.start+1)
            ctx.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return self.finish(ctx, False)

    def modal(self, ctx, event):
        if event.type == 'ESC':
            return self.finish(ctx, False)
        if event.type == 'TIMER' and self._timer is not None:
            try:
                s = self.scan
                deadline = time.monotonic()+.065
                while s.frame <= s.stop and time.monotonic() < deadline:
                    s.step(ctx)
                ctx.window_manager.progress_update(s.frame-s.start)
                if s.frame > s.stop:
                    return self.finish(ctx, True)
                if ctx.area:
                    ctx.area.tag_redraw()
            except Exception as e:
                self.report({'ERROR'}, str(e))
                return self.finish(ctx, False)
        return {'RUNNING_MODAL'}

    def cancel(self, ctx):
        if _active is self.scan:
            self.finish(ctx, False)

    def finish(self, ctx, save):
        global _active
        _active = None
        s = self.scan
        if self._timer:
            ctx.window_manager.event_timer_remove(self._timer)
            ctx.window_manager.progress_end()
            self._timer = None
        s.restore()
        if ctx.area:
            ctx.area.tag_redraw()
        if not save:
            return {'CANCELLED'}
        s.rig[KEY] = json.dumps(s.out,ensure_ascii=False,allow_nan=False)
        self.report({'INFO'}, '可见 %d 帧，建议复查 %d 帧' % (s.out['visible'], s.out['flagged']))
        return {'FINISHED'}


def annotate(actors, folder, ratio):
    """Keep the source diagnostics even if the engine cache is removed."""
    from .clock174 import switch_frame
    for rig in actors:
        role = rig.get('ms174_role')
        if not rig.get('ms_cd29') or role not in ('A','B','C','D'):
            continue
        path = folder / ('take_%d'%('ABCD'.index(role))) / 'boundaries173.json'
        if not path.is_file():
            continue
        try:
            rows = json.loads(path.read_text('utf8')).get('holds',[])
            spans = []
            for a,b,label in rows:
                f = switch_frame(int(a),ratio)
                g = switch_frame(int(b)+1,ratio)-1
                if g >= f and f >= 1:
                    spans.append([f,g,str(label)[:48]])
            if spans:
                rig['ms_cd29_source_spans'] = json.dumps(sorted(spans),ensure_ascii=False)
        except (AttributeError,OSError,TypeError,ValueError,OverflowError) as exc:
            print('MotionSync CD29: cannot read optional tracking diagnostics',role,exc)


def spans(rig):
    try:
        return [(int(a),int(b),str(label)) for a,b,label in json.loads(rig.get('ms_cd29_source_spans','[]'))]
    except (ValueError,TypeError,OverflowError):
        return []


ORIGINAL = 'ms_cd29_visibility_original'
PREVIEW = 'ms_cd29_visibility_preview'


def body_mesh(rig):
    return next((o for s in rig.children if 'cd29_map' in s for o in s.children
                 if o.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == s for m in o.modifiers)),None)


def hide_keys(action, frame):
    # Only edit native binary on/off tracks with a visible anchor on each side.
    if len(action.slots)!=1 or len(action.layers)!=1:
        raise ValueError('仅支持原生单槽显隐动作')
    curves = [fc for layer in action.layers for strip in layer.strips
              for bag in strip.channelbags for fc in bag.fcurves]
    if len(curves)!=2 or {fc.data_path for fc in curves}!={'hide_viewport','hide_render'}:
        raise ValueError('需要独立的视口和渲染显隐通道')
    keys = []
    for fc in curves:
        pts = fc.keyframe_points
        if fc.mute or fc.lock or fc.modifiers or not fc.is_valid or len(pts)<3:
            raise ValueError('不能更改受保护或自定义的显隐通道')
        j = next((i for i,k in enumerate(pts) if k.co.x>frame+1.e-5),len(pts))-1
        if j<=0 or j>=len(pts)-1 or [round(pts[i].co.y,4) for i in (j-1,j,j+1)] != [0.,1.,0.]:
            raise ValueError('请移至前后均有可见帧的原生隐藏区间内')
        if any(k.interpolation!='CONSTANT' for k in pts):
            raise ValueError('显隐通道含非恒定插值，已保留原动作')
        keys.append((pts[j],pts[j+1].co.x,fc))
    if keys[0][0].co.x != keys[1][0].co.x or keys[0][1]!=keys[1][1]:
        raise ValueError('视口和渲染显隐边界不一致')
    return keys


class ShowGap(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_gap'
    bl_label = '查看被隐藏的动作'
    bl_description = '在显隐动作副本上显示当前缺口，可还原。仅显示已有姿态，不能恢复被遮挡的真实动作'
    bl_options = {'UNDO'}
    restore: bpy.props.BoolProperty(default=False)

    def execute(self, ctx):
        rig = controller(ctx.object)
        mesh = body_mesh(rig) if rig and rig.get('ms_cd29') else None
        ad = mesh.animation_data if mesh else None
        if _active or not ad or not ad.action or mesh.library or ad.nla_tracks or ad.drivers or ctx.scene.is_nla_tweakmode:
            self.report({'WARNING'}, '仅支持 CD29 原生显隐动作')
            return {'CANCELLED'}
        if self.restore:
            original = mesh.get(ORIGINAL)
            if not isinstance(original,bpy.types.Action) or ad.action != mesh.get(PREVIEW):
                self.report({'WARNING'}, '动作已切换，未覆盖当前内容')
                return {'CANCELLED'}
            ad.action = original
            ad.action_slot = original.slots[0]
            del mesh[ORIGINAL],mesh[PREVIEW]
        else:
            if ORIGINAL in mesh:
                self.report({'WARNING'}, '请先恢复上次显隐预览')
                return {'CANCELLED'}
            f = ctx.scene.frame_current_final
            original = ad.action
            try:
                hide_keys(original,f)
            except ValueError as e:
                self.report({'WARNING'},str(e))
                return {'CANCELLED'}
            preview = original.copy()
            preview.name = original.name+' · 显隐预览'
            preview.use_fake_user = False
            for key,end,curve in hide_keys(preview,f):
                key.co.y = 0.
                curve.update()
            mesh[ORIGINAL],mesh[PREVIEW] = original,preview
            ad.action = preview
            ad.action_slot = preview.slots[0]
        ctx.scene.frame_set(ctx.scene.frame_current,subframe=ctx.scene.frame_subframe)
        return {'FINISHED'}


class SeekSkin(bpy.types.Operator):
    bl_idname = 'msfull160.cd29_seek'
    bl_label = '跳转到变形复查帧'
    kind: bpy.props.EnumProperty(items=[('PEAK','峰值',''),('BACK','上段',''),('NEXT','下段',''),('HIDDEN','隐藏',''),('SOURCE','源追踪','')])

    def execute(self, ctx):
        rig = controller(ctx.object)
        if not _active and rig and self.kind == 'SOURCE':
            rows = spans(rig)
            if not rows:
                return {'CANCELLED'}
            a,b,reason = next((s for s in rows if s[0] > ctx.scene.frame_current),rows[0])
            ctx.scene.frame_set(a)
            self.report({'INFO'}, f'{a}–{b} · {reason}')
            return {'FINISHED'}
        out = read(rig)
        if _active or not out or out['action'] != action_stamp(rig):
            return {'CANCELLED'}
        f = ctx.scene.frame_current
        if self.kind == 'PEAK':
            target = out['peak_frame']
        else:
            starts = [a for a,b in out['hidden' if self.kind=='HIDDEN' else 'risk']]
            if not starts:
                return {'CANCELLED'}
            if self.kind == 'BACK':
                target = next((t for t in reversed(starts) if t < f), starts[-1])
            else:
                target = next((t for t in starts if t > f), starts[0])
        if target is None:
            return {'CANCELLED'}
        ctx.scene.frame_set(target)
        return {'FINISHED'}


def read(rig):
    if rig and KEY in rig:
        try:
            out = json.loads(rig[KEY])
            if isinstance(out,dict) and out.get('version') == 1:
                return out
        except (TypeError,ValueError):
            pass


def draw(box, rig, frame):
    if _active:
        box.label(text=f'检查中 {_active.frame-_active.start} / {_active.stop-_active.start+1} · Esc 取消')
        return
    mesh = body_mesh(rig)
    if mesh and ORIGINAL in mesh:
        box.operator(ShowGap.bl_idname,text='恢复原始显隐',icon='LOOP_BACK').restore=True
        box.label(text='显隐预览中 · 不代表已恢复动作',icon='INFO')
        return
    if mesh and mesh.hide_viewport and mesh.animation_data:
        box.operator(ShowGap.bl_idname,text='在副本显示当前隐藏段',icon='HIDE_OFF')
    if rig.get('ms_auto174'):
        try:
            data=json.loads(rig['ms_auto174'])
            y=len(data.get('yaw_segments',[]))
            h=len(data.get('bridged',[]))
            box.label(text=f'复核记录 · 转向 {y} 段 · 补显 {h} 段')
            if data.get('armed_guard'):
                box.label(text='持械保护 · 限制握持侧修正',icon='INFO')
        except (ValueError,TypeError,AttributeError):
            pass
    rows = spans(rig)
    if rows:
        box.operator(SeekSkin.bl_idname, text='下一处源追踪提示 · %d 段'%len(rows), icon='NEXT_KEYFRAME').kind='SOURCE'
        for a,b,label in rows:
            if a <= frame <= b:
                box.label(text=f'{a}–{b} · {label}',icon='INFO')
    box.operator(ReviewSkin.bl_idname, icon='VIEWZOOM')
    out = read(rig)
    if not out:
        return
    if action_stamp(rig) != out['action']:
        box.label(text='动作已切换，请重新检查', icon='INFO')
        return
    box.label(text='上次检查 %d–%d · 可见 %d 帧' % (out['start'],out['end'],out['visible']))
    if out['peak_frame'] is not None:
        box.label(text='最大边长比 %.2f×' % out['peak'])
        mesh_name = out.get('peak_mesh')
        if mesh_name:
            box.label(text=mesh_name)
        box.label(text=out['group'])
        box.label(text='逐帧 P99 最高 %.2f×' % out['p99'])
        box.operator(SeekSkin.bl_idname, text='跳到峰值帧 %d' % out['peak_frame']).kind='PEAK'
    for name, row in out.get('meshes',{}).items():
        box.label(text=name)
        if row['peak_frame'] is not None:
            box.label(text='F%d · %.2f× · P99 %.2f×' % (row['peak_frame'],row['peak'],row['p99']))
            box.label(text=row['group'])
        for key, title in [('broken','修改器失效'),('scale','异常缩放'),('nonfinite','非有限顶点'),('risk','风险')]:
            for a,b in row[key]:
                box.label(text=f'{title} F{a}–{b}')
    if out['hidden']:
        box.operator(SeekSkin.bl_idname, text='下一隐藏段 · 共 %d 段'%len(out['hidden'])).kind='HIDDEN'
    if out['risk']:
        box.label(text='建议复查 %d 帧 · %d 段'%(out['flagged'],len(out['risk'])),icon='INFO')
        row = box.row(align=True)
        row.operator(SeekSkin.bl_idname,text='上一段').kind='BACK'
        row.operator(SeekSkin.bl_idname,text='下一段').kind='NEXT'
    box.label(text='改动关键帧后请重查')


