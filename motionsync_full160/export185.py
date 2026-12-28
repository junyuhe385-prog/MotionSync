"""Snapshot a take, then bake it in a disposable factory-startup Blender."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty


def targets(context):
    selected = list(context.selected_objects)
    rigs = [o for o in selected if o.type == 'ARMATURE']
    for o in selected:
        if o.type == 'MESH' and (arm := o.find_armature()) and arm not in rigs:
            rigs.append(arm)
    return rigs


def rigid(context):
    return any(o.type=='MESH' and 'ms_rigid180_backup' in o for o in context.selected_objects)


def bake(context, filepath, rigs, first, last, deform=True, preset='BLENDER', props=True, cameras=True):
    """Never seek, clear actions, change selection, or toggle visibility in the artist's scene."""
    sc = context.scene
    rigs = list(rigs)
    if (not rigs and not (props and rigid(context))) or any(r.type != 'ARMATURE' or r.name not in sc.objects for r in rigs):
        raise ValueError('请先选中要导出的骨架或蒙皮角色')
    if context.mode == 'EDIT_ARMATURE' or context.mode.startswith('EDIT_'):
        raise ValueError('请先退出编辑模式')
    if first > last:
        raise ValueError('导出帧段无效')
    if preset not in {'BLENDER', 'UE5', 'UNITY'}:
        raise ValueError('导出预设无效')
    target = Path(bpy.path.abspath(str(filepath))).absolute()
    if target.suffix.lower() not in {'.fbx', '.glb'} or not target.parent.is_dir():
        raise ValueError('请选择已有目录中的 .fbx 或 .glb 文件')
    with TemporaryDirectory(prefix='MS185_') as tmp, TemporaryDirectory(
            prefix='.ms185_', dir=target.parent) as out:
        tmp = Path(tmp)
        path = Path(out) / target.name
        config = dict(scene=sc.name, layer=context.view_layer.name, path=str(path),
                      rigs=[r.name for r in rigs], first=int(first), last=int(last),
                      selected=[o.name for o in context.selected_objects if o.type == 'MESH'],
                      deform=deform, preset=preset, props=props, cameras=cameras)
        source = tmp / 'snapshot.blend'
        bpy.data.libraries.write(str(source), {sc}, path_remap='ABSOLUTE')
        (tmp/'job.json').write_text(json.dumps(config), 'utf8')
        worker = Path(__file__).with_name('export185_worker.py')
        cmd = [bpy.app.binary_path, '--factory-startup', '--disable-autoexec', '-b', str(source),
               '-t', str(min(os.cpu_count() or 4, 8)), '--python-exit-code', '1', '-P', str(worker),
               '--', str(tmp)]
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if run.returncode or not path.exists() or path.stat().st_size < 64 or not (tmp/'result.json').exists():
            details = run.stdout.decode('utf8', 'replace')
            print(details[-3500:])
            error = tmp/'error.txt'
            raise RuntimeError(error.read_text('utf8')[:350] if error.exists() else '后台导出失败，请检查控制台日志')
        result = json.loads((tmp/'result.json').read_text('utf8'))
        os.replace(path, target)
        return result


class Settings185(bpy.types.PropertyGroup):
    show: BoolProperty(default=False)
    deform: BoolProperty(name='仅变形骨', default=True)
    props: BoolProperty(name='道具', default=True, description='导出所选刚体网格和随角色运动的兵器')
    cameras: BoolProperty(name='分镜相机', default=True)
    preset: EnumProperty(name='坐标', items=[
        ('BLENDER','Blender','FBX 前向 -Z、向上 Y，保留场景单位'),
        ('UE5','UE5','FBX 前向 -Y、向上 Z，厘米转换'),
        ('UNITY','Unity','FBX 前向 -Z、向上 Y，单位写入文件')])
    format: EnumProperty(name='格式', items=[('FBX','FBX',''),('GLB','GLB','')])
    preview: BoolProperty(name='仅预览区间', description='使用已启用的时间轴预览区间')


class Export185(bpy.types.Operator):
    bl_idname = 'msfull160.clean_export185'
    bl_label = '烘焙并导出'
    bl_description = '在后台副本逐帧合并可见动作层与约束，导出选中角色及蒙皮'
    filepath: StringProperty(subtype='FILE_PATH')
    check_existing: BoolProperty(default=True, options={'HIDDEN'})
    filter_glob: StringProperty(default='*.fbx;*.glb', options={'HIDDEN'})

    def check(self, context):
        ext = '.' + context.scene.ms_export185.format.lower()
        if self.filepath and not self.filepath.lower().endswith(ext):
            self.filepath = str(Path(self.filepath).with_suffix(ext))
            return True
        return False

    def invoke(self, context, event):
        if not targets(context) and not rigid(context):
            self.report({'WARNING'}, '请先选中一套或多套骨架，也可选蒙皮角色')
            return {'CANCELLED'}
        self.filepath = bpy.path.abspath('//MotionSync.'+context.scene.ms_export185.format.lower())
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        sc = context.scene
        cfg = sc.ms_export185
        if cfg.preview and not sc.use_preview_range:
            self.report({'WARNING'}, '请先设置并启用时间轴预览区间')
            return {'CANCELLED'}
        first,last = (sc.frame_preview_start,sc.frame_preview_end) if cfg.preview else (sc.frame_start,sc.frame_end)
        try:
            result = bake(context,self.filepath,targets(context),first,last,cfg.deform,cfg.preset,cfg.props,cfg.cameras)
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        self.report({'INFO'},f"导出完成 · {result['rigs']} 套骨架 · {result['frames']} 帧")
        if result.get('warnings'):
            self.report({'WARNING'},'；'.join(result['warnings'][:3]))
        return {'FINISHED'}


def draw(layout, context):
    opt = context.scene.ms_export185
    box = layout.box()
    box.prop(opt,'show',text='干净导出',icon='TRIA_DOWN' if opt.show else 'TRIA_RIGHT',emboss=False)
    if not opt.show:
        return
    box.label(text='选中骨架或蒙皮角色 · 可多选')
    box.prop(opt,'format',expand=True)
    if opt.format == 'FBX':
        box.prop(opt,'preset')
    else:
        box.label(text='GLB · 标准 Y 向上')
    row=box.row(align=True)
    row.prop(opt,'deform')
    row.prop(opt,'preview')
    row=box.row(align=True)
    row.prop(opt,'props')
    row.prop(opt,'cameras')
    box.operator(Export185.bl_idname,icon='EXPORT')


def register():
    bpy.utils.register_class(Settings185)
    bpy.types.Scene.ms_export185 = PointerProperty(type=Settings185)
    bpy.utils.register_class(Export185)


def unregister():
    bpy.utils.unregister_class(Export185)
    del bpy.types.Scene.ms_export185
    bpy.utils.unregister_class(Settings185)
