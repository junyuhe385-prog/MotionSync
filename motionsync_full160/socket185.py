"""Rigid prop anchors. Direct child empties use exact names (or Blender .001 suffix).

The active custom mesh is read only. The destination inherits its own animation
and +Z length driver. Two-point normalization is baked into a private mesh;
all sockets survive in mesh-local space without live links to the authoring rig.
Grip_Main's local X defines roll, with Y as a fallback for axial X.
"""
import math
import re

import bpy
from mathutils import Matrix, Vector

SLOTS = ('Grip_Main', 'Muzzle', 'Grip_Off', 'Stock')
LABEL = ('主手', '远端', '副手', '抵肩')
TAG = 'ms_socket185'
DATA = 'ms_slots185'
ORIGINAL = 'ms_original185'
FITTINGS = ('Leaf |', 'Socket |', 'Butt |')
EPS = 1.e-7


def markers(model):
    found = {}
    for obj in model.children:
        if obj.type != 'EMPTY':
            continue
        key = obj.get(TAG, re.sub(r'\.\d{3,}$', '', obj.name))
        if key in SLOTS:
            if key in found:
                raise ValueError('槽位重复，请移除多余标记 · ' + key)
            found[key] = obj
    return found


def local_slots(model):
    """Positions authored on empties, or baked on the replacement mesh."""
    found = markers(model)
    if found:
        return {k: o.matrix_local.translation.copy() for k, o in found.items()}
    packed = model.data.get(DATA, {})
    return {k: Vector(packed[k]) for k in SLOTS if k in packed}


def world_slots(model):
    return {k: model.matrix_world @ v for k, v in local_slots(model).items()}


def _fit(model, positions, length):
    # Work in scaled vectors so a nonuniformly scaled source is still usable.
    linear = model.matrix_world.to_3x3()
    if not all(math.isfinite(v) for point in positions.values() for v in point):
        raise ValueError('槽位坐标无效')
    if any(k not in positions for k in SLOTS[:2]):
        raise ValueError('请补齐 Grip_Main 与 Muzzle，或移除所有槽位使用旧版网格')
    main = positions['Grip_Main']
    axis = linear @ (positions['Muzzle'] - main)
    if axis.length < EPS or not math.isfinite(axis.length):
        raise ValueError('主手和远端不能重合')
    if length < EPS or not math.isfinite(length):
        raise ValueError('代理远端长度无效')
    anchor = markers(model).get('Grip_Main')
    basis = linear @ anchor.matrix_local.to_3x3() if anchor else linear
    z = axis.normalized()
    for ref in basis.col:
        # A nearly parallel reference suffers cancellation under dot-product
        # projection in float32, especially for hand-placed cursor markers.
        y = z.cross(ref)
        if y.length > 1.e-4 * ref.length:
            break
    else:
        raise ValueError('主手槽位坐标轴退化')
    y.normalize()
    local = Matrix((y.cross(z), y, z)) @ linear
    if abs(local.determinant()) < 1.e-15:
        raise ValueError('请检查道具缩放，不能为零')
    affine = (local * (length / axis.length)).to_4x4()
    return affine @ Matrix.Translation(-main)


def _proxy(obj):
    if obj.type != 'MESH':
        return None, None
    if 'take186' in obj:return obj,None
    # Imported takes can insert both an MS175 handle and a sliding-grip
    # controller. A selected leaf resolves to the actual tracked shaft.
    p = obj.parent
    while p:
        if 'blade175' in p:
            blade = p.get('blade175')
            if blade and (obj == blade or p.get('tip175') == obj or obj.name.startswith(FITTINGS)):
                return blade, p
            break
        if 'MS_source' in p and (obj.parent == p or obj.name.startswith('MS_Prop')):
            return obj, None
        p = p.parent
    return None, None


def _pieces(blade, node):
    if not node:
        return []
    return [o for o in node.children_recursive if o != blade and
            ((o.type == 'MESH' and o.name.startswith(FITTINGS)) or
             (o.type == 'CURVE' and o.name.startswith('MS_Silk')))]


def _targets(c, model=None):
    return {blade: node for obj in c.selected_objects if obj != model
            for blade, node in [_proxy(obj)] if blade}


def _assign(edits):
    modern=[(o,o.data,o.get(ORIGINAL)) for o,_ in edits if 'take186' in o]
    if len(modern)>1:raise ValueError('枪械请按角色单独替换')
    _assign_meshes(edits)
    if modern:
        from . import firearm186
        import json
        gun,old,before=modern[0]
        try:
            firearm186.update(bpy.context.scene,gun,json.loads(gun['take186']))
        except Exception:
            gun.data=old
            if before:gun[ORIGINAL]=before
            elif ORIGINAL in gun:del gun[ORIGINAL]
            firearm186.update(bpy.context.scene,gun,json.loads(gun['take186']))
            raise


def _assign_meshes(edits):
    """Atomic multi-proxy swap. Remember original geometry across replacements."""
    history = []
    try:
        for obj, data in edits:
            if not obj.is_editable:
                raise ValueError('代理属于只读链接，请先本地化')
            before = obj.get(ORIGINAL)
            history.append((obj, obj.data, before))
            if data is None:
                if before:
                    obj.data = before
                    del obj[ORIGINAL]
            else:
                if not before:
                    obj[ORIGINAL] = obj.data
                obj.data = data
    except Exception:
        for obj, data, original in reversed(history):
            obj.data = data
            if original:
                obj[ORIGINAL] = original
            elif ORIGINAL in obj:
                del obj[ORIGINAL]
        raise


def swap(c, model):
    if c.mode != 'OBJECT' or not model or model.type != 'MESH' or model not in c.selected_objects:
        raise ValueError('物体模式下请先选代理，再加选自备网格')
    targets = _targets(c, model)
    if not targets or model in targets or any(model in _pieces(o,n) for o,n in targets.items()):
        raise ValueError('请先选中代理，再加选独立道具网格作为活动物体')
    if not len(model.data.vertices):
        raise ValueError('自备网格没有顶点')
    c.view_layer.update()
    slots = local_slots(model)
    staged, edits = [], []
    try:
        for blade, node in targets.items():
            data = model.data.copy()
            staged.append(data)
            edits.append((blade, data))
            if slots:
                if node:
                    length = float(node['high175'])
                else:
                    original = blade.get(ORIGINAL) or blade.data
                    length = blade.get('length186',max((v.co.z for v in original.vertices), default=0.))
                affine = _fit(model, slots, length)
                data.transform(affine, shape_keys=True)
                if affine.to_3x3().determinant() < 0:
                    data.flip_normals()
                data.update()
                data[DATA] = {k:list(affine @ v) for k,v in slots.items()}
            # Keep the animated tip object for aim175.endpoints, but suppress
            # the stock tassel/leaf when the source supplies the entire prop.
            for part in _pieces(blade, node):
                if not slots:
                    edits.append((part, None))
                elif ORIGINAL not in part:
                    empty = (bpy.data.meshes.new('MS185 · 空枪头') if part.type=='MESH'
                             else bpy.data.curves.new('MS185 · 空挂件','CURVE'))
                    edits.append((part, empty))
                    staged.append(empty)
        _assign(edits)
    except Exception:
        for item in staged:
            if item.users == 0:
                store = bpy.data.meshes if isinstance(item,bpy.types.Mesh) else bpy.data.curves
                store.remove(item)
        raise
    return len(targets), bool(slots)


def replace(operator, c):
    try:
        count, fitted = swap(c, c.active_object)
    except (ValueError, RuntimeError, TypeError, KeyError) as exc:
        operator.report({'ERROR'}, str(exc))
        return {'CANCELLED'}
    operator.report({'INFO'}, ('双点对齐' if fitted else '旧版网格') + ' · %d 件' % count)
    return {'FINISHED'}


def create(model, keys, cursor=None):
    if not model or model.type!='MESH' or not model.is_editable or not model.users_collection:
        raise ValueError('请激活可编辑的自备道具网格')
    if not len(model.data.vertices) or _proxy(model)[0]:
        raise ValueError('请激活有顶点的独立道具网格')
    found = markers(model)
    lo,hi = zip(*[(min(c[i] for c in model.bound_box), max(c[i] for c in model.bound_box)) for i in range(3)])
    axis = max(range(3), key=lambda i: hi[i]-lo[i])
    span = hi[axis]-lo[axis]
    if span < EPS:
        raise ValueError('无可用的道具长度')
    center = Vector([(x+y)*.5 for x,y in zip(lo,hi)])
    made = []
    try:
        for key in keys:
            if key in found:
                continue
            pos = center.copy()
            pos[axis] = lo[axis]+span*dict(Grip_Main=.22,Muzzle=1.,Grip_Off=.57,Stock=0.)[key]
            if cursor is not None:
                pos = model.matrix_world.inverted() @ cursor
            mark = bpy.data.objects.new(key,None)
            made.append(mark)
            model.users_collection[0].objects.link(mark)
            mark.parent = model
            mark.location = pos
            mark[TAG] = key
            mark.show_name = True
            mark.show_in_front = True
            mark.empty_display_type = 'ARROWS'
            mark.empty_display_size = span*.065
    except Exception:
        for mark in made:
            bpy.data.objects.remove(mark, do_unlink=True)
        raise
    return made


class Sockets(bpy.types.Operator):
    bl_idname = 'msfull160.socket185'
    bl_label = '道具槽位'
    bl_description = '自动按长轴估算初值，请拖动槽位校准。单独创建时使用 3D 游标，已有槽位不会被覆盖'
    bl_options = {'REGISTER','UNDO'}
    task: bpy.props.EnumProperty(items=[('CREATE','补齐四槽',''),('RESTORE','恢复代理','')]+
                                       [(k,v,'') for k,v in zip(SLOTS,LABEL)])

    def execute(self,c):
        try:
            if c.mode != 'OBJECT':
                raise ValueError('请切换到物体模式')
            if self.task=='RESTORE':
                edits=[]
                for blade,node in _targets(c).items():
                    edits.extend((o,None) for o in [blade]+_pieces(blade,node) if ORIGINAL in o)
                if not edits:
                    raise ValueError('请选中已替换的道具代理')
                _assign(edits)
            else:
                c.view_layer.update()
                made = create(c.active_object,SLOTS if self.task=='CREATE' else (self.task,),
                              None if self.task=='CREATE' else c.scene.cursor.location)
                self.report({'INFO'}, '已创建 %d 个槽位，拖动标记可校准' % len(made))
        except (ValueError, RuntimeError, TypeError, KeyError) as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout,context):
    model = context.active_object
    box = layout.box()
    box.label(text='道具槽位 · Socket')
    if model and model.type == 'MESH' and not _proxy(model)[0]:
        try:
            found = markers(model)
        except ValueError as exc:
            box.label(text=str(exc),icon='ERROR')
            return
        box.operator(Sockets.bl_idname,text='按长轴补齐四槽').task='CREATE'
        box.label(text='单槽放在 3D 游标，拖动空物体可校准')
        for k,name in zip(SLOTS,LABEL):
            row=box.row()
            row.enabled=k not in found
            row.operator(Sockets.bl_idname,text=name+' · '+k,
                         icon='CHECKMARK' if k in found else 'ADD').task=k
        if not found:
            box.label(text='无槽位 · 原点握把，+Z 远端')
    else:
        box.label(text='先选代理，再加选自备网格')
    box.operator('msfull160.replace168',text='替换选中代理')
    box.operator(Sockets.bl_idname,text='还原选中代理').task='RESTORE'


def register():
    bpy.utils.register_class(Sockets)


def unregister():
    bpy.utils.unregister_class(Sockets)
