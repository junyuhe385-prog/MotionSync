"""R187 character-level diagnostics and deterministic weight repair."""
import json
import math

import bpy


def actor(obj):
    """Resolve the animation owner without changing CD29's ARP-only controller contract."""
    if obj and obj.type == 'MESH':
        arm = next((m.object for m in obj.modifiers if m.type == 'ARMATURE' and m.object), None)
        obj = arm or obj.parent
    while obj:
        if obj.type == 'ARMATURE':
            return obj.parent if 'cd29_map' in obj and obj.parent else obj
        obj = obj.parent


def binding(rig, skin=None, extra=None):
    if skin is None:
        skin = next((o for o in rig.children if o.type == 'ARMATURE' and 'cd29_map' in o), rig)
    if skin == rig and rig.get('ms_cd29'):
        raise ValueError('缺少 CD29 蒙皮骨架')
    shapes = {p.custom_shape for a in (skin, rig) for p in a.pose.bones if p.custom_shape}
    def belongs(o):
        if o.type != 'MESH' or o in shapes:
            return False
        mods = [m for m in o.modifiers if m.type == 'ARMATURE']
        return (any(m.object == skin for m in mods) or
                (o.parent == skin and (mods or (o.parent_type != 'BONE' and o.vertex_groups))))
    meshes = [o for o in bpy.context.scene.objects if belongs(o)]
    if extra and extra not in meshes:
        meshes.append(extra)
    if not meshes:
        raise ValueError('未找到关联蒙皮网格')
    return skin, sorted(meshes, key=lambda o:o.name)


def active(m, skin):
    return (m.type == 'ARMATURE' and m.object == skin and m.use_vertex_groups
            and m.show_viewport and m.show_render)


def broken_modifiers(mesh, skin):
    mods = [m for m in mesh.modifiers if m.type == 'ARMATURE']
    n = sum(active(m, skin) for m in mods)
    return len(mods) - n + max(n - 1, 0) if mods else 1


def deform(mesh, skin):
    return {g.index:g.name for g in mesh.vertex_groups
            if g.name in skin.data.bones and skin.data.bones[g.name].use_deform}


def check_links(rig, skin):
    if 'cd29_map' not in skin:
        return 0
    mapping = json.loads(skin['cd29_map'])
    broken = abs(68 - len(mapping))
    for key, (target, rotation_only) in mapping.items():
        bone = skin.pose.bones.get(key)
        kind = 'COPY_ROTATION' if rotation_only else 'COPY_TRANSFORMS'
        if not (bone and target in rig.data.bones and any(
                con.type == kind and con.target == rig and con.subtarget == target
                and not con.mute and con.influence > .999 and con.is_valid
                and con.target_space == con.owner_space == 'POSE' for con in bone.constraints)):
            broken += 1
    return broken


def referenced_groups(mesh):
    """Resolve live RNA references even on disabled modifiers or empty groups."""
    names = {g.name for g in mesh.vertex_groups}
    refs = set()
    def scan(owner):
        if not owner:
            return
        for prop in owner.bl_rna.properties:
            field = prop.identifier
            if prop.type == 'STRING' and ('vertex_group' in field or field.startswith('vgroup')):
                value = getattr(owner, field)
                if value in names:
                    refs.add(value)
    def nodes(tree, seen):
        if not tree or tree.as_pointer() in seen:
            return
        seen.add(tree.as_pointer())
        for node in tree.nodes:
            if getattr(node, 'string', None) in names:
                refs.add(node.string)
            if node.type == 'GROUP':
                nodes(node.node_tree, seen)
            for socket in node.inputs:
                if socket.type == 'STRING' and getattr(socket, 'default_value', '') in names:
                    refs.add(socket.default_value)
    seen = set()
    for mod in mesh.modifiers:
        scan(mod)
        for key in ('settings', 'collision_settings', 'canvas_settings', 'brush_settings'):
            settings = getattr(mod, key, None)
            scan(settings)
            for surface in getattr(settings, 'canvas_surfaces', ()):
                scan(surface)
        if mod.type == 'NODES':
            # Blender 5.3 stores input values on the node modifier's properties.
            for owner in (mod, getattr(mod, 'properties', None)):
                if owner is None:
                    continue
                try:
                    refs.update(v for v in owner.values() if isinstance(v, str) and v in names)
                except (TypeError, AttributeError):
                    pass
            for item in getattr(getattr(mod.node_group, 'interface', None), 'items_tree', ()):
                if getattr(item, 'in_out', '') == 'INPUT':
                    for suffix in ('', '_attribute_name'):
                        try:
                            value = mod[item.identifier + suffix]
                        except (KeyError, TypeError):
                            continue
                        if isinstance(value, str) and value in names:
                            refs.add(value)
            nodes(mod.node_group, seen)
    for psys in mesh.particle_systems:
        scan(psys)
        scan(psys.settings)
    for key in getattr(mesh.data.shape_keys, 'key_blocks', ()):
        scan(key)
    return refs


def mesh_stats(mesh, skin):
    valid = deform(mesh, skin)
    missing = bad = invalid = peak = over = 0
    for v in mesh.data.vertices:
        raw = [g.weight for g in v.groups if g.group in valid]
        weights = [w for w in raw if math.isfinite(w) and w > 0]
        invalid += any(not math.isfinite(w) or w < 0 or w > 1 for w in raw)
        peak = max(peak, len(weights))
        over += len(weights) > 4
        if not weights:
            missing += 1
        elif abs(sum(weights) - 1) > .001:
            bad += 1
    refs = referenced_groups(mesh)
    orphan = [g.name for g in mesh.vertex_groups if g.index not in valid and g.name not in refs]
    return dict(mesh=mesh.name, vertices=len(mesh.data.vertices), faces=len(mesh.data.polygons),
                vertex_groups_total=len(mesh.vertex_groups), vertex_groups_valid=len(valid),
                missing_verts=missing, unnormalized_verts=bad, invalid_verts=invalid,
                max_bones_per_vert=peak, over4_verts=over, orphan_groups=orphan, protected_groups=sorted(refs),
                active_armature_mods=[m.name for m in mesh.modifiers if active(m, skin)],
                broken_mods=broken_modifiers(mesh, skin))


def inspect_weights(rig, skin=None, extra=None):
    from . import mapping180
    skin, meshes = binding(rig, skin, extra)
    rows = [mesh_stats(m, skin) for m in meshes]
    result = {k:sum(r[k] for r in rows) for k in (
        'vertices','vertex_groups_valid','vertex_groups_total','missing_verts',
        'unnormalized_verts','invalid_verts','over4_verts','broken_mods')}
    try:
        slots = len({v for v in mapping180.mapping(rig).values() if v and v in rig.data.bones})
    except (ValueError, TypeError, AttributeError):
        slots = 0
    result.update(meshes=rows, core_slots=slots, broken_links=check_links(rig, skin),
                  max_bones_per_vert=max(r['max_bones_per_vert'] for r in rows),
                  protected_groups=[n for r in rows for n in r['protected_groups']],
                  orphan_groups=[n for r in rows for n in r['orphan_groups']])
    # The 4-influence export warning must not reject an intact CD29 asset.
    result['ok'] = all(r['vertices'] for r in rows) and not any(result[k] for k in (
        'missing_verts','unnormalized_verts','invalid_verts','broken_mods','orphan_groups','broken_links'))
    return result


def report(result):
    lines = [f"总览 · {len(result['meshes'])} 个网格",
             f"核心骨 {result['core_slots']}/17 · 断联骨 {result['broken_links']}"]
    for row in [result, *result['meshes']]:
        if 'mesh' in row:
            lines.append(row['mesh'])
        lines.extend([
            '顶点 {vertices} · 权重组 {vertex_groups_valid}'.format(**row),
            '最多骨 {max_bones_per_vert} · 超4骨 {over4_verts}'.format(**row),
            '未绑定 {missing_verts} · 未归一 {unnormalized_verts}'.format(**row),
            '非法权重 {invalid_verts} · 失效修改器 {broken_mods}'.format(**row),
            f"失配组 {len(row['orphan_groups'])}"])
        if 'mesh' in row:
            lines.extend(row['orphan_groups'])
            if row.get('protected_groups'):
                lines.append('已保护引用组 ' + str(len(row['protected_groups'])))
                lines.extend(row['protected_groups'])
    if result['missing_verts']:
        lines.append('留空顶点请手动赋权')
    if result['over4_verts']:
        lines.append('导出前建议限制为 4 骨')
    return '\n'.join(lines)


def repair(rig, limit):
    skin, meshes = binding(rig)
    references = {m:referenced_groups(m) for m in meshes}
    # Check every target before the first write. Never mutate a second user's mesh data.
    for mesh in meshes:
        if (not mesh.is_editable or not mesh.data.is_editable or mesh.data.users > 1
                or mesh.mode != 'OBJECT' or broken_modifiers(mesh, skin)
                or any(g.lock_weight and g.name not in references[mesh] for g in mesh.vertex_groups)):
            raise ValueError(mesh.name + ' · 请先排除共享数据、只读、锁定组和修改器异常')
    for mesh in meshes:
        valid = deform(mesh, skin)
        groups = mesh.vertex_groups
        protected = {g.index for g in groups if g.name in references[mesh]}
        used = protected.copy()
        for vert in mesh.data.vertices:
            values = {g.group:g.weight for g in vert.groups if g.group in valid}
            # A group can be both a bone and a physics mask. Its values are immutable.
            # Leave conflicting vertices for manual review instead of altering the mask.
            if not protected.isdisjoint(values):
                used.update(values)
                continue
            keep = sorted((i for i,w in values.items() if math.isfinite(w) and w > 0),
                          key=lambda i:(-values[i], i))
            if limit:
                keep = keep[:4]
            total = sum(values[i] for i in keep)
            used.update(keep)
            for i in values.keys() - set(keep):
                groups[i].remove([vert.index])
            for i in keep:
                groups[i].add([vert.index], values[i]/total, 'REPLACE')
        for i in reversed(range(len(groups))):
            if i not in used:
                groups.remove(groups[i])
        mesh.data.update()
