"""Animal write workflow. No inference calls or changes to the observation files."""

import json
import math

from . import layout183, retarget183 as generic, rig181 as native


def structure(rig, profile, request):
    if profile["species"] != native.CAT:
        return "AVIAN"
    if request in ("PAW", "HOOF"):
        return request
    slots = profile.get("slots", {})
    if slots.get("hips") == "DRV_pelvis" or slots.get("rearL") == "hind_foot_ik.L":
        return "HOOF"
    names = [rig.name, rig.data.name] + [o.name for o in rig.children]
    names += [o.data.name for o in rig.children if o.type == "MESH"]
    return (
        "HOOF"
        if any(
            key in " ".join(names).casefold()
            for key in ("horse", "deer", "stag", "pony", "elk", "马", "鹿")
        )
        else "PAW"
    )


def hoof_rotation(q, up, stance):
    """Limit distal joint swing relative to the surface; keep axial turn intact."""
    from mathutils import Quaternion

    axis = q @ up
    swing = up.rotation_difference(axis)
    twist = swing.inverted() @ q
    # Short roll on a loaded hoof, substantially freer during flight.
    weight = min(1.0, max(0.0, stance))
    cap = math.radians(69 - 45 * weight)
    if swing.angle > cap:
        swing = Quaternion().slerp(swing, cap / swing.angle)
    return swing @ twist


def metadata(act, samples, start, motion):
    gaps = []
    for i, row in enumerate(samples):
        if not row["missing184"]:
            continue
        t = start + i
        if gaps and gaps[-1] + 1 == t and not row["cut"]:
            gaps[-1] = t
        else:
            gaps.extend([t, t])
    if gaps:
        act["gaps184"] = gaps
    act["structure184"] = motion.get(
        "structure184", "PAW" if motion["species"] == native.CAT else "AVIAN"
    )


def plan(rig, kind, opts, path, number):
    if rig.library or rig.data.library and not rig.override_library:
        raise ValueError("请使用本地或已覆盖的目标骨架")
    if generic._slots(rig):
        adapter = generic
    else:
        adapter = native
    profile = adapter.extract(rig, kind)
    if adapter == native:
        profile["envelopes"] = native.profile(kind)["envelopes"]
    if number > 1:
        path = path.with_name(
            path.name.removesuffix(".motion.json") + "_" + str(number) + ".motion.json"
        )
    motion = json.loads(path.read_text("utf-8-sig"))
    if motion.get("species") != kind:
        raise ValueError("动作与物种不匹配")
    group = motion.get("group183")
    if group and number > 1 and group["index"] != number - 1:
        raise ValueError("选角编号与文件不符，请从 A 动作文件开始")
    if kind == native.CAT and opts.stage_group:
        if not group:
            raise ValueError("此文件无同框数据，请关闭相对站位或载入多目标结果")
        motion = layout183.apply(motion, group["layout"], group["index"], native.profile(kind))
    motion["sparse"] = opts.sparse
    motion["structure184"] = structure(rig, profile, opts.structure)
    return rig, adapter, profile, motion


def selected(context):
    return sorted(
        [o for o in context.selected_objects if o.type == "ARMATURE"], key=lambda o: o.name.casefold()
    )


def write(context, path, single=None):
    import bpy

    sc = context.scene
    opts = sc.ms181
    kind = sc.msfull160.species_mode
    rigs = [single] if single else selected(context)
    if not single and not 2 <= len(rigs) <= 4:
        raise ValueError("批量写入需要选择 2–4 套骨架")
    plans = [plan(r, kind, opts, path, opts.target if single else i + 1) for i, r in enumerate(rigs)]
    if not single and any(
        m.get("group183", {}).get("index", i) != i for i, (_, _, _, m) in enumerate(plans)
    ):
        raise ValueError("请从 A 动作文件开始")
    if len({(m["fps"], len(m["frames"])) for _, _, _, m in plans}) != 1:
        raise ValueError("同批动作帧率或帧数不一致")
    stage = kind == native.CAT and opts.stage_group
    if stage and any(
        m["group183"]["layout"] != plans[0][3]["group183"]["layout"] for _, _, _, m in plans
    ):
        raise ValueError("同框站位数据不一致")
    mode, start = opts.mode, opts.start
    if not single and mode == "APPEND":
        mode, start = "WRITE", native.append_start((r.animation_data for r in rigs), start)
    time, sub, end = sc.frame_current, sc.frame_subframe, sc.frame_end
    states = []
    flags = {a: a.use_fake_user for a in bpy.data.actions if not a.library}
    actions = []
    try:
        for r, adapter, pr, m in plans:
            ad = r.animation_data
            pose = (
                [(b, b.matrix_basis.copy()) for b in r.pose.bones]
                if adapter == native and mode == "NEW"
                else []
            )
            states.append(
                (
                    r,
                    ad is not None,
                    ad and ad.action,
                    ad and ad.action_slot,
                    len(ad.nla_tracks) if ad else 0,
                    pose,
                )
            )
            act = adapter.write(sc, r, pr, m, mode, start, opts.lo, opts.hi)
            actions.append(act)
        if stage:
            # A later single write may displace only its own keys.
            from hashlib import sha256

            signature = json.dumps(
                [
                    str(path),
                    plans[0][3]["group183"]["layout"],
                    list(actions[0]["range181"]),
                    opts.lo if mode == "RANGE" else 1,
                ]
            )
            key = sha256(signature.encode()).hexdigest()
            for a, (_, _, _, m) in zip(actions, plans):
                a["stage184"] = key
                a["role184"] = m["group183"]["index"]
            fixed = []
            if single:
                for obj in sc.objects:
                    if obj == single or obj.type != "ARMATURE" or not obj.animation_data:
                        continue
                    ad = obj.animation_data
                    old = (
                        [ad.action]
                        if ad.action
                        else [
                            s.action
                            for tr in ad.nla_tracks
                            if not tr.mute
                            for s in tr.strips
                            if ad.use_nla
                            and not s.mute
                            and s.type == "CLIP"
                            and s.scale == 1
                            and s.frame_start == s.action_frame_start
                        ]
                    )
                    if any(
                        a and a.get("stage184") == key and a.get("role184") != actions[0]["role184"]
                        for a in old
                    ):
                        fixed.append(obj)
            if fixed or not single:
                at = sc.frame_current
                separate(sc, plans, actions, fixed)
                sc.frame_set(at)
        if not single:
            sc.frame_set(start)
    except Exception:
        for r, had, old, slot, count, pose in reversed(states):
            ad = r.animation_data
            if ad:
                while len(ad.nla_tracks) > count:
                    ad.nla_tracks.remove(ad.nla_tracks[-1])
                ad.action = old
                if old:
                    ad.action_slot = slot
                if not had:
                    r.animation_data_clear()
            for bone, mat in pose:
                bone.matrix_basis = mat
        for a, v in flags.items():
            if a.use_fake_user != v:
                a.use_fake_user = v
        for a in actions:
            if not a.users:
                bpy.data.actions.remove(a)
        sc.frame_end = end
        sc.frame_set(time, subframe=sub)
        raise
    return actions


def separate(sc, plans, actions, fixed):
    """Use evaluated mesh bounds, not triangles. Translate only generated root keys."""
    import bpy
    from mathutils import Vector

    start, end = actions[0]["range181"]
    cuts = sorted({start, end + 1} | {i for act in actions for i in act.get("cuts180", [])})
    targets = []

    def skinned(rig):
        return [
            o
            for o in sc.objects
            if o.type == "MESH"
            and not o.hide_render
            and any(mod.type == "ARMATURE" and mod.object == rig for mod in o.modifiers)
        ]

    static = [meshes for obj in fixed if (meshes := skinned(obj))]
    for (rig, adapter, pr, m), act in zip(plans, actions):
        meshes = skinned(rig)
        root = rig.pose.bones[pr["slots"]["root"] if adapter == generic else "CTR_root"]
        bag = act.layers[0].strips[0].channelbag(act.slots[0])
        curves = [bag.fcurves.find(root.path_from_id("location"), index=i) for i in range(3)]
        if not all(curves) or not meshes:
            raise ValueError("相对站位需要根位移与蒙皮模型")
        movers = [root]
        if pr.get("family") == "QUATERNIUS_GLB":
            # Feet are separate weighted roots, never children of Body.
            movers.extend(
                rig.pose.bones[pr["slots"][pair + side][-1]]
                for pair in ("front", "rear")
                for side in "LR"
            )
        channels = []
        for bone in movers:
            axis = (rig.matrix_world.to_3x3() @ bone.bone.matrix_local.to_3x3()).inverted() @ Vector(
                (1, 0, 0)
            )
            for i, c in enumerate(axis):
                fc = bag.fcurves.find(bone.path_from_id("location"), index=i)
                if not fc:
                    raise ValueError("缺少独立位移通道 " + bone.name)
                channels.append((fc, c))
        targets.append((meshes, channels))

    def box(meshes, dg):
        points = []
        for o in meshes:
            ev = o.evaluated_get(dg)
            points.extend(ev.matrix_world @ Vector(corner) for corner in ev.bound_box)
        return (
            min(p.x for p in points),
            max(p.x for p in points),
            min(p.y for p in points),
            max(p.y for p in points),
        )

    history = [[] for _ in plans]
    for a, b in zip(cuts, cuts[1:]):
        frames = []
        for t in range(a, b):
            sc.frame_set(t)
            graph = bpy.context.evaluated_depsgraph_get()
            frames.append(
                [box(objects, graph) for objects, _ in targets] + [box(m, graph) for m in static]
            )
        pad = 0.01 * min(box[1] - box[0] for box in frames[0])
        offsets = [layout183.against_fixed(frames, pad)] if static else layout183.repel(frames, pad)
        for i, d in enumerate(offsets):
            history[i].append(d)
    for (_, channels), act, shifts in zip(targets, actions, history):
        from bisect import bisect_right

        act["depth_shift184"] = shifts
        for fc, c in channels:
            for pt in fc.keyframe_points:
                d = c * shifts[bisect_right(cuts, round(pt.co.x)) - 1]
                y, left, right = pt.co.y, pt.handle_left.y, pt.handle_right.y
                pt.co.y = y + d
                pt.handle_left.y = left + d
                pt.handle_right.y = right + d
            fc.update()
        act.update_tag()


def hooves(samples, profile):
    """Bound hoof roll and reduce lateral splay in swing. Never move a stance anchor."""
    from mathutils import Matrix, Vector

    bones = profile["bones"]
    up = Vector((0, 0, 1))
    for i, leg in enumerate(("f.L", "b.L", "f.R", "b.R")):
        name = "CTR_leg_" + leg
        basis = Matrix(bones[name]["matrix"]).to_quaternion()
        for row in samples:
            stance = row["stance184"]
            if len(stance) != 4:
                continue
            load = float(stance[i])
            if name in row["rotation"]:
                q = basis @ row["rotation"][name] @ basis.inverted()
                row["rotation"][name] = basis.inverted() @ hoof_rotation(q, up, load) @ basis
            if not load and any(stance) and name in row["location"]:
                d = basis @ Vector(row["location"][name])
                d.x *= 0.93
                row["location"][name] = basis.inverted() @ d
