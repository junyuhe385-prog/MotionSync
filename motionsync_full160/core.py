"""R160 Blender Core Import / Export / Rollback / Restore (Blender 5.3.1)."""
import json
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix

names = (
    "hips spine chest neck head shoulder_l upper_arm_l forearm_l hand_l "
    "shoulder_r upper_arm_r forearm_r hand_r thigh_l shin_l foot_l thigh_r shin_r foot_r"
).split()
arp = (
    "c_root_master.x c_spine_01.x c_spine_02.x c_neck.x c_head.x c_shoulder.l c_arm_fk.l "
    "c_forearm_fk.l c_hand_fk.l c_shoulder.r c_arm_fk.r c_forearm_fk.r c_hand_fk.r "
    "c_thigh_fk.l c_leg_fk.l c_foot_fk.l c_thigh_fk.r c_leg_fk.r c_foot_fk.r"
).split()
indices = [0, 3, 9, 12, 15, 13, 16, 18, 20, 14, 17, 19, 21, 1, 4, 7, 2, 5, 8]
extra = ["spine_mid", "toe_l", "toe_r"]
par = [-1, 0, 19, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 0, 16, 17, 1, 15, 18]
axis = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def proper(r):
    if (
        not np.isfinite(r).all()
        or not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=0.002)
        or np.min(np.linalg.det(r)) < 0.99
    ):
        raise ValueError("Invalid rotation data")


def load(path):
    with np.load(path, allow_pickle=False) as a:
        fps = float(a["fps"])
        ir = "world_rots" in a
        if ir:
            order = [list(a["joint_names"]).index(k) for k in names]
            r = a["world_rots"][:, order].astype(float)
            x = a["world_positions"][:, order].astype(float)
            r = np.concatenate([r, r[:, [1, 15, 18]]], 1)
            mid = (x[:, 1] + x[:, 2]) * 0.5
            toe = x[:, [15, 18]] + r[:, [15, 18]][:, :, :, 1] * float(a["char_h"]) * 0.07
            x = np.concatenate([x, mid[:, None], toe], 1)
        else:
            ids = indices + [6, 10, 11]
            r = axis @ a["global_rot_world"][:, ids] @ axis.T
            x = a["joints_world_m"][:, ids] @ axis.T
        if (
            not 1 <= fps <= 240
            or len(x) < 2
            or x.shape != (len(r), 22, 3)
            or r.shape != (len(r), 22, 3, 3)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Bad frame data")
        proper(r)
        return ir, fps, x, r


def standalone(c, x, r):
    obj = bpy.data.objects.new("MotionSync R160", bpy.data.armatures.new("MS110"))
    c.collection.objects.link(obj)
    c.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.mode_set(mode="EDIT")
        for j, k in enumerate(names + extra):
            b = obj.data.edit_bones.new(k)
            b.head = x[0, j]
            child = {0: 1, 2: 3}.get(j, next((i for i, v in enumerate(par) if v == j), None))
            b.tail = x[0, child] if child is not None else x[0, j] + (x[0, j] - x[0, par[j]]) * 0.4
        for j, p in enumerate(par):
            if p >= 0:
                obj.data.edit_bones[(names + extra)[j]].parent = obj.data.edit_bones[(names + extra)[p]]
        bpy.ops.object.mode_set(mode="OBJECT")
        return obj
    except Exception:
        if obj.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.data.objects.remove(obj, do_unlink=True)
        raise


def write(action, pb, channel, vals):
    if not np.isfinite(vals).all():
        raise ValueError(channel)
    path = pb.path_from_id(channel)
    frames = np.arange(1, len(vals) + 1, dtype=np.float32)
    for i, col in enumerate(vals.T):
        fc = action.fcurve_ensure_for_datablock(pb.id_data, path, index=i)
        fc.keyframe_points.add(len(col))
        fc.keyframe_points.foreach_set("co", np.column_stack((frames, col.astype(np.float32))).ravel())
        for key in fc.keyframe_points:
            key.interpolation = "LINEAR"
        fc.update()


def quats(m):
    q = np.array([tuple(Matrix(v.tolist()).to_quaternion()) for v in m])
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
    return q


def independent(obj, action, x, r):
    bones = [obj.pose.bones[k] for k in names + extra]
    rest = np.array([np.array(b.bone.matrix_local) for b in bones])
    world = np.broadcast_to(np.eye(4), (len(x), 22, 4, 4)).copy()
    world[:, :, :3, :3] = r @ r[0].transpose(0, 2, 1) @ rest[:, :3, :3]
    world[:, :, :3, 3] = x
    for j, b in enumerate(bones):
        p = par[j]
        basis = (
            np.linalg.inv(rest[j]) @ world[:, j]
            if p < 0
            else np.linalg.inv(rest[j]) @ rest[p] @ np.linalg.inv(world[:, p]) @ world[:, j]
        )
        b.rotation_mode = "QUATERNION"
        write(action, b, "rotation_quaternion", quats(basis[:, :3, :3]))
        write(action, b, "location", basis[:, :3, 3])


def active(c, obj, action, x, r, ir):
    """Fast vectorized parent-relative active rig writer (scales smoothly to 2000+ frames)."""
    bones = [obj.pose.bones[k] for k in arp]
    A = np.array(obj.matrix_world)
    if not np.allclose(A[:3, :3].T @ A[:3, :3], np.eye(3), atol=0.001):
        raise ValueError("Apply object scale first")
    rest = np.array([np.array(b.bone.matrix_local) for b in bones])
    if not ir:
        scale = np.linalg.norm(rest[0, :3, 3] - rest[15, :3, 3]) / 0.82
        x = (x - x[0, 0]) * scale + np.array(obj.matrix_world @ bones[0].bone.head_local)
        r = r[:, :19] @ A[:3, :3] @ rest[:, :3, :3]
    for pb in obj.pose.bones:
        if "ik_fk_switch" in pb:
            pb["ik_fk_switch"] = 1.0
            pb.keyframe_insert(data_path='["ik_fk_switch"]', frame=1)
    for j, b in enumerate(bones):
        b.rotation_mode = "QUATERNION"
        if j == 0:
            loc = (x[:, 0] - np.array(obj.matrix_world @ b.bone.head_local)) @ (A[:3, :3] @ rest[j, :3, :3])
            write(action, b, "location", loc)

    # Exact Blender depsgraph layered solve respecting all ARP intermediate bones & constraints.
    T = len(x)
    for layer in [[0], [1, 13, 16], [2, 14, 17], [3, 5, 9, 15, 18], [4, 6, 10], [7, 11], [8, 12]]:
        buf = {j: [] for j in layer}
        for i in range(T):
            c.scene.frame_set(i + 1)
            for j in layer:
                b = bones[j]
                parent = b.parent
                pre = A[:3, :3]
                if parent:
                    pre = pre @ np.array(parent.matrix.to_3x3()) @ np.array(parent.bone.matrix_local.to_3x3()).T
                buf[j].append((pre @ rest[j, :3, :3]).T @ r[i, j])
        for j in layer:
            write(action, bones[j], "rotation_quaternion", quats(np.array(buf[j])))
        obj.update_tag()
        c.view_layer.update()


def apply(c, path, new=False, fail=False):
    ir, fps, x, r = load(path)
    scene = c.scene
    orig = c.active_object
    if c.mode != "OBJECT":
        raise ValueError("Switch to object mode")
    if not new and (not orig or orig.type != "ARMATURE" or any(k not in orig.pose.bones for k in arp)):
        raise ValueError("Select matching ARP 19 rig")
    state = (scene.frame_start, scene.frame_end, scene.frame_current, scene.render.fps, scene.render.fps_base)
    obj = standalone(c, x, r) if new else orig
    had = obj.animation_data is not None
    ad = obj.animation_data_create()
    old = ad.action
    slot = ad.action_slot
    backup = [
        (b, b.rotation_mode, b.matrix_basis.copy(), b.get("ik_fk_switch"))
        for b in obj.pose.bones
        if b.name in arp or "ik_fk_switch" in b
    ]
    act = bpy.data.actions.new("R160 | " + Path(path).stem)
    fake = old.use_fake_user if old else False
    try:
        if old:
            old.use_fake_user = True
        ad.action = act
        ad.action_slot = act.slots.new(id_type="OBJECT", name=obj.name)
        scene.frame_start = 1
        scene.frame_end = len(x)
        scene.render.fps = round(fps)
        scene.render.fps_base = round(fps) / fps
        if new:
            independent(obj, act, x, r)
        else:
            active(c, obj, act, x, r, ir)
        if fail:
            raise ValueError("Injected rollback")
        if new:
            act["ms_time"] = json.dumps(state)
        else:
            remember(act, old, slot, state, backup)
            if old:
                act["ms_previous_action"] = old
        curves = [f for l in act.layers for s in l.strips for b in s.channelbags for f in b.fcurves]
        if sum(f.data_path.endswith("rotation_quaternion") and len(f.keyframe_points) == len(x) for f in curves) != (
            88 if new else 76
        ):
            raise ValueError("Incomplete animation")
        obj.update_tag()
        scene.frame_set(1)
        c.view_layer.update()
        return obj
    except Exception:
        ad.action = old
        if old:
            ad.action_slot = slot
            old.use_fake_user = fake
        for b, mode, m, sw in backup:
            b.rotation_mode = mode
            b.matrix_basis = m
            if sw is not None:
                b["ik_fk_switch"] = sw
        if not had:
            obj.animation_data_clear()
        if new:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.armatures.remove(data)
            c.view_layer.objects.active = orig
        bpy.data.actions.remove(act)
        scene.frame_start, scene.frame_end, t, scene.render.fps, scene.render.fps_base = state
        scene.frame_set(t)
        raise


def remember(act, old, slot, state, backup):
    act["ms_restore"] = json.dumps(
        dict(
            previous=old.name if old else None,
            slot=slot.identifier if slot else None,
            state=state,
            bones=[(b.name, m, [list(row) for row in mat], sw) for b, m, mat, sw in backup],
        )
    )


def restore(c):
    obj = c.active_object
    ad = obj.animation_data if obj else None
    if ad and ad.action and "ms_time" in ad.action:
        s = c.scene
        s.frame_start, s.frame_end, t, s.render.fps, s.render.fps_base = json.loads(ad.action["ms_time"])
        s.frame_set(t)
        return
    if not ad or not ad.action or "ms_restore" not in ad.action:
        raise ValueError("当前角色没有可恢复的 R160 记录")
    record = json.loads(ad.action["ms_restore"])
    old = ad.action.get("ms_previous_action")
    if record["previous"] and not old:
        raise ValueError("找不到原动作，已取消恢复")
    slot = next((s for s in old.slots if s.identifier == record["slot"]), None) if old else None
    if record["slot"] and not slot:
        raise ValueError("前一动作槽不可用")
    vals = [(obj.pose.bones[n], mode, Matrix(mat), sw) for n, mode, mat, sw in record["bones"]]
    ad.action.use_fake_user = True
    ad.action = old
    if slot:
        ad.action_slot = slot
    for b, mode, mat, sw in vals:
        b.rotation_mode = mode
        b.matrix_basis = mat
        if sw is not None:
            b["ik_fk_switch"] = sw
    s = c.scene
    s.frame_start, s.frame_end, t, s.render.fps, s.render.fps_base = record["state"]
    obj.update_tag()
    s.frame_set(t)
    c.view_layer.update()

