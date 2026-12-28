"""Canonical humanoid bone slots, presets (Rigify/Mixamo/CloudRig), and fuzzy auto-mapper."""

import json
import re
from typing import Dict

CANONICAL_SLOTS = (
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    "upper_arm_l",
    "forearm_l",
    "hand_l",
    "upper_arm_r",
    "forearm_r",
    "hand_r",
    "thigh_l",
    "shin_l",
    "foot_l",
    "thigh_r",
    "shin_r",
    "foot_r",
)

SLOT_LABELS = {
    "hips": "Hips / Pelvis",
    "spine": "Spine",
    "chest": "Chest",
    "neck": "Neck",
    "head": "Head",
    "upper_arm_l": "Upper Arm (L)",
    "forearm_l": "Forearm (L)",
    "hand_l": "Hand (L)",
    "upper_arm_r": "Upper Arm (R)",
    "forearm_r": "Forearm (R)",
    "hand_r": "Hand (R)",
    "thigh_l": "Thigh (L)",
    "shin_l": "Shin (L)",
    "foot_l": "Foot (L)",
    "thigh_r": "Thigh (R)",
    "shin_r": "Shin (R)",
    "foot_r": "Foot (R)",
}

PRESET_MAPS: Dict[str, Dict[str, list]] = {
    "AUTO_RIG_PRO": {
        "hips": ["c_root_master.x", "c_root.x"],
        "spine": ["c_spine_01.x"],
        "chest": ["c_spine_02.x", "c_spine_03.x"],
        "neck": ["c_neck.x"],
        "head": ["c_head.x"],
        "upper_arm_l": ["c_arm_fk.l"],
        "forearm_l": ["c_forearm_fk.l"],
        "hand_l": ["c_hand_fk.l"],
        "upper_arm_r": ["c_arm_fk.r"],
        "forearm_r": ["c_forearm_fk.r"],
        "hand_r": ["c_hand_fk.r"],
        "thigh_l": ["c_thigh_fk.l"],
        "shin_l": ["c_leg_fk.l"],
        "foot_l": ["c_foot_fk.l"],
        "thigh_r": ["c_thigh_fk.r"],
        "shin_r": ["c_leg_fk.r"],
        "foot_r": ["c_foot_fk.r"],
    },
    "MOTIONSYNC_CTRL": {
        "hips": ["CTRL_Hips"],
        "spine": ["CTRL_Spine"],
        "chest": ["CTRL_Chest"],
        "neck": ["CTRL_Neck"],
        "head": ["CTRL_Head"],
        "upper_arm_l": ["CTRL_UpperArm_FK.L"],
        "forearm_l": ["CTRL_Forearm_FK.L"],
        "hand_l": ["CTRL_Hand_FK.L"],
        "upper_arm_r": ["CTRL_UpperArm_FK.R"],
        "forearm_r": ["CTRL_Forearm_FK.R"],
        "hand_r": ["CTRL_Hand_FK.R"],
        "thigh_l": ["CTRL_Thigh_FK.L"],
        "shin_l": ["CTRL_Shin_FK.L"],
        "foot_l": ["CTRL_Foot_FK.L"],
        "thigh_r": ["CTRL_Thigh_FK.R"],
        "shin_r": ["CTRL_Shin_FK.R"],
        "foot_r": ["CTRL_Foot_FK.R"],
    },
    "RIGIFY": {
        "hips": ["torso", "hips", "DEF-spine", "pelvis"],
        "spine": ["spine_fk.001", "DEF-spine.001", "spine"],
        "chest": ["chest", "spine_fk.002", "spine_fk.003", "DEF-spine.002", "DEF-spine.003", "chest"],
        "neck": ["neck", "DEF-spine.004"],
        "head": ["head", "DEF-spine.006"],
        "upper_arm_l": ["upper_arm_fk.L", "DEF-upper_arm.L"],
        "forearm_l": ["forearm_fk.L", "DEF-forearm.L"],
        "hand_l": ["hand_fk.L", "DEF-hand.L"],
        "upper_arm_r": ["upper_arm_fk.R", "DEF-upper_arm.R"],
        "forearm_r": ["forearm_fk.R", "DEF-forearm.R"],
        "hand_r": ["hand_fk.R", "DEF-hand.R"],
        "thigh_l": ["thigh_fk.L", "DEF-thigh.L"],
        "shin_l": ["shin_fk.L", "DEF-shin.L"],
        "foot_l": ["foot_fk.L", "DEF-foot.L"],
        "thigh_r": ["thigh_fk.R", "DEF-thigh.R"],
        "shin_r": ["shin_fk.R", "DEF-shin.R"],
        "foot_r": ["foot_fk.R", "DEF-foot.R"],
    },
    "MIXAMO": {
        "hips": ["mixamorig:Hips", "Hips"],
        "spine": ["mixamorig:Spine", "Spine"],
        "chest": ["mixamorig:Spine2", "mixamorig:Spine1", "Spine2", "Chest"],
        "neck": ["mixamorig:Neck", "Neck"],
        "head": ["mixamorig:Head", "Head"],
        "upper_arm_l": ["mixamorig:LeftArm", "LeftArm"],
        "forearm_l": ["mixamorig:LeftForeArm", "LeftForeArm"],
        "hand_l": ["mixamorig:LeftHand", "LeftHand"],
        "upper_arm_r": ["mixamorig:RightArm", "RightArm"],
        "forearm_r": ["mixamorig:RightForeArm", "RightForeArm"],
        "hand_r": ["mixamorig:RightHand", "RightHand"],
        "thigh_l": ["mixamorig:LeftUpLeg", "LeftUpLeg"],
        "shin_l": ["mixamorig:LeftLeg", "LeftLeg"],
        "foot_l": ["mixamorig:LeftFoot", "LeftFoot"],
        "thigh_r": ["mixamorig:RightUpLeg", "RightUpLeg"],
        "shin_r": ["mixamorig:RightLeg", "RightLeg"],
        "foot_r": ["mixamorig:RightFoot", "RightFoot"],
    },
    "CLOUDRIG": {
        "hips": ["Hips", "Root", "Torso", "FK-Spine", "DEF-Spine"],
        "spine": ["FK-Spine1", "Spine", "DEF-Spine1"],
        "chest": ["FK-Chest", "Chest", "FK-Spine2", "DEF-Chest"],
        "neck": ["FK-Neck", "Neck", "DEF-Neck"],
        "head": ["FK-Head", "Head", "DEF-Head"],
        "upper_arm_l": ["FK-UpperArm.L", "UpperArm.L", "DEF-UpperArm.L"],
        "forearm_l": ["FK-Forearm.L", "Forearm.L", "DEF-Forearm.L"],
        "hand_l": ["FK-Hand.L", "Hand.L", "DEF-Hand.L"],
        "upper_arm_r": ["FK-UpperArm.R", "UpperArm.R", "DEF-UpperArm.R"],
        "forearm_r": ["FK-Forearm.R", "Forearm.R", "DEF-Forearm.R"],
        "hand_r": ["FK-Hand.R", "Hand.R", "DEF-Hand.R"],
        "thigh_l": ["FK-Thigh.L", "Thigh.L", "DEF-Thigh.L"],
        "shin_l": ["FK-Shin.L", "Shin.L", "DEF-Shin.L"],
        "foot_l": ["FK-Foot.L", "Foot.L", "DEF-Foot.L"],
        "thigh_r": ["FK-Thigh.R", "Thigh.R", "DEF-Thigh.R"],
        "shin_r": ["FK-Shin.R", "Shin.R", "DEF-Shin.R"],
        "foot_r": ["FK-Foot.R", "Foot.R", "DEF-Foot.R"],
    },
    "DAZ_GENESIS": {
        "hips": ["hip", "pelvis"],
        "spine": ["abdomenLower", "abdomenUpper"],
        "chest": ["chestUpper", "chestLower"],
        "neck": ["neckLower", "neckUpper"],
        "head": ["head"],
        "upper_arm_l": ["lShldrBend", "lShldr"],
        "forearm_l": ["lForearmBend", "lForearm"],
        "hand_l": ["lHand"],
        "upper_arm_r": ["rShldrBend", "rShldr"],
        "forearm_r": ["rForearmBend", "rForearm"],
        "hand_r": ["rHand"],
        "thigh_l": ["lThighBend", "lThigh"],
        "shin_l": ["lShin"],
        "foot_l": ["lFoot"],
        "thigh_r": ["rThighBend", "rThigh"],
        "shin_r": ["rShin"],
        "foot_r": ["rFoot"],
    },
}


def _side_of(name: str) -> str:
    name = name.split(":")[-1]
    low = name.lower()
    if re.search(r"([._-]l$|^l[._-]|left)", low) or re.match(r"^l[A-Z]", name):
        return "L"
    if re.search(r"([._-]r$|^r[._-]|right)", low) or re.match(r"^r[A-Z]", name):
        return "R"
    return ""


def _strip_side_and_prefix(name: str) -> str:
    s = name.split(":")[-1].lower()
    s = re.sub(r"^(mixamorig:|def-|org-|mch-|fk-|ik-)", "", s)
    s = re.sub(r"([._-][lr]$|^[lr][._-])", "", s)
    s = s.replace("left", "").replace("right", "")
    return re.sub(r"[^a-z0-9]+", "", s)


_FUZZY_PATTERNS = {
    "hips": ("hips", "pelvis", "hip", "rootmotion", "cog"),
    "spine": ("spine", "spine01", "spine1", "waist", "abdomen"),
    "chest": ("chest", "spine2", "spine02", "spine3", "upperchest", "thorax", "ribcage"),
    "neck": ("neck", "neck01", "neck1"),
    "head": ("head",),
    "upper_arm": ("upperarm", "arm", "shoulder", "humerus", "uparm"),
    "forearm": ("forearm", "lowerarm", "elbow", "radius", "loarm"),
    "hand": ("hand", "wrist", "palm"),
    "thigh": ("thigh", "upleg", "upperleg", "femur", "hipleg"),
    "shin": ("shin", "calf", "lowerleg", "foreleg", "leg", "knee", "tibia"),
    "foot": ("foot", "ankle"),
}


_AUXILIARY = re.compile(
    r"twist|helper|corrective|jiggle|skirt|breast|[._-](?:spo|phy)|kdi|"
    r"pole|roll|finger|thumb|pinky|index|middle|ring|nub|end$|_ik[._]", re.I)


def _common_chest(r, slots):
    # The top spine can be lettered or numbered. Find the closest shared
    # ancestor of the neck/head and both arms, above the lower spine.
    bones = r.data.bones
    names = [slots['upper_arm_l'], slots['upper_arm_r'], slots['neck'] or slots['head']]
    if not all(names):
        return ''
    # Do not infer a complete deform chain for disconnected IK targets.
    for side in ('_l', '_r'):
        shin, foot = slots['shin'+side], slots['foot'+side]
        if shin and foot and bones[shin] not in bones[foot].parent_recursive:
            return ''
    left, right, head = [bones[n].parent_recursive for n in names]
    for bone in head:
        if bone in left and bone in right:
            if (bone.name not in slots.values() and not _AUXILIARY.search(bone.name)
                    and re.search(r'spine|thorax|chest|torso', bone.name, re.I)
                    and (not slots['spine'] or bones[slots['spine']] in bone.parent_recursive)):
                return bone.name
            break
    return ''


def _anonymous_humanoid(r):
    # Strict fallback for unnamed glTF joints. Require a three-way pelvis,
    # paired bent legs with toes, and a three-way torso with mirrored arms.
    bones = list(r.data.bones)
    if not bones or not all(re.fullmatch(r'Node_\d+', b.name) for b in bones):
        return None
    roots = [b for b in bones if not b.parent]
    if len(roots) != 1 or len(roots[0].children) != 3:
        return None
    hip = roots[0]
    trunks = [b for b in hip.children if len(b.children) == 3]
    if len(trunks) != 1:
        return None
    chest = trunks[0]
    heads = [b for b in chest.children if not b.children]
    if len(heads) != 1:
        return None
    head = heads[0]
    up = (head.head_local - hip.head_local).normalized()
    legs = []
    for thigh in hip.children:
        if thigh == chest:
            continue
        leg = [thigh]
        for _ in range(3):
            if len(leg[-1].children) != 1:
                return None
            leg.append(leg[-1].children[0])
        if (leg[2].head_local - thigh.head_local).normalized().dot(up) > -.7:
            return None
        legs.append(leg)
    toe = sum(((leg[3].head_local - leg[2].head_local).normalized() for leg in legs), up * 0)
    left = up.cross(toe)
    if left.length < .25:
        return None
    left.normalize()
    slots = {k: '' for k in CANONICAL_SLOTS}
    slots.update(hips=hip.name, chest=chest.name, head=head.name)
    for chain, label, origin in ((legs, 'thigh', hip), ([[b] for b in chest.children if b != head], 'upper_arm', chest)):
        for parts in chain:
            start = parts[0]
            offset = (start.head_local-origin.head_local).normalized().dot(left)
            side = '_l' if offset > 0 else '_r'
            if abs(offset) < .35 or slots[label+side]:
                return None
            if label == 'thigh':
                keys = ('thigh','shin','foot')
            else:
                if len(start.children) != 1:
                    return None
                elbow = start.children[0]
                parts.append(elbow)
                if elbow.children:
                    # A fan of distal joints can represent fingers. Choose the
                    # wrist most nearly in line with the upper arm.
                    direction = (elbow.head_local - start.head_local).normalized()
                    parts.append(max(elbow.children, key=lambda b: (b.head_local - elbow.head_local).normalized().dot(direction)))
                keys = ('upper_arm','forearm','hand')
            slots.update((k+side, b.name) for k,b in zip(keys,parts))
    return slots


def auto_detect_mapping(armature_obj, preset: str = "AUTO") -> Dict[str, str]:
    """Detect bone names on an Armature for each canonical MotionSync slot."""
    if armature_obj is None or armature_obj.type != "ARMATURE":
        return {s: "" for s in CANONICAL_SLOTS}

    bones = {b.name for b in armature_obj.data.bones}
    lower_lookup = lookup(bones)
    result = {s: "" for s in CANONICAL_SLOTS}

    # The glTF sample skeleton numbers arms in opposite orders on each side.
    # Follow parentage, never lexical suffixes.
    if preset == "AUTO":
        chains = joint_chains(armature_obj) or _anonymous_humanoid(armature_obj)
        if chains:
            return chains

    # Try explicit preset priority first
    search_order = (
        [preset] if preset in PRESET_MAPS else list(PRESET_MAPS)
    )
    if preset not in PRESET_MAPS:
        # Resolve shared names (e.g. pelvis) from evidence across the entire rig.
        def coverage(name):
            return sum(any(c.lower() in lower_lookup for c in candidates)
                       for candidates in PRESET_MAPS[name].values())
        search_order.sort(key=coverage, reverse=True)
    for p_name in search_order:
        pmap = PRESET_MAPS[p_name]
        for slot, candidates in pmap.items():
            if result[slot]:
                continue
            for cand in candidates:
                if cand in bones and cand not in result.values():
                    result[slot] = cand
                    break
                if cand.lower() in lower_lookup and lower_lookup[cand.lower()] not in result.values():
                    result[slot] = lower_lookup[cand.lower()]
                    break

    # Fill any still-unmapped slots using normalized token scoring
    # Prefer FK/control bones over ORG/MCH helper bones
    def _rank_bone(bname: str) -> int:
        low = bname.lower()
        if low.startswith(("org-", "mch-")):
            return 3
        if low.startswith("def-"):
            return 2
        if "ik" in low:
            return 2
        return 0

    sorted_bones = sorted(bones, key=lambda n: (_rank_bone(n), len(n), n))

    for slot in CANONICAL_SLOTS:
        if result[slot]:
            continue
        req_side = "L" if slot.endswith("_l") else ("R" if slot.endswith("_r") else "")
        base_slot = slot[:-2] if req_side else slot
        keywords = _FUZZY_PATTERNS.get(base_slot, (base_slot,))

        best = ""
        best_score = 999
        for bname in sorted_bones:
            if bname in result.values() or _AUXILIARY.search(bname):
                continue
            if req_side and _side_of(bname) != req_side:
                continue
            if not req_side and _side_of(bname) != "":
                continue
            clean = _strip_side_and_prefix(bname)
            for idx, kw in enumerate(keywords):
                if clean == kw:
                    score = _rank_bone(bname) * 10 + idx
                    if score < best_score:
                        best_score = score
                        best = bname
                    break
                if kw in clean and not clean.startswith(("toe", "thumb", "index", "middle", "ring", "pinky")) and not (kw=="arm" and ("fore" in clean or "lower" in clean)) and not (kw=="leg" and "up" in clean):
                    score = 50 + _rank_bone(bname) * 10 + idx
                    if score < best_score:
                        best_score = score
                        best = bname
        if best:
            result[slot] = best

    if not result['chest']:
        result['chest'] = _common_chest(armature_obj, result)
    return result

# R180. Retain the original 037d339 slot contract. Overrides belong to a
# particular target, never the video or scene-wide settings.
import bpy
from bpy.props import StringProperty, CollectionProperty

PRESET_MAPS['UE5'] = {
    'hips':['pelvis'], 'spine':['spine_01'], 'chest':['spine_05','spine_03'],
    'neck':['neck_01'],'head':['head'],
    **{slot+'_'+s:[name+'_'+s] for s in 'lr' for slot,name in zip(
        ('upper_arm','forearm','hand','thigh','shin','foot'),
        ('upperarm','lowerarm','hand','thigh','calf','foot'))}
}


def lookup(names):
    index = {}
    for name in sorted(names, key=lambda x:(len(x),x)):
        index.setdefault(name.split(':')[-1].lower(),name)
    index.update({n.lower():n for n in names})
    return index


def joint_chains(r):
    slots = {}
    for stem, order in (
        ("torso", ("hips","spine","chest")), ("neck", ("neck","head")),
        ("arm_joint_l", ("upper_arm_l","forearm_l","hand_l")),
        ("arm_joint_r", ("upper_arm_r","forearm_r","hand_r")),
        ("leg_joint_l", ("thigh_l","shin_l","foot_l")),
        ("leg_joint_r", ("thigh_r","shin_r","foot_r"))):
        prefix = stem if "_joint_" in stem else stem+"_joint_"
        chain = [b for b in r.data.bones if not _AUXILIARY.search(b.name) and b.name.lower().removeprefix("skeleton_").startswith(prefix)]
        chain.sort(key=lambda b:len(b.parent_recursive))
        if len(chain)<len(order) or any(b.parent!=a for a,b in zip(chain,chain[1:len(order)])):
            return None
        slots.update(zip(order,(b.name for b in chain)))
    return {s:slots[s] for s in CANONICAL_SLOTS}


def family(r):
    if joint_chains(r):return 'glTF Joint'
    names=lookup(b.name for b in r.data.bones)
    scores={k:sum(any(x.lower() in names for x in candidates)
                  for candidates in m.values()) for k,m in PRESET_MAPS.items()}
    best=max(scores,key=scores.get)
    return best if scores[best]>=9 else 'FBX'


def mapping(r):
    if 'ms_map180' not in r:
        return auto_detect_mapping(r)
    raw=json.loads(r['ms_map180'])
    return {s:raw.get(s,'') for s in CANONICAL_SLOTS}


def optional(r):
    return ('spine','neck','hand_l','hand_r') if r.get('ms_custom187') else ('spine','neck')


def validate(r,m):
    used=[name for name in m.values() if name]
    missing=[s for s,n in m.items() if (n and n not in r.data.bones)
             or (not n and s not in optional(r))]
    if missing or len(set(used))!=len(used):
        raise ValueError(r.name+' · 请核对映射 '+(', '.join(missing) or '存在重复骨骼'))


class Row180(bpy.types.PropertyGroup):
    slot: StringProperty()
    bone: StringProperty()


class Map180(bpy.types.Operator):
    bl_idname='msfull160.map180'
    bl_label='核对骨骼映射 · 选择 FK 控制骨'
    bl_options={'UNDO'}
    role: StringProperty()
    target: StringProperty()
    rows: CollectionProperty(type=Row180)
    reset: bpy.props.BoolProperty(name='恢复自动匹配',default=False)

    def invoke(self,c,event):
        r=getattr(c.scene.ms174,self.role)
        self.target=r.name
        self.rows.clear()
        for k,v in mapping(r).items():
            row=self.rows.add()
            row.slot=k
            row.bone=v
        return c.window_manager.invoke_props_dialog(self,width=410)

    def draw(self,c):
        r=bpy.data.objects.get(self.target)
        if not r:return
        self.layout.label(text=r.name+' · '+family(r)+' · 脊柱和颈部可留空')
        self.layout.prop(self,'reset')
        col=self.layout.column(align=True)
        col.enabled=not self.reset
        for row in self.rows:
            sub=col.row()
            sub.alert=not row.bone and row.slot not in optional(r)
            sub.prop_search(row,'bone',r.data,'bones',text=SLOT_LABELS[row.slot])

    def execute(self,c):
        r=bpy.data.objects.get(self.target)
        if not r or r.library or r.type!='ARMATURE':return {'CANCELLED'}
        if self.reset:
            if 'ms_map180' in r:del r['ms_map180']
        else:
            m={row.slot:row.bone for row in self.rows}
            if set(m)!=set(CANONICAL_SLOTS):return {'CANCELLED'}
            try:validate(r,m)
            except ValueError as e:
                self.report({'ERROR'},str(e))
                return {'CANCELLED'}
            r['ms_map180']=json.dumps(m)
        return {'FINISHED'}


def draw(box,opt,role):
    box.prop(opt,role)
    r=getattr(opt,role)
    if r and 'c_root_master.x' not in r.pose.bones:
        box.operator(Map180.bl_idname,text=family(r)+' · 核对映射',icon='BONE_DATA').role=role


classes=[Row180,Map180]
