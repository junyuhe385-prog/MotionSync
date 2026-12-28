"""Read-only wrist/shaft evidence from an existing MotionSync take.

Rows are one per *source* frame. No Blender context, network, video decode or
new inference. TWO_HAND here is only a 2D proposal, never permission for IK.
"""
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def _frames(path, n):
    try:
        a = json.loads(path.read_text(encoding="utf-8-sig"))["frames"]
        return a if isinstance(a, list) and len(a) == n else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _point(p):
    if not isinstance(p, list) or len(p) != 2:
        return None
    x, y = map(float, p)
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _axis(e, wrists, h, pole):
    if not isinstance(e, dict) or e.get("kind") not in ("axis", "flow"):
        return None
    side = e.get("hand")
    g, tip = _point(e.get("grip")), _point(e.get("tip"))
    conf = float(e.get("confidence", 0))
    if side not in ("l", "r") or not g or not tip or not math.isfinite(conf):
        return None
    dx, dy = (tip[0]-g[0])/h, (tip[1]-g[1])/h
    span = math.hypot(dx, dy)
    if not .065 < span < 1.65:
        return None
    dx, dy = dx/span, dy/span
    # track169 only traces a forward local ridge, often < 1/3 of a staff.
    # Allow a *bounded* extension on both sides of its measured grip.
    lo, hi = (-1.02, 1.02) if pole else (-.085, span)
    ds, along = [], []
    for x,y in wrists:
        rx, ry = (x-g[0])/h, (y-g[1])/h
        t = rx*dx + ry*dy
        along.append(t)
        ds.append(math.hypot(rx*dy-ry*dx, t-min(hi,max(lo,t))))
    idx = int(side == "r")
    valid = conf >= (.32 if e["kind"] == "flow" else .35)
    valid &= abs(along[idx]) < .14 and ds[idx] < .105
    return side, ds, along, conf, valid, (dx,dy)


def _hands(points, scores, wrists, height, size):
    """Wrist and four non-thumb chains. Require three agreeing fingers."""
    n = len(height)
    if points.shape != (n,42,2) or scores.shape != (n,42):
        return [{} for _ in range(n)]
    norm = lambda x: np.linalg.norm(x, axis=-1)
    p = points.reshape(n,2,21,2)
    q = scores.reshape(n,2,21)
    h = np.maximum(height[:,None], 1.)
    ok = np.isfinite(p).all(-1) & np.isfinite(q) & (q > 1.5)
    if size is not None:
        ok &= ((p>=0) & (p<size)).all(-1)
    with np.errstate(invalid="ignore",over="ignore"):
        root = p[:,:,0]
        valid = ok[:,:,0] & (norm(root-wrists) < .045*h)
        fingers = p[:,:,5:].reshape(n,2,4,4,2)
        joint,tip = fingers[:,:,:,0], fingers[:,:,:,-1]
        palm = norm(joint-root[:,:,None])
        radius = norm(tip-root[:,:,None])
        chord = norm(tip-joint)
        path = norm(np.diff(fingers,axis=3)).sum(-1)
        scale = h[:,:,None]
        trusted = (valid[:,:,None] & ok[:,:,5:].reshape(n,2,4,4).all(-1)
                   & (palm>.014*scale) & (palm<.115*scale)
                   & (path>.008*scale) & (path<.14*scale))
        straight = trusted & (chord>.90*path) & (radius>1.45*palm) & (radius>.07*scale)
        curled = trusted & (radius<1.43*palm) & ((chord<.85*path)|(chord<.52*palm))
        reach = np.median(radius,axis=2)/h
    return [{side: ("open" if straight[i,k].sum()>=3 else
                    "grip" if curled[i,k].sum()>=3 else "")
             for k,side in enumerate("lr")} | {"extent":tuple(reach[i])}
            for i in range(n)]


def _short_block(run):
    # Duplicates inherit a verified block. Never count them as fresh votes.
    independent = [x for x in run if not x["duplicate"]]
    if len(independent)<2 or run[0]["duplicate"]:
        return False
    first = independent[0]
    dx,dy = first["direction"]
    return (max(x["confidence"] for x in independent)>=.70
            and any("grip" in x.get("hands",{}).values() for x in independent)
            and all(x["primary"]==first["primary"] and x["confidence"]>=.50
                    and max(x["l"],x["r"])<=.055
                    and abs(dx*x["direction"][0]+dy*x["direction"][1])>=.94
                    for x in run))


def _finger_owner(rows):
    """Transfer curl after a verified two-hand hold and open palm.
    Pending identity can continue, but never initiate a finger-only edit.
    """
    main = None
    anchor = -10
    active = False
    for i,x in enumerate(rows):
        if x["cut"] or not x.get("visible"):
            main,active = None,False
        if x["state"]=="TWO_HAND":
            main,anchor,active = x["primary"],i,False
            hold=i+1
            continue
        if not main or i-anchor>3 or x["state"]!="UNCERTAIN":
            main,active = None,False
            continue
        other = "l" if main=="r" else "r"
        if x.get("bound")!=other:
            if active:
                main,active = None,False
            continue
        hand = x.get("hands",{})
        if not hand:
            continue
        a = hand["extent"][int(other=="r")]
        b = hand["extent"][int(main=="r")]
        if (hand.get(other)=="open" and a>1.5*b and a>.095
                and not x["duplicate"]):
            if not active and x["pending"]:
                continue
            active,anchor=True,i
        elif not active:
            main,active=None,False
            continue
        # An abrupt collapse of one hand cloud while both wrists barely
        # move is not a new ownership observation. Limit carry to 3 frames.
        if active and i>anchor and max(math.dist(u,v) for u,v in
                zip(rows[i-1]["wrists"],x["wrists"])) > .09*x["height"]:
            main,active=None,False
            continue
        x.update(state="ONE_"+main.upper(),finger_only=True,near=False,hold=hold)


def _qualify(rows):
    """No joins through cuts, missing observations or occluded wrists."""
    # A single clear measurement just outside the normal radius can stay
    # in a sliding grip when both adjoining observations agree. No filling
    # missing points, inferring wrist positions or smoothing through a cut.
    for left, x, right in zip(rows, rows[1:], rows[2:]):
        if (not x["reliable"] or x["cut"] or right["cut"] or x["duplicate"]
                or not .085 < max(x["l"] or 0., x["r"] or 0.) <= .10
                or not x.get("spread_ok") or x["confidence"] < .70
                or min(x["sl"],x["sr"]) <= 1.8):
            continue
        dx,dy = x["direction"]
        if all(y["near"] and y["primary"] == x["primary"]
               and dx*y["direction"][0]+dy*y["direction"][1] >= .96
               for y in (left,right)):
            x.update(near=True, hysteresis=True)
    i = 0
    while i < len(rows):
        if not rows[i]["near"]:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and rows[j]["near"] and not rows[j]["cut"]:
            j += 1
        # Repeated input pictures may extend a real hold but never turn
        # a single screenshot into a confirmed four-frame observation.
        if ((j-i >= 4 and sum(not x["duplicate"] for x in rows[i:j]) >= 3)
                or (2 <= j-i and _short_block(rows[i:j]))):
            for x in rows[i:j]:
                x.update(state="TWO_HAND",block=j-i<=3)
        i = j
    return rows


def _read(d, kind):
    pole = kind == "SPEAR"
    path = d/"track.npz"
    if not path.is_file():
        path = d/"observed173.npz"
    with np.load(path, allow_pickle=False) as tr:
        points, scores = tr["whole_px"], tr["score"]
        xy = points[:,9:11,:2].astype(float)
        score = scores[:,9:11].astype(float)
        # Inverse detector padding, same scale as measure175.
        height = tr["boxes"][:,2].astype(float)/1.19
        n = len(xy)
        if xy.shape != (n,2,2) or score.shape != (n,2) or height.shape != (n,):
            return []
        size = tr["size"].reshape(2) if "size" in tr else None
        def flags(key):
            return tr[key].reshape(n).astype(bool) if key in tr else np.zeros(n,bool)
        cut = flags("shot_cut")
        reject = flags("identity_rejected") | flags("exclude105")
        ambiguous = flags("pending_id")
        duplicate = flags("duplicate171") | flags("reused172")
    bound = _frames(d/"bound169.json", n)
    raw = _frames(d/"raw173.json", n) or _frames(d/"prop169.json", n)
    if not bound and not raw:
        return []
    if n:
        cut[0] = True
    ok = np.isfinite(xy).all(2) & np.isfinite(score) & ~reject[:,None]
    if size is not None:
        ok &= ((xy >= 0) & (xy < size)).all(2)
    score[~ok] = 0
    hands = _hands(points[:,91:133,:2].astype(float), scores[:,91:133].astype(float),
                   xy, height, size) if pole else None
    rows = []
    for i in range(n):
        sl, sr = map(float,score[i])
        row = dict(l=None,r=None,sl=sl,sr=sr,cut=bool(cut[i]),primary="",
                   reliable=False,state="UNCERTAIN",near=False,duplicate=bool(duplicate[i]))
        rows.append(row)
        h = float(height[i])
        if reject[i] or not math.isfinite(h) or h < 40:
            continue
        obs = (bound[i] if bound else None) or {}
        if not isinstance(obs, dict):
            continue
        main = obs.get("hand")
        if pole:
            row.update(hands=hands[i],bound=main,visible=min(sl,sr)>1.5,pending=bool(ambiguous[i]),
                       wrists=xy[i].tolist(),height=h)
        try:
            ax = _axis(obs, xy[i], h, pole)
            if not ax and raw:
                ax = _axis(raw[i], xy[i], h, pole)
        except (ValueError, TypeError, OverflowError):
            continue
        if not ax:
            continue  # a cached "hold" hand alone is not a visual observation
        side, ds, along, conf, valid, direction = ax
        left,right = [float(v) if ok[i,k] else None for k,v in enumerate(ds)]
        row.update(l=left, r=right, primary=side, confidence=conf, direction=direction)
        k = int(side == "r")
        if not valid or score[i,k] <= 1.5:
            continue
        if pole:
            if ambiguous[i] or min(sl,sr) <= 1.5 or abs(along[0]-along[1]) > 1.04:
                continue
            # A nearby opening palm and the opponent's blade are easily
            # mistaken for a switched grip. Do not trust a weak isolated
            # angle, or transfer control away from a contradictory binding.
            if conf < .44:
                continue
            if (hands[i].get(side)=="open" or
                    (hands[i].get("lr"[1-k])=="open" and ds[1-k]<=.16)):
                continue
            row["spread_ok"] = bool(.075 <= abs(along[0]-along[1]) <= .91)
            if max(ds) <= .085 and row["spread_ok"]:
                row["near"] = True
                if main in ("l","r"):
                    row["primary"] = main
            elif ds[1-k] > .16 and (not main or main == side):
                row["state"] = "ONE_"+side.upper()
        elif not main or main == side:
            # On a short weapon the grip, not a wrist crossing the edge,
            # identifies the holding hand. Do not curl the other hand.
            row["state"] = "ONE_"+side.upper()
        row["reliable"] = True
    if pole:
        for i,x in enumerate(rows):
            if not x["state"].startswith("ONE_"):
                continue
            # Sudden large isolated direction changes during a clash often
            # trace the opponent's blade instead of this actor's pole.
            dx,dy = x["direction"]
            neighbours = [rows[j] for j in (i-1,i+1) if 0 <= j < n and not rows[max(i,j)]["cut"]]
            stable = any(y["reliable"] and not y["duplicate"] and y.get("primary")==x["primary"] and "direction" in y and
                         abs(dx*y["direction"][0]+dy*y["direction"][1]) >= .94
                         for y in neighbours)
            if not stable and x["confidence"] < .70:
                x.update(reliable=False, state="UNCERTAIN")
    _qualify(rows)
    if pole:
        _finger_owner(rows)
    return rows


def read(folder,slot,kind):
    """Return source-frame rows (list[f-1]) or [] on missing/incompatible data."""
    if kind not in ("SPEAR","SWORD","SHORT"):
        return []
    try:
        return _read(Path(folder)/f"take_{int(slot)}", kind)
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile, OverflowError):
        return []
