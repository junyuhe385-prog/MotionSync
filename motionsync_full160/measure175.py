"""Lightweight read-only prop sizing from the existing tracking cache.

All lengths are approximate fractions of standing height. No world metric
calibration is assumed. One observation per time window avoids letting a
single long hold dominate the classification.
"""
import json
from pathlib import Path
import numpy as np

# intent174 divides by the padded detector box. Undo its 1.19 crop margin
# (also used by continuity174), before comparing against the rig's height.
PAD = 1.19
LIMITS = {'SHORT': (.12, .325), 'SWORD': (.34, .79), 'SPEAR': (.78, 1.55)}


def read(path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding='utf-8-sig'))


def blank(kind, reason):
    return dict(kind=kind, ratio=None, low=None, high=None, confidence=0.,
                source=reason, windows=0, accepted=0)


def combine(kind, samples, source, locked=False):
    """Each row is (window, span/H, confidence, supported_by_two_hands)."""
    best = {}
    for window, span, score, both in samples:
        if not (.075 <= span <= 1.65 and .45 <= score <= 1.00001):
            continue
        if window not in best or best[window][1] < score:
            best[window] = (span, score, bool(both))
    if len(best) < 2:
        return blank(kind, 'insufficient_windows')
    values = np.array(list(best.values()), dtype=float)
    med = np.median(values[:, 0])
    mad = np.median(abs(values[:, 0]-med))
    inliers = abs(values[:, 0]-med) <= max(.09, .32*med, 2.5*mad)
    # An isolated, very long region at the moment of contact can include
    # the second performer's weapon. A lone long sample never overrules a
    # short majority, except that repeated two-hand evidence vetoes SHORT.
    short = values[:, 0] < .285
    two = values[:, 2].sum() >= 2
    if not locked and kind == 'SWORD' and not two and short.sum() >= 2 and short.mean() >= .65:
        inliers &= short
        if inliers.sum() >= 2:
            kind = 'SHORT'
    if kind == 'SPEAR':
        # A pole frequently extends beyond the cropped foreground. Accept
        # a long view only when another independent window corroborates it.
        long = (values[:, 0] >= LIMITS[kind][0]) & (values[:, 1] >= .65)
        for x0 in sorted(values[long, 0], reverse=True):
            cluster = long & (abs(values[:, 0]-x0) <= .14*x0)
            if cluster.sum() >= 2:
                inliers = cluster
                break
        else:
            return blank(kind, 'partial_pole')
    kept = values[inliers]
    if len(kept) < 2:
        return blank(kind, 'ambiguous_windows')
    x = kept[:, 0]
    q20, q50, q75, q90 = np.percentile(x, [20, 50, 75, 90])
    if q90 > 2.45*q20 and len(x) <= 3:
        return blank(kind, 'inconsistent_lengths')
    # Prefer a higher quantile to counter perspective shortening. Include
    # a small allowance for the hilt when only the cutting edge was seen.
    lo, hi = LIMITS[kind]
    size = q75*1.045 + (.025 if kind != 'SPEAR' else .04)
    if size < lo*.68 or size > hi*1.45:
        return blank(kind, 'incompatible_length')
    ratio = float(np.clip(size, lo, hi))
    low = max(lo, min(ratio*.90, q20))
    high = min(hi, max(ratio*1.15, q90+.04))
    reliability = kept[:, 1].mean()*(len(kept)/len(best))**.5*min(1., .55+.10*len(kept))
    reliability *= 1./(1.+np.median(abs(x-q50))/max(.08,q50))
    return dict(kind=kind, ratio=round(ratio, 5), low=round(float(low), 5),
                high=round(float(high), 5), confidence=round(float(min(.94, reliability)), 3),
                source=source, windows=len(best), accepted=len(kept))


def observations(take, kind):
    """Fallback for single/explicit takes with no intent174 motion votes."""
    sam = read(take/'sam173.json', {})
    mask = read(take/'masks171.json', [])
    if not (sam or mask) or not (take/'track.npz').is_file():
        return [], ''
    with np.load(take/'track.npz', allow_pickle=False) as tr:
        hands = tr['whole_px'][:, 9:11, :2]
        score = tr['score'][:, 9:11]
        heights = tr['boxes'][:, 2]/PAD
        cuts = np.cumsum(tr['shot_cut'].reshape(-1))
        fps = float(tr['fps'].reshape(-1)[0]) if 'fps' in tr else 24.
    frames = read(take/'bound169.json', {}).get('frames')
    if not frames:
        frames = read(take/'prop169.json', {}).get('frames', [])
    stride = max(5, round(fps*.40))
    norm = np.linalg.norm
    def evidence(i, points, confidence, legacy):
        if not 0 <= i < len(heights) or i >= len(frames):
            return
        h = heights[i]
        frame = frames[i] or {}
        if h < 40 or frame.get('hand') not in ('l','r') or frame.get('kind') != 'axis':
            return
        side = int(frame['hand']=='r')
        p = np.asarray(points, float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p)<3 or not np.isfinite(p).all():
            return
        if score[i,side] < .95 or confidence < .48:
            return
        grip = np.asarray(frame.get('grip', []), float)
        if grip.shape != (2,) or not norm(grip-hands[i,side]) < .12*h:
            return
        center = p.mean(0)
        axis = np.linalg.svd(p-center, full_matrices=False)[2][0]
        u = (p-center)@axis
        span = np.ptp(u)
        width = np.ptp((p-center)@np.array([-axis[1],axis[0]]))
        if span < max(9., .075*h, 2.3*width):
            return
        delta = hands[i]-center
        dist = norm(delta - np.clip(delta@axis, u.min(),u.max())[:,None]*axis, axis=1)
        if not dist[side] < .135*h:
            return
        both = dist.max()<.11*h and min(score[i])>.90 and norm(hands[i,0]-hands[i,1])>.08*h
        length = span/h
        if legacy:
            # Tracked local masks can hit the end of the search crop.
            # Do not measure a two-handed pole with a one-sided blade ROI.
            if kind == 'SPEAR' or not (.08 < length < .66):
                return
        return (int(cuts[i]), i//stride), length, confidence, both
    rows = []
    for key, items in sam.items():
        for tag, confidence, poly in items:
            if tag=='blade':
                row = evidence(int(key), poly, confidence, False)
                if row:
                    rows.append(row)
    if len({x[0] for x in rows}) >= 3:
        return rows, 'sam173_hand'
    rows = []
    for i, item in enumerate(mask):
        if item:
            row = evidence(i,item.get('mask'),item.get('confidence',0.),True)
            if row:
                rows.append(row)
    return rows, 'masks171_hand'


def estimate(folder, index, kind):
    """Size an already assigned prop, never spawn a new prop on weak evidence."""
    kind = kind if kind in (*LIMITS,'NONE') else 'UNKNOWN'
    try:
        root = Path(folder)
        entries = read(root/'weapons174.json', [])
        rec = entries[index] if 0 <= index < len(entries) else {}
        asked = rec.get('requested','AUTO')
        if asked in (*LIMITS,'NONE'):
            kind = asked
        elif rec.get('kind') in ('NONE','UNKNOWN'):
            kind = rec['kind']
        if kind not in LIMITS:
            return blank(kind, 'no_confirmed_prop')
        # The upstream association checks track co-motion, foreground SAM
        # geometry and wrist proximity. Prefer these independent samples.
        rows = []
        for v in rec.get('votes',[]):
            corr = float(v.get('correlation', 0.))
            if corr >= .72 and v.get('hand') in ('l','r'):
                rows.append((int(v['window']), float(v['length'])*PAD, corr,
                             v.get('two_hand_run',0) >= 3))
        if len({x[0] for x in rows}) >= 2:
            return combine(kind,rows,'sam173_motion',asked != 'AUTO')
        rows, source = observations(root/f'take_{index}', kind)
        return combine(kind, rows, source, asked != 'AUTO')
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError,
            OverflowError, np.linalg.LinAlgError):
        return blank(kind, 'measurement_unavailable')
