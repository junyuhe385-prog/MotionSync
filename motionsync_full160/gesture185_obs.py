"""Six broad pose presets from the existing whole-body cache. No video inference."""
from pathlib import Path
import numpy as np

STATES = ('RELAX','OPEN','FIST','POINT','GRIP','TRIGGER')


def classify(points, scores, wrist, body):
    """21 joints per hand. Preserve uncertainty for edge-on palms and smeared fingers."""
    n = len(body)
    norm = lambda v: np.linalg.norm(v, axis=-1)
    root = points[:,0]
    chains = points[:,5:].reshape(n,4,4,2)
    palm = norm(chains[:,:,0]-root[:,None])
    tip = norm(chains[:,:,-1]-root[:,None])
    chord = norm(chains[:,:,-1]-chains[:,:,0])
    arc = norm(np.diff(chains, axis=2)).sum(-1)
    base = np.maximum(body[:,None],1.)
    valid = ((scores[:,0]>1.5) & (np.median(scores,axis=1)>2.4) &
             (body>40) & (norm(root-wrist)<.052*base[:,0]))
    good = ((scores[:,5:].reshape(n,4,4).min(-1)>1.5) & (palm>.013*base) &
            (palm<.115*base) & (arc>.008*base) & (arc<.145*base))
    straight = good & (chord>.89*arc) & (tip>1.42*palm) & (tip>.053*base)
    folded = good & (tip<1.39*palm) & ((chord<.81*arc) | (chord<.46*palm))
    labels = np.full(n,-1,dtype=np.int8)
    labels[valid & (good.sum(1)>=3)] = 0
    labels[valid & (straight.sum(1)>=3)] = 1
    labels[valid & (folded.sum(1)>=3)] = 2
    labels[valid & straight[:,0] & (folded[:,1:].sum(1)>=2)] = 3
    return labels


def stabilize(raw,cuts,fps):
    """Debounce observations, hold briefly across occlusion, then ease into rest."""
    required = max(2,round(.085*fps))
    hold = max(3,round(.22*fps))
    ramp = max(2,round(.12*fps))
    values = np.zeros((len(raw),len(STATES)))
    state = 0
    for i,obs in enumerate(raw):
        if i==0 or cuts[i]:
            state = candidate = max(0,obs)
            run = lost = 0
            past = np.eye(len(STATES))[state]
            elapsed = ramp
        lost = lost+1 if obs<0 else 0
        x = (state if lost<=hold else 0) if obs<0 else obs
        run = run+1 if x==candidate else 1
        candidate = x
        if state!=candidate and run>=required:
            past = values[i-1]
            elapsed = 0
            state = candidate
        elapsed = min(elapsed+1,ramp)
        t = .5-.5*np.cos(np.pi*elapsed/ramp)
        values[i] = past*(1-t)
        values[i,state] += t
    return values


def tracks(path, fps):
    with np.load(Path(path),allow_pickle=False) as cache:
        pixels = cache['whole_px'][:,:,:2].astype(float)
        scores = cache['score'].astype(float)
        n = len(pixels)
        if n<2 or pixels.shape[1]<133 or scores.shape[:2]!=pixels.shape[:2]:
            return None
        cuts = cache['shot_cut'].reshape(n).astype(bool) if 'shot_cut' in cache else np.zeros(n,bool)
        cuts[0] = True
        h = cache['boxes'][:,2]/1.19
        good = np.isfinite(pixels).all(-1) & np.isfinite(scores)
        if 'size' in cache:
            good &= ((pixels>=0)&(pixels<cache['size'].reshape(2))).all(-1)
        scores[~good] = 0
        for name in ('pending_id','exclude105','identity_rejected'):
            if name in cache:
                scores[cache[name].reshape(n).astype(bool)] = 0
        out = []
        for j,offset in enumerate((91,112)):
            sl = slice(offset,offset+21)
            with np.errstate(invalid='ignore',over='ignore'):
                raw = classify(pixels[:,sl],scores[:,sl],pixels[:,9+j],h)
            raw[scores[:,9+j]<=1.5] = -1
            out.append(stabilize(raw,cuts,fps))
        return np.stack(out,axis=1), cuts


def apply_contact(weight, contact, firearm=False):
    """Use verified grip weights, never infer a firearm from a closed hand alone."""
    weight = weight.copy()
    for j,amount in enumerate(contact):
        if amount<=0:
            continue
        extended = weight[j,3]>.6
        weight[j] *= 1.-amount
        weight[j,5 if firearm and extended else 4] += amount
    return weight
