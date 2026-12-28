"""Continuous, shot-isolated articulated fitting for MotionSync animal profiles.

Coordinates are metres in the rig's rest axes. Screen coordinates are pixels.
Only the macro controls listed in the profile are ever returned.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, maximum_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def _smooth(a, sigma=1.0):
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _track(p, fallback, threshold=.12):
    """Interpolate gaps only for initialization, never as confident evidence."""
    ok = p[:, 2] > threshold
    if not ok.any():
        return fallback.copy()
    t = np.arange(len(ok))
    v = np.stack([np.interp(t, t[ok], x[ok]) for x in p[:, :2].T], 1)
    return np.where((maximum_filter1d(ok, 13))[:, None], v, fallback)


def _pool(*args):
    v = np.stack(args, 1)
    w = v[:, :, 2:3] ** 2
    return np.c_[(v[:, :, :2]*w).sum(1)/w.sum(1).clip(1e-9), v[:, :, 2].max(1)]


def _crossings(poly, start, end, fraction):
    # Intersect a perpendicular transect with the closed silhouette.
    d = end-start
    length = max(1., np.linalg.norm(d))
    u = d/length
    v = np.array([-u[1], u[0]])
    x = (poly-start)@u - fraction*length
    y = (poly-start)@v
    ix = np.flatnonzero((x >= 0) != (np.roll(x, -1) >= 0))
    j = (ix+1) % len(x)
    return np.sort(y[ix] + x[ix]*(y[j]-y[ix])/(x[ix]-x[j])), v


def _tail(p, contours, count):
    """Lift resampled centreline targets through the FK projection loss."""
    out = np.zeros((len(contours), count, 3))
    for i, (a, b, poly) in enumerate(zip(p["tail_base"], p["tail_end"], contours)):
        if a[2] > .25 and b[2] < .24 and len(poly) > 4:
            # Try a distal silhouette endpoint on the rump side when the
            # landmark detector has missed a thin tail.
            front = p["neck_base"][i]
            axis = a[:2]-front[:2]
            if front[2] > .25 and _norm(axis)>5:
                long = (poly-a[:2])@axis/(_norm(axis)**2)
                dist = _norm(poly-a[:2])/_norm(axis)
                candidate = np.argmax(long+.36*dist)
                if long[candidate]>.23 and dist[candidate]<1.52:
                    b = np.r_[poly[candidate],.32]
        confidence = min(a[2], b[2])
        length = _norm(b[:2]-a[:2])
        if confidence < .08 or length < 4:
            continue
        xy = [a[:2]]
        for t in np.arange(1, count)/count:
            center = a[:2]*(1-t) + t*b[:2]
            if len(poly) > 3:
                ys, v = _crossings(poly, a[:2], b[:2], t)
                pairs = ys[:2*(len(ys)//2)].reshape(-1, 2)
                pairs = pairs[np.diff(pairs)[:, 0] < length*.52]
                if len(pairs):
                    mids = center + pairs.mean(1)[:, None]*v
                    c = mids[np.argmin(_norm(mids-xy[-1])+_norm(mids-center)*.35)]
                    if _norm(c-center) < .4*length:
                        center = c
            xy.append(center)
        xy = _smooth(np.array(xy+[b[:2]]), .65)
        xy[0], xy[-1] = a[:2], b[:2]
        arc = np.cumsum(np.r_[0., _norm(np.diff(xy, axis=0))+.0001])
        out[i, :, :2] = CubicSpline(arc, xy, axis=0)(np.linspace(0, arc[-1], count+1)[1:])
        out[i, :, 2] = confidence
    return out


def _avian(p, contours, center, bill, tail, length, known):
    n = len(center)
    if __package__:
        from .avian182 import tail_fold
    else:
        from avian182 import tail_fold
    fan = tail_fold(p, contours, center, tail, length)
    extent = []
    wing_angle = []
    # Ambiguous side labels are frequent in motion blur. Resolve duplicates
    # with silhouette extremities, not a second copy of the visible wing.
    l, r = p["left_wing_tip"], p["right_wing_tip"]
    duplicate = _norm(l[:, :2]-r[:, :2]) < .34*length
    order = np.where(duplicate, 1., np.sign(l[:,0]-r[:,0]))
    sign = 1 if duplicate.all() or np.median(order[~duplicate]) >= 0 else -1
    if known:
        # The sign of the projected rest X axis is determined by camera
        # azimuth, independent of detector left/right label ordering.
        sign = known
    span = np.zeros(n)
    for i,poly in enumerate(contours):
        if len(poly)>3:
            span[i] = _norm(np.ptp(poly,axis=0))
    for side, lateral in (("left", sign), ("right", -sign)):
        tip = p[side+"_wing_tip"]
        wrist = p[side+"_wrist"]
        shoulder = _track(p[side+"_wing_shoulder"], center)
        for i,poly in enumerate(contours):
            if len(poly)<4 or span[i]<.91*length[i]:
                continue
            d = poly-shoulder[i]
            side_x = lateral*d[:,0]
            score = _norm(d)+.12*side_x
            score[side_x<-.04*length[i]] = -1.
            exclude = np.minimum(_norm(poly-tail[i]),_norm(poly-bill[i])) < .17*length[i]
            score[exclude] *= .68
            j = np.argmax(score)
            if score[j]<.43*length[i]:
                continue
            if known or duplicate[i] or tip[i,2]<.44 or order[i]!=sign or _norm(tip[i,:2]-shoulder[i])<.62*_norm(d[j]):
                tip[i] = [*poly[j],.54]
                if _norm(wrist[i,:2]-shoulder[i]-.43*d[j])>.23*length[i]:
                    wrist[i,2] *= .14
        delta = _track(tip,shoulder)-shoulder
        axis = tail-bill
        along = (delta*axis).sum(1)/(_norm(axis)*length).clip(1.)
        ext = np.sqrt(np.maximum(0,(_norm(delta)/length)**2-.83*np.maximum(along,0)**2))
        ext *= maximum_filter1d(tip[:,2]>.12,5)
        extent.append(ext)
        wing_angle.append(np.arcsin(np.clip(-delta[:,1]/length,-.97,.97)))
    ext = np.stack(extent,1)
    # A short minimum in projected span during a downstroke is not a
    # landing. Combine sustained silhouette expansion with per-side lengths.
    ratio = span/length
    scale = max(1.42,np.percentile(ratio,94))
    start = np.clip(np.percentile(ratio,12),.79,1.24)
    if not known:
        # A perched bird spans roughly one body diagonal. Do not mistake
        # the bill and tail of a resting silhouette for extended wings.
        good = ratio[ratio>.45]
        start = np.clip(np.percentile(good,32) if len(good) else 1.12,1.12,1.35)
    spread = np.clip((ratio-start)/max(.37,.82*scale-start),0,1)
    broad = maximum_filter1d(spread,7)
    expansion = np.maximum(.58*broad+.42*spread, _smooth(broad,1.3)*.92)
    side_ref = np.maximum(.84,np.percentile(ext,96,axis=0))
    opening = np.clip((ext-.36)/(side_ref*.88-.36),0,1)
    if not known:
        support = np.clip((ratio-start+.035)/.36,0,1)
        opening *= support[:,None]
    opening = np.maximum(opening,expansion[:,None])
    opening = np.maximum(opening,.78*maximum_filter1d(opening,5,axis=0))
    if not known:
        # Foreshortening (preening/turning) or a truncated edge box can
        # shorten bill-to-tail distances without any takeoff. Confirm the
        # proposed extension with an increase in actual foreground area
        # or a wide, noncompact wing contour, relative to the shot.
        footprint = np.zeros(n)
        for i,poly in enumerate(contours):
            if len(poly)>3:
                x,y=poly.T
                footprint[i]=.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
        ok=footprint>0
        if ok.sum()>=10:
            mid=np.percentile(footprint[ok],50)
            upper=np.percentile(span[ok],64)
            area=np.clip((footprint/mid-1.15)/.35,0,1)
            reach=np.clip((span/upper-1.03)/.19,0,1)
            slender=np.clip((span**2/np.maximum(footprint,1.)-6.)/3.,0,1)
            evidence=np.maximum.reduce([area,reach,slender*np.clip((ratio-1.1)/.4,0,1)])
            # Reject half a silhouette just appearing around another actor
            # or the frame boundary. Small visible area alone is not flight.
            evidence *= ok*np.clip((footprint/mid-.61)/.25,0,1)
            # Allow a brief contraction during a genuine flap.
            evidence=maximum_filter1d(median_filter(evidence,3),7)
            # A first upstroke can be foreshortened. Retain its onset if
            # the following beat confirms an unambiguous spread.
            upcoming=maximum_filter1d(evidence,11,origin=-5)
            gain=np.maximum(evidence,.84*upcoming*np.clip((ratio-1.24)/.28,0,1))
            gain*=np.clip((footprint/mid-.55)/.32,0,1)
            opening*=np.maximum(.04,gain[:,None])
            # A sustained glide has no relative change in area. A thin
            # contour spanning both sides of the torso still supports flight.
            width = np.array([np.ptp(poly[:,0]) if len(poly)>3 else 0. for poly in contours])
            broadside = width**2/np.maximum(footprint,1.)
            wide = np.clip((ratio-1.31)/.29,0,1)*slender*(ext.min(1)>.53)
            # Two widely spread primaries may align with the apparent
            # bill-tail axis, so the projected tip distance can collapse.
            extended = np.clip((broadside-5.8)/1.7,0.,1.)*np.clip((ratio-1.21)/.29,0.,1.)
            if np.mean(extended>.5)<.2:
                extended[:] = 0.
            glide = median_filter(np.maximum(wide,extended),7,mode='nearest')
            opening = np.maximum(opening,glide[:,None])
    f = 1-_smooth(.66*opening+.34*opening.mean(1,keepdims=True),1.05)
    claws = np.minimum(p["left_foot"][:, 2], p["right_foot"][:, 2])>.12
    ground = (f.mean(1)>.75) & maximum_filter1d(claws, 7)
    if not known:
        ground=median_filter(ground.astype('u1'),5,mode='nearest').astype(bool)
    return f.clip(0,1), fan.clip(0,1), ground, np.stack(wing_angle, 1)


class _Skeleton:
    """Sparse kinematic proxy. Offsets come from the destination's rest matrices."""
    def __init__(self, profile):
        self.bones = profile["bones"]
        self.names, self.parents, self.targets = [], [], []
        self.bird = profile["species"] == "AVIAN"
        self.root = "root" if self.bird else "CTR_root"
        self.add(self.root)
        if self.bird:
            self.avian()
        else:
            self.cat()
        self.basis = Rotation.from_matrix(np.array(
            [self.bones[b]["matrix"] for b in self.names])[:, :3, :3]).as_matrix()

    def head(self, name, key="head"):
        return np.array(self.bones[name][key])

    def add(self, name, parent=None):
        self.parents.append(self.names.index(parent) if parent else 0)
        self.names.append(name)
        return name

    def mark(self, label, bone, pos=None, weight=1.):
        self.targets.append((label, self.names.index(bone),
                             self.head(bone) if pos is None else pos, weight))

    def chain(self, parent, names):
        for name in names:
            parent = self.add(name, parent)
        return parent

    def cat(self):
        hip = self.add("CTR_gravity_b", self.root)
        chest = self.add("CTR_gravity_f", self.root)
        self.unit = _norm(self.head(chest)-self.head(hip))
        self.origin = (self.head(chest)+self.head(hip))*.5
        h = self.chain(chest, ["CTR_neck_a", "CTR_neck_b", "CTR_head"])
        self.mark("nose", h, self.head(h)+self.unit*np.array([0,-.36,-.15]), 1.8)
        self.mark("neck_base", chest, self.head("CTR_neck_a"), .55)
        self.mark("neck_end", h, weight=.5)
        self.mark("back_middle", self.root, self.origin+[0,0,.18*self.unit], .65)
        self.mark("tail_base", hip, self.head("CTR_tail"), 2.)
        for s, side, sg in ((".L","left",1),(".R","right",-1)):
            ear = self.add("CTR_ear"+s, h)
            self.mark(side+"_earbase", ear, weight=.6)
            self.mark(side+"_earend", ear, self.head(ear,"tail"), .3)
            self.mark(side+"_eye", h, self.head(h)+self.unit*np.array([sg*.11,-.25,-.03]), .7)
            shoulder = self.add("CTR_scapular"+s, chest)
            for label, base, chain in (("front_", shoulder, ["arm","forearm","palm_f"]),
                                       ("back_", hip, ["thigh","shin","palm_b"])):
                names = ["FK_"+k+s for k in chain]
                self.chain(base, names)
                for i, joint in enumerate(("thai", "knee", "paw")):
                    point = self.head(names[i+1]) if i<2 else self.head(names[i],"tail")
                    self.mark(label+side+"_"+joint, names[i], point, (.75,1.55,4.5)[i])
        self.tails = ["CTR_tail"]+sorted(b for b in self.bones if b.startswith("CTR_tail_"))
        self.chain(hip, self.tails)
        for i,b in enumerate(self.tails):
            end = (self.head(self.tails[i+1]) if i+1 < len(self.tails)
                   else self.head(b,"tail"))
            self.mark("curve_"+str(i), b, end, .46 if i+1<len(self.tails) else 1.)

    def avian(self):
        chest = self.chain(self.root, ["CTR_spine_a","CTR_spine_b","CTR_spine_c"])
        h = self.chain(chest, ["CTR_neck_a","CTR_Head_Rot"])
        tail = self.chain(self.root, ["CTR_tail_a","CTR_tail_b","CTR_tail_c"])
        self.unit = _norm(self.head(h,"tail")-self.head("CTR_tail"))
        self.origin = (self.head("CTR_spine_b")+self.head(chest))*.5
        self.mark("bill", h,self.head(h,"tail"),2.)
        self.mark("neck", chest,self.head("CTR_neck_a"))
        self.mark("upper_spine",chest,weight=.55)
        self.mark("lower_spine","CTR_tail_a",weight=.55)
        self.mark("tail_tip",tail,self.head("CTR_tail"),1.5)
        self.mark("belly",self.root,self.origin-[0,0,self.unit*.1])
        for s,side,sg in ((".L","left",1),(".R","right",-1)):
            self.mark(side+"_eye",h,self.head(h)+self.unit*np.array([sg*.024,-.04,.008]))
            a,b,c = ["CTR_FK_wing_"+k+s for k in "abc"]
            self.chain(chest,[a,b,c])
            self.mark(side+"_wing_shoulder",chest,self.head(a))
            self.mark(side+"_wing_elbow",a,self.head(b))
            self.mark(side+"_wrist",b,self.head(c),1.6)
            self.mark(side+"_wing_tip",c,self.head(c)+self.unit*np.array([sg*.59,.09,0]),1.8)
            u,l,k = [j+s for j in ("upper_arm_fk","forearm_fk","hand_fk")]
            self.chain(self.root,[u,l,k])
            self.mark(side+"_tibia",u,self.head(l),.55)
            self.mark(side+"_leg",l,self.head(k),.6)
            self.mark(side+"_foot",k,self.head(k)*.7+self.head(k,"tail")*.3,2.)


def _prepare(obs, sk, start, stop):
    sl = slice(start,stop)
    n = stop-start
    boxes = np.asarray(obs["boxes"][sl],float)
    xy = .5*(boxes[:,:2]+boxes[:,2:])
    wh = (boxes[:,2:]-boxes[:,:2]).clip(2)
    pts = np.array(obs["points"][sl],float)
    pts[~np.isfinite(pts).all(2)] = 0
    if "valid" in obs:
        pts[~np.asarray(obs["valid"][sl],bool)] = 0
    pts[:,:,2] = np.clip(pts[:,:,2],0,1)
    pts[:,:,2][(abs(pts[:,:,:2]-xy[:,None])>.85*wh[:,None]).any(2)] = 0
    from collections import defaultdict
    p = defaultdict(lambda:np.zeros((n,3)),zip(obs["names"], pts.transpose(1,0,2)))
    contours = [np.asarray(c,float).reshape(-1,2) for c in obs["contours"][sl]] if "contours" in obs else [[]]*n
    known = "ortho_scale" in obs
    fps = float(obs["fps"])
    if sk.bird:
        hover = None
        if not known:
            if __package__:
                from .avian182 import hovering, reject_midair_support
            else:
                from avian182 import hovering, reject_midair_support
            hover = hovering(p,contours,fps)
        front = _track(_pool(p["bill"],p["upper_cere"],p["left_eye"],p["right_eye"]),xy)
        back = _track(_pool(p["tail_tip"],p["tail_left"],p["tail_right"]),xy)
        center = _track(_pool(p["back"],p["upper_half_spine"],p["lower_half_spine"]),.6*front+.4*back)
        body_px = np.maximum(_norm(front-back)*1.12, wh.max(1)*.58)
        body_px = _smooth(median_filter(body_px,5),2).clip(4)
        if known:
            body_px[:] = obs["size"][1]*sk.unit/float(obs["ortho_scale"])
        fold, fan, ground, angles = _avian(p,contours,center,front,back,body_px,-np.sign(obs.get("camera",[1,0,0])[1]) if known else 0)
        if not known and hover is None:
            reject_midair_support(p,boxes,ground,fold,fps)
        if hover is not None:
            opened,ground,elevation,period = hover
            fold = np.broadcast_to((1.-opened)[:,None],(n,2)).copy()
            angles = np.broadcast_to(elevation[:,None],(n,2))
        # The two lengths give complementary scale cues during banking.
        span = _norm(p["left_wing_tip"][:,:2]-p["right_wing_tip"][:,:2])
        span *= (np.minimum(p["left_wing_tip"][:,2],p["right_wing_tip"][:,2])>.16)
        body_px = _smooth(np.maximum(body_px,.5*span),2)
        upright = np.ones(n)
    else:
        front = _track(_pool(p["neck_base"],p["back_base"]),xy)
        back = _track(_pool(p["tail_base"],p["back_end"]),xy)
        center = _track(_pool(p["body_middle_left"],p["body_middle_right"]),.5*(front+back))
        # Shoulder-to-pelvis length, cross-checked against visible leg chains.
        leg_px = []
        for s in ("front_left_", "front_right_", "back_left_", "back_right_"):
            thigh, knee, paw = [p[s+k] for k in ("thai","knee","paw")]
            leg_px.append((_norm(thigh[:,:2]-knee[:,:2])+_norm(knee[:,:2]-paw[:,:2])) *
                          (np.minimum.reduce([thigh[:,2],knee[:,2],paw[:,2]])>.16))
        body_px = np.maximum.reduce([_norm(front-back)*.78, np.max(leg_px,0)*1.22, wh.max(1)*.36])
        body_px = _smooth(median_filter(body_px,7),3).clip(4)
        tail = _tail(p,contours,len(sk.tails))
        for j in range(len(sk.tails)):
            p["curve_"+str(j)] = tail[:,j]
        feet = _pool(*[p[k] for k in list(p) if k.endswith("_paw")])
        standing = (_track(feet,xy+.5*wh)-.5*(front+back))[:,1]/body_px
        fore = _pool(p["front_left_paw"],p["front_right_paw"])
        fore_height = (_track(fore,xy+.5*wh)-front)[:,1]/body_px
        upright = _smooth(np.clip((np.minimum(standing,fore_height)-.29)/.60,0,1),1.4)
        ground, fold, fan = np.ones(n,bool),np.zeros((n,2)),np.zeros(n)
    unit = sk.unit
    if known:
        body_px[:] = obs["size"][1]*unit/float(obs["ortho_scale"])
    # Suppress momentary scale changes induced by pose, while retaining zoom.
    else:
        body_px = .3*body_px+.7*_smooth(body_px, max(1,fps*.36))
    meta = {}
    recovered = not known and not sk.bird and any(a<=start+1 and b>=stop
                                                   for a,b in obs.get('recovery_shots',[]))
    if recovered:
        # Partial observations change box size without proving a depth jump.
        ok = np.asarray(obs['valid'][sl],bool)
        ref_px = np.median(body_px[ok])
        slow = _smooth(np.interp(np.arange(n),np.flatnonzero(ok),body_px[ok]),.35*fps)
        body_px = ref_px + .22*(slow-ref_px)
    if sk.bird and hover is not None:
        meta['beat_period_frames'] = float(period)
        body_px = _smooth(body_px,fps*.65)
    if not sk.bird:
        if __package__:
            from . import gait182 as gait
        else:
            import gait182 as gait
        meta["identity"]=gait.recover(p,body_px,boxes,obs["size"],fps,known)
        meta["scale_init"]=gait.proportions(p,sk,body_px,known)
        # Resolve crouch and bow independently from the height of the two girdles.
        def lower(side, joint):
            foot = _track(_pool(p[side+"_left_paw"], p[side+"_right_paw"]),xy+.5*wh)
            gap = (foot[:,1]-joint[:,1])/body_px
            return _smooth(np.clip((.88-gap)*.83,0.,.66),2)
        meta["sink"]=np.stack([lower("back",back),lower("front",front)],1)
        if known:
            meta["sink"][:]=0.
        else:
            # Do not turn the visible half of an entering animal toward the lens.
            edge=(boxes[:,0]<.015*obs['size'][0]) | (boxes[:,2]>.985*obs['size'][0])
            # A partial side view cannot measure back flexion or torso span.
            crop=edge & ((wh[:,0]<1.35*body_px)|(p['tail_base'][:,2]<.26))
            clear=np.flatnonzero(~edge)
            if len(clear):
                for k in range(clear[0]):
                    back[k] = front[k]+(back[clear[0]]-front[clear[0]])*body_px[k]/body_px[clear[0]]
    look = np.array(obs.get("camera",[1.,0.,0.]),float)
    look /= np.linalg.norm(look)
    right = np.cross([0,0,1],look)
    right /= np.linalg.norm(right)
    up = np.cross(look,right)
    proj = np.stack([right,up])
    centers = (np.asarray(obs["camera_centers"][sl]) if "camera_centers" in obs
               else np.broadcast_to(obs.get("camera_center",sk.origin),(n,3)))
    labels, link, rest, weight = zip(*sk.targets)
    measurements = np.stack([p[k] for k in labels],1)
    weights = np.array(weight)*np.clip((measurements[:,:,2]-.045)/.75,0,1)**1.25
    if not sk.bird and not known:
        for j,k in enumerate(labels):
            if k.startswith(("back_","curve_","tail_base")):
                weights[crop,j]=0.
    pixels = measurements[:,:,:2]
    # Correct camera movement in the projection only. Keep image coordinates
    # for contour tests, confidence, and truncation checks.
    principal=np.broadcast_to(.5*np.asarray(obs['size'],float),(n,2)).copy()
    if recovered and 'background_dx' in obs:
        dx=np.asarray(obs['background_dx'][sl],float)
        principal[:,0]+=np.cumsum(dx)-dx[0]
        meta['background_pan_px']=float(principal[-1,0]-principal[0,0])
    if not sk.bird and not known and 'pan_y_px' in obs:
        delta=np.asarray(obs['pan_y_px'][sl],float)
        principal[:,1]+=np.cumsum(delta)-delta[0]
        meta['shared_vertical_pan_px']=float(principal[-1,1]-principal[0,1])
    uv = (pixels-principal[:,None])*[1,-1]/body_px[:,None,None]
    uv += (centers@proj.T/unit)[:,None]
    feet_ids = [i for i,k in enumerate(labels) if k.endswith(("_paw","_foot"))]
    for j,k in enumerate(labels):
        if sk.bird and ("_wing_elbow" in k or "_wrist" in k):
            weights[:,j] *= .36
        if sk.bird and ("_wing_" in k or "_wrist" in k) and "shoulder" not in k:
            weights[:,j] *= (1-fold[:,int(k.startswith("right"))])**2
    # Robust estimate of travel direction. Projection onto screen X encodes
    # cos(yaw-azimuth). Use the bilateral cues to resolve sign ambiguity.
    side = (back[:,0]-front[:,0])/body_px
    cos_yaw = _smooth(np.clip(side*(1.15 if sk.bird else .95),-1,1),2.5)
    across = []
    for suffix in (("_eye","_wing_shoulder","_foot") if sk.bird else ("_eye","_earbase")):
        l,r = p["left"+suffix],p["right"+suffix]
        across.append((l[:,0]-r[:,0])*np.minimum(l[:,2],r[:,2]))
    signal = _smooth(np.sum(across,0)/body_px,3)
    sign = np.where(signal<-.004,-1.,1.)
    sign = median_filter(sign,9,mode="nearest")
    if known:
        yaw = np.zeros(n)
    elif sk.bird:
        if __package__:
            from .avian182 import heading
        else:
            from avian182 import heading
        yaw = heading(front, back, center, body_px, signal, ground, fps)
        # With both wings spanning a large part of the frame, the image
        # velocity includes pan. Reconstruct yaw from the projected torso
        # and wingspan instead of pulling the bird into a side-on pose.
        if np.mean((fold.max(1)<.25)&(wh[:,0]>2.1*wh[:,1]))>.52:
            meta['glide'] = True
            projected = _smooth((back[:,0]-front[:,0])/body_px,.16*fps)
            yaw = np.sign(yaw)*np.arccos(np.clip(1.14*projected,-.93,.93))
            if __package__:
                from .avian182 import distant_glide
            else:
                from avian182 import distant_glide
            if (hover is None and not ground.any() and
                    distant_glide(front, back, body_px, obs['size'][0], fps)):
                meta['distant_glide'] = True
                tips = [labels.index(k+'_wing_tip') for k in ('left','right')]
                # Contour extremities are assigned by detector majority, which
                # can reverse the projected rest X axis in a frontal view.
                span_x = uv[:,tips[0],0]-uv[:,tips[1],0]
                if np.median(span_x*np.sin(yaw)) < -.7:
                    uv[:,tips] = uv[:,tips[::-1]]
                    weights[:,tips] = weights[:,tips[::-1]]
                    angles = angles[:,::-1]
                    fold = fold[:,::-1]
                    meta['reordered_tips'] = True
    else:
        yaw = _smooth(np.unwrap(sign*np.arccos(cos_yaw)),2.4)
    yaw += np.arctan2(look[1],look[0]) if not known else 0
    initial = np.zeros((n,len(sk.names),3))
    initial[:,0,2] = yaw
    if sk.bird:
        for i,s in enumerate((".L",".R")):
            initial[:,sk.names.index("CTR_FK_wing_a"+s),1] = (2*i-1)*angles[:,i]*(1-fold[:,i])*.74
            for b,angle in (("upper_arm_fk",.67),("forearm_fk",.88)):
                initial[:,sk.names.index(b+s),0] = angle*(~ground)
    else:
        reversed_body = (_track(p["belly_bottom"],xy)-_track(p["back_middle"],xy))[:,1]/body_px
        initial[:,0,1] = _smooth(np.clip(-reversed_body*5,0,1)*np.pi,2)
        if not known:
            # A sustained reversal of the muzzle at shoulder height on
            # an upright, side-on torso is a neck turn, not a backbend.
            neck=p['neck_base']
            nose=p['nose']
            trunk=(neck[:,0]-p['tail_base'][:,0])/body_px
            offset=(nose[:,:2]-neck[:,:2])/body_px[:,None]
            good=(np.minimum.reduce([neck[:,2],nose[:,2],p['tail_base'][:,2]])>.38)
            good &= (np.abs(trunk)>.85)&(upright>.65)&(np.abs(offset[:,1])<.52)
            reverse=good & (offset[:,0]*np.sign(trunk)<-.13)
            duration=max(2,round(.1*fps))
            turn=median_filter(reverse,2*duration+1,mode='nearest')
            if turn.any():
                # Resolve front/back ambiguity from the existing torso yaw.
                direction=np.sign(np.sin(yaw-np.arctan2(look[1],look[0])))
                direction=np.where(np.abs(np.sin(yaw))<.04,np.sign(trunk),direction)
                strength=_smooth(turn.astype(float),max(1.,.12*fps))
                angle=2.20*strength*median_filter(direction,2*duration+1,mode='nearest')
                for name,fraction in [('CTR_neck_a',.29),('CTR_neck_b',.32),('CTR_head',.39)]:
                    initial[:,sk.names.index(name),2]=fraction*angle
    # Anchor translation by a robust centroid residual. Limb and tail motion
    # must not drive the body up and down in the absence of landmarks.
    start_rot = Rotation.from_rotvec(initial[:,0]).as_matrix()
    pred = (start_rot@((np.array(rest)-sk.origin)/unit).T).transpose(0,2,1)@proj.T
    seed = (center-principal)*[1,-1]/body_px[:,None]+centers@proj.T/unit
    core = [i for i,k in enumerate(labels) if not k.startswith("curve") and "_wing_" not in k and "_wrist" not in k]
    residual = uv[:,core]-pred[:,core]-seed[:,None]
    w = weights[:,core,None].clip(0,1)
    seed += (residual.clip(-.45,.45)*w).sum(1)/w.sum(1).clip(.1)
    pos = _smooth(seed, .9)@proj + ((centers@look)/unit)[:,None]*look
    if not known:
        # Relative optical depth only. Shift along the viewing ray.
        depth = (np.median(body_px)/body_px-1)*np.array(obs["size"])[0]/np.median(body_px)
        if recovered:
            depth = .36*np.tanh(depth/.36)
        pos -= _smooth(depth,4)[:,None]*look
    # Detect low-velocity contact on each foot separately.
    paws = uv[:,feet_ids]
    speed = _norm(np.diff(_smooth(paws,.7), axis=0, prepend=paws[:1]))*fps/30
    floor = np.zeros((n,len(feet_ids)))
    for j,i in enumerate(feet_ids):
        valid = weights[:,i]>.15
        if valid.any():
            floor[:,j] = np.percentile(paws[valid & ground,j,1] if (valid & ground).any() else paws[valid,j,1], 16)
    contact = np.exp(-(speed/.055)**2-((paws[:,:,1]-floor)/.135)**2)
    contact *= weights[:,feet_ids].clip(0,1)*ground[:,None]
    if not sk.bird:
        contact,meta['stride']=gait.phases(paws,weights[:,feet_ids],fps,known)
    prone = None
    if not sk.bird and not known and not recovered and meta['stride'] != 'RUN':
        if __package__:
            from .ground182 import prone_pose
        else:
            from ground182 import prone_pose
        prone = prone_pose(p,fps,np.arctan2(look[1],look[0]))
    return dict(prone=prone,crop=None if sk.bird or known else crop,meta=meta,initial=initial,pos=pos,projection=proj,uv=uv,weight=weights,body_px=body_px,
                feet=feet_ids,contact=contact,ground=ground,fold=fold,fan=fan,upright=upright,
                fps=fps,known=known)


def _fit(sk, profile, data, device, steps):
    import torch
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    def idx(x):
        return torch.as_tensor(x,dtype=torch.long,device=device)
    init = data["initial"]
    n, nb = init.shape[:2]
    heads = np.array([sk.head(b) for b in sk.names])
    heads[0] = sk.origin
    offset = tensor((heads-heads[sk.parents])/sk.unit)
    labels,links,rest,_ = zip(*sk.targets)
    local = tensor((np.array(rest)-heads[list(links)])/sk.unit)
    target = idx(links)
    # Prefix products along the tree, doubling ancestor distance each pass.
    # Identity sentinel permits all chains to run in parallel on CUDA.
    parents = np.array([0,0]+[p+1 for p in sk.parents[1:]])
    paths = []
    while parents.any():
        paths.append(idx(parents))
        parents = parents[parents]
    eye = tensor(np.eye(3))
    zero = tensor(np.zeros((n,1,3)))
    unit_rot = eye[None,None].expand(n,1,3,3)
    def rot(v):
        x,y,z = v.unbind(-1)
        a = torch.zeros_like(x)
        cross = torch.stack((a,-z,y,z,a,-x,-y,x,a),-1).reshape(*v.shape[:-1],3,3)
        rad = torch.sqrt((v*v).sum(-1,True)+1.e-8)[...,None]
        return eye + cross*torch.sinc(rad/np.pi) + (cross@cross)*(.5*torch.sinc(rad/(2*np.pi))**2)
    yaw_mask = tensor([0,0,1])
    cat = not sk.bird
    if cat:
        segments = ["FK_"+s for s in ("arm","forearm","palm_f","thigh","shin","palm_b")]
        ids = [segments.index(b[:-2]) if b[:-2] in segments else 6 for b in sk.names]
        link_scale = idx([ids[i] for i in sk.parents])
        point_scale = idx([ids[i] for i in links])
        init_scale = tensor(data["meta"]["scale_init"])
        bone_scale = init_scale.clone().requires_grad_(not data['known'])
        sink = tensor(data["meta"]["sink"])
        gravity = tensor(np.eye(nb)[[sk.names.index("CTR_gravity_b"),sk.names.index("CTR_gravity_f")]])
        drop = -(sink@gravity)[...,None]*tensor([0,0,1])
    def fk(angles, position, transfer=False):
        root = angles[:,:1]
        root_mat = rot(root*yaw_mask)@rot(root*(1-yaw_mask))
        r = torch.cat((unit_rot,root_mat,rot(angles[:,1:])),1)
        joint = offset[None].expand(n,-1,-1)
        tip = local
        if cat:
            if not transfer:
                factors = torch.cat([bone_scale,bone_scale.new_ones(1)])
                joint = joint*factors[link_scale][None,:,None]
                tip = local*factors[point_scale][:,None]
            joint = joint+drop
        x = torch.cat((zero,position[:,None],joint[:,1:]),1)
        for ancestor in paths:
            parent = r.index_select(1,ancestor)
            x = x.index_select(1,ancestor)+(parent@x.unsqueeze(-1)).squeeze(-1)
            r = parent@r
        points = x.index_select(1,target+1)+(r.index_select(1,target+1)@tip[...,None]).squeeze(-1)
        return points,root_mat[:,0]

    # Transform statistical soft limits to the rig's local axes at evaluation.
    lo, hi, regular, smooth = [],[],[],[]
    basis = tensor(sk.basis)
    for b in sk.names:
        records = [v[b]["rotvec"] for v in profile.get("envelopes",{}).values() if b in v]
        lower, upper = np.min(records,0)[0] if records else [-.75]*3, np.max(records,0)[1] if records else [.75]*3
        pad = .18 if "wing" not in b else .38
        lo.append(np.minimum(lower,0)-pad)
        hi.append(np.maximum(upper,0)+pad)
        amount = [.012,.02,.018]
        if b==sk.root:
            amount = [.022,.08,.035]
        elif b.startswith(("FK_", "upper_arm_fk", "forearm_fk")):
            amount = [.004,.15,.14]
        elif "tail" in b:
            amount = [.018,.05,.025]
        elif "wing" in b:
            amount = [.02,.006,.025]
        elif "spine" in b or "gravity" in b:
            amount = [.042,.075,.055]
        regular.append(amount)
        smooth.append(.023 if "wing" in b else (.08 if b.startswith("FK_") else .18))
    reg = np.broadcast_to(regular,(n,nb,3)).copy()
    reg[:,0,:2] *= .12+.88*data["upright"][:,None]
    reg[:,0,2] = .08 if data["known"] else .038
    if sk.bird:
        if data['meta'].get('distant_glide'):
            reg[:,0,:2] += .24
        for i,b in enumerate(sk.names):
            if "wing" in b:
                reg[:,i] = [.35,.015 if "wing_a" in b else .095,.48]
            elif "spine" in b:
                reg[:,i] = [.18,.3,.32]
    if not sk.bird:
        # Side views have almost no depth information. Penalize out-of-plane
        # bends that would explain pixel noise by spreading the limbs.
        sagittal = (np.cos(init[:,0,2])**4)*data["upright"]
        reg[:,:,1:] += .36*sagittal[:,None,None]
        for name in ('CTR_neck_a','CTR_neck_b','CTR_head'):
            j=sk.names.index(name)
            reg[:,j,0]+=.32*np.abs(init[:,j,2])
        if data['crop'] is not None and data['crop'].any():
            cropped=data['crop']
            reg[cropped,0,:2]+=.65
            for b in ('CTR_gravity_b','CTR_gravity_f'):
                reg[cropped,sk.names.index(b)]+=.72
            neck_idx,hip_idx=labels.index("neck_base"),labels.index("tail_base")
            span=_norm(np.asarray(rest[neck_idx])-np.asarray(rest[hip_idx]))/sk.unit
            crop_gain=tensor(cropped)
    reg = tensor(reg)
    smooth = tensor(smooth)[None,:,None]
    lo,hi = tensor(np.array(lo)),tensor(np.array(hi))
    project,uv,w = map(tensor,[data["projection"],data["uv"],data["weight"]])
    contact = tensor(np.minimum(data["contact"][:-1],data["contact"][1:]))
    feet = idx(data["feet"])
    start = tensor(init)
    seed = tensor(data["pos"])
    theta = start.clone().requires_grad_(True)
    shift = torch.zeros_like(seed,requires_grad=True)
    optimizer = torch.optim.Adam([theta,shift]+([bone_scale] if cat and not data['known'] else []),lr=.045)
    limits = np.zeros((nb,2,3))
    limits[:,0],limits[:,1] = -1.42,1.42
    limits[0,0],limits[0,1] = [-1.15,-3.5,-100],[1.15,3.5,100]
    for j,b in enumerate(sk.names):
        # Signed flexion relative to rest in the animal's sagittal plane.
        if b.startswith("FK_"):
            limits[j,:,1:] = [[-.32,-.28],[.32,.28]]
            if b.startswith("FK_shin"):
                limits[j,:,0] = [-1.08,1.25]
            if b.startswith("FK_forearm"):
                limits[j,:,0] = [-1.55,.79]
            if b.startswith("FK_palm_b"):
                limits[j,:,0] = [-1.28,1.03]
        if "tail" in b:
            limits[j] *= .48
        if "wing" in b:
            limits[j,:,0] = [-.18,.18]
            limits[j,:,2] = [-.20,.20]
            if "wing_a" not in b:
                limits[j,:,1] = [-.38,.38]
    lower,upper = tensor(limits[:,0]),tensor(limits[:,1])
    rate = min(2.,max(.5,data["fps"]/30))
    if sk.bird:
        head = labels.index("bill")
        on_ground = tensor(data["ground"])[1:]
        if not data["known"]:
            # Preserve supported side direction in the fitted pose, not just
            # the initial root. The head may still turn independently.
            posterior = labels.index("tail_tip")
            pelvis = labels.index("lower_spine")
            shoulder = labels.index("upper_spine")
            facing = torch.cos(start[:,0,2])
            strength = facing.abs().clamp(0.,.65)
            direction = facing.sign()
            reg[:,0,2] += strength*.55
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = .002+.043*(.5+.5*np.cos(np.pi*step/steps))
        pos = seed+.45*shift
        points,_ = fk(theta,pos)
        diff = points@project.T-uv
        err = ((diff**2).sum(2)+.12**2).sqrt()-.12
        loss = (err*w).sum()*.24 + ((theta-start)**2*reg).sum() + .018*(shift**2).sum()
        if cat:
            loss += .18*n*(bone_scale-init_scale).square().sum()
            if data['crop'] is not None and data['crop'].any():
                trunk=points[:,neck_idx]-points[:,hip_idx]
                loss += 2.*(crop_gain*(trunk.norm(dim=1)-span).square()).sum()
        elif not data["known"]:
            side_gap = ((points[:,posterior]-points[:,head])@project[0])*direction
            loss += 2.8*(strength*torch.relu(.72*strength-side_gap).square()).sum()
            # Tail feathers can swing through the silhouette independently.
            # Anchor the actual shoulder/pelvis baseline as well as bill-to-rump.
            trunk_gap = ((points[:,pelvis]-points[:,shoulder])@project[0])*direction
            bill_gap = ((points[:,pelvis]-points[:,head])@project[0])*direction
            loss += 6.*(strength*torch.relu(.32*strength-trunk_gap).square()).sum()
            loss += 4.*(strength*torch.relu(.62*strength-bill_gap).square()).sum()
        local_angle = (theta[...,None,:]@basis).squeeze(-2)
        violation = torch.relu(local_angle-hi)+torch.relu(lo-local_angle)
        loss += .039*violation[:,1:].square().sum()
        if n>1:
            speed = points[1:]-points[:-1]
            loss += 2.4*(speed.index_select(1,feet).square().sum(2)*contact).sum()
            loss += ((theta[1:]-theta[:-1]).square()*smooth).sum()*.13*rate
            if sk.bird:
                loss += .38*(on_ground*speed[:,head].square().sum(1)).sum()
        if n>2:
            accel = theta[2:]-2*theta[1:-1]+theta[:-2]
            loss += rate**2*((accel.square()*smooth).sum()+.72*(speed[1:]-speed[:-1]).square().sum()/len(labels))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            theta.clamp_(lower,upper)
            if cat:
                bone_scale.clamp_(.6,1.8)
    with torch.no_grad():
        pos = seed+.45*shift
        points,root = fk(theta,pos)
        if cat:
            data["meta"]["bone_scale"]=bone_scale.cpu().tolist()
            data["transfer"]=fk(theta,pos,True)[0].cpu().numpy()
        return [v.cpu().numpy() for v in (theta,pos,points,root)]


def _encode(sk,data,angles,pos,points,rot):
    # Controls not inheriting through a plain FK path retain their native
    # constraints. The action slider owns the folded pose.
    n = len(pos)
    unit = sk.unit
    pivot = sk.head(sk.root)
    shift = pos*unit-pivot-(rot@(sk.origin-pivot))
    if not data["known"]:
        planted = data["contact"]>.22
        z = points[:,data["feet"],2]*unit
        floor = np.median(z[planted]) if planted.any() else np.percentile(z,7)
        shift[:,2] += .024*unit-floor
    location = {sk.root:shift@sk.basis[0]}
    if sk.bird:
        if __package__:
            from .avian182 import animate
        else:
            from avian182 import animate
        animate(sk,data,angles,pos,points,rot,location)
    if not sk.bird:
        if __package__:
            from .ground182 import apply, down
        else:
            from ground182 import apply, down
        if data.get('prone') is None:
            apply(sk,data,rot,pos,location)
        else:
            down(sk,data,angles,rot,location)
    angles[:,0] = Rotation.from_matrix(rot).as_rotvec()
    local = np.einsum("tbi,bij->tbj",angles,sk.basis)
    quats = Rotation.from_rotvec(local.reshape(-1,3)).as_quat().reshape(n,-1,4)[:,:,[3,0,1,2]]
    sign = np.where((quats[:-1]*quats[1:]).sum(2)<0,-1.,1.)
    quats[1:] *= sign.cumprod(0)[:,:,None]
    result = []
    for i in range(n):
        params = {}
        if sk.bird:
            params = dict(wing_fold_L=float(data["fold"][i,0]),wing_fold_R=float(data["fold"][i,1]),
                          tail_fan=float(data["fan"][i]))
        result.append(dict(rotation=dict(zip(sk.names,quats[i].tolist())),
                           location={b:v[i].tolist() for b,v in location.items()},
                           params=params,ik_fk=float(data["flight"][i]) if sk.bird else 0,cut=i==0))
        if not sk.bird:
            result[-1]["rotation"].update({k:v[i].tolist() for k,v in data["sole"].items()})
            if data.get('prone') is not None:
                result[-1]['prone184'] = True
            result[-1]["stance"]=data["support"][i].tolist()
    return result


def solve(obs,profile):
    """Solve one tracked individual. Cuts are local, one-based shot starts."""
    import torch
    if obs["species"] not in ("AVIAN","QUADRUPED") or obs["species"]!=profile["species"]:
        raise ValueError("Mismatched species profile")
    n = len(obs["boxes"])
    if not n or len(obs["points"])!=n or not float(obs["fps"])>0:
        raise ValueError("Invalid animal track length or frame rate")
    sk = _Skeleton(profile)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cuts = sorted({0,n}|{int(c)-1 for c in obs.get("cuts",[]) if 1<=int(c)<=n})
    import copy
    valid = np.asarray(obs.get("valid",np.ones(n)),bool)
    if valid.shape!=(n,):
        raise ValueError("Expected one visibility flag per frame")
    confidence = np.asarray(obs["points"])[:,:,2]
    valid = valid & np.any(np.isfinite(confidence)&(confidence>.045),axis=1)
    frames = []
    report = []
    missing = []
    for first,last in zip(cuts,cuts[1:]):
        seen = np.flatnonzero(valid[first:last])+first
        if ([first+1,last] in obs.get('recovery_shots',[]) and len(seen)>=8
                and not sk.bird and 'ortho_scale' not in obs):
            # When an occluded animal is seen side-on, a smaller nested head
            # can borrow the other animal's torso. Require sustained evidence
            # of a pivot before accepting an isolated reversal.
            pts=np.asarray(obs['points'])[seen]
            nose,base=(pts[:,obs['names'].index(k)] for k in ('nose','tail_base'))
            span=nose[:,0]-base[:,0]
            widths=np.diff(np.asarray(obs['boxes'])[seen,::2],axis=1).ravel()
            long=np.percentile(widths,75)
            clear=(np.minimum(nose[:,2],base[:,2])>.35)&(np.abs(span)>.56*long)
            if clear.sum()>=max(6,.32*len(seen)):
                sign=np.sign(np.median(span[clear]))
                if (sign*span[clear]>0).mean()>.83:
                    # A brief apparent collapse of the spine between two side
                    # views may reflect a partial detection during overlap.
                    short=(sign*span<.48*np.median(abs(span[clear])))
                    enclosed=(seen>seen[clear][0]) & (seen<seen[clear][-1])
                    flip=(sign*span<-.11*long)|(widths<.54*long)|(short & enclosed)
                    for run in np.split(np.flatnonzero(flip),np.flatnonzero(np.diff(np.flatnonzero(flip))>1)+1):
                        if len(run) and np.sum(clear[run])<.2*obs['fps']:
                            valid[seen[run]]=False
                    # Reject isolated partial detections between gaps.
                    remaining=np.flatnonzero(valid[seen])
                    for l,j,r in zip(remaining,remaining[1:],remaining[2:]):
                        if seen[j]-seen[l]>=4 and seen[r]-seen[j]>=4 and not clear[j]:
                            valid[seen[j]]=False
                    seen=np.flatnonzero(valid[first:last])+first
        if not sk.bird and "ortho_scale" not in obs and len(seen)>2:
            # A lone, truncated detection after an occlusion cannot prove
            # a turn. Extend the last reliable pose through this shot tail.
            i,j=seen[-2:]
            left,_,right,_=obs["boxes"][j]
            width=obs["size"][0]
            if (j-i>.24*obs["fps"] and (left<.015*width or right>.985*width)
                    and right-left<.65*(obs["boxes"][i][2]-obs["boxes"][i][0])):
                valid[j]=False
                seen=seen[:-1]
                # The last partial boxes can already be collapsing as the
                # subject exits. Stop before that collapse contaminates yaw.
                while len(seen)>3:
                    i,j=seen[-2:]
                    left,_,right,_=obs["boxes"][j]
                    if (left>=.015*width and right<=.985*width) or right-left>=.81*(obs["boxes"][i][2]-obs["boxes"][i][0]):
                        break
                    valid[j]=False
                    seen=seen[:-1]
        gaps = np.flatnonzero(np.diff(np.r_[False,~valid[first:last],False]))
        missing.extend([[int(i+first+1),int(j+first)] for i,j in gaps.reshape(-1,2)])
        if not len(seen):
            for i in range(first,last):
                frames.append(dict(rotation={b:[1.,0.,0.,0.] for b in sk.names},
                    location={sk.root:[0.,0.,0.]},cut=i==first,observed=False,
                    params=dict(wing_fold_L=1.,wing_fold_R=1.,tail_fan=0.) if sk.bird else {},
                    ik_fk=0 if sk.bird else 1))
            report.append(dict(first=first+1,last=last,observed_frames=0,proxy_reprojection_px=None,
                               contacts=0,relaxed_frames=0,ik_frames=0))
            continue
        a,b = int(seen[0]),int(seen[-1]+1)
        fit_obs=obs
        if [first+1,last] in obs.get('recovery_shots',[]):
            # Rejected points and stale boxes must not affect the initial
            # torso, proportions, IK contacts, or the depth prior in gaps.
            boxes=np.asarray(obs['boxes'],float).copy()
            for col in boxes.T:
                col[a:b]=np.interp(np.arange(a,b),seen,col[seen])
            contours=list(obs.get('contours',[]))
            if contours:
                for j in np.flatnonzero(~valid[a:b])+a:
                    contours[j]=[]
            fit_obs=dict(obs,valid=valid,boxes=boxes)
            if contours:fit_obs['contours']=contours
        data = _prepare(fit_obs,sk,a,b)
        data["weight"][~valid[a:b]] = 0
        data["contact"][~valid[a:b]] = 0
        angles,pos,points,root = _fit(sk,profile,data,device,72)
        error = _norm(points@data["projection"].T-data["uv"])*data["body_px"][:,None]
        weight = data["weight"]
        if not np.isfinite(points).all():
            raise ArithmeticError("Non-finite articulated pose")
        report.append(dict(first=first+1,last=last,observed_frames=int(len(seen)),
                           proxy_reprojection_px=float(np.average(error,weights=weight)) if weight.sum()>0 else None,
                           contacts=int((data["contact"]>.25).sum()),
                           relaxed_frames=int((data["upright"]<.5).sum()),
                           ik_frames=int(data["ground"].sum()) if sk.bird else 0))
        solved = _encode(sk,data,angles,pos,points,root)
        if sk.bird:
            report[-1].update(data["meta"],ik_frames=int((data["flight"]==0).sum()))
        if not sk.bird:
            data['meta'].pop('sink')
            data['meta'].pop('scale_init')
            report[-1].update(data['meta'],ik_frames=b-a)
        # Interpolate invisible interiors in local rotation space. Never
        # use zeroed detections as IK switches, depth or takeoff cues.
        for left,right in zip(seen,seen[1:]):
            if right-left<2:continue
            x,y=solved[left-a],solved[right-a]
            for j in range(left+1,right):
                q=(1-np.cos(np.pi*(j-left)/(right-left)))*.5
                row=solved[j-a]
                for k in ('location','params'):
                    for name,value in x[k].items():
                        row[k][name]=((1-q)*np.asarray(value)+q*np.asarray(y[k][name])).tolist()
                for name,value in x['rotation'].items():
                    v,w=np.asarray(value),np.asarray(y['rotation'][name])
                    mix=(1-q)*v+q*w*(1 if v@w>=0 else -1)
                    row['rotation'][name]=(mix/_norm(mix)).tolist()
                row['ik_fk']=((1-q)*x['ik_fk']+q*y['ik_fk'] if sk.bird
                              else (x if q<.5 else y)['ik_fk'])
        for i in range(first,last):
            frame = copy.deepcopy(solved[max(0,min(b-a-1,i-a))])
            frame.update(observed=bool(valid[i]),cut=i==first)
            frames.append(frame)
    motion=dict(species=obs["species"],fps=float(obs["fps"]),frames=frames,
                diagnostics=dict(device=device,reference_length_m=float(sk.unit),missing_ranges=missing,shots=report))
    return motion
