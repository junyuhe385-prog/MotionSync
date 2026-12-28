"""Fit a neutral, upright character. Coordinates here are fractions of height."""
import math
from itertools import product

import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def xyz(data):
    a = np.empty((len(data.vertices), 3), np.float32)
    data.vertices.foreach_get('co', a.ravel())
    return a


def section(p):
    # Midrange resists differences in tessellation on the two sides of a limb.
    return np.percentile(p, (4, 96), axis=0).mean(axis=0)


def fit(meshes, height, positions, pose, resample=False):
    p = np.concatenate([xyz(m.data) for m in meshes])/height
    if resample:
        # Low-poly cylinders may only have rings at the elbow and wrist.
        # Recover the missing intermediate sections from actual edge spans.
        extra = []
        for mesh in meshes:
            coords = xyz(mesh.data)/height
            idx = np.empty((len(mesh.data.edges),2), np.int32)
            mesh.data.edges.foreach_get('vertices', idx.ravel())
            ends = coords[idx]
            ends = ends[np.abs(ends[:,1,0]-ends[:,0,0]) > .022]
            for t in np.linspace(0.,1.,17)[1:-1]:
                extra.append(ends[:,0]*(1-t)+ends[:,1]*t)
        p = np.concatenate([p,*extra])
    p[:, 0] = abs(p[:, 0])
    x, _, z = p.T
    span = x.max()
    if not np.isfinite(p).all() or np.ptp(p[:,1]) > 1.5:
        raise ValueError('请检查无效坐标或异常模型深度')
    arm = p[(z > .38) & (z < .92)]
    shoulder = min(.098, span*.27)
    if span < .24 or span > .68:
        raise ValueError('请检查正面朝向与臂展，使用双臂展开的 A 或 T 形站姿')

    # Equal-width lateral slices keep dense fingers from biasing the slope.
    samples = []
    for a in np.linspace(max(.14, span*.36), span*.96, 22):
        band = arm[abs(arm[:, 0]-a) < max(.012, span*.035)]
        if len(band) >= 4:
            lo, hi = np.percentile(band, (4,96), axis=0)
            # Winsorize isolated detail vertices. Balance the centroid with the
            # contour midpoint when one side has denser tessellation.
            centroid = np.clip(band, lo, hi).mean(axis=0)
            samples.append(.5*centroid+.25*(lo+hi))
    if len(samples) < 5:
        if not resample:
            return fit(meshes, height, positions, pose, True)
        raise ValueError('无法识别手臂轮廓，请检查朝向，保持双臂与身体分离')
    slices = np.unique(samples, axis=0)
    middle = slices[slices[:, 0] < .8*span]
    if len(middle) < 3 or np.ptp(middle[:,0]) < .025:
        if not resample:
            return fit(meshes, height, positions, pose, True)
        raise ValueError('上臂轮廓不完整，请检查模型朝向')
    slope, intercept = np.polyfit(middle[:, 0], middle[:, 2], 1)
    measured = 'A' if slope < -.24 else 'T'
    mode = measured if pose == 'AUTO' else pose
    if mode == 'T':
        slope, intercept = 0., np.median(middle[:, 2])
    elif measured == 'T':
        slope, intercept = -.65, np.median(middle[:, 2]+.65*middle[:, 0])
    origin = np.clip(intercept+slope*shoulder, .69, .87)
    shoulder_y = np.median(middle[:4, 1])

    # Estimate where separate legs join. Ignore floor props and foot geometry.
    joined = z[(x < .003) & (z > .36) & (z < .58)]
    crotch = float(np.clip(np.min(joined) if len(joined) else .47, .41, .54))
    hip_z = min(.565, crotch+.055)
    legs = {}
    for slot, h in [('thigh', hip_z), ('shin', hip_z*.54), ('foot', .06)]:
        band = p[(abs(z-h)<.022) & (x<.18)]
        if len(band) < 6:
            continue
        cx, cy, _ = section(band)
        legs[slot] = (np.clip(cx, .032, .14), cy, h)
    pelvis_y = legs.get('thigh', (0., 0., 0.))[1]
    for k in ('hips', 'spine'):
        positions[k].y = height*pelvis_y
    positions['chest'].y = height*shoulder_y
    positions['neck'].y = height*shoulder_y
    positions['head'].y = height*(shoulder_y-.02)
    tips = {}
    for side, sign in [('l', 1), ('r', -1)]:
        for slot, (cx, cy, h) in legs.items():
            positions[slot+'_'+side] = Vector((sign*cx, cy, h))*height
        for slot, frac in [('upper_arm', 0.), ('forearm', .425), ('hand', .735), ('tip', .96)]:
            a = shoulder+(span-shoulder)*frac
            cy = np.interp(a, slices[:, 0], slices[:, 1]) if frac else shoulder_y
            h = np.interp(a, slices[:, 0], slices[:, 2]) if frac else origin
            if mode == 'T':
                h = origin
            elif measured == 'T':
                h = origin+slope*(a-shoulder)
            joint = Vector((sign*a, cy, h))*height
            if slot == 'tip':
                tips[side] = joint
            else:
                positions[slot+'_'+side] = joint
    return tips, mode, math.degrees(math.atan(float(slope))), crotch


def smoothstep(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def corners(p):
    base = np.floor(p).astype(np.int32)
    offset = p-base
    for step in product((0,1), repeat=3):
        coeff = np.where(step,offset,1.-offset).prod(axis=1)
        yield tuple((base+step).T), coeff[:,None]


def heat_field(points, values, step):
    """Splat and smooth on a regular grid; the original topology stays intact."""
    origin = points.min(axis=0)-step*4.
    loc = (points-origin)/step
    dims = tuple(np.ceil(loc.max(axis=0)).astype(int)+5)
    field = np.zeros((*dims, values.shape[1]),np.float32)
    for ix, coeff in corners(loc):
        np.add.at(field,ix,values*coeff)
    for axis in range(3):
        for _ in range(3):
            a = field.swapaxes(0,axis)
            a[1:-1] = .25*(a[:-2]+a[2:])+.5*a[1:-1]
    return field, origin


def transfer(proxy, meshes, rig, mapping, height, crotch):
    """Continuous trilinear heat interpolation with a pelvis transition."""
    points = proxy.data.vertices
    names = [g.name for g in proxy.vertex_groups]
    values = np.zeros((len(points), len(names)), np.float32)
    tree = KDTree(len(points))
    count = 0
    for p in points:
        for g in p.groups:
            values[p.index, g.group] = g.weight
        total = values[p.index].sum()
        if total > 0:
            values[p.index] /= total
            tree.insert(p.co, p.index)
            count += 1
    if count < 4:
        raise ValueError('热力网格未绑定')
    tree.balance()
    step = .016
    field, origin = heat_field(xyz(proxy.data)/height, values, step)
    legs = [[names.index(mapping[k+'_'+s]) for k in ('thigh','shin','foot')] for s in 'lr']
    for mesh in meshes:
        mesh.parent = rig
        mod = mesh.modifiers.new('ARP','ARMATURE')
        mod.object = rig
        groups = [mesh.vertex_groups.new(name=n) for n in names]
        coords = xyz(mesh.data)/height

        for start in range(0, len(coords), 2048):
            chunk = coords[start:start+2048]
            w = np.zeros((len(chunk),len(names)),np.float32)
            loc = (chunk-origin)/step
            valid = ((loc>=0)&(loc<np.array(field.shape[:3])-1)).all(axis=1)
            for ix, coeff in corners(loc[valid]):
                w[valid] += field[ix]*coeff
            for i in np.flatnonzero(w.sum(axis=1) < .0001):
                _, source, dist = tree.find(chunk[i]*height)
                if dist > height*.15:
                    raise ValueError('孤立组件距离过大')
                w[i] = values[source]
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1.e-12)
            x, _, z = chunk.T
            # Keep each inner leg on its own side even if the remesher bridges
            # a gap. Release the constraint gradually above the crotch.
            release = smoothstep((z-crotch+.025)/.12)
            width = .001 + .050*smoothstep((z-crotch+.110)/.135)
            left = smoothstep(.5+.5*x/width)
            pair = w[:,legs[0]] + w[:,legs[1]]
            for own, fraction in zip(legs, (left, 1.-left)):
                w[:,own] = (release[:,None]*w[:,own]
                            + ((1.-release)*fraction)[:,None]*pair)
            # Subtract the fifth influence continuously at the four-bone
            # boundary. Hard top-k truncation creates jumps when ranks swap.
            # Preserve blended weights around a rare five-way tie.
            floor = np.partition(w, -5, axis=1)[:, -5:-4]
            compact = np.maximum(0., w-floor)
            mix = smoothstep(compact.sum(axis=1, keepdims=True)/.12)
            w = compact*mix+w*(1.-mix)
            w[w < 1.e-6] = 0.
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1.e-12)
            for i,j in zip(*np.nonzero(w)):
                groups[j].add([start+int(i)], float(w[i,j]), 'REPLACE')
