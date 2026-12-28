"""Condition extreme shoulder-weight seams on new, private library instances."""
import numpy as np

from .weights187 import referenced_groups


def soften(mesh, rig, slots):
    # Never touch existing scene actors, masks, locked groups or shared data.
    data = mesh.data
    if (data.users != 1 or not data.is_editable or not data.edges or data.shape_keys or
            any(g.lock_weight for g in mesh.vertex_groups) or referenced_groups(mesh)):
        return 0
    names = [slots[k] for k in ('upper_arm_l','upper_arm_r','chest','hips')]
    if not all(name in mesh.vertex_groups for name in names):
        return 0
    arms = [mesh.vertex_groups[n].index for n in names[:2]]
    trunk = {mesh.vertex_groups[n].index for n in names[2:] + [slots.get('spine')] if n and n in mesh.vertex_groups}
    deform = {g.index for g in mesh.vertex_groups if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
    span = (rig.data.bones[names[0]].head_local-rig.data.bones[names[1]].head_local).length
    xyz = np.empty((len(data.vertices),3),np.float32)
    data.vertices.foreach_get('co',xyz.ravel())
    xyz = xyz @ np.array((rig.matrix_world.inverted_safe() @ mesh.matrix_world).to_3x3()).T
    edges = np.empty((len(data.edges),2),np.int32)
    data.edges.foreach_get('vertices', edges.ravel())
    left,right = edges.T
    length = np.linalg.norm(xyz[left]-xyz[right],axis=1)
    edges = edges[(length > span*1.e-6) & (length < span*.12)]
    if not len(edges):
        return 0
    i,j = edges.T
    weights = np.zeros((len(xyz),3))
    for v in data.vertices:
        for g in v.groups:
            if g.group in arms:
                weights[v.index,arms.index(g.group)] = g.weight
            elif g.group in trunk:
                weights[v.index,2] += g.weight
    changed = 0
    for col,arm in enumerate(arms):
        w = weights[:,col].copy()
        t = weights[:,2]
        # Require a real blend. A rigid, hard-edged mechanical joint is intentional.
        seam = ((abs(w[i]-w[j]) > .48) & (abs(t[i]-t[j]) > .30)
                & (np.maximum(w[i],w[j]) < .999))
        if not seam.any():
            continue
        active = np.zeros(len(w),bool)
        active[edges[seam]] = True
        for _ in range(2):
            active[edges[active[i] | active[j]]] = True
        # Diffuse along short connected edges, never between disconnected shells.
        for _ in range(5):
            diff = (w[i]-w[j])*.28
            delta = np.bincount(j,diff,len(w))-np.bincount(i,diff,len(w))
            degree = np.bincount(np.r_[i,j],minlength=len(w))
            w[active] += delta[active] / np.maximum(1.,degree[active]*.48)
        for k in np.flatnonzero(active & (abs(w-weights[:,col])>.001)):
            v = data.vertices[int(k)]
            row = {g.group:g.weight for g in v.groups if g.group in deform and g.weight>0}
            if len(row)>4 or abs(sum(row.values())-1)>.005 or not row.keys() & trunk:
                continue
            spare = sum(row[g] for g in trunk if g in row)
            total = spare + row.get(arm,0.)
            val = min(float(w[k]),total)
            for g in trunk & row.keys():
                row[g] *= (total-val)/spare
            row[arm] = val
            if len(row)>4:
                drop = min((g for g in row if g in trunk),key=row.get)
                if row[drop]>.08 or len(row.keys() & trunk)<2:
                    continue
                gain = max((row.keys() & trunk)-{drop},key=row.get)
                row[gain] += row[drop]
                row[drop] = 0.
            for g,x in row.items():
                if g in trunk or g==arm:
                    if x>1.e-7:
                        mesh.vertex_groups[g].add([int(k)],x,'REPLACE')
                    else:
                        mesh.vertex_groups[g].remove([int(k)])
            changed += 1
    if changed:
        data.update()
    return changed
