"""Source frame 1 is time zero. Only change data newly appended by this operation."""
import math
import numpy as np

def mapped(frame, ratio):
    return 1+(frame-1)*ratio

def switch_frame(frame,ratio):
    return math.ceil(mapped(frame,ratio)-1.e-6)

def timeline(obs,cams,ratio,old):
    if not math.isfinite(ratio) or not .05<=ratio<=20:raise ValueError('异常帧率')
    if abs(ratio-1)<1.e-7:return cams
    cuts={f for f,_ in cams}
    for obj in obs.values():
        if obj.type=='ARMATURE':cuts.update(obj.get('cuts180',[]))
    used=set()
    for o in obs.values():
        for block in (o,o.data):
            if block is None or not block.animation_data:continue
            ad=block.animation_data
            if ad.nla_tracks:raise ValueError('源素材含 NLA，请先烘焙再跨帧率导入')
            action=ad.action
            if not action or action in used:continue
            if action.as_pointer() in old:raise ValueError('不能重定时用户原动作')
            used.add(action)
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        for fc in bag.fcurves:
                            points=fc.keyframe_points
                            if not len(points):continue
                            coords=np.empty((len(points),2),dtype=np.float32)
                            for attr in ('handle_left','handle_right','co'):
                                points.foreach_get(attr,coords.ravel())
                                if attr=='co':
                                    for idx in np.flatnonzero(np.isin(coords[1:,0],list(cuts))):
                                        points[int(idx)].interpolation='CONSTANT'
                                coords[:,0]=mapped(coords[:,0],ratio)
                                points.foreach_set(attr,coords.ravel())
                            fc.update()
    out=[]
    for first,cam in cams:
        f=switch_frame(first,ratio)
        if out and out[-1][0]>=f:raise ValueError('目标帧率过低，存在重叠切点')
        cam['first']=f
        if 'last' in cam:cam['last']=switch_frame(int(cam['last'])+1,ratio)-1
        out.append((f,cam))
    return out

def frames(a,b,ratio):
    count=round((b-a)*ratio)+1
    if count<2:raise ValueError('目标帧段过短')
    return [min(float(b),a+j/ratio) for j in range(count)]
