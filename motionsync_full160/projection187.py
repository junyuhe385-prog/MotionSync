"""Back-project in the animated shot camera. Explicit camera motion replaces image stabilization."""
import math
from mathutils import Vector,Quaternion
import numpy as np


def project(sc,ob,result,times):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Matrix
    raw=result.get('raw',result['poses'])
    w,h=result['width'],result['height']
    pos=[];axes=[];parent=[]
    cuts=[];prev=None
    for i,f in enumerate(times):
        sc.frame_set(math.floor(f),subframe=f-math.floor(f))
        cam=sc.camera
        if not cam or cam.data.type!='PERSP':raise ValueError('透视模式需要活动透视相机')
        C=cam.matrix_world.normalized()
        if not i:
            world=ob.matrix_world.copy()
            rotation=world.to_quaternion()
            offset=world.to_3x3()@(sum((Vector(v) for v in ob.bound_box),Vector())/8) if ob.type=='MESH' else Vector()
            pivot=world.translation+offset
            z0=-(C.inverted()@pivot).z
            if z0<cam.data.clip_start:raise ValueError('起始帧物体必须位于相机前方')
            ref=world_to_camera_view(sc,cam,pivot)
            bias=Vector((ref.x-raw[0][0]/w,ref.y-1+raw[0][1]/h))
        if prev!=cam:cuts.append(i)
        prev=cam
        view=cam.data.view_frame(scene=sc)
        xs=[v.x/abs(v.z) for v in view];ys=[v.y/abs(v.z) for v in view]
        row=raw[i]
        # Fade a small box-picking offset. Keep deliberate large pivots.
        b=bias*max(0.,1-i/8) if bias.length<.05 else bias
        u,v=row[0]/w+b.x,1-row[1]/h+b.y
        ray=C.to_3x3()@Vector((min(xs)+u*(max(xs)-min(xs)),min(ys)+v*(max(ys)-min(ys)),-1))
        if not i:width=max(xs)-min(xs)
        depth=z0*width/(max(xs)-min(xs))/max(row[2],.025)
        if sc.rigid180_ground:
            depth=(pivot.z-C.translation.z)/ray.z if abs(ray.z)>1.e-5 else -1
            if depth<=0 or depth>z0*30:raise ValueError('射线无法可靠命中起始高度，请关闭水平地面')
        pos.append(C.translation+ray*depth)
        axes.append(C.to_quaternion())
        parent.append((ob.parent.matrix_world@ob.matrix_parent_inverse).inverted_safe() if ob.parent else Matrix.Identity(4))
    out=[];rot=[];last=None
    for l,r in zip(cuts,cuts[1:]+[len(pos)]):
        span=max(4,round(sc.render.fps/sc.render.fps_base*.6))
        turns=[]
        for i in range(l,r):
            lo=max(l,i-span);hi=min(r,i+span+1)
            vel=pos[hi-1]-pos[lo]
            if hi-lo>=5:
                x=np.arange(lo,hi);delta=x-x.mean()
                vel=Vector((delta@np.array(pos[lo:hi]))*len(x)/float(delta@delta))
            turns.append(math.atan2(vel.y,vel.x) if vel.length>.003*z0 else (turns[-1] if turns else 0.))
        if sc.rigid180_ground and len(turns)>8:
            un=np.unwrap(turns)
            turns=np.convolve(np.pad(un,4,mode='edge'),np.ones(9)/9,'valid')
        for i in range(l,r):
            x,y,s,roll,*tilt=raw[i]
            if sc.rigid180_ground and sc.rigid180_follow:
                q=Quaternion((0,0,1),float(turns[i-l]-turns[0]))@rotation
            else:
                pitch,yaw=tilt or (0.,0.)
                local=Quaternion((0,0,1),-roll)@Quaternion((1,0,0),pitch)@Quaternion((0,1,0),yaw)
                q=axes[i]@local@axes[i].inverted()@rotation
            q=parent[i].to_quaternion()@q
            if last is not None:
                if q.dot(last)<0:q.negate()
                angle=last.rotation_difference(q).angle
                if angle>.56:q=last.slerp(q,.56/angle)
            last=q
            out.append(parent[i]@(pos[i]-((parent[i].to_quaternion().inverted()@q@rotation.inverted())@offset)));rot.append(q)
    return out,rot,[round(times[i]) for i in cuts[1:]]
