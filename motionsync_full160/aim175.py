"""Bounded edits for MotionSync grip-space weapon handles and ARP FK chains."""
import bpy
import math
import time
from mathutils import Quaternion, Vector
from .local180 import chain
from .tools175 import selected, LABEL

def endpoints(node):
    tip=node['tip175']
    m=tip.matrix_world
    z=Vector((0,0,1))
    return m@(z*node['low175']),m@(z*node['high175'])

def along(point,a,b):
    axis=b-a
    return max(0.,min(1.,(point-a).dot(axis)/max(axis.length_squared,1.e-12)))

def active(node,t):
    return node and node['range175'][0]<=t<=node['range175'][1] and not node['blade175'].hide_viewport

def shot(node,f):
    a,b=node['range175']
    for i in node['cuts175']:
        if i<=f:a=max(a,i)
        else:b=min(b,i-1)
    return a,b

def other(node,c):
    partners=[o for o in node.users_collection[0].objects if o!=node and 'blade175' in o and active(o,c.scene.frame_current)]
    return partners[0] if len(partners)==1 else None

def make(c,contact):
    node=selected(c)
    f=c.scene.frame_current
    if not active(node,f):raise ValueError('选中当前帧可见的兵器或角色')
    if c.mode=='POSE':bpy.ops.object.mode_set(mode='OBJECT')
    if c.mode!='OBJECT':raise ValueError('需使用物体模式')
    peer=other(node,c) if contact else None
    if contact and not peer:raise ValueError('交锋需同批次两件可见兵器')
    a,b=endpoints(node)
    u=1.
    point=b
    if peer:
        d,e=endpoints(peer)
        # Closest points on both visible segments, biased toward the blade.
        v=.75
        for _ in range(12):
            u=max(.3,along(d.lerp(e,v),a,b))
            v=max(.3,along(a.lerp(b,u),d,e))
        point=a.lerp(b,u).lerp(d.lerp(e,v),.5)
        # A contact can slide along the blade. Choose the point at the
        # target radius before rotating so a long reach doesn't detach the hilt.
        def radius(obj,base,end,param):
            pivot=capture(obj,obj['ms175_owner'],param)[1]
            axis=end-base
            t=along(pivot,base,end)
            return min(1.,max(t+.08,t+(point-pivot).length/max(axis.length,1.e-7)))
        # Constrain the shared suggestion to the reach of both blades.
        # Do not translate a hilt merely to achieve a mathematically exact contact.
        for tool,base,end,param in ((node,a,b,u),(peer,d,e,v)):
            pivot=capture(tool,tool['ms175_owner'],param)[1]
            reach=(end-pivot).length
            if (point-pivot).length>reach:
                point=pivot+(point-pivot).normalized()*reach
        u=radius(node,a,b,u)
        v=radius(peer,d,e,v)
    obj=bpy.data.objects.new('MS175 · '+('交锋' if peer else '尖端')+' · '+str(f),None)
    node.users_collection[0].objects.link(obj)
    obj.empty_display_type='SPHERE'
    obj.empty_display_size=node['height175']*.042
    obj.location=point
    obj.show_in_front=True
    obj['aim175']=node
    obj['frame175']=f
    obj['u175']=u
    if peer:
        obj['peer175']=peer
        obj['v175']=v
    for o in c.selected_objects:o.select_set(False)
    obj.select_set(True)
    c.view_layer.objects.active=obj
    c.view_layer.update()
    return obj

def limited(q,max_angle):
    if q.w<0:q.negate()
    if q.angle>max_angle:return Quaternion(q.axis,max_angle)
    return q

def capture(node,rig,u):
    a,b=endpoints(node)
    M=rig.matrix_world
    wrists={}
    for s in 'lr':
        p=chain(rig,'H'+s)
        wrist=M@p[2].head
        t=along(wrist,a,b)
        anchor=a.lerp(b,t)
        wrists[s]=(p,wrist,anchor,(anchor-wrist).length)
    dominant=min('lr',key=lambda s:(wrists[s][1]-node.matrix_world.translation).length)
    if node['kind175']=='SPEAR':dominant=min('lr',key=lambda s:wrists[s][3]+.18*(wrists[s][1]-node.matrix_world.translation).length)
    pivot=wrists[dominant][2] if node['kind175']=='SPEAR' else node.matrix_world.translation.copy()
    return a.lerp(b,u),pivot,wrists,dominant

def fk(rig,p,goal,rotation,secondary=False):
    # Analytic two-link solve, evaluated without changing the pose during sampling.
    a,b,e=p
    if any(q.rotation_mode!='QUATERNION' for q in p):raise ValueError('持械链需四元数 FK')
    scale=rig.matrix_world
    r,h,w=[scale@q.head for q in p]
    x,y=(h-r).length,(w-h).length
    axis=goal-r
    if min(x,y,axis.length)<1.e-7:raise ValueError('手臂长度无效')
    L=max(abs(x-y)+1.e-7,min(axis.length,x+y-1.e-7))
    axis.normalize()
    pole=h-r-axis*(h-r).dot(axis)
    if pole.length<1.e-7:pole=axis.orthogonal()
    z=(x*x-y*y+L*L)/(2*L)
    elbow=r+axis*z+pole.normalized()*math.sqrt(max(0,x*x-z*z))
    A=limited((h-r).rotation_difference(elbow-r),1.18 if secondary else .48)
    elbow=r+A@(h-r)
    B=limited((A@(w-h)).rotation_difference(goal-elbow),1.12 if secondary else .68)@A
    result={}
    for bone,parent,delta in ((a,Quaternion(),A),(b,A,B),(e,B,rotation)):
        frame=(scale@bone.matrix).to_quaternion()
        local=bone.rotation_quaternion
        q=(local@frame.inverted()@parent.inverted()@delta@frame).normalized()
        if q.dot(local)<0:q.negate()
        result[bone.name]=q
    return result

def sample_plan(node,rig,u,focus,weight,primary):
    point,pivot,wrists,main=capture(node,rig,u)
    if main!=primary or weight==0 or node['blade175'].hide_viewport:
        return {},node.matrix_world.copy()
    target=point+focus*weight
    v=point-pivot
    if min(v.length,(target-pivot).length)<1.e-6:raise ValueError('目标与握点重合，请沿刃身方向外移')
    rotation=limited(v.rotation_difference(target-pivot),1.22)
    residual=target-pivot-rotation@v
    height=node['height175']
    if residual.length>.085*height:residual=residual.normalized()*(.085*height)
    out={}
    for s,(p,wrist,at,dist) in wrists.items():
        if s!=main:continue
        if rig.pose.bones['c_hand_ik.'+s].get('ik_fk_switch',0)<.96:
            if s==main:raise ValueError('持械手处于 IK 模式，请切换至 FK')
            continue
        desired=pivot+rotation@(wrist-pivot)+residual
        out.update(fk(rig,p,desired,rotation))
    from mathutils import Matrix
    new=Matrix.Translation(pivot+residual)@rotation.to_matrix().to_4x4()@Matrix.Translation(-pivot)@node.matrix_world
    return out,new

def bake(c,ball,radius):
    from .quick176 import bake as submit
    return submit(c,ball,radius)

class Aim(bpy.types.Operator):
    bl_idname='msfull160.aim175'
    bl_label='建立兵器目标球'
    bl_options={'REGISTER','UNDO'}
    contact:bpy.props.BoolProperty(default=False)
    def execute(self,c):
        try:
            from .quick176 import show_ball
            make(c,self.contact);show_ball(c)
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}

class Apply(bpy.types.Operator):
    bl_idname='msfull160.adjust175'
    bl_label='应用局部微调'
    bl_options={'REGISTER','UNDO'}
    def execute(self,c):
        start=time.perf_counter()
        try:
            ball=c.active_object
            lo,hi,error=bake(c,ball,c.scene.radius180)
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}
        self.report({'INFO'},f'{lo}–{hi} · 目标偏差 {error*100:.2f}% 身高 · {time.perf_counter()-start:.2f} 秒')
        return {'FINISHED'}

class Drag(bpy.types.Operator):
    bl_idname='msfull160.drag175'
    bl_label='拖动目标 · 确认即烘焙'
    bl_description='在视图中移动鼠标定位，滚轮调深度，单击或回车应用，Esc 取消'
    bl_options={'UNDO','BLOCKING'}
    def invoke(self,c,event):
        self.ball=c.active_object
        if (not self.ball or not (self.ball.get('aim175') or self.ball.get('rig176')) or self.ball.get('frame175')!=c.scene.frame_current
            or not c.area or c.area.type!='VIEW_3D'):return {'CANCELLED'}
        self.region=next(r for r in c.area.regions if r.type=='WINDOW')
        self.view=c.space_data.region_3d
        self.saved=self.ball.location.copy()
        self.depth=self.saved.copy()
        self.direction=self.view.view_rotation@Vector((0,0,-1))
        from .quick176 import rig_of,height
        self.step=height(rig_of(c))*.012
        c.area.header_text_set('移动鼠标定位 · 滚轮调整远近 · 单击确认并烘焙 · Esc 取消')
        c.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def cancel(self,c):
        if c.area:c.area.header_text_set(None)
        if self.ball:self.ball.location=self.saved
    def modal(self,c,event):
        if event.type in ('ESC','RIGHTMOUSE'):
            self.cancel(c);return {'CANCELLED'}
        if event.type in ('MOUSEMOVE','WHEELUPMOUSE','WHEELDOWNMOUSE'):
            from bpy_extras.view3d_utils import region_2d_to_location_3d
            r=self.region
            xy=event.mouse_x-r.x,event.mouse_y-r.y
            if 0<=xy[0]<r.width and 0<=xy[1]<r.height:
                self.depth+=self.direction*self.step*{'WHEELUPMOUSE':-1,'WHEELDOWNMOUSE':1}.get(event.type,0)
                self.ball.location=region_2d_to_location_3d(r,self.view,xy,self.depth)
                c.area.tag_redraw()
        if event.type in ('LEFTMOUSE','RET','NUMPAD_ENTER') and event.value=='PRESS':
            c.area.header_text_set(None)
            try:
                lo,hi,err=bake(c,self.ball,c.scene.radius180)
            except Exception as exc:
                self.cancel(c);self.report({'ERROR'},str(exc));return {'CANCELLED'}
            self.report({'INFO'},f'{lo}–{hi} · 目标偏差 {err*100:.2f}% 身高')
            return {'FINISHED'}
        return {'RUNNING_MODAL'}
