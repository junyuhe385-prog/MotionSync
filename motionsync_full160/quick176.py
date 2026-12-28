"""One edit transaction for a pose, a gripped object or a shared contact."""
import math
import time
import bpy
from mathutils import Matrix, Vector
from . import aim175 as aim, tools175, cd29
from bpy.props import BoolProperty, IntProperty, EnumProperty

TARGETS={'Hl':'左手','Hr':'右手','Fl':'左脚','Fr':'右脚','HEAD':'头部视线','ROOT':'骨盆重心'}
OPTIONS={'feet176':BoolProperty(name='移动重心时保持双脚',default=True),
         'force176':BoolProperty(name='副手强制握杆 · 送肩补偿',default=True),
         'pina176':IntProperty(name='起帧',default=1,min=-1048574,max=1048574),
         'pinb176':IntProperty(name='止帧',default=24,min=-1048574,max=1048574)}

def rig_of(c):
    o=c.active_object
    if not o:return
    if o.get('rig176'):return o['rig176']
    native=o.find_armature() if o.type=='MESH' else o
    if native and native.type=='ARMATURE' and native.get('ms_custom187'):return native
    r=cd29.controller(o) or (cd29.controller(o.find_armature()) if o.type=='MESH' else None)
    if r:return r
    n=tools175.selected(c)
    if n:return n.get('ms175_owner')

def solver(r):
    if r.get('ms_custom187'):
        from .library187 import NativePose
        return NativePose(r)
    from . import body176
    return body176


def height(r):
    if r.get('ms_custom187'):return solver(r).height()
    b=r.data.bones
    return (r.matrix_world.to_3x3()@(b['head.x'].tail_local-b['foot.l'].head_local)).length

def bounds(sc,rig,frame,node=None):
    # Clips written into NLA keep their own retimed cut frame numbers.
    cuts={m.frame for m in sc.timeline_markers if m.camera}
    cuts.update(rig.get('cuts180',[]))
    for track in rig.animation_data.nla_tracks if rig.animation_data else ():
        if track.mute:continue
        for s in track.strips:
            if s.mute or not s.action or 'cuts176' not in s.action:continue
            cuts.update([math.ceil(s.frame_start),math.floor(s.frame_end)+1])
            cuts.update(math.ceil(s.frame_start+(x-s.action_frame_start)*s.scale-1e-5) for x in s.action['cuts176'])
    lo,hi=sc.frame_start,sc.frame_end
    if node:
        l,h=aim.shot(node,frame)
        lo=max(lo,l);hi=min(hi,h)
    lo=max([lo]+[x for x in cuts if x<=frame])
    hi=min([hi]+[x-1 for x in cuts if x>frame])
    if not lo<=frame<=hi:raise ValueError('当前帧不在编辑范围内')
    return int(lo),int(hi)

def new_ball(c,kind):
    rig=rig_of(c)
    if not rig:raise ValueError('请选中角色骨架或蒙皮网格')
    if c.mode=='POSE':bpy.ops.object.mode_set(mode='OBJECT')
    if c.mode!='OBJECT':raise ValueError('请使用物体或姿态模式')
    h=height(rig)
    pos=solver(rig).point(rig,kind,h)
    ball=bpy.data.objects.new('MS176 · '+TARGETS[kind]+' · '+str(c.scene.frame_current),None)
    c.scene.collection.objects.link(ball)
    ball['rig176']=rig
    ball['frame175']=c.scene.frame_current
    ball['part176']=kind
    ball.location=pos
    ball.empty_display_type='SPHERE';ball.empty_display_size=.037*h
    ball.show_in_front=True
    for o in c.selected_objects:o.select_set(False)
    ball.select_set(True)
    c.view_layer.objects.active=ball
    c.view_layer.update()
    return ball

def show_ball(c):
    if c.area and c.area.type=='VIEW_3D':
        overlay=c.space_data.overlay
        overlay.show_overlays=True
        overlay.show_extras=True

def cosine(x):
    return .5+.5*math.cos(math.pi*min(1.,max(0.,x)))

def transform_at(rig,side):
    return rig.matrix_world@rig.pose.bones['hand.'+side].matrix

def follow(rig,node,kind):
    if not aim.active(node,bpy.context.scene.frame_current):return None
    if kind in ('ROOT','Fl','Fr'):side=aim.capture(node,rig,1.)[3]
    elif kind in ('Hl','Hr') and kind[1]==aim.capture(node,rig,1.)[3]:side=kind[1]
    else:return None
    return (side,transform_at(rig,side).inverted_safe()@node.matrix_world)

class Rows:
    def __init__(self,rig):
        self.rig=rig
        self.rows=[]
        self.keys=set()
        self.orig=[]
        self.bones=[b for b in rig.pose.bones if b.name.startswith(('c_shoulder','c_arm_fk','c_forearm_fk','c_hand_fk','c_spine_02','c_index','c_middle','c_pinky','c_ring','c_thumb1_base','c_head.x','c_neck.x','c_hand_ik','c_root_master','c_thigh_fk','c_leg_fk','c_foot_fk','c_foot_ik'))]
        if rig.get('ms_custom187'):
            self.bones=[rig.pose.bones[n] for n in solver(rig).mapping.values() if n]
    def push(self,t,changes):
        self.rows.append((t,changes))
        self.keys.update(changes)
        # An off-hand or clavicle channel can first appear halfway into the interval.
        self.orig.append({(b.name,k):getattr(b,k).copy() for b in self.bones for k in
                          ('location','rotation_quaternion' if b.rotation_mode=='QUATERNION' else 'rotation_euler')})
    def complete(self):
        for (t,vals),orig in zip(self.rows,self.orig):
            for key in self.keys-vals.keys():vals[key]=orig[key]
        return self.rows

def write_props(tx,plans):
    from . import layers176
    sc=bpy.context.scene
    if not plans:return
    curves={node:[] for node in plans}
    for i,(t,_) in enumerate(next(iter(plans.values()))):
        sc.frame_set(t)
        for node,plan in plans.items():
            goal=plan[i][1]
            if isinstance(goal,tuple):
                side,offset=goal
                goal=transform_at(node['ms175_owner'],side)@offset
            if goal is None:
                loc=node.location.copy();q=node.rotation_quaternion.copy()
            else:
                local=(node.parent.matrix_world@node.matrix_parent_inverse).inverted_safe()@goal
                loc=local.translation;q=local.to_quaternion()
                if q.dot(node.rotation_quaternion)<0:q.negate()
            curves[node].append((t,{('','location'):loc,('','rotation_quaternion'):q}))
    for node,rows in curves.items():layers176.write(tx,node,rows)

def body(c,ball,radius,kind=None):
    from . import layers176 as layers
    sc=c.scene;f=sc.frame_current
    pin=kind is not None
    if not pin:
        if not ball or not ball.get('rig176') or ball['frame175']!=f:raise ValueError('请选择目标球并返回创建帧')
        kind=ball['part176'];r=ball['rig176']
    else:r=rig_of(c)
    if not r or sc.is_nla_tweakmode:raise ValueError('请选择可编辑角色并退出 NLA 微调')
    c.view_layer.update()
    h=height(r)
    core=solver(r)
    node=tools175.selected(c) if pin or kind in ('Hl','Hr','ROOT') else None
    if node and node.get('ms175_owner')!=r:node=None
    lo,hi=bounds(sc,r,f,node)
    if pin:
        x,y=sc.pina176,sc.pinb176
        if not x<=f<=y:raise ValueError('将时间指针移至钉地区间内的支撑帧')
        x=max(x,lo);y=min(y,hi)
        left=max(lo,x-4);right=min(hi,y+4)
        anchor=core.anchor(r,kind);delta=Vector()
    else:
        left=max(lo,f-radius);right=min(hi,f+radius)
        anchor=None;delta=ball.matrix_world.translation-core.point(r,kind,h)
        if delta.length<1.e-7:raise ValueError('请先移动目标球')
    tx=layers.begin(sc)
    try:
        rows=Rows(r);socket=[]
        for t in range(left,right+1):
            sc.frame_set(t)
            w=cosine(max(x-t,t-y)/5.) if pin else cosine(abs(t-f)/(radius+1))
            vals=core.plan(r,kind,h,delta,w,sc.lock181,sc.feet176,anchor)
            rows.push(t,vals)
            if node:socket.append((t,follow(r,node,kind)))
        if not rows.keys:raise ValueError('没有可用的目标链')
        layers.write(tx,r,rows.complete())
        if node and any(goal is not None for _,goal in socket):write_props(tx,{node:socket})
        sc.frame_set(f)
        error=0.
        if kind=='HEAD':
            # A gaze target specifies a ray, not a fixed distance from the face.
            eye=r.matrix_world@(core.head if r.get('ms_custom187') else r.pose.bones['c_head.x']).head
            ray=core.point(r,kind,h)-eye
            dest=ball.matrix_world.translation-eye
            error=(ray-dest.normalized()*ray.length).length/h
        elif not pin:error=(core.point(r,kind,h)-ball.matrix_world.translation).length/h
        if not math.isfinite(error):raise ValueError('检测到无效姿态')
        layers.commit(tx)
        return left,right,error
    except Exception:
        layers.rollback(tx)
        raise
    finally:sc.frame_set(f)

def weapon(c,ball,radius,repair=None):
    from . import layers176 as layers
    sc=c.scene;f=sc.frame_current
    if sc.is_nla_tweakmode:raise ValueError('请先退出 NLA 微调')
    if repair is not None:
        if repair.get('kind175')!='SPEAR' or not sc.force176:raise ValueError('请启用副手握杆并选择长杆')
        jobs=[(repair,1.)]
    else:
        if not ball or not ball.get('aim175') or f!=ball.get('frame175'):raise ValueError('请返回目标创建帧')
        jobs=[(ball['aim175'],ball['u175'])]
        if ball.get('peer175'):jobs.append((ball['peer175'],ball['v175']))
    c.view_layer.update()
    plans=[];left=f-radius;right=f+radius
    for node,u in jobs:
        rig=node['ms175_owner']
        if not aim.active(node,f):raise ValueError('当前兵器不可见')
        a,b=bounds(sc,rig,f,node)
        if repair is not None:left,right=a,b
        left=max(left,a);right=min(right,b)
        point,pivot,wrists,main=aim.capture(node,rig,u)
        focus=Vector() if repair is not None else ball.matrix_world.translation-point
        if repair is None and len(jobs)==1 and focus.length<1.e-7:raise ValueError('请先移动目标球')
        plans.append((node,rig,u,focus,main,Rows(rig)))
    tx=layers.begin(sc)
    try:
        sockets={node:[] for node,_ in jobs}
        for t in range(left,right+1):
            sc.frame_set(t)
            w=1. if repair is not None else cosine(abs(t-f)/(radius+1))
            for node,rig,u,focus,main,rows in plans:
                from .auto177 import frame_info,TWO
                state=frame_info(node,t)
                dual=node['kind175']=='SPEAR' and sc.force176 and (not state or state[0]==TWO)
                if repair is not None and not dual:
                    change,goal={},None
                elif dual:
                    from . import grip176
                    primary=aim.capture(node,rig,u)[3] if repair is not None else main
                    if aim.active(node,t):
                        change,goal=grip176.plan(node,rig,u,focus,w,primary)
                    else:change,goal={},None
                else:
                    change,goal=aim.sample_plan(node,rig,u,focus,w,main)
                values={(k,'rotation_quaternion'):v for k,v in change.items()}
                if change and rig.get('ms_cd29'):
                    from . import grip176
                    if state:
                        if state[0]!='SWITCH':
                            values.update(grip176.curl(rig,{s:w*v for s,v in zip('lr',state[1])}))
                    else:values.update(grip176.curl(rig,'lr' if dual else main,w))
                rows.push(t,values)
                sockets[node].append((t,goal))
        for node,rig,u,focus,main,rows in plans:
            if not rows.keys:raise ValueError('未找到稳定的持械链')
            layers.write(tx,rig,rows.complete())
        write_props(tx,sockets)
        sc.frame_set(f)
        error=0.
        if repair is None:
            for node,rig,u,focus,main,rows in plans:
                pt=aim.endpoints(node)
                err=(pt[0].lerp(pt[1],u)-ball.matrix_world.translation).length/height(rig)
                if not math.isfinite(err) or err>.12 or err>focus.length/height(rig)+.002:
                    raise ValueError('目标超出局部可达范围，请靠近当前刃尖')
                error=max(error,err)
        layers.commit(tx)
        return left,right,error
    except Exception:
        layers.rollback(tx)
        raise
    finally:sc.frame_set(f)

def bake(c,ball,radius):
    if ball and ball.get('rig176'):return body(c,ball,radius)
    return weapon(c,ball,radius)


class Target(bpy.types.Operator):
    bl_idname='msfull160.target176'
    bl_label='建立快修目标'
    bl_options={'UNDO'}
    kind:EnumProperty(items=[(k,v,'') for k,v in TARGETS.items()])
    def execute(self,c):
        try:new_ball(c,self.kind);show_ball(c)
        except Exception as e:self.report({'ERROR'},str(e));return {'CANCELLED'}
        return {'FINISHED'}

class Action(bpy.types.Operator):
    bl_idname='msfull160.quick176'
    bl_label='应用局部快修'
    bl_description='清除本镜时会恢复该时间范围内所有参与角色和兵器的快修'
    bl_options={'UNDO'}
    mode:EnumProperty(items=[(x,x,'') for x in ('Fl','Fr','GRIP','UNDO','CLEAR','IN','OUT')])
    def invoke(self,c,event):
        if self.mode=='CLEAR':return c.window_manager.invoke_confirm(self,event)
        return self.execute(c)
    def execute(self,c):
        sc=c.scene
        t=time.perf_counter()
        try:
            if self.mode in ('IN','OUT'):
                setattr(sc,'pina176' if self.mode=='IN' else 'pinb176',sc.frame_current)
                return {'FINISHED'}
            if self.mode in ('UNDO','CLEAR'):
                from . import layers176
                if self.mode=='UNDO':count=layers176.undo(sc)
                else:
                    rig=rig_of(c)
                    if not rig:raise ValueError('请选择角色以确定当前镜头范围')
                    left,right=bounds(sc,rig,sc.frame_current,tools175.selected(c))
                    count=layers176.clear(sc,left,right)
                self.report({'INFO'},f'已恢复 {count} 个对象' if count else '没有匹配的快修记录')
                return {'FINISHED'}
            if self.mode=='GRIP':
                node=tools175.selected(c)
                if not node:raise ValueError('请选中长杆')
                a,b,e=weapon(c,None,0,node)
            else:a,b,e=body(c,None,0,self.mode)
            self.report({'INFO'},f'已调整 {a}–{b} · {time.perf_counter()-t:.2f} 秒')
        except Exception as e:self.report({'ERROR'},str(e));return {'CANCELLED'}
        return {'FINISHED'}

class Panel(bpy.types.Panel):
    bl_label='MotionSync · 局部快修'
    bl_idname='MSFULL160_PT_quick176'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MotionSync'
    def draw(self,c):
        from . import issues176
        layout=self.layout;sc=c.scene
        if sc.msfull160.species_mode=='HUMAN':
            from . import gesture185
            gesture185.draw(layout,c)
            from . import firearm186
            firearm186.draw(layout,c)
        rig=rig_of(c);node=tools175.selected(c)
        box=layout.box()
        row=box.row(align=True)
        row.prop(sc.msfull160,'show_issues',text='',icon='TIME')
        row.operator('msfull160.navigate176',text='上一处',icon='TRIA_LEFT').mode='PREV'
        row.operator('msfull160.navigate176',text='下一处',icon='TRIA_RIGHT').mode='NEXT'
        box.label(text='蓝 遮挡    橙 待确认    红 蒙皮 / 碰撞')
        box.label(text='绿 副手已自动吸合')
        if node and 'states177' in node:
            from .auto177 import frame_info,LABEL
            info=frame_info(node,sc.frame_current)
            if info:box.label(text='握持 · '+LABEL[info[0]],icon='HAND')
        for a,b,k,label in issues176.rows(sc):
            if a<=sc.frame_current<=b:box.label(text=f'{label} · {a}–{b}',icon='INFO')
        if not rig:layout.label(text='请选择角色或兵器',icon='ARMATURE_DATA')
        else:
            if not rig.get('ms_custom187'):box.operator('msfull160.navigate176',text='检查本镜滑移与副手',icon='VIEWZOOM').mode='SCAN'
            box=layout.box()
            box.label(text=rig.name,icon='ARMATURE_DATA')
            box.prop(sc,'radius180')
            ball=c.active_object
            if ball and (ball.get('rig176') or ball.get('aim175')):
                box.label(text=f"目标帧 {ball['frame175']} · 滚轮调深度")
                box.operator('msfull160.drag175',icon='ORIENTATION_VIEW')
                box.operator('msfull160.adjust175',text='应用已移动目标',icon='CHECKMARK')
            for a,b in (('Hl','Hr'),('Fl','Fr'),('HEAD','ROOT')):
                row=box.row(align=True)
                for k in (a,b):row.operator(Target.bl_idname,text=TARGETS[k]).kind=k
            box.prop(sc,'lock181',text='保持手掌朝向')
            box.prop(sc,'feet176')
            box=layout.box()
            box.label(text='支撑脚钉地 · 当前帧为锚点')
            row=box.row(align=True)
            for prop,mode in [('pina176','IN'),('pinb176','OUT')]:
                row.prop(sc,prop);row.operator(Action.bl_idname,text='',icon='KEY_HLT').mode=mode
            row=box.row(align=True)
            for k in ('Fl','Fr'):row.operator(Action.bl_idname,text='钉住'+TARGETS[k]).mode=k
            if node:
                box=layout.box()
                box.label(text=tools175.LABEL[node['kind175']]+' · %.2f 倍身高'%(node['span175']*node['length175']/node['height175']))
                if 'limits175' in node:
                    low,high=node['limits175']
                    box.label(text=f'估计范围 {low:.2f}–{high:.2f} 倍身高')
                box.prop(node,'["length175"]',text='武器长度倍率',slider=True)
                row=box.row(align=True)
                row.operator('msfull160.aim175',text='兵器尖端').contact=False
                row.operator('msfull160.aim175',text='双兵交锋').contact=True
                box.prop(sc,'force176')
                if node['kind175']=='SPEAR':
                    row=box.row();row.enabled=sc.force176
                    row.operator(Action.bl_idname,text='修复本镜副手握杆').mode='GRIP'
                    box.label(text='只吸合已确认的双手段' if 'states177' in node else '旧工程 · 单持时请关闭吸合',icon='INFO')
        row=layout.row(align=True)
        row.operator(Action.bl_idname,text='撤回上次',icon='LOOP_BACK').mode='UNDO'
        row.operator(Action.bl_idname,text='清除本镜快修').mode='CLEAR'
        from . import curves180
        curves180.draw(layout,c)
