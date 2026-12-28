"""Editable animation props. Nothing in this module starts an inference process."""
import json
import math
from collections import Counter
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector,Matrix
from . import socket185, poses186 as pose, cd29, vision177

KINDS={'RIFLE','PISTOL'}


def owner(o):
    if not o:return None
    if o.get('owner186'):return o['owner186']
    arm=o if o.type=='ARMATURE' else o.find_armature() if o.type=='MESH' else None
    return cd29.controller(o) or cd29.controller(arm) or arm


def find(sc,rig):
    return next((o for o in sc.objects if o.get('owner186')==rig and 'take186' in o),None)


def geometry(kind,h):
    # Stylized blockout in character-height coordinates. +Z is distal, +Y up.
    rifle=kind=='RIFLE'
    slots={'Grip_Main':[0.,0.,0.],'Muzzle':[0.,0.,.326 if rifle else .1],
           'Grip_Off':[0.,.003,.156] if rifle else [.006,-.014,.019]}
    if rifle:slots['Stock']=[0.,.021,-.152]
    verts=[];faces=[];colors=[]
    def block(width,y1,y2,z1,z2,tone=0,tilt=0.):
        n=len(verts)
        for z in (z1,z2):
            for a,y in ((-1,y1),(1,y1),(1,y2),(-1,y2)):
                verts.append((a*width*h/2,y*h,(z+y*tilt)*h))
        for row in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            faces.append(tuple(n+i for i in row));colors.append(tone)
    block(.019,-.036,.014,-.009,.01,1,.23)
    if rifle:
        block(.026,.006,.045,-.031,.094)
        block(.022,-.048,.014,.045,.071,1,-.19)
        block(.017,.017,.031,-.119,-.03,1)
        block(.024,-.004,.04,-.152,-.079)
        block(.024,.011,.037,.09,.221)
        block(.01,.018,.028,.221,.326,1)
        block(.014,.016,.030,.305,.326)
        block(.014,.045,.063,-.019,.038,1)
        for j in range(6):block(.025,.018,.026,.109+j*.017,.118+j*.017,1)
    else:
        block(.019,.009,.032,-.019,.1)
        block(.014,.002,.013,.004,.078,1)
        block(.006,.032,.036,.091,.097,1)
        block(.008,-.009,.005,.032,.035)
        block(.008,-.011,-.008,.009,.035)
    mesh=bpy.data.meshes.new('MS186 | '+kind)
    mesh.from_pydata(verts,[],faces)
    for name,shade in (('Chalk',.83),('Graphite',.22)):
        name='MS186 '+name
        mat=bpy.data.materials.get(name) or bpy.data.materials.new(name)
        if not mat.users:mat.diffuse_color=(shade*.92,shade*.96,shade,1)
        mesh.materials.append(mat)
    for poly,i in zip(mesh.polygons,colors):poly.material_index=i
    mesh[socket185.DATA]={k:list(Vector(v)*h) for k,v in slots.items()}
    return mesh


def clasp(folder):
    """Two foreshortened hands may coincide on screen but drift in depth."""
    if not folder:return {}
    try:
        with np.load(Path(folder)/'track.npz',allow_pickle=False) as t:
            points=t['whole_px'][:,7:11,:2]
            v=points[:,2:]-points[:,:2]
            length=np.linalg.norm(v,axis=-1)
            gap=np.linalg.norm(points[:,2]-points[:,3],axis=-1)
            valid=(t['score'][:,7:11]>1.5).all(1)&(length.min(1)>14)
            valid&=(v[:,0]*v[:,1]).sum(1)>.77*length.prod(1)
            cuts=np.cumsum(t['shot_cut'].reshape(-1)) if 'shot_cut' in t else np.zeros(len(gap))
            for k in ('pending_id','identity_rejected','exclude105'):
                if k in t:valid&=~t[k].reshape(-1).astype(bool)
            valid&=gap<.32*length.mean(1)
            return {i:True for i in range(len(gap)) if valid[i] and
                    sum(valid[j] and cuts[j]==cuts[i] for j in range(max(0,i-2),min(len(gap),i+3)))>=3}
    except (KeyError,ValueError,IndexError,OSError):return {}


def hints(folder,side):
    if not folder:return {}
    d=Path(folder)
    if not any((d/name).is_file() for name in ('bound169.json','raw173.json','prop169.json')):return {}
    try:
        with np.load(d/'track.npz',allow_pickle=False) as tr:
            xy=tr['whole_px'][:,9:11,:2]
            conf=tr['score'][:,9:11]
            height=tr['boxes'][:,2]/1.19
            n=len(xy)
            reject=np.zeros(n,bool)
            for key in ('pending_id','identity_rejected','exclude105'):
                if key in tr:reject|=tr[key].reshape(n).astype(bool)
        result={}
        for key in ('prop169','raw173','bound169'):
            for i,obs in enumerate(vision177._frames(d/(key+'.json'),n)):
                if reject[i] or height[i]<40 or not conf[i,int(side=='r')]>1.5:continue
                ax=vision177._axis(obs,xy[i],float(height[i]),False)
                if ax and ax[0]==side and ax[4] and .5<ax[3]<=1:
                    result[i]=[*ax[5],ax[3]]
        return result
    except (IndexError,KeyError,OSError,ValueError,TypeError):return {}


def _write(gun,rows,cuts,first,last):
    from .export185_worker import _write as bake
    data=np.array([[*x['main'],*x['rotation'],1.,1.,1.] for x in rows.values()],dtype=np.float32)
    ad=gun.animation_data_create()
    before=ad.action
    bake(gun,{None:data},first)
    act=ad.action
    for field in ('hide_render','hide_viewport'):
        for f,val in ((first-1,True),(first,False),(last,False),(last+1,True)):
            setattr(gun,field,val)
            gun.keyframe_insert(data_path=field,frame=f)
    for fc in act.layers[0].strips[0].channelbags[0].fcurves:
        for pt in fc.keyframe_points:
            if round(pt.co.x)+1 in cuts or fc.data_path.startswith('hide_'):pt.interpolation='CONSTANT'
    if before and not before.users:bpy.data.actions.remove(before)


def _compute(sc,rig,gun,cfg):
    from . import arms186
    first,last=cfg['first'],cfg['last']
    cuts=set(cfg['cuts'])|{m.frame for m in sc.timeline_markers if m.camera}
    hints2d=cfg['hints']
    samples={};visual={}
    for f in range(first,last+1):
        sc.frame_set(f)
        s=samples[f]=arms186.sample(rig)
        s["clasp"]=str(f) in cfg.get("clasp",{})
        for e in cfg['edits']:
            if e['mode']!='AIM' or not e['first']<=f<=e['last']:continue
            obj=gun.get(e['key'])
            if not obj or obj.name not in sc.objects:raise ValueError('目标已移除，请先撤销对应操作')
            p=arms186.sample(obj)[e['part']] if e['part']!='object' else obj.matrix_world.translation.copy()
            s.setdefault('targets',{})[e['key']]=p
        obs=hints2d.get(str(f))
        if obs and sc.camera:
            cam=sc.camera.matrix_world.to_quaternion()
            visual[f]=(cam @ pose.X,cam @ Vector((0,1,0)),obs[0],-obs[1],obs[2])
    slots=socket185.local_slots(gun)
    if not slots:slots={k:Vector(v) for k,v in gun[socket185.ORIGINAL][socket185.DATA].items()}
    rows=pose.solve(samples,slots,cfg['side'],cfg['kind'],cuts,cfg['edits'],visual)
    diag=arms186.apply(sc,rig,cfg['side'],rows,cuts)
    _write(gun,rows,cuts,first,last)
    states=Counter(x['state'] for x in rows.values())
    gun['states186']=json.dumps([x['state'] for x in rows.values()])
    gun['take186']=json.dumps(cfg)
    print('MOTION186',rig.name,dict(states),diag,flush=True)
    return rows,diag


def update(sc,gun,cfg):
    from . import arms186
    rig=gun['owner186']
    old=json.loads(gun['take186']) if 'take186' in gun else None
    frame,sub,cam=sc.frame_current,sc.frame_subframe,sc.camera
    try:
        if old:arms186.restore(sc,rig)
        try:
            return _compute(sc,rig,gun,cfg)
        except Exception:
            arms186.restore(sc,rig)
            if old:_compute(sc,rig,gun,old)
            raise
    finally:
        sc.frame_set(frame,subframe=sub)
        sc.camera=cam


def bind(sc,rig,kind,side,first,last,folder=None,offset=0,ratio=1.,collection=None):
    from . import arms186
    if not rig or kind not in KINDS or side not in ('l','r'):raise ValueError('请选择人体骨架和枪械')
    if first>=last:raise ValueError('绑定范围至少需要两帧')
    if find(sc,rig):raise ValueError('角色已有枪械，请先还原')
    sample=arms186.sample(rig)
    mesh=geometry(kind,sample['height'])
    gun=bpy.data.objects.new('MS_Prop_186 | '+kind,mesh)
    (collection or sc.collection).objects.link(gun)
    gun['owner186']=rig
    gun['ms174_role']=rig.get('ms174_role','A')
    gun['kind175']='FIREARM'
    gun['style186']=kind
    gun['length186']=float(mesh[socket185.DATA]['Muzzle'][2])
    try:
        cuts=set(map(int,rig.get('cuts180',[])))
        for track in rig.animation_data.nla_tracks if rig.animation_data else ():
            if track.mute:continue
            for strip in track.strips:
                if strip.mute or not strip.action:continue
                for v in strip.action.get('cuts176',[]):
                    cuts.add(math.ceil(strip.frame_start+(v-strip.action_frame_start)*strip.scale-1e-5))
        observations=hints(folder,side)
        together=clasp(folder) if kind=='PISTOL' else {}
        proof={}
        soft={}
        for f in range(first,last+1):
            i=offset+int((f-first)/ratio+1e-6)
            if i in together:proof[str(f)]=True
            if i in observations:soft[str(f)]=observations[i]
        cfg=dict(first=int(first),last=int(last),side=side,kind=kind,edits=[],clasp=proof,hints=soft,cuts=sorted(cuts))
        rows,diag=update(sc,gun,cfg)
        return gun,rows,diag
    except Exception:
        bpy.data.objects.remove(gun,do_unlink=True)
        if not mesh.users:bpy.data.meshes.remove(mesh)
        raise


def remove(sc,gun):
    from . import arms186
    arms186.restore(sc,gun['owner186'])
    action=gun.animation_data.action if gun.animation_data else None
    mesh=gun.data
    bpy.data.objects.remove(gun,do_unlink=True)
    if mesh and not mesh.users:bpy.data.meshes.remove(mesh)
    if action and not action.users:bpy.data.actions.remove(action)


def edit(sc,gun,mode,first,last,fade=3,target=None,part='object',events=(),strength=1.,duration=8):
    cfg=json.loads(gun['take186'])
    cuts=sorted(set(cfg['cuts'])|{m.frame for m in sc.timeline_markers if m.camera})
    key=''
    if mode not in ('UNDO','HOLD','RELEASE','AIM','KICK'):raise ValueError('无效的枪械编辑模式')
    if mode=='UNDO':
        if not cfg['edits']:raise ValueError('无可撤销的枪械快修')
        removed=cfg['edits'].pop()
        if removed.get('batch'):
            while cfg['edits'] and cfg['edits'][-1].get('batch')==removed['batch']:cfg['edits'].pop()
        result=update(sc,gun,cfg)
        if 'key' in removed:del gun[removed['key']]
        return result
    a,b=cfg['first'],cfg['last']
    if mode=='KICK':
        if not events or any(i<a or i>b for i in events):raise ValueError('开火帧不在绑定范围内')
        batch=len(cfg['edits'])+1
        for i in sorted(set(events)):
            end=min([i+duration,b]+[x-1 for x in cuts if x>i])
            cfg['edits'].append(dict(mode=mode,first=i,last=end,duration=duration,events=[i],strength=strength,batch=batch))
    else:
        if first>last or first<a or last>b:raise ValueError('区间超出当前枪械动作')
        if any(first<x<=last for x in cuts):raise ValueError('区间跨越切镜，请在单个镜头内操作')
        e=dict(mode=mode,first=first,last=last,fade=min(fade,(last-first)//2))
        if mode=='AIM':
            if not target or target in (gun,gun['owner186']):raise ValueError('请先指定独立目标球或另一角色')
            key='aim186_'+str(len(cfg['edits']))
            gun[key]=target
            e.update(key=key,part=part)
        cfg['edits'].append(e)
    try:return update(sc,gun,cfg)
    except Exception:
        if key:del gun[key]
        raise


def imported(sc,root,obs,folder,opt,ratio,undo):
    from .tools175 import interval
    if not getattr(opt,'props',False) or not hasattr(sc,'fire186'):return ''
    actors=({o.get('ms174_role'):o for o in obs.values() if o.type=='ARMATURE'}
            if opt.mode=='NEW' else {r:getattr(opt,r.lower()) for r in root.get('actors','')})
    done=[]
    for role,rig in actors.items():
        if role not in ('A','B') or not rig:continue
        kind=getattr(sc.msfull160,'weapon'+role+'174')
        if kind not in KINDS or (sc.msfull160.dual and sc.msfull160.bare171):continue
        if any(o.get('ms175_owner')==rig and 'blade175' in o for o in root.all_objects):
            raise ValueError('该角色的缓存已含冷兵器，请先重绑定为徒手或取消导入旧道具')
        side=getattr(sc.fire186,'hand'+role)
        path=folder/('take_'+str('AB'.index(role)))
        start,first,last=interval(root,role,opt,ratio)
        if opt.mode=='NEW':
            end=math.floor(rig.animation_data.action.frame_range[1])
        else:end=int(root['target_range'][1])
        gun,_,_=bind(sc,rig,kind,side,int(start),end,path,first-1,ratio,root)
        undo.append(lambda g=gun:remove(sc,g))
        done.append(role)
    return ' · 枪械 '+','.join(done) if done else ''

def configure(cfg,s):
    for key in ('weaponA174','weaponB174'):
        if cfg.get(key) in KINDS:cfg[key]='NONE'
    if not s.dual and s.weaponA174 in KINDS:cfg['prop168']=False


def selection(layout,c):
    s=c.scene.msfull160
    if s.dual and s.count140>2:return
    ui=c.scene.fire186
    if not s.dual:
        row=layout.row(align=True)
        row.prop(s,'weaponA174',text='A · 道具')
    elif not s.fight173:
        for key in 'AB':layout.prop(s,'weapon'+key+'174',text=key+' · 道具')
    for key in ('AB' if s.dual else 'A'):
        if getattr(s,'weapon'+key+'174') in KINDS:
            layout.prop(ui,'hand'+key,text=key+' · 主手')
            if not c.scene.ms174.props:layout.label(text='导入时请启用兵器与道具',icon='INFO')


HANDS=[('r','右手',''),('l','左手','')]
class Options(bpy.types.PropertyGroup):
    show:bpy.props.BoolProperty(name='枪械 · 双手与视线')
    handA:bpy.props.EnumProperty(items=HANDS)
    handB:bpy.props.EnumProperty(items=HANDS)
    model:bpy.props.EnumProperty(items=[('PISTOL','手枪',''),('RIFLE','步枪 / 长枪械','')])
    side:bpy.props.EnumProperty(items=HANDS)
    first:bpy.props.IntProperty(default=1,name='起帧')
    last:bpy.props.IntProperty(default=24,name='止帧')
    fade:bpy.props.IntProperty(default=3,min=0,max=90,name='羽化')
    target:bpy.props.PointerProperty(type=bpy.types.Object,name='目标')
    part:bpy.props.EnumProperty(items=[('object','目标球 / 物体',''),('chest','角色胸腔',''),('head','角色头部','')])
    events:bpy.props.StringProperty(name='开火帧',description='留空取当前帧，多帧以逗号分隔')
    strength:bpy.props.FloatProperty(default=1.,min=0.,max=2.,name='强度')
    duration:bpy.props.IntProperty(default=8,min=2,max=60,name='恢复帧')


class Tool(bpy.types.Operator):
    bl_idname='ms186.edit'
    bl_label='枪械动作'
    bl_options={'REGISTER','UNDO'}
    mode:bpy.props.StringProperty()

    def execute(self,c):
        sc=c.scene
        u=sc.fire186
        rig=owner(c.active_object)
        mode=self.mode
        if not rig:
            self.report({'WARNING'},'请选择角色骨架、蒙皮或枪械')
            return {'CANCELLED'}
        gun=find(sc,rig)
        try:
            if mode=='BIND':
                bind(sc,rig,u.model,u.side,u.first,u.last)
            elif not gun:raise ValueError('角色尚未绑定枪械')
            elif mode=='REMOVE':remove(sc,gun)
            elif mode=='BALL':
                g=bpy.data.objects.new('MS186 · Aim Target',None)
                sc.collection.objects.link(g)
                g.empty_display_type='SPHERE'
                g.empty_display_size=gun['length186']*.24
                g.show_in_front=True
                g.location=gun.matrix_world @ Vector((0,0,gun['length186']*5))
                u.target=g
                u.part='object'
            elif mode in ('AIM','RELEASE','HOLD','KICK','UNDO'):
                target=u.target if u.part=='object' else owner(u.target)
                events=[]
                if mode=='KICK':
                    try:events=[int(i) for i in u.events.replace('，',',').split(',')] if u.events.strip() else [sc.frame_current]
                    except ValueError:raise ValueError('开火帧应为整数，多个帧号用逗号分隔')
                edit(sc,gun,mode,u.first,u.last,u.fade,target,u.part,events,u.strength,u.duration)
            else:raise ValueError('未知操作')
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout,c):
    sc=c.scene
    ui=sc.fire186
    box=layout.box()
    box.prop(ui,'show',icon='TRIA_DOWN' if ui.show else 'TRIA_RIGHT',emboss=False)
    if not ui.show:return
    rig=owner(c.active_object)
    gun=find(sc,rig) if rig else None
    if not rig:
        box.label(text='请选中角色或枪械',icon='INFO')
        return
    row=box.row(align=True)
    for k in ('first','last','fade'):row.prop(ui,k)
    if not gun:
        row=box.row(align=True)
        row.prop(ui,'model',text='')
        row.prop(ui,'side',text='')
        box.operator('ms186.edit',text='绑定至所选角色').mode='BIND'
        return
    cfg=json.loads(gun['take186'])
    i=sc.frame_current-cfg['first']
    status=json.loads(gun['states186'])[i] if 0<=i<=cfg['last']-cfg['first'] else '区间外'
    box.label(text=f"{cfg['kind']} · {cfg['first']}–{cfg['last']} · {status}")
    box.operator('ms186.edit',text='创建瞄准目标球').mode='BALL'
    box.prop(ui,'target')
    box.prop(ui,'part',text='')
    box.operator('ms186.edit',text='应用目标与头部注视').mode='AIM'
    row=box.row(align=True)
    row.operator('ms186.edit',text='释放副手').mode='RELEASE'
    row.operator('ms186.edit',text='吸附副手').mode='HOLD'
    box.prop(ui,'events')
    row=box.row(align=True)
    row.prop(ui,'strength')
    row.prop(ui,'duration')
    box.operator('ms186.edit',text='叠加后坐力').mode='KICK'
    row=box.row(align=True)
    row.operator('ms186.edit',text='撤回上次').mode='UNDO'
    row.operator('ms186.edit',text='解除并还原').mode='REMOVE'


def register():
    bpy.utils.register_class(Options)
    bpy.types.Scene.fire186=bpy.props.PointerProperty(type=Options)
    bpy.utils.register_class(Tool)


def unregister():
    bpy.utils.unregister_class(Tool)
    del bpy.types.Scene.fire186
    bpy.utils.unregister_class(Options)
