"""Per-take tool metadata, grip-relative length and interval markers."""
import bpy,json,math
from mathutils import Vector
from .clock174 import switch_frame
from .assembly174 import PROP

LABEL={'SHORT':'短匕首 / 短棍','SWORD':'刀剑','SPEAR':'双手长杆','NONE':'徒手','UNKNOWN':'待确认'}
def group(obj,obs):
    while obj:
        if obj==obs.get('White | camera alignment'):return 'B'
        obj=obj.parent
    return 'A'

def identify(folder,info,obs):
    if info.get('count',2)>2:return {}
    entries=[]
    src=folder/'weapons174.json'
    if src.is_file():entries=json.loads(src.read_text(encoding='utf-8-sig'))
    kinds=str(info.get('weapons','')).split('/')
    out={}
    for n,o in obs.items():
        if not n.startswith('MS_Prop') or o.type!='MESH':continue
        role=group(o,obs)
        index='AB'.index(role)
        kind=entries[index].get('kind') if index<len(entries) else (kinds[index].strip() if index<len(kinds) else '')
        if kind in ('NONE','UNKNOWN'):continue
        if not kind:kind='SPEAR' if o.parent and 'Sliding' in o.parent.name else 'SWORD'
        from .measure175 import estimate
        out[role]=estimate(folder,index,kind)
    return out

def interval(root,role,opt,ratio):
    if opt.mode=='NEW':return 1,1,1048574
    if role not in root['actors']:return None
    return root['target_range'][0],root['ms175_first'],root['ms175_last']

def mark(sc,root,report,opt,ratio,created):
    for role,data in report.items():
        if not isinstance(data,dict):continue
        dest=interval(root,role,opt,ratio)
        if not dest:continue
        start,first,last=dest
        for a,b in data.get('bridged',[]):
            lo=max(first,a);hi=min(last,b)
            if lo>hi:continue
            i=start-1+switch_frame(lo-first+1,ratio)
            j=start-2+switch_frame(hi-first+2,ratio)
            if opt.mode!='NEW':j=min(root['target_range'][1],j)
            if j<i:continue
            title='遮挡插值' if data.get('interpolated') else '遮挡补显'
            for pos,word in [(i,'始'),(j,'止')] if i<j else [(i,'')]:
                name=f'MS175 {role} {title} {i}–{j} {word}'
                created.append(sc.timeline_markers.new(name,frame=pos))

def merge_cuts(folder,obs):
    """Track, camera and source action cuts all use source time at this point."""
    import numpy as np
    rigs=[v for v in obs.values() if v.type=='ARMATURE']
    cuts={int(cam['first']) for cam in obs.values() if cam.type=='CAMERA' and 'first' in cam}
    for rig in rigs:
        cuts.update(map(int,rig.get('cuts180',[])))
        path=folder/('take_'+str('ABCD'.index(rig['ms174_role'])))/'track.npz'
        if path.is_file():
            with np.load(path,allow_pickle=False) as data:
                if 'shot_cut' in data:cuts.update((np.flatnonzero(data['shot_cut'])+1).tolist())
    if cuts:
        for rig in rigs:rig['cuts180']=sorted(cuts)

def configure(sc,root,obs,specs,opt,ratio):
    rigs={o['ms174_role']:o for o in obs.values() if o.type=='ARMATURE'}
    handles=[]
    for role,spec in specs.items():
        target=interval(root,role,opt,ratio)
        if not target:continue
        start,first,last=target
        rig=rigs[role] if opt.mode=='NEW' else getattr(opt,role.lower())
        if opt.mode=='NEW':
            pieces=[v for k,v in obs.items() if k.startswith(PROP) and group(v,obs)==role]
        else:pieces=[v for v in root.objects if v.get('ms175_owner')==rig]
        blade=next((o for o in pieces if o.name.startswith('MS_Prop') and o.type=='MESH'),None)
        if not blade:continue
        grip=blade.parent
        if opt.mode=='NEW':
            while grip and not grip.name.startswith('MS Grip'):grip=grip.parent
        if not grip:continue
        if spec['kind']=='SHORT':
            # Do not carry the long-sword tassel into a dagger proxy.
            for obj in pieces:
                if obj.name.startswith('MS_Silk'):
                    for collection in list(obj.users_collection):collection.objects.unlink(obj)
            pieces=[obj for obj in pieces if not obj.name.startswith('MS_Silk')]
        # Insert a neutral frame BELOW tracking constraints but above the sliding socket.
        collection=blade.users_collection[0]
        node=bpy.data.objects.new('MS175 · '+role+' · '+LABEL[spec['kind']],None)
        collection.objects.link(node)
        node.parent=grip
        node.empty_display_size=.0001
        node.rotation_mode='QUATERNION'
        for obj in pieces:
            p=obj
            while p and p.parent!=grip and p.parent!=node:p=p.parent
            if p and p.parent==grip:p.parent=node
        tip=next((o for o in pieces if o.name.startswith('Leaf |')),blade)
        meshes=[o for o in pieces if o.type=='MESH']
        lo=min(float(v[2]) for o in meshes for v in o.bound_box)
        hi=max(float(v[2]) for o in meshes for v in o.bound_box)
        sc.frame_set(start)
        sc.view_layers[0].update()
        b=rig.data.bones
        height=(rig.matrix_world.to_3x3()@(b['head.x'].tail_local-b['foot.l'].head_local)).length
        ref=(hi-lo)*grip.matrix_world.to_scale().z
        if min(height,ref)<1.e-6:raise ValueError('兵器或角色比例异常')
        auto=max(.21,min(1.45,float(spec['ratio'])*height/ref)) if spec.get('ratio') else 1.
        handles.append(node)
        node['ms175_owner']=rig
        node['order180']=1+max((x.get('order180',0) for x in sc.objects
                                if x!=node and x.get('ms175_owner')==rig and 'blade175' in x),default=0)
        node['blade175']=blade
        node['tip175']=tip
        node['role175']=role
        node['kind175']=spec['kind']
        node['base175']=auto
        node['length175']=auto
        node['evidence175']=json.dumps(spec,ensure_ascii=False)
        if spec.get('low') and spec.get('high'):node['limits175']=[spec['low'],spec['high']]
        node['height175']=height
        node['span175']=ref
        node['low175']=lo
        node['high175']=hi
        cuts=[int(v) for v in rigs[role].get('cuts180',[]) if first<=v<=last]
        boundaries=[start-1+switch_frame(x-first+1,ratio) for x in cuts]
        if opt.mode=='NEW' and boundaries:rig['cuts180']=sorted(set(boundaries))
        node['cuts175']=sorted(set([start]+boundaries))
        node['range175']=[start,int(rig.animation_data.action.frame_range[1]) if opt.mode=='NEW' else int(root['target_range'][1])]
        node.id_properties_ui('length175').update(min=.12,max=2.5,soft_min=.2,soft_max=1.6,default=auto,precision=3)
        fc=node.driver_add('scale',2)
        fc.driver.type='AVERAGE'
        var=fc.driver.variables.new();var.name='length';var.type='SINGLE_PROP'
        var.targets[0].id=node;var.targets[0].data_path='["length175"]'
        node.update_tag()
        print('MS175',role,spec,round(auto,3),flush=True)
    root['ms175_specs']=json.dumps(specs,ensure_ascii=False)
    return handles

def selected(c):
    obj=c.active_object
    if not obj:return None
    if obj.get('aim175'):return obj['aim175']
    from .cd29 import controller
    rig=obj.get('rig176') or controller(obj)
    if not rig and obj.type=='MESH':rig=controller(obj.find_armature())
    while obj:
        if 'blade175' in obj:return obj
        obj=obj.parent
    if rig:
        # An overlaid RANGE strip can share an owner and times with a
        # previous weapon. Explicit mesh picks above still have priority.
        f=c.scene.frame_current
        candidates=[n for n in c.scene.objects if 'blade175' in n and n.get('ms175_owner')==rig
                    and n['range175'][0]<=f<=n['range175'][1]]
        return max(candidates,key=lambda n:(n.get('order180',0),n['range175'][0],
                                             -n['range175'][1]),default=None)
    return None

from . import aim175
classes=[aim175.Aim,aim175.Apply,aim175.Drag]
