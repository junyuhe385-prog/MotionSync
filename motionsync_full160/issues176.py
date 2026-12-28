"""Read existing hints at draw time. Only scan evaluated poses on request."""
import bpy
import re
import json
from . import skinreview
COLORS=((.08,.43,1.,1.),(1.,.50,.04,1.),(.96,.07,.10,1.),(.10,.85,.47,1.))
MARK=re.compile(r'^MS175 ([A-D]) (遮挡插值|遮挡补显) (-?\d+)–(-?\d+)')
def rows(sc):
    result=set()
    for m in sc.timeline_markers:
        hit=MARK.match(m.name)
        if hit:result.add((int(hit[3]),int(hit[4]),0,hit[1]+' '+hit[2]))
        elif m.name.startswith('Support /'):result.add((m.frame,m.frame,1,'支撑异常'))
        elif m.name.startswith('Mesh overlap /'):result.add((m.frame,m.frame,2,'网格交叠'))
    for r in sc.objects:
        if 'review177' in r:
            try:
                role=r.get('role175','')
                for a,b in json.loads(r['review177']):result.add((a,b,1,role+' 握持待确认'))
            except (TypeError,ValueError):pass
        if r.type!='ARMATURE':continue
        label=r.get('ms174_role') or r.name
        if 'healed177' in r:
            from .auto177 import spans
            for a,b in spans(json.loads(r['healed177'])):result.add((a,b,3,label+' 副手已自动吸合'))
        if r.get('ms_cd29'):
            for lo,hi in (skinreview.read(r) or {}).get('risk',[]):
                result.add((lo,hi,2,label+' 蒙皮拉伸'))
        if 'risk176' in r:
            try:
                for a,b,msg in json.loads(r['risk176']):result.add((int(a),int(b),1,label+' '+str(msg)))
            except (ValueError,TypeError):pass
    return sorted(result)

def flag(ranges,key,f):
    prev=ranges.setdefault(key,[])
    if prev and prev[-1][1]==f-1:prev[-1][1]=f
    else:prev.append([f,f])
def scan(c):
    from . import quick176 as q, aim175 as aim, grip176 as grip, body176 as body
    sc=c.scene;f=sc.frame_current;rig=q.rig_of(c)
    if not rig:raise ValueError('请选择要复核的角色')
    start,end=q.bounds(sc,rig,f)
    groups={};h=q.height(rig)
    poles=[o for o in sc.objects if o.get('kind175')=='SPEAR' and o.get('ms175_owner')==rig]
    feet=[]
    try:
        for t in range(start,end+1):
            sc.frame_set(t)
            feet.append([body.point(rig,'F'+side,h)/h for side in 'lr'])
            for node in poles:
                if not aim.active(node,t):continue
                from .auto177 import frame_info,TWO
                state=frame_info(node,t)
                if state is not None and state[0]!=TWO:continue
                a,b=aim.endpoints(node)
                side='r' if aim.capture(node,rig,1.)[3]=='l' else 'l'
                x=grip.palm(rig,side)
                if (x-a.lerp(b,aim.along(x,a,b))).length/h>.03:flag(groups,'副手离杆',t)
    finally:sc.frame_set(f)
    import numpy as np
    if len(feet)>2:
        world=np.array(feet)
        floor=np.percentile(world[:,:,2],8)
        speed=np.linalg.norm(np.diff(world[:,:,:2],axis=0),axis=2)*sc.render.fps/sc.render.fps_base
        support=(world[:,:,2]<floor+.027)
        suspect=support[:-1]&support[1:]&(speed>.055)&(speed<.75)
        for side,key in enumerate(('左脚疑似滑移','右脚疑似滑移')):
            for i in np.flatnonzero(suspect[:,side]):
                if suspect[max(0,i-1):i+2,side].sum()>1:flag(groups,key,int(start+i+1))
    saved=[]
    for a,b,key in json.loads(rig.get('risk176','[]')):
        if a<start:saved.append([a,min(start-1,b),key])
        if b>end:saved.append([max(end+1,a),b,key])
    saved.extend([a,b,key] for key,spans in groups.items() for a,b in spans)
    rig['risk176']=json.dumps(saved,ensure_ascii=False)
    return sum(len(v) for v in groups.values())

class Navigate(bpy.types.Operator):
    bl_idname='msfull160.navigate176'
    bl_label='局部问题导航'
    mode:bpy.props.EnumProperty(items=[(k,k,'') for k in ('PREV','NEXT','SCAN')])
    def execute(self,c):
        try:
            if self.mode=='SCAN':
                count=scan(c)
                self.report({'INFO'},f'本镜发现 {count} 段疑似滑移或脱杆')
            else:
                sc=c.scene
                f=sc.frame_current
                data=rows(sc)
                if not data:raise ValueError('没有已标记的区间')
                if self.mode=='NEXT':row=next((v for v in data if v[0]>f),data[0])
                else:row=next((v for v in reversed(data) if v[0]<f),data[-1])
                sc.frame_set(row[0])
                self.report({'INFO'},f'{row[3]} · {row[0]}–{row[1]}')
            for area in c.screen.areas if c.screen else []:area.tag_redraw()
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
