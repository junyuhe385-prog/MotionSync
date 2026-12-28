"""Local edge tension relief for new CD29 meshes. No topology or weight edits."""
import bpy
import numpy as np

ATTR='ms_rest_edge174'
def attach(mesh):
    data=mesh.data
    if data.attributes.get(ATTR) or data.users!=1:return
    x=np.empty(len(data.vertices)*3,'f')
    data.vertices.foreach_get('co',x)
    ed=np.empty(len(data.edges)*2,np.int32)
    data.edges.foreach_get('vertices',ed)
    a,b=ed.reshape(-1,2).T
    x=x.reshape(-1,3)
    rest=np.linalg.norm(x[a]-x[b],axis=1)
    rest[rest<.00015]=1.e6
    tree=bpy.data.node_groups.new('CD29 · Local tension','GeometryNodeTree')
    tree.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    def node(kind,u,v):
        t=tree.nodes.new(kind)
        t.location=(u*205,v*180)
        return t
    def link(t,i,x):
        if isinstance(x,(float,int)):t.inputs[i].default_value=x
        else:tree.links.new(x,t.inputs[i])
    def math(op,a,b,u,v):
        t=node('ShaderNodeMath',u,v)
        t.operation=op
        link(t,0,a);link(t,1,b)
        return t.outputs[0]
    def vec(op,a,b,u,v):
        t=node('ShaderNodeVectorMath',u,v)
        t.operation=op
        link(t,0,a);link(t,'Scale' if op=='SCALE' else 1,b)
        return t.outputs['Value' if op=='DISTANCE' else 'Vector']
    def edge(val,typ,u,v):
        t=node('GeometryNodeFieldOnDomain',u,v)
        t.data_type=typ;t.domain='EDGE'
        link(t,0,val)
        return t.outputs[0]
    start=node('NodeGroupInput',6,3).outputs[0]
    attr=node('GeometryNodeInputNamedAttribute',0,-1)
    attr.data_type='FLOAT';attr.inputs['Name'].default_value=ATTR
    ev=node('GeometryNodeInputMeshEdgeVertices',0,1)
    a,b=ev.outputs['Position 1'],ev.outputs['Position 2']
    length=vec('DISTANCE',a,b,1,0)
    limit=math('MULTIPLY',attr.outputs[0],1.65,1,-1)
    ratio=math('DIVIDE',limit,length,2,0)
    weight=math('SUBTRACT',1.,ratio,3,0)
    weight.node.use_clamp=True
    # Edge fields are averaged over incident edges on the point domain.
    gain=math('MULTIPLY',weight,2.10,4,0)
    mid=vec('SCALE',vec('ADD',a,b,1,2),.5,2,2)
    weighted=edge(vec('SCALE',mid,gain,5,2),'FLOAT_VECTOR',6,2)
    pos=node('GeometryNodeInputPosition',6,-1).outputs[0]
    ref=vec('SCALE',pos,edge(gain,'FLOAT',6,0),7,0)
    offset=vec('SUBTRACT',weighted,ref,8,1)
    for index in range(2):
        t=node('GeometryNodeSetPosition',9+index,3)
        link(t,'Geometry',start);link(t,'Offset',offset)
        start=t.outputs[0]
    link(node('NodeGroupOutput',11,3),0,start)
    attr=data.attributes.new(ATTR,'FLOAT','EDGE')
    attr.data.foreach_set('value',rest.astype('f'))
    mod=mesh.modifiers.new('CD29 · 局部张力保护','NODES')
    mod.node_group=tree
    tree['ms_strain174']=1

