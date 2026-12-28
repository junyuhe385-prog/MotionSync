import numpy as np,json
def sample(path,names):
 n=144
 u=np.arange(n)*2*np.pi/n
 def rot(a,k):
  R=np.repeat(np.eye(3)[None],n,axis=0);p=(k+1)%3;q=(k+2)%3
  R[:,p,p]=R[:,q,q]=np.cos(a);R[:,p,q]=-np.sin(a);R[:,q,p]=np.sin(a)
  return R
 x=np.zeros((n,19,3));r=np.tile(np.eye(3),(n,19,1,1))
 x[:,0,0]=.1*np.sin(u);x[:,0,2]=.93-.085*np.sin(u)**2
 r[:,0]=rot(.17*np.sin(u),2)
 for j,h in [(1,.17),(2,.23),(3,.16),(4,.13)]:
  r[:,j]=rot((.23+.09*j)*np.sin(u+.1*j),2)@rot(.10*np.cos(u),1)
  x[:,j]=x[:,j-1]+r[:,j,:,2]*h
 for k,side in [(5,1),(9,-1)]:
  r[:,k]=r[:,2];x[:,k]=x[:,2]+r[:,2,:,2]*.11
  x[:,k+1]=x[:,k]+side*r[:,2,:,0]*.185
  phase=u+(np.pi if side<0 else 0)
  reach=(.5+.5*np.sin(phase))**3
  r[:,k+1]=r[:,2]@rot(side*(.13+.28*np.sin(phase)),2)@rot(side*(1.1-2.05*reach),1)
  r[:,k+2]=r[:,k+1]@rot(-side*(.45+1.02*reach),1)@rot(-side*.75,2)
  r[:,k+3]=r[:,k+2]
  for j,h in [(k+1,.32),(k+2,.275)]:x[:,j+1]=x[:,j]+side*h*r[:,j,:,0]
  l=13 if side>0 else 16
  x[:,l]=x[:,0]+r[:,0,:,0]*side*.105;x[:,l+2]=[side*.265,side*.08,.07]
  diff=x[:,l+2]-x[:,l];bend=np.cross(diff,[1,0,0]);bend/=np.linalg.norm(bend,axis=1,keepdims=True)
  x[:,l+1]=x[:,l]+diff/2+bend*np.sqrt(.46**2-(diff**2).sum(1,keepdims=True)/4)
  for j in [l,l+1]:
   axis=(x[:,j+1]-x[:,j])/.46;z=-axis;v=np.cross(z,[1,0,0]);v/=np.linalg.norm(v,axis=1,keepdims=True)
   r[:,j]=np.stack([np.cross(v,z),v,z],2)
 np.savez(path,world_positions=x,world_rots=r,joint_names=names,fps=24.,char_h=1.76,issues=json.dumps([[28,39,'Demo · Left reach'],[100,111,'Demo · Right reach']]))

