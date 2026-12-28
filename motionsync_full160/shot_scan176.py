"""Find editorial boundaries independently of tracked actors. Output 0-based source indices."""
import cv2 as cv,numpy as np,sys,json
cv.setNumThreads(2)
def evidence(a,b):
 sift=cv.SIFT_create(nfeatures=600,contrastThreshold=.018)
 def desc(im):
  im=im.copy();im[:34,:124]=0
  return sift.detectAndCompute(im,None)
 pa,A=desc(a);pb,B=desc(b)
 if A is None or B is None or min(len(A),len(B))<4:return [0,0,0]
 pairs=[(pa[u.queryIdx].pt,pb[u.trainIdx].pt) for u,v in cv.BFMatcher().knnMatch(A,B,k=2) if u.distance<.74*v.distance]
 if len(pairs)<3:return [0,0,0]
 x,y=np.float32(pairs).transpose(1,0,2).copy()
 _,m=cv.estimateAffinePartial2D(x,y,ransacReprojThreshold=3)
 if m is None:return [0,0,0]
 idx=m.ravel()>0
 return [int(idx.sum()),round(float(np.linalg.norm(np.ptp(x[idx],axis=0))) if idx.any() else 0.,1),min(len(A),len(B))]
def scan(path,n):
 cap=cv.VideoCapture(path);fps=cap.get(5);matches={};last=None;changes=[];state=None;features=[];texture=[]
 try:
  for i in range(n):
   ok,img=cap.read()
   if not ok:raise ValueError('Video shorter than timeline at frame %d'%(i+1))
   im=cv.resize(img,(192,108),interpolation=cv.INTER_AREA)
   gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
   texture.append(float(gray.std()))
   if state is None:changes.append(0.);features.append(0.)
   else:
    delta=cv.absdiff(im,state)
    changes.append(float(delta.mean()))
    features.append(float((delta.mean(2)>22).mean()))
   current=cv.resize(cv.cvtColor(img,cv.COLOR_BGR2GRAY),(512,288),interpolation=cv.INTER_AREA)
   if changes[-1]>17 and features[-1]>.24:matches[i]=evidence(last,current)
   last=current;state=im
 finally:cap.release()
 cand=[]
 for i in range(1,n):
  x=changes[i]
  if x<16 or min(texture[i-1:i+1])<5 or features[i]<.22:continue
  other=changes[max(1,i-5):i]+changes[i+1:i+6]
  med=np.median(other or [0]);peak=max([0]+changes[max(1,i-1):i]+changes[i+1:i+2])
  if x>max(med*1.86+4,peak*1.28,18) and (x>=29 or x>3*med+4):cand.append(i)
 raw=set(cand)
 for i in matches:
  if changes[i]>36 and features[i]>.56:raw.add(i)
 return dict(cuts=sorted(raw),matches=matches,delta=changes,area=features,texture=texture,fps=fps)
if __name__=='__main__':
 r=scan(sys.argv[1],int(sys.argv[2]))
 with open(sys.argv[3],'w') as f:json.dump(r,f)


