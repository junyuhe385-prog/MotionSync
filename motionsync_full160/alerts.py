import numpy as np
def review(rots,track,fps):
    """One-based review intervals. Keep alerts separate from measurement validity."""
    rows=[]
    def merge(hits,label,pad):
        if not len(hits):return
        for g in np.split(hits,np.flatnonzero(np.diff(hits)>max(2,round(.25*fps)))+1):
            rows.append([max(1,int(g[0])+1-pad),min(len(rots),int(g[-1])+1+pad),label])
    q=(rots[:-1]*rots[1:]).sum((2,3))
    merge(np.flatnonzero((q<1+2*np.cos(np.deg2rad(100))).any(1))+1,'大角度突变 · 检查旋转',2)
    if 'boxes' in track and len(track['boxes'])==len(rots):
        box=track['boxes']
        for span in (1,max(2,round(.20*fps))):
            if len(box)<=span:continue
            scale=np.maximum(1,np.minimum(box[span:,2],box[:-span,2]))
            gap=np.linalg.norm(box[span:,:2]-box[:-span,:2],axis=1)/scale
            ratio=np.abs(np.log(np.maximum(1,box[span:,2])/np.maximum(1,box[:-span,2])))
            if span==1:hot=(gap>.4)|((gap>.23)&(ratio>.17))
            else:hot=(gap>.32)&(ratio>.32)
            if span==1:cuts=set(np.flatnonzero(hot)+span)
            else:cuts.update(np.flatnonzero(hot)+span)
        merge(np.array(sorted(cuts),int),'疑似切镜或换人 · 核对原片',max(3,round(.55*fps)))
    return sorted(rows)


