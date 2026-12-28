"""Optional shot-local refinement using the detector's boxes and thumbnails."""
import cv2 as cv
import numpy as np


def separate(row, minimum=.08):
    """Keep spatially distinct, confident observations for automatic seeding."""
    keep = []
    def area(b):
        return (b[2]-b[0])*(b[3]-b[1])
    for box in sorted(row, key=area, reverse=True):
        if box[4] < minimum:
            continue
        for other in keep:
            overlap = np.maximum(0, np.minimum(box[2:4], other[2:4]) -
                                 np.maximum(box[:2], other[:2]))
            if overlap.prod() > .60*area(box):
                break
        else:
            keep.append(box)
    return keep


def cast_limit(d, requested):
    # A head inside its body can be detected as a second animal for many frames.
    # A single independent false detection must not create a whole second rig.
    counts = np.array([len(separate(row['QUADRUPED'])) for row in d['detections']])
    edges = [c-1 for c in d['cuts']] + [len(counts)]
    votes = max(2, round(.12*d['fps']))
    for k in range(requested, 1, -1):
        ids = []
        for a,b in zip(edges, edges[1:]):
            good = np.flatnonzero(counts[a:b] >= k) + a
            if len(good) >= min(votes,b-a):
                ids.extend(good.tolist())
        if ids:
            return k, ids
    return 1, []


def background(thumb, size, cuts):
    """Robust screen translation, reset at cuts. Abstain on weak texture."""
    delta = np.zeros((len(thumb),2))
    scale = np.array(size)/thumb.shape[1:][::-1]
    for i in range(1,len(thumb)):
        if i+1 in cuts:
            continue
        a,b = thumb[i-1],thumb[i]
        pts = cv.goodFeaturesToTrack(a,100,.01,4)
        if pts is None or len(pts)<10:
            continue
        q,valid,_ = cv.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(11,11),maxLevel=2)
        flow = (q-pts)[valid.ravel()==1,0]
        if len(flow)<10:
            continue
        v = np.median(flow,axis=0)
        good = np.linalg.norm(flow-v,axis=1)<1.2
        if good.mean()>.58 and np.max(np.abs(v))<14:
            delta[i] = np.median(flow[good],axis=0)*scale
    return delta


def assign(costs, miss=1.12):
    """Minimum-cost independent assignment with one private skip per actor."""
    # Process detections one at a time. Only 2**4 possible actor subsets.
    best = {0:(0.,[-1]*len(costs))}
    for j,col in enumerate(costs.T):
        for mask,(old,ids) in list(best.items()):
            for k,value in enumerate(col):
                if mask & (1<<k) or value>=miss:
                    continue
                key = mask | (1<<k)
                total = old+value-miss
                if key not in best or total < best[key][0]:
                    choice = ids.copy()
                    choice[k] = j
                    best[key] = total, choice
    return min(best.values(),key=lambda entry:entry[0])[1]


def recover(d, tracks, anchors, thumb):
    """Only challenge poor multi-animal shots. Preserve reliable shots and manual seeds."""
    n = len(d['detections'])
    if len(tracks)<2:
        return
    shift = None
    cuts = [c-1 for c in d['cuts']] + [n]
    for frame,seeds in anchors:
        f = frame-d['first']
        a,b = next((a,b) for a,b in zip(cuts,cuts[1:]) if a<=f<b)
        if min(sum(t['valid'][a:b]) for t in tracks)>=.80*(b-a):
            continue
        if shift is None:
            shift = background(thumb,d['size'],d['cuts'])
        init = np.asarray(seeds,float)
        size = np.maximum(6,init[:,2:4]-init[:,:2])
        new = [dict(valid=[False]*n,boxes=list(t['boxes'])) for t in tracks]
        for j,t in enumerate(new):
            t['valid'][f]=True
            t['boxes'][f]=seeds[j][:4]
        for step,end in ((1,b),(-1,a-1)):
            mid = (init[:,:2]+init[:,2:4])*.5
            vel = np.zeros_like(mid)
            wh = size.copy()
            gap = np.zeros(len(new),int)
            color = init[:,5:8].copy()
            for i in range(f+step,end,step):
                pan = step*shift[max(i,i-step)]
                predict = mid+pan+vel
                boxes = np.asarray(d['detections'][i]['QUADRUPED'],float)
                choices = [-1]*len(new)
                if len(boxes):
                    cen = (boxes[:,:2]+boxes[:,2:4])*.5
                    dims = np.maximum(5,boxes[:,2:4]-boxes[:,:2])
                    costs = []
                    for j in range(len(new)):
                        ratio = dims/wh[j]
                        scale = np.abs(np.log(ratio)).sum(1)
                        shape = np.abs(np.log((dims[:,0]/dims[:,1])/(size[j,0]/size[j,1])))
                        dist = np.linalg.norm((cen-predict[j])/np.maximum(wh[j],.7*size[j]),axis=1)
                        chroma = np.mean(np.abs(boxes[:,5:8]-color[j]),axis=1)/100
                        tolerance = min(1.6,.56+.106*gap[j])
                        cost = .55*dist/tolerance+.24*scale+.23*shape+.42*chroma-.25*boxes[:,4]
                        cost[(dist>tolerance)|(scale>1.62)|(shape>1.26)|(chroma>.9)] = np.inf
                        costs.append(cost)
                    choices = assign(np.array(costs))
                for j,k in enumerate(choices):
                    if k<0:
                        gap[j]+=1
                        mid[j]=predict[j]
                        vel[j]*=.87
                        continue
                    residual = cen[k]-predict[j]
                    vel[j] = .84*vel[j]+.23*residual/(1+gap[j])
                    mid[j] = cen[k]
                    wh[j] = .8*wh[j]+.2*dims[k]
                    color[j] = .9*color[j]+.1*boxes[k,5:8]
                    gap[j]=0
                    new[j]['valid'][i]=True
                    new[j]['boxes'][i]=boxes[k,:4].astype(int).tolist()
        # A merged body or a head inside another box is not independent
        # evidence. Keep the better supported track and bridge the other.
        spans = []
        for tr in new:
            boxes = np.asarray(tr['boxes'][a:b],float)
            dim = boxes[:,2:]-boxes[:,:2]
            spans.append(np.percentile(dim[np.asarray(tr['valid'][a:b])],75,axis=0))
        for i in range(a,b):
            if i==f:
                continue
            accepted=[]
            def mismatch(j):
                box=new[j]['boxes'][i]
                dims=np.subtract(box[2:4],box[:2])
                change=np.log(np.maximum(1,dims)/spans[j])
                return np.abs(change).sum()+.6*abs(change[0]-change[1])
            for j in sorted((j for j,t in enumerate(new) if t['valid'][i]), key=mismatch):
                box=new[j]['boxes'][i]
                area=np.prod(np.subtract(box[2:],box[:2]))
                for other in accepted:
                    overlap=np.maximum(0,np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2]))
                    smaller=min(area,np.prod(np.subtract(other[2:],other[:2])))
                    if overlap.prod()>.63*smaller:
                        new[j]['valid'][i]=False
                        break
                else:
                    accepted.append(box)
        counts = np.array([sum(t['valid'][a:b]) for t in tracks])
        found = np.array([sum(t['valid'][a:b]) for t in new])
        if found.sum()<=counts.sum() or np.any(found<.85*counts):
            continue
        for dst,src in zip(tracks,new):
            for attr in ('boxes','valid'):
                dst[attr][a:b] = src[attr][a:b]
            dst.setdefault('recovery_shots',[]).append([a+1,b])
            dst['background_dx'] = shift[:,0].tolist()
