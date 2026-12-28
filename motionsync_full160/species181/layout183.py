"""Optional group staging for similar-sized quadrupeds. Blender-free, no model calls."""
import math
from statistics import median


def anchors(job):
    tracks = job.get('tracks', [])
    if job.get('species') != 'QUADRUPED' or len(tracks)<2 or job.get('calibration'):
        return []
    n=len(tracks[0]['valid'])
    cuts=sorted({0,n}|{c-1 for c in job['cuts'] if 1<=c<=n})
    result=[]
    for start,stop in zip(cuts,cuts[1:]):
        # Use an early co-visible window rather than changing the formation
        # on every detection. Preserve travel and support within each shot.
        votes=[]
        for i in range(start,stop):
            if not all(t['valid'][i] for t in tracks):
                continue
            boxes=[t['boxes'][i] for t in tracks]
            heights=[v-y for x,y,u,v in boxes]
            h=median(heights)
            if min(heights)<.52*h or max(heights)>1.75*h or h<8:
                continue
            x=[(l+r)*.5 for l,_,r,_ in boxes]
            if min(b-a for a,b in zip(sorted(x),sorted(x)[1:]))<.42*h:
                continue
            if votes and i-votes[0][0]>.45*job['fps']:
                votes=[]
            votes.append((i,x,[q[3] for q in boxes],h))
            if len(votes)>=max(5,round(.24*job['fps'])):
                break
        if len(votes)<4:
            continue
        span=median(row[3] for row in votes)
        positions=[]
        for j in range(len(tracks)):
            # Screen X is world +Y. Screen bottom provides only a weak depth cue.
            lateral=median((row[1][j]-sum(row[1])/len(tracks))/span for row in votes)
            depth=median((row[2][j]-median(row[2]))/span for row in votes)
            # Box height includes the head above the hips. Use a conservative
            # whole-body to hip ratio, with no inferred change in bone size.
            positions.append([max(-.7,min(.7,2*depth)),1.28*lateral])
        if len(tracks)==2:
            # First-frame feet often vanish in grass. For a crossing only,
            # prefer near-pass lower edges if their depth order is persistent.
            pairs=[]
            for i in range(start,stop):
                if not all(t['valid'][i] for t in tracks):
                    continue
                one,two=(t['boxes'][i] for t in tracks)
                dx=(one[0]+one[2]-two[0]-two[2])*.5/span
                if abs(dx)<.4 or min(one[3]-one[1],two[3]-two[1])<.58*span:
                    continue
                pairs.append((dx,(one[3]-two[3])/span))
            if (sum(x>.6 for x,_ in pairs)>=5 and sum(x<-.6 for x,_ in pairs)>=5):
                close=sorted(pairs,key=lambda t:abs(t[0]))[:max(8,len(pairs)//4)]
                dz=median(y for x,y in close)
                if abs(dz)>.17 and sum(y*dz>0 for x,y in close)>=.8*len(close):
                    positions[0][0]=max(-.68,min(.68,dz))
                    positions[1][0]=-positions[0][0]
        refs=[row[0] for row in votes]
        if len(tracks)>=3:
            # Use a longer baseline if the whole formation holds still.
            steady=[]
            for i in range(start,stop):
                if all(t['valid'][i] for t in tracks):
                    xs=[.5*(t['boxes'][i][0]+t['boxes'][i][2]) for t in tracks]
                    avg=sum(xs)/len(xs)
                    if all(abs((x-avg)/span-pos[1]/1.28)<.18 for x,pos in zip(xs,positions)):
                        steady.append(i)
            if len(steady)>.8*(stop-start):
                refs=steady
        result.append(dict(start=start,stop=stop,refs=refs,xy=positions))
    return result


def apply(motion, layout, index, profile):
    """Return an isolated copy with a constant ground-plane translation per shot."""
    import copy
    data=copy.deepcopy(motion)
    frames=data['frames']
    ref=profile['bones']['CTR_gravity_b']['head'][2]
    basis=profile['bones']['CTR_root']['matrix']
    count=0
    for row in layout:
        a,b=row['start'],row['stop']
        if not 0<=a<b<=len(frames) or not 0<=index<len(row['xy']):
            raise ValueError('站位记录与动作不匹配')
        if any(f.get('cut') for f in frames[a+1:b]):
            raise ValueError('站位范围越过切镜')
        coords=row['xy'][index]
        if len(coords)!=2 or any(not math.isfinite(x) or abs(x)>30 for x in coords):
            raise ValueError('同框间距异常')
        points=[frames[i]['location']['CTR_root'] for i in row['refs']
                if a<=i<b and frames[i].get('observed',True)]
        if len(points)<3:
            continue
        offset=[ref*coords[j]-median(sum(basis[j][k]*v[k] for k in range(3))
                                    for v in points) for j in range(2)]
        delta=[sum(basis[j][k]*offset[j] for j in range(2)) for k in range(3)]
        for f in frames[a:b]:
            loc=f['location']['CTR_root']
            f['location']['CTR_root']=[v+d for v,d in zip(loc,delta)]
        count+=1
    if not count:
        raise ValueError('没有可靠同框片段，请关闭相对站位后写入')
    return data


def repel(frames, margin=0.0):
    """Least-norm per-shot X translations preserving depth order and screen Y.
    Every box is (min_x,max_x,min_y,max_y). Solve at most six inequalities.
    """
    n=len(frames[0])
    if not 1<=n<=4 or any(len(f)!=n or any(not all(map(math.isfinite,b)) or
            b[1]<b[0] or b[3]<b[2] for b in f) for f in frames):
        raise ValueError('无效的同框包围盒')
    order=sorted(range(n),key=lambda i:median(f[i][0]+f[i][1] for f in frames))
    edges=[]
    for k,j in enumerate(order):
        for i in order[:k]:
            need=[f[i][1]-f[j][0]+margin for f in frames
                  if f[i][2]<f[j][3] and f[j][2]<f[i][3]]
            if need: edges.append((i,j,max(need)))
    shift=[0.]*n
    # Dual coordinate projection keeps the centroid fixed, including chains.
    force=[0.]*len(edges)
    for _ in range(80):
        change=0.
        for k,(i,j,d) in enumerate(edges):
            step=max(-force[k],(d+shift[i]-shift[j])*.5)
            force[k]+=step
            shift[i]-=step
            shift[j]+=step
            change=max(change,abs(step))
        if change<1e-9:break
    return shift


def against_fixed(frames, margin=0.):
    """Closest constant offset outside the open union of forbidden X intervals."""
    intervals=[]
    for box,*others in frames:
        for other in others:
            if box[2]<other[3] and other[2]<box[3]:
                intervals.append((other[0]-box[1]-margin,other[1]-box[0]+margin))
    union=[]
    for a,b in sorted(intervals):
        if union and a<union[-1][1]:
            union[-1][1]=max(union[-1][1],b)
        else:
            union.append([a,b])
    return next((min(pair,key=abs) for pair in union if pair[0]<0<pair[1]),0.)
