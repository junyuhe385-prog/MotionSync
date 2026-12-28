"""R180 isolated vision worker. Adapted from 037d339 motionsync/core/rigid_object.py."""
import json
import math
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np


def one_euro(samples, fps, cutoff=1.5, beta=.03):
    def alpha(freq):
        return 1. / (1. + fps / (2*math.pi*freq))

    # Offline pass in both directions avoids the causal lag of a live filter.
    # Odd extension keeps a constant-velocity endpoint moving through the pad.
    def pass_once(samples):
        out = np.copy(samples)
        speed = np.zeros(4)
        for i in range(1, len(samples)):
            speed += alpha(1.)*((samples[i]-samples[i-1])*fps-speed)
            out[i] = out[i-1]+alpha(cutoff+beta*np.abs(speed))*(samples[i]-out[i-1])
        return out

    pad = min(len(samples)-1, max(2, round(fps*.5)))
    padded = np.pad(samples, ((pad,pad),(0,0)), mode='reflect', reflect_type='odd')
    forward = pass_once(padded)
    backward = pass_once(padded[::-1])[::-1]
    result = .5*(forward+backward)[pad:-pad]
    result[0] = samples[0]
    return result


class Flow:
    def __init__(self, roi, gray):
        self.size = roi[2:]
        self.points = None

    def step(self, prev, gray, pose):
        cx, cy, scale, angle = pose
        p = self.points
        if p is None or len(p) < 12:
            mask = np.zeros_like(prev)
            corners = cv2.boxPoints(((cx, cy), tuple(s*scale for s in self.size), math.degrees(angle)))
            cv2.fillConvexPoly(mask, np.int32(corners), 255)
            p = cv2.goodFeaturesToTrack(prev, 100, .01, 4, mask=mask)
        self.points = None
        if p is None or len(p) < 4:
            return None
        q, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p, None)
        r, back, _ = cv2.calcOpticalFlowPyrLK(gray, prev, q, None)
        good = (st & back).ravel().astype(bool) & (np.linalg.norm((p-r)[:, 0], axis=1) < 1.8)
        if good.sum() < 4:
            return None
        mat, inliers = cv2.estimateAffinePartial2D(p[good], q[good], method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.5)
        if mat is None or inliers.sum() < max(4, good.sum()*.45):
            return None
        ratio = math.hypot(*mat[:, 0])
        turn = math.atan2(mat[1, 0], mat[0, 0])
        if .85 <= ratio <= 1.15 and abs(turn) <= .45:
            self.points = q[good][inliers.ravel() > 0]
            x, y = mat @ [cx, cy, 1.]
            return float(x), float(y), scale*ratio, angle+turn


class Template:
    """Match the original patch in pose-normalized space, refine by ECC."""
    def __init__(self, roi, gray):
        x, y, w, h = roi
        self.factor = max(1., max(w,h)/280.)
        self.size = (round(w/self.factor), round(h/self.factor))
        self.center = np.array(self.size)/2
        self.patch = cv2.resize(gray[y:y+h, x:x+w], self.size, interpolation=cv2.INTER_AREA)
        if min(self.size) < 12 or self.patch.std() < 2:
            raise ValueError("请框选有纹理、宽高适中的区域")

    def step(self, prev, gray, pose):
        cx, cy, scale, angle = pose
        w, h = self.size
        pad = max(36, min(w, h)//2)
        rot = cv2.getRotationMatrix2D((0., 0.), -math.degrees(angle), scale*self.factor)[:, :2]
        offset = np.array([cx, cy]) - rot @ (self.center + pad)
        win = cv2.warpAffine(gray, np.column_stack((rot, offset)), (w+2*pad, h+2*pad),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        scores = cv2.matchTemplate(win, self.patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(scores)
        if score < .35:
            return None
        m = np.float32([[1,0,loc[0]], [0,1,loc[1]]])
        try:
            corr, refined = cv2.findTransformECC(self.patch, win, m.copy(), cv2.MOTION_AFFINE,
                                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 1e-5))
            if corr >= max(score, .65):
                m = refined
        except cv2.error:
            pass  # Failed refinement can still leave a reliable translation.
        a, b = (m[0,0]+m[1,1])/2, (m[1,0]-m[0,1])/2
        ratio, turn = math.hypot(a, b), math.atan2(b, a)
        if .85 <= ratio <= 1.15 and abs(turn) <= .45:
            x, y = offset + rot @ (m[:, :2] @ self.center + m[:, 2])
            return float(x), float(y), scale*ratio, angle+turn


def legacy(cfg):
    cap = cv2.VideoCapture(cfg['video'])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        end = cfg['end'] or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = cfg['start']
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("视频无法读取或帧率无效")
        sign=cfg.get('sign',1)
        if end and end == start:
            raise ValueError("请至少选择两帧")
        if start > 1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, start-1):
            raise ValueError("无法跳到指定视频帧")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("无法读取起始帧")
        h, w = frame.shape[:2]
        roi = cfg['roi']
        if not roi:
            return {'cancelled': True}
        x,y,rw,rh = roi
        if min(x,y)<0 or x+rw>w or y+rh>h or min(rw,rh)<16:
            raise ValueError("选区越界或小于 16 像素")
        prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tracker = {'LK_AFFINE':Flow, 'TEMPLATE':Template}[cfg['method']](roi, prev)
        rows = [(x+rw/2, y+rh/2, 1., 0.)]
        lost = []
        while not end or (end-start)*sign>=len(rows):
            if sign<0:cap.set(1,start-len(rows)-1)
            ok, frame = cap.read()
            if not ok:
                if end:
                    raise ValueError(f"视频在第 {start+len(rows)} 帧解码中断，请调整结束帧")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            pose = tracker.step(prev, gray, rows[-1])
            if pose and 0 <= pose[0] < w and 0 <= pose[1] < h:
                pass
            else:
                lost.append(len(rows))
                pose = rows[-1]
            prev=gray
            rows.append(pose)
        if len(rows) <= len(lost)+1:
            raise ValueError("追踪失败，请框选纹理清晰的物体或更换模式")
        data = np.array(rows)
        if cfg['smooth']:
            data = one_euro(data, fps, cfg['cutoff'], cfg['beta'])
        return dict(fps=fps, width=w, height=h, roi=roi, lost=lost, poses=data.tolist())
    finally:
        cap.release()


def extract(cfg):
    if cfg.get('roi'):return legacy(cfg)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import roi187
    return roi187.run(cfg,legacy)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        result = extract(json.loads((root/'input.json').read_text(encoding='utf8')))
    except Exception as exc:
        traceback.print_exc()
        result = {'error': str(exc)}
    (root/'output.json').write_text(json.dumps(result, allow_nan=False), encoding='utf8')
