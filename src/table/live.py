"""Direct reads from the rolling camera buffer and independent confirmation receipts."""
import threading,time
from collections import deque
import numpy as np
import secrets
from mat import locate,crop

FULL=(0,0,1,1)

def bottom_box(q):
    # The dashed bottom slots are shorter than the physical cards.
    if q is None:return FULL
    lo,hi=q.min(axis=0),q.max(axis=0)
    pad=(hi-lo)*[.15,.59]
    return tuple(np.clip(np.r_[lo-pad,hi+pad],0,1).tolist())

class LiveReader:
    def __init__(self):
        # Only one inference at a time. Never acquire this lock on a click.
        self.lock=threading.Lock()
        self.records=()
    def guard(self,cam,rev,receipt):
        now=time.monotonic()
        if cam.raw is None or now-cam.stamp>1.5:
            raise ValueError('摄像头连接已变化，请重新识别')
        # A click confirms a displayed result, never a later camera frame.
        # The HTTP handler checks both the exact faces and the game revision.
        for version,token,cards,stamp in self.records:
            if rev==version and token==receipt and now-stamp<30:
                return list(cards)
        raise ValueError('识别结果已过期，请重新核对')
    def read(self,cam,rev,stage,box,recognize,force=False,seat=None):
        if box is not None and (not isinstance(box,(list,tuple)) or len(box)!=4 or not all(isinstance(v,(float,int)) and 0<=v<=1 for v in box)):
            raise ValueError('选区无效')
        if cam.raw is None or time.monotonic()-cam.stamp>1.5:return {'waiting':'等待摄像头'}
        if not self.lock.acquire(False):return {'busy':True}
        try:
            frames=list(cam.frames)[-3:]
            if len(frames)<3:return {'waiting':'等待画面'}
            start=time.monotonic()
            mode='manual'
            if box is None:
                box=FULL
                mode='full'
                if stage=='play':
                    quad=locate(frames[-1]).get(seat)
                    if quad is None:
                        return {'waiting':'未定位当前出牌区，请露出桌布白线和区域名称，或拖选当前区域','mode':'missing'}
                    frames=[crop(f,quad,seat) for f in frames]
                    mode='mat'
                elif stage=='bottom':
                    box=bottom_box(locate(frames[-1]).get('bottom'))
                    if box!=FULL:mode='bottom'
            result=recognize(frames,box,stage)
            if result is None:return {'busy':True}  # turn advanced during inference
            now=time.monotonic()
            token=secrets.token_hex(12)
            result.update(mode=mode,receipt=token,ms=round(1000*(now-start)))
            record=(rev,token,tuple(result['cards']),now)
            # One writer publishes immutable snapshots. Keep no JPEG data.
            self.records=(record,)+tuple(v for v in self.records[:31] if v[0]==rev and now-v[3]<30)
            return result
        finally:self.lock.release()
