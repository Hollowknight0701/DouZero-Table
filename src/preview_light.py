import numpy as np, cv2 as c,time
class PaperLight:
    """Preview-only tone curve. Keep black text and avoid clipping white cards."""
    def __init__(self):
        self.ev=None
        self.last=0
        self.level=0
    def update(self,frame):
        small=c.resize(frame,(160,90),interpolation=c.INTER_AREA)
        gray=c.cvtColor(small,c.COLOR_BGR2GRAY)
        neutral=(small.max(2)-small.min(2))<52
        hist=gray[neutral]
        if len(hist)<500:hist=gray.ravel()
        level=float(np.percentile(hist,94))
        # A small white card or patch of glare must not dominate the meter.
        bright=gray[(gray>max(65,level*.72))&neutral]
        if len(bright)>350:
            level=float(np.percentile(bright,67))
        self.level=level
        target=np.clip(np.log2(212/max(1,level)),0,1.35) if level>48 else .35
        now=time.monotonic()
        if self.ev is None:self.ev=float(target)
        elif abs(target-self.ev)>.045:
            self.ev+=(target-self.ev)*(1-np.exp(-(now-self.last)/(.18 if target<self.ev else .38)))
        self.last=now
        return self.ev
    def apply(self,image):
        if not self.ev or self.ev<.02:return image.copy()
        gain=2**self.ev
        # Linear mids, smooth shoulder toward white.
        x=np.arange(256,dtype=float)
        knee=181/gain
        curve=np.where(x<knee,x*gain,181+74*(1-np.exp(-(x-knee)*gain/74)))
        curve=np.maximum(x,curve)
        return c.LUT(image,np.rint(curve).clip(0,255).astype('uint8'))
