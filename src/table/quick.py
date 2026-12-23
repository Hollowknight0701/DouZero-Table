from collections import Counter
import base64
import cv2 as cv
import numpy as np
from poker import PaperLight,jokers,words
from detail import indices,center

def small_scan(frames,model,*,play=False,cancelled=None):
    votes=Counter();samples=[];unsure=False
    size=960 if frames[0].shape[1]>760 else 640
    # Start with the newest frame. Agreement on two frames settles
    # every two-out-of-three vote. Use the third only to resolve differences.
    if play:frames=frames[::-1]
    for frame_index,f in enumerate(frames):
        if cancelled and cancelled():return None
        m=PaperLight();m.update(f)
        js=jokers(f,m.level)
        if not js:
            for score,name,p,v in words(cv.resize(f,None,fx=2.,fy=2.,interpolation=cv.INTER_CUBIC)):
                if score>=.77 and name!='王待确认':js.append((score,name,p/2.,v))
        hits={}
        for score,name,p,v in js:
            if name=='王待确认':unsure=True;continue
            hits[name]=np.r_[p.min(0),p.max(0)]
        boxes=indices(model,f,size)
        if frame_index==0 and (len(boxes)>=5 or any(n[:-1] in ('4','A') for n,_,_ in boxes)):
            size=1120
        elif frame_index==1 and size==1120:
            size=1280
        for label,conf,b in boxes:
            if conf<.45 or any(cv.pointPolygonTest(p,tuple(center(b)),True)>=-4 for _,_,p,_ in js):continue
            hits.setdefault(label,b)
        samples.append((f,hits,m))
        votes.update(hits.keys())
        if play and frame_index==1 and hits.keys()==samples[0][1].keys() and not unsure:
            break
    ids={n for n in votes if votes[n]>=2}
    f,hits,m=min(samples,key=lambda item:len(ids^set(item[1])))
    out=m.apply(f)
    for n,b in hits.items():
        if n in ids:cv.rectangle(out,tuple(b[:2].astype(int)),tuple(b[2:].astype(int)),(115,255,150),2)
    order=sorted(ids,key=lambda n:next(b[n][0] for _,b,_ in samples if n in b))
    return dict(cards=order,weak=sorted(set(votes)-ids),unsure=unsure,ordered=True,partial=any(v<len(samples) for v in votes.values()),image=base64.b64encode(cv.imencode('.jpg',out)[1]).decode())
