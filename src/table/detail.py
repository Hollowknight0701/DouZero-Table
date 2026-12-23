"""Read small card indices without downscaling a whole table to 640 pixels."""
from collections import Counter, defaultdict
import base64
import numpy as np
import cv2 as cv
from poker import PaperLight, jokers,words

def card_strip(f):
    h,w=f.shape[:2]
    g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    t=max(85,float(np.percentile(g,92))*.74)
    mask=((g>t)&(f.max(2)-f.min(2)<60)).astype('uint8')
    mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((9,9),np.uint8))
    # Use broad rows of light paper, ignoring isolated mat text.
    ids=np.flatnonzero(mask.mean(1)>.14)
    if len(ids)<60:return None
    y0,y1=max(0,int(ids.min())-65),min(h,int(ids.max())+66)
    if y1-y0>.86*h:return None
    return y0,y1

def indices(model,f,size):
    r=model.predict(f,conf=.38,imgsz=size,agnostic_nms=True,iou=.47,verbose=False)[0]
    return [(r.names[int(b.cls[0])],float(b.conf[0]),np.array(b.xyxy[0].tolist())) for b in r.boxes]

def center(b):return (b[:2]+b[2:])/2

def match(a,b):
    return np.linalg.norm(center(a)-center(b))<max(9,.41*min(a[3]-a[1],b[3]-b[1]))

def read_strip(frames,model,box,stage):
    h,w=frames[0].shape[:2]
    x,y,a,b=[int(min(1,max(0,float(v)))*scale) for v,scale in zip(box,[w,h,w,h])]
    if a-x<65 or b-y<65:raise ValueError('选区太小，请重新框选')
    rois=[f[y:b,x:a] for f in frames]
    strip=card_strip(rois[1])
    if strip:
        rois=[f[strip[0]:strip[1]] for f in rois]
    hh,ww=rois[1].shape[:2]
    if ww<640 or hh<90:return None
    probe=indices(model,rois[1],960)
    heights=[b[3]-b[1] for _,_,b in probe]
    if heights and np.median(heights)>74:return None
    if not heights and hh>480:return None
    if not heights and not strip and stage!='hand':return None
    tracks=[]
    ambiguous=False
    for i,f in enumerate(rois):
        primary=probe if i==1 else indices(model,f,960)
        high=indices(model,f,1600 if ww>=1000 else 1280)
        meter=PaperLight();meter.update(f)
        js=jokers(f,meter.level)
        scale=1.8
        big=cv.resize(f,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
        for score,n,p,v in words(big):
            if score<.76 or n=='王待确认':continue
            p=p/scale
            if all(cv.pointPolygonTest(q[2],tuple(map(float,p.mean(0))),True)<-12 for q in js):
                js.append((score,n,p,v))
        hits=[]
        for score,n,p,v in js:
            if n=='王待确认':
                ambiguous=True
                continue
            hits.append((n,float(score),np.r_[p.min(0),p.max(0)],2))
        for k,items in enumerate((primary,high)):
            for name,conf,bb in items:
                if any(cv.pointPolygonTest(q[2],tuple(center(bb)),True)>=-4 for q in js if q[1]!='王待确认'):continue
                hits.append((name,conf,bb,k))
        for name,conf,bb,k in hits:
            tr=next((tr for tr in tracks if match(tr[0],bb)),None)
            if tr is None:
                tr=(bb,{})
                tracks.append(tr)
            if (i,k) not in tr[1] or tr[1][i,k][1]<conf:tr[1][i,k]=(name,conf,bb)
    found={};weak=set();partial=False
    for bb,entries in tracks:
        score=Counter();seen=defaultdict(set)
        for (i,k),(n,conf,_) in entries.items():
            score[n]+=conf
            seen[n].add(i)
        n=score.most_common(1)[0][0]
        if len(seen[n])<2 or score[n]<.96:
            weak.add(n);continue
        quality=score[n]
        if len(seen[n])<3 or len(score)>1:partial=True
        chosen=np.median([item[2] for item in entries.values() if item[0]==n],axis=0)
        if n not in found or quality>found[n][0]:found[n]=(quality,chosen)
    order=sorted(found,key=lambda n:center(found[n][1])[0])
    light=PaperLight();light.update(rois[1]);img=light.apply(rois[1])
    img=cv.copyMakeBorder(img,40,0,0,0,cv.BORDER_CONSTANT,value=(28,54,46))
    for j,n in enumerate(order):
        x1,y1,x2,y2=np.rint(found[n][1]).astype(int)
        col=(85,225,250) if n.endswith('王') else (140,255,140)
        cv.rectangle(img,(x1,y1+40),(x2,y2+40),col,2)
        cx=max(12,min(ww-15,(x1+x2)//2))
        cy=max(15,y1+25)
        cv.circle(img,(cx,cy),12,col,-1)
        cv.putText(img,str(j+1),(cx-(5 if j<9 else 9),cy+5),0,.46,(20,34,32),1,cv.LINE_AA)
    return dict(cards=order,weak=sorted(weak-set(order)),unsure=ambiguous,partial=partial,
        image=base64.b64encode(cv.imencode('.jpg',img,[cv.IMWRITE_JPEG_QUALITY,92])[1]).decode(),ordered=True)
