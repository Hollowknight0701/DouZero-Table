"""Register the printed mat. Anchors are local SIFT descriptors of the labels only."""
from pathlib import Path
import cv2 as cv
import numpy as np

NAMES=('left','right','self','bottom')
with np.load(Path(__file__).with_name('mat.npz')) as bank:
    REFERENCES=[(bank[f'p{i}'],bank[f'd{i}'].astype('float32'),bank[f'q{i}']) for i in range(len(bank.files)//3)]

def support(lines,quads):
    # Sample each printed edge, avoiding the rounded corners. A white card's
    # interior does not count: lines must contrast with their surroundings.
    q=quads[..., :3,:,:]/1.6
    t=np.linspace(.09,.91,32,dtype=np.float32)[:,None]
    pts=q[...,None,:]*(1-t)+np.roll(q,-1,axis=-2)[...,None,:]*t
    x,y=np.moveaxis(np.rint(pts).astype(np.int32),-1,0)
    inside=(x>=0)&(x<800)&(y>=0)&(y<450)
    return (inside & (lines[y.clip(0,449),x.clip(0,799)]>18)).mean(-1)

def from_lines(gray,lines):
    # Cards may obscure all three labels. Match collinear fragments of the
    # long borders, validating each hypothesis on the other printed edges.
    segments=cv.createLineSegmentDetector().detect(gray)[0]
    if segments is None:return None
    x,y,u,v=segments.reshape(-1,4).T
    strokes=np.zeros_like(gray)
    for x1,y1,x2,y2 in np.rint(segments.reshape(-1,4)[np.hypot(x-u,y-v)>42]).astype(int):
        cv.line(strokes,(x1,y1),(x2,y2),255,11)
    lines=cv.bitwise_and(lines,strokes)
    keep=(abs(x-u)>55)&(abs(y-v)<.35*abs(x-u))
    if keep.sum()<3:return None
    idx=np.flatnonzero(keep)[np.argsort(-abs(x-u)[keep])[:48]]
    a,b=(x+1j*y)[idx],(u+1j*v)[idx]
    start,end=np.where(a.real<b.real,a,b),np.where(a.real<b.real,b,a)
    unit=(end-start)/abs(end-start)
    span=end[None,:]-start[:,None]
    i,j=np.where((span.real>245)&(abs((span/unit[:,None]).imag)<12)&
                 (abs((span/unit[None,:]).imag)<12))
    if not len(i):return None
    # Allow for rounded corners where each straight line ends a little early.
    left=(start[i]-6*unit[i])*1.6
    right=(end[j]+6*unit[j])*1.6
    best=.39
    result=None
    for _,_,q in REFERENCES:
        z=q[:,:,0]+1j*q[:,:,1]
        for lo,hi in [(z[0,0],z[1,1]),(z[0,3],z[1,2]),(z[2,0],z[2,1]),(z[2,3],z[2,2])]:
            factor=(right-left)/(hi-lo)
            valid=(abs(factor)>.68)&(abs(factor)<1.42)
            if not valid.any():continue
            m=(z-lo)*factor[valid,None,None]+left[valid,None,None]
            guesses=np.stack([m.real,m.imag],axis=-1).astype(np.float32)
            scores=support(lines,guesses)
            for k in np.argsort(-scores.mean((1,2)))[:3]:
                edges=scores[k]
                if edges.mean()<=best:break
                if (edges[:,1::2]>.42).sum()<4 or (edges[:,::2]>.24).sum()<3:continue
                if edges.max(1).min()<.38:continue
                best=edges.mean()
                result=guesses[k]
    return result

def visible_regions(regions):
    found={}
    if regions is None:return found
    for name,q in zip(NAMES,regions):
        area=cv.contourArea(q)
        visible=cv.intersectConvexConvex(q,np.float32([[0,0],[1280,0],[1280,720],[0,720]]))[0]
        if visible>=.89*area:
            found[name]=q/np.float32([1280,720])
    return found

def locate(frame):
    if frame is None:return {}
    gray=cv.cvtColor(cv.resize(frame,(800,450),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
    pts,desc=cv.SIFT_create(contrastThreshold=.025).detectAndCompute(gray,None)

    target=np.float32([v.pt for v in pts])*1.6
    lines=cv.dilate(cv.subtract(gray,cv.blur(gray,(13,13))),np.ones((9,9),np.uint8))
    best=0
    result=None
    for source,ref,quads in REFERENCES:
        if len(pts)<8:break
        pairs=[(a.queryIdx,a.trainIdx) for a,b in cv.BFMatcher().knnMatch(ref,desc,k=2) if a.distance<.79*b.distance]
        if len(pairs)<8:continue
        i,j=np.int32(pairs).T
        matrix,ok=cv.estimateAffinePartial2D(source[i],target[j],ransacReprojThreshold=7)
        if matrix is None or ok.sum()<8:continue
        scale=np.linalg.norm(matrix[0,:2])
        if not .65<scale<1.46 or matrix[0,0]<.86*scale:continue
        # The three labels share 出牌区. A match to those characters alone
        # must also agree with the outlines of several seats.
        regions=cv.transform(quads,matrix)
        edges=support(lines,regions)
        if (edges.max(axis=1)>.38).sum()<2 or (edges>.32).sum()<3:continue
        score=edges.mean()+.12*min(1,ok.sum()/80)
        if score<=best:continue
        best=score
        result=regions
    if result is None:result=from_lines(gray,lines)
    return visible_regions(result)

# In rectified coordinates the printed frame is 174 px high. A label and
# the gap above the outline occupy ~48 px. Leave room for tilted corners.
PLAY_HEIGHT=174
PLAY_MARGIN=round(PLAY_HEIGHT*.36)

def trim_spill(roi,pad):
    """Suppress the extra strip wherever the white border separates it from play."""
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    white=.79*np.percentile(gray[::4,::4],98)
    for band,g in ((roi,gray),(roi[::-1],gray[::-1])):
        # Compare each short segment with its immediate surroundings on
        # both sides. A card covering the line keeps its overhanging corner
        # even when its paper is darker than the lettering on the mat.
        stripe=cv.blur(g[pad-26:pad+27],(11,2)).astype(np.int16)
        contrast=stripe[8:-8]-np.maximum(stripe[:-16],stripe[16:])
        # A printed border continues horizontally. Short strokes in a
        # picture card must not be mistaken for that border.
        ridge=(contrast>20).astype(np.uint8)
        ridge=cv.dilate(ridge,np.ones((5,1),np.uint8))
        ridge=cv.morphologyEx(ridge,cv.MORPH_CLOSE,np.ones((1,9),np.uint8))
        ridge=cv.morphologyEx(ridge,cv.MORPH_OPEN,np.ones((1,55),np.uint8))
        line=ridge.max(0,keepdims=True)
        # A bright playing card beside a visible line can appear to extend
        # the stripe through its own lettering. Protect the paper behind it.
        paper=(g[pad+6:pad+45]>white).astype(np.uint8)
        paper=cv.morphologyEx(paper,cv.MORPH_OPEN,np.ones((7,7),np.uint8))
        line[:,paper.sum(0)>=15]=0
        # Leave space for a tilted card whose corner goes past its footprint.
        exposed=cv.erode(line,np.ones((1,43),np.uint8))[0]
        band[:pad,exposed!=0]=(80,90,85)
    return roi

def crop(frame,quad,seat):
    # Keep registration on the printed outline. Offset the destination,
    # preserving the card scale and extending along the mat's vertical axis.
    h,w=frame.shape[:2]
    src=quad*np.float32([w,h])
    a=810 if seat=='self' else 552
    pad=PLAY_MARGIN if seat in ('left','right','self') else 0
    end=pad+PLAY_HEIGHT-1
    dest=np.float32([[0,pad],[a-1,pad],[a-1,end],[0,end]])
    roi=cv.warpPerspective(frame,cv.getPerspectiveTransform(src,dest),
                           (a,PLAY_HEIGHT+2*pad),borderValue=(80,90,85))
    return trim_spill(roi,pad) if pad else roi

