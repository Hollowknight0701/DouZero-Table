import cv2 as c,numpy as np
from pathlib import Path
root=Path(__file__).parent
sift=c.SIFT_create(contrastThreshold=.025)
gray=lambda f:c.cvtColor(f,c.COLOR_BGR2GRAY)
with np.load(root/'joker_features.npz') as data:
 refs=[tuple(data[f'{key}{i}'] for key in ('v','p','d','x','y')) for i in range(2)]
 word=data['word']

def faces(f):
 k,d=sift.detectAndCompute(gray(f),None)
 if len(k)<5:return []
 pts=np.float32([p.pt for p in k])
 found=[]
 for g,p,r,ix,iy in refs:
  m=[a for a,b in c.BFMatcher().knnMatch(d,r,k=2) if a.distance<.79*b.distance]
  if len(m)<5:continue
  x=p[[a.trainIdx for a in m]]
  y=pts[[a.queryIdx for a in m]]
  for _ in range(3):
   if len(x)<5:break
   A,I=c.estimateAffinePartial2D(x,y,ransacReprojThreshold=6)
   if A is None or I.sum()<5:break
   good=I.ravel()>0
   spread=c.contourArea(c.convexHull(x[good]))
   x,y=x[~good],y[~good]
   if spread<850 or not .33<np.linalg.norm(A[0,:2])<3:continue
   crop=c.warpAffine(f,A,(168,265),flags=c.INTER_LINEAR|c.WARP_INVERSE_MAP)
   sim=c.matchTemplate(gray(crop)[iy,ix].reshape(40,40),g.reshape(40,40),c.TM_CCOEFF_NORMED)[0,0]
   if sim<.43:continue
   b,g1,r1=crop[iy,ix].astype("float32").T
   mask=(g<np.percentile(g,35))&(g1>25)
   if mask.sum()<20:continue
   chroma=(r1-b)/(r1+b+40)
   val=np.percentile(chroma[mask],92)-np.percentile(chroma[mask],8)
   name='大王' if val>.22 else '小王' if val<.155 else '王待确认'
   poly=c.transform(np.float32([[[-44,-63],[212,-63],[212,325],[-44,325]]]),A)[0]
   found.append((sim,name,poly,val))
 out=[]
 for a in sorted(found,key=lambda a:-a[0]):
  if all(c.pointPolygonTest(b[2],tuple(a[2].mean(0)),False)<0 for b in out):out.append(a)
 return out
def blobs(f):
 g=c.cvtColor(f,c.COLOR_BGR2GRAY)
 ms=c.MSER_create(2,20,900,.65,.1)
 ms.setPass2Only(True)
 _,boxes=ms.detectRegions(255-g)
 pts=[]; taken=np.zeros(g.shape,np.uint8)
 for x,y,w,h in sorted(boxes,key=lambda b:-b[2]*b[3]):
  if 5<=w<=35 and 5<=h<=35 and max(w,h)/min(w,h)<2.6:
   a,b=x+w/2,y+h/2
   if not taken[int(b),int(a)]:
    pts.append((a,b,w,h));c.circle(taken,(int(a),int(b)),8,1,-1)
    if len(pts)>=650:break
 return np.array(pts)

def words(f):
 b=blobs(f)
 if len(b)<4:return []
 p=b[:,:2].astype('float32')
 size=b[:,2:].max(1)
 tree=c.flann_Index(p,dict(algorithm=1,trees=2))
 pairs=[]
 for gap in (4,3):
  for i,a in enumerate(p):
   delta=p-a
   length=np.linalg.norm(delta,axis=1)
   step=length/gap
   ok=(step>11)&(step<39)&(size[i]>.47*step)&(size[i]<1.45*step)&(size>.47*step)&(size<1.45*step)
   for v,l in zip(delta[ok]/gap,step[ok]):
    pairs.append((a,v,l))
 if not pairs:return []
 a,v,l=map(np.asarray,zip(*pairs))
 q=a[:,None,:]+v[:,None,:]*np.arange(5,dtype='float32')[None,:,None]
 idx,dist=tree.knnSearch(q.reshape(-1,2),1,params=dict(checks=16))
 hit=(dist.reshape(-1,5)<(l[:,None]*.24)**2)&(size[idx.reshape(-1,5)]>.4*l[:,None])
 out=[]
 for pt,vec,len1 in zip(q[hit.sum(1)>=4],v[hit.sum(1)>=4],l[hit.sum(1)>=4]):
  x,y=vec/22.6
  A=np.float32([[y,x,pt[0,0]-14*y-16*x],[-x,y,pt[0,1]+14*x-16*y]])
  crop=c.warpAffine(f,A,(28,121),flags=c.INTER_LINEAR|c.WARP_INVERSE_MAP)
  g=gray(crop)
  score=float(c.matchTemplate(g,word,c.TM_CCOEFF_NORMED)[0,0])
  if score<.52:continue
  # Compare ink with adjacent paper separately for each letter.
  votes=[]
  for t in range(5):
   sl=slice(5+22*t,27+22*t)
   patch=crop[sl].astype(float)
   lum=g[sl]
   paper=np.median(patch[lum>=np.percentile(lum,65)],0)
   ink=np.median(patch[lum<=np.percentile(lum,18)],0)
   if paper.mean()<85 or paper.mean()-ink.mean()<8:continue
   rel=ink/(paper+1)
   votes.append(rel[2]-rel[1])
  if len(votes)<3:continue
  val=np.median(votes)
  name='大王' if val>.052 else '小王' if val<.030 else '王待确认'
  poly=c.transform(np.float32([[[0,0],[28,0],[28,121],[0,121]]]),A)[0]
  out.append((score,name,poly,val))
 kept=[]
 for r in sorted(out,key=lambda a:-a[0]):
  if all(np.linalg.norm(r[2].mean(0)-t[2].mean(0))>40 for t in kept):kept.append(r)
 return kept
