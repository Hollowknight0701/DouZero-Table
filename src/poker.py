import os
from vision import c,np,root,faces,words
# The table ships with local weights. Avoid DNS checks and runtime installs.
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['YOLO_CONFIG_DIR']=str(root.parent/'data'/'yolo')
os.environ['YOLO_VERBOSE']='false'
import detect_v2 as d
c.setNumThreads(4)
jm=d.YOLO(d.DEFAULT_JOKER_W)
def jokers(f,level=None):
 found=faces(f)
 boxes=None
 candidates=words(f)
 # Recover dim corner lettering separately. Keep primary classifications.
 if level is not None and 35<level<116:
  corrected=c.convertScaleAbs(f,alpha=min(2.4,145/level))
  for candidate in words(corrected):
   score,name,poly,val=candidate
   if score<.73 or name=='王待确认':continue
   if all(np.linalg.norm(poly.mean(0)-q[2].mean(0))>48 for q in candidates):
    candidates.append(candidate)
 for score,name,poly,val in candidates:
  x,y=poly.mean(0)
  existing=next((i for i,r in enumerate(found) if c.pointPolygonTest(r[2],(float(x),float(y)),True)>-10),None)
  if existing is not None:
   s,n,p,v=found[existing]
   if n=='王待确认' and score>.72:found[existing]=(s,name,p,v)
   continue
  if score<.68:
   if boxes is None:boxes=[r['xyxy'] for r in d._predict(jm,f,.16)]
   if not any(a<x<b and u<y<w for a,u,b,w in boxes):continue
  found.append((score,name,poly,val))
 return found

from preview_light import PaperLight

def render(f,cm,light=None,enhance=True):
 js=jokers(f,light.level if light else None)
 cards=d.detect_all(cm,None,f)
 cards=[b for b in cards if not any(c.pointPolygonTest(p,tuple(map(float,d._center(b))),False)>=0 for _,_,p,_ in js)]
 out=d.draw(light.apply(f) if light is not None and enhance else f.copy(),cards)
 labels=[]
 for score,n,p,_ in js:
  col=d.COLORS.get(n,(0,190,255))
  c.polylines(out,[p.astype(int)],True,col,3,c.LINE_AA)
  x,y=p.min(0).astype(int)
  labels.append((min(max(x,0),f.shape[1]-120),max(0,y-36),n,col))
 img=d.Image.fromarray(c.cvtColor(out,c.COLOR_BGR2RGB))
 pen=d.ImageDraw.Draw(img)
 font=d.load_font(23)
 for x,y,n,col in labels:
  pen.rectangle((x,y,x+len(n)*24+10,y+33),fill=col[::-1])
  pen.text((x+4,y+2),n,font=font,fill='black')
 return c.cvtColor(np.array(img),c.COLOR_RGB2BGR),[n for _,n,_,_ in js],[b['cn'] for b in cards]

