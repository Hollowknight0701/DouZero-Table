import os,sys,time,json,threading,webbrowser,secrets,traceback,base64
# Limit native worker teams before importing NumPy, OpenCV or Torch.
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
from copy import deepcopy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from engine import *
import poker
from poker import c,np,PaperLight,d
from cv2_enumerate_cameras import enumerate_cameras
DATA=ROOT.parents[1]/'data'
STATE=DATA/'session-live.json'
RANKS='3 4 5 6 7 8 9 10 J Q K A 2'.split()
FACES=[r+s for r in RANKS for s in 'SHCD']+['小王','大王']
SUITS={'黑桃':'S','红桃':'H','梅花':'C','方块':'D'}
import auction,ledger
from auction import fresh,numbers,rank
from live import LiveReader,deque
reader=LiveReader()
def check_cards(cards):
    if not isinstance(cards,list) or any(x not in FACES for x in cards):raise ValueError('请核对牌面')
    if len(set(cards))!=len(cards):raise ValueError('同花色同点数的牌不能重复')
    numbers(cards)
def change(s,msg):
    op=msg['op']; stage=s['stage'];g=s['game']
    if op=='reset':
        new=fresh()
        new.update(upper=s.get('upper','left'),stats=s['stats'].copy(),
                   opponents=deepcopy(s['opponents']),series=s['series'])
        return new
    if op=='clear_stats':
        s.update(stats=auction.empty_stats(),opponents=auction.empty_opponents(),
                 series=s['series']+1,credited=None)
        return s
    if op=='back':return auction.back(s)
    if op=='bid':
        auction.bid(s,msg)
        return s
    if op=='role' and stage=='role':
        role=msg['role']
        hand=s['hand']+(s['bottom'] if role=='landlord' else [])
        s['game']=create_game('assist',role,numbers(hand),numbers(s['bottom']))
        s['upper']=msg.get('upper','left')
        s['stage']='play'
        return s
    cards=msg.get('cards',[])
    check_cards(cards)
    if stage=='hand' and op in ['confirm','batch']:
        if not cards:raise ValueError('没有手牌，不能确认')
        if len(cards)>17:raise ValueError('初始手牌只录入 17 张，叫分结束后再扫底牌')
        if op=='confirm':
            if len(cards)!=17:raise ValueError('请先凑齐 17 张手牌')
            s.setdefault('first',secrets.randbelow(3))
            s.update(bids=[],base=0,early=False,bottom=[],stage='bid')
        if not s.get('started'):s['started']=time.time()
        s['hand']=cards
    elif stage=='bottom' and op=='confirm':
        if len(cards)!=3:raise ValueError('请确认 3 张地主底牌')
        if set(cards)&set(s['hand']):raise ValueError('底牌和我方手牌出现同一张实体牌，请核对花色或返回更正')
        if not s['base'] or (s['base']!=3 and len(s['bids'])!=3):
            raise ValueError('请先完成叫分')
        s['bottom']=cards
        auction.start(s,auction.auction_role(s))
    elif stage=='play' and op in ['confirm','pass','suggest']:
        p=derive(g)['turn']
        if op=='suggest':
            if p!=g['role']:raise ValueError('尚未轮到我方')
            move=advice(g)
        elif op=='pass':move=[]
        else:
            if not cards:raise ValueError('空画面不会记作不出，请点「不出」')
            move=numbers(cards)
        # Check the proposed action before reserving any physical faces.
        # A rank warning takes precedence over a simultaneous suit warning.
        trial=g.copy()
        play(trial,p,move,accept_record=msg.get('acceptRecord') is True,
             replace=msg.get('replace'))
        action=trial['actions'][-1]
        if action.get('recordConflict'):
            action['rankOnly']=True
        elif op=='confirm' or (op=='suggest' and cards and numbers(cards)==move):
            try:auction.verify_faces(s,p,cards)
            except auction.SuitConflict:
                if op=='confirm' and msg.get('ignoreSuits') is not True:raise
                action['rankOnly']=True
            else:action['faces']=cards[:]
        g['actions']=trial['actions']
        auction.settle(s,derive(g))
    else:raise ValueError('当前步骤不支持该操作')
    return s
cache={}
def advice(g):
    key=(g['id'],len(g['actions']))
    if key not in cache:
        cache.clear()
        cache[key]=models.choose(infoset(g))
    return cache[key]
def view(s):
    out={k:v for k,v in s.items() if k!='game'}
    g=s['game']
    if g:
        t=derive(g); role=g['role']
        seats=auction.seat_roles(role)
        places={role:'我方',seats['upper']:'上家',seats['lower']:'下家'}
        sug=None
        if not t['winner'] and t['turn']==role:sug=labels(advice(g))
        out.update(role=role,turn=t['turn'],places=places,counts=t['counts'],remaining=labels(t['hand']),winner=t['winner'],suggestion=sug,
            history=[dict(who=places[a['player']],cards=labels(a['cards']),rankOnly=a.get('rankOnly',False),
                          disputed=bool(a.get('recordConflict'))) for a in g['actions']],
            disputed=any(a.get('recordConflict') for a in g['actions']),
            canpass=bool(g['actions'] and any(a['cards'] for a in g['actions'][-2:])))
    auction.extra(s,out)
    return out
def active_zone(s):
    if s['stage']!='play':return None
    game=s['game']
    turn=derive(game)['turn']
    if turn==game['role']:return 'self'
    if turn==POSITIONS[POSITIONS.index(game['role'])-1]:return s['upper']
    return 'right' if s['upper']=='left' else 'left'

class Camera:
    def __init__(self):
        self.frames=deque(maxlen=4);self.raw=None; self.jpg=None; self.error='正在连接罗技 C270';self.stamp=0
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.worker,daemon=True); self.thread.start()
    def worker(self):
        while not self.stop.is_set():
            cap=ae=None
            try:
                devices=list(enumerate_cameras(c.CAP_DSHOW))
                idx=os.environ.get('DOUZERO_CAMERA','').strip()
                if idx:
                    cam=next(x for x in devices if str(x.index)==idx)
                else:
                    cam=next((x for x in devices if 'C270' in x.name.upper()),devices[0])
                cap=c.VideoCapture(cam.index,c.CAP_DSHOW)
                cap.set(3,1280);cap.set(4,720)
                if not cap.isOpened():raise RuntimeError('camera unavailable')
                try:
                    from camera_ae import Exposure
                    ae=Exposure(cam);ae.auto()
                except Exception:pass
                light=PaperLight();last=0
                while not self.stop.is_set():
                    ok,f=cap.read()
                    if not ok:raise RuntimeError('No frame')
                    now=time.monotonic()
                    if now-last<.07:continue
                    last=now;light.update(f)
                    self.jpg=jpeg(light.apply(f));self.raw=f;self.frames.append(f);self.stamp=now;self.error=''
            except Exception:
                self.error='未连接摄像头，请检查 USB 或关闭占用摄像头的程序，正在重试'
                self.raw=self.jpg=None;self.frames.clear()
            finally:
                if ae:
                    try:ae.close()
                    except Exception:pass
                if cap:cap.release()
            self.stop.wait(2)
def jpeg(f):
    return c.imencode('.jpg',f,[c.IMWRITE_JPEG_QUALITY,87])[1].tobytes()
from detail import read_strip
def recognize(frames,box,stage='hand',cancelled=None):
    if cancelled and cancelled():return None
    if stage!='hand':
        h,w=frames[0].shape[:2]
        x,y,a,b=[int(v*u) for v,u in zip(box,[w,h,w,h])]
        if a-x<65 or b-y<65:raise ValueError('选区太小，请重新框选')
        # Scale the active area only, preserving small indices and ignoring other seats.
        if a-x<1100 and b-y<510:
            frames=[f[y:b,x:a] for f in frames]
            box=[0,0,1,1]
            if a-x<760 or (a-x<=1050 and b-y<=410 and stage=='play'):
                from quick import small_scan
                return small_scan(frames,cm,play=stage=='play',cancelled=cancelled)
    enhanced=read_strip(frames,cm,box,stage)
    if enhanced is not None:return enhanced
    votes=Counter(); samples=[];uncertain=False
    h,w=frames[0].shape[:2]
    x,y,a,b=[int(min(1,max(0,float(v)))*scale) for v,scale in zip(box,[w,h,w,h])]
    if a-x<65 or b-y<65:raise ValueError('选区太小，请重新框选')
    for f in frames:
        roi=f[y:b,x:a].copy()
        ratio=(a-x)/(b-y)
        if ratio>2.65:
            pad=int(((a-x)/2.65-(b-y))/2)
            roi=c.copyMakeBorder(roi,pad,pad,0,0,c.BORDER_CONSTANT,value=(45,45,45))
        light=PaperLight();light.update(roi)
        img,js,cs=poker.render(roi,cm,light)
        ids={SUITS[n[:2]] and n[2:]+SUITS[n[:2]] for n in cs if n[:2] in SUITS}
        ids.update(n for n in js if n in FACES)
        ids.intersection_update(FACES)
        uncertain|='王待确认' in js
        votes.update(ids);samples.append((img,ids))
    kept={n for n in votes if votes[n]>=2}
    img=min(samples,key=lambda v:len(v[1]^kept))[0]
    return dict(cards=sorted(kept,key=FACES.index),weak=[x for x,v in votes.items() if v==1],unsure=uncertain,
                partial=any(v<3 for v in votes.values()),image=base64.b64encode(jpeg(img)).decode())
lock=threading.RLock()
token=secrets.token_urlsafe(24)
def history_path():
    return STATE.with_name('rounds.sqlite3')

def save_state(new):
    tmp=STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(new,ensure_ascii=False),encoding='utf8')
    os.replace(tmp,STATE)

def load_state():
    saved=json.loads(STATE.read_text(encoding='utf8')) if STATE.exists() else fresh()
    changed=auction.migrate(saved)
    for k,v in fresh().items():saved.setdefault(k,v)
    with ledger.sync(history_path(),saved,initialize=True):
        if changed:save_state(saved)
    return saved

def commit_change(previous,new):
    # Keep camera scans and ordinary plays off the database path.
    finished=new.get('credited') is not None
    undone=previous.get('ended') and previous.get('game') and new.get('game') and not new.get('ended')
    if not (finished or undone):return save_state(new)
    replaced=False
    try:
        with ledger.sync(history_path(),new):
            save_state(new)
            replaced=True
    except Exception:
        # A failed SQLite commit must not leave the live save a move ahead.
        if replaced:save_state(previous)
        raise

class TableServer(ThreadingHTTPServer):
    """Reuse a bounded set of request threads and one camera inference thread."""
    request_queue_size=16
    def __init__(self,*args,**kwargs):
        self.requests=ThreadPoolExecutor(max_workers=6,thread_name_prefix='table-http')
        self.scanner=ThreadPoolExecutor(max_workers=1,thread_name_prefix='table-scan')
        self.slots=threading.BoundedSemaphore(12)
        super().__init__(*args,**kwargs)

    def process_request(self,request,client_address):
        if not self.slots.acquire(False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(4)
            self.requests.submit(self.serve_client,request,client_address)
        except Exception:
            self.slots.release()
            raise

    def serve_client(self,request,client_address):
        try:
            self.process_request_thread(request,client_address)
        finally:
            self.slots.release()

    def server_close(self):
        super().server_close()
        self.requests.shutdown(wait=True)
        self.scanner.shutdown(wait=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def reply(self,obj,mime='application/json',code=200):
        if not isinstance(obj,bytes):obj=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(code)
        for k,v in [('Content-Type',mime),('Content-Length',str(len(obj))),('Cache-Control','no-store'),('X-Frame-Options','DENY'),('Cross-Origin-Resource-Policy','same-origin')]:self.send_header(k,v)
        self.end_headers();self.wfile.write(obj)
    def valid(self):return self.headers.get('Host')==address
    def do_GET(self):
        if not self.valid():return self.send_error(403)
        path=self.path.split('?')[0]
        if path=='/':return self.reply((ROOT/'index.html').read_text(encoding='utf-8-sig').replace('__KEY__',token).encode(),'text/html;charset=utf-8')
        if path=='/audio/table.wav':
            content=(ROOT/path[1:]).read_bytes()
            return self.reply(content,'audio/wav' if path.endswith('.wav') else 'application/json;charset=utf-8')
        if path=='/preview':
            data=camera.jpg
            if data is None or time.monotonic()-camera.stamp>3:return self.reply({},code=503)
            try:return self.reply(data,'image/jpeg')
            except OSError:return
        if path=='/state':
            with lock:return self.reply(view(state))
        self.send_error(404)
    def do_POST(self):
        global state
        if not self.valid() or self.headers.get('X-Table')!=token or self.path!='/action':return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<10000:raise ValueError('请求长度异常')
            req=json.loads(self.rfile.read(n))
            with lock:
                if req['rev']!=state['rev']:raise ValueError('牌局已更新，请刷新网页核对')
                phase=state['stage']
                seat=active_zone(state) if req['op']=='live' else None
            if req['op']=='rounds':
                page=req.get('page',1)
                if type(page)!=int:raise ValueError('页码无效')
                with lock:result=ledger.page(history_path(),page)
            elif req['op']=='live':
                if phase not in ('hand','bottom','play'):raise ValueError('此阶段不需要扫描')
                def run_scan(frames,box,stage):
                    # LiveReader takes a nonblocking lock before calling this.
                    # Only one job can enter the scanner, even with multiple tabs.
                    return self.server.scanner.submit(recognize,frames,box,stage,
                        cancelled=lambda:state['rev']!=req['rev']).result()
                result=reader.read(camera,req['rev'],phase,req.get('box'),run_scan,seat=seat)
            elif req['op']=='close':
                threading.Thread(target=self.server.shutdown,daemon=True).start();result={}
            else:
                with lock:
                    if req['rev']!=state['rev']:raise ValueError('牌局已更新，请刷新网页核对')
                    if req['op'] in ('confirm','batch') and req.get('receipt'):
                        current=reader.guard(camera,state['rev'],req['receipt'])
                        expected=set(current) | (set(state['hand']) if phase=='hand' else set())
                        if set(req['cards'])!=expected:raise ValueError('牌面已变化，请重新核对')
                    new=change(deepcopy(state),req)
                    new['rev']=state['rev']+1
                    cache.clear();result=view(new)
                    commit_change(state,new)
                    state=new
        except auction.SuitConflict as e:
            return self.reply(dict(error=str(e),code='suit_conflict',faces=e.faces),code=409)
        except RecordConflict as e:
            return self.reply(dict(error=str(e),code='record_conflict',choices=e.choices,required=e.required),code=409)
        except ValueError as e:return self.reply(dict(error=str(e)),code=400)
        except Exception:
            traceback.print_exc()
            return self.reply(dict(error='处理失败，请核对牌面或重新扫描'),code=500)
        try:self.reply(result)
        except OSError:pass
if __name__=='__main__':
    address='127.0.0.1:18787'
    server=TableServer(('127.0.0.1',18787),Handler)
    DATA.mkdir(parents=True,exist_ok=True)
    state=load_state()
    models=Models(ROOT/'models');cm=d.YOLO(d.DEFAULT_CARD_W)
    camera=Camera()
    try:
        print('http://'+address,flush=True)
        if '--no-open' not in sys.argv:webbrowser.open('http://'+address+('/?trial=1' if '--trial' in sys.argv else '/'))
        server.serve_forever()
    finally:
        camera.stop.set();camera.thread.join(3);server.server_close()
