"""No camera, real game or external service needed."""
from pathlib import Path
import tempfile, hashlib, sys, json, threading, http.client
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]
for entry in (root/'assets.sha256').read_text(encoding='ascii').splitlines():
    digest,item=entry.split('  ')
    if hashlib.sha256((root/item).read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Asset mismatch: {item}')
sys.path.insert(0,str(root/'src/table'))
import desk as t

def main():
    t.models=t.Models(t.ROOT/'models')
    t.cm=t.d.YOLO(t.d.DEFAULT_CARD_W)
    frame=t.np.full((360,640,3),100,dtype=t.np.uint8)
    for model in (t.cm,t.poker.jm):
        model.predict(frame,imgsz=640,device='cpu',verbose=False)
    t.camera=SimpleNamespace(raw=frame,jpg=t.jpeg(frame),frames=[frame]*3,stamp=t.time.monotonic())
    with tempfile.TemporaryDirectory() as test:
        t.STATE=Path(test)/'test.json'
        t.state=t.load_state()
        server=t.TableServer(('127.0.0.1',0),t.Handler)
        t.address='127.0.0.1:'+str(server.server_port)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        def request(path,payload=None):
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=60)
            try:
                conn.request('POST' if payload else 'GET',path,json.dumps(payload) if payload else None,{'X-Table':t.token,'Content-Type':'application/json'})
                r=conn.getresponse();data=r.read()
                assert r.status==200,(path,r.status,data[:200])
                return data
            finally:conn.close()
        try:
            for path in ['/','/state','/audio/table.wav']:
                assert request(path)
            t.camera.stamp=t.time.monotonic()
            assert request('/preview')
            t.camera.stamp=t.time.monotonic()
            assert json.loads(request('/action',dict(op='live',rev=0,box=None)))['cards']==[]
            cards=t.FACES
            for rev,msg in enumerate([dict(op='confirm',cards=cards[:17]),dict(op='bid',points=3,first=0),dict(op='confirm',cards=cards[17:20])]):
                response=json.loads(request('/action',dict(rev=rev,**msg)))
            assert response['suggestion'] and response['stage']=='play'
            response=json.loads(request('/action',dict(op='suggest',rev=3)))
            assert len(response['history'])==1
            assert t.ledger.page(t.history_path(),1)['total']==0
        finally:
            server.shutdown();thread.join();server.server_close()
    print('PASS: assets, both detectors, local web UI, auction, DouZero, play and SQLite')
if __name__=='__main__':main()
