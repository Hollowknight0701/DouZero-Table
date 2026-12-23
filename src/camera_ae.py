"""Read and temporarily enable DirectShow exposure for a verified USB camera."""
import ctypes as t,uuid
P,L=t.c_void_p,t.c_long
ole=t.windll.ole32
def guid(s):return t.create_string_buffer(uuid.UUID(s).bytes_le)
def call(obj,i,types,*args):
    ptr=t.cast(obj,t.POINTER(t.POINTER(P)))[0][i]
    return t.WINFUNCTYPE(L,P,*types)(ptr)(obj,*args)
def check(hr):
    if hr!=0:raise OSError(hex(hr & 0xffffffff))
class Exposure:
    def __init__(self,cam):
        self.ptrs=[]
        self.initialized=ole.CoInitialize(None)>=0
        self.original=None
        try:
            dev,enum,mon,ctx,self.control=[P() for i in range(5)]
            check(ole.CoCreateInstance(guid('62BE5D10-60EB-11D0-BD3B-00A0C911CE86'),None,1,guid('29840822-5B84-11D0-BD3B-00A0C911CE86'),t.byref(dev)))
            self.ptrs.append(dev)
            check(call(dev,3,[P,P,L],guid('860BB310-5D01-11D0-BD3B-00A0C911CE86'),t.byref(enum),0))
            self.ptrs.append(enum)
            if cam.index:check(call(enum,4,[L],cam.index))
            check(call(enum,3,[L,P,P],1,t.byref(mon),None))
            self.ptrs.append(mon)
            check(ole.CreateBindCtx(0,t.byref(ctx)))
            self.ptrs.append(ctx)
            path=P()
            check(call(mon,20,[P,P,P],ctx,None,t.byref(path)))
            display=t.wstring_at(path).lower()
            ole.CoTaskMemFree(path)
            if cam.path.lower() not in display:raise OSError('Device path mismatch')
            check(call(mon,8,[P,P,P,P],ctx,None,guid('C6E13370-30AC-11d0-A18C-00A0C9118956'),t.byref(self.control)))
            self.ptrs.append(self.control)
            vals=[L() for _ in range(5)]
            check(call(self.control,3,[L]+[P]*5,4,*map(t.byref,vals)))
            self.limits=[v.value for v in vals]
            self.original=self.read()
        except Exception:
            self.close()
            raise
    def read(self):
        val,mode=L(),L()
        check(call(self.control,5,[L,P,P],4,t.byref(val),t.byref(mode)))
        return val.value,mode.value
    def auto(self):
        if self.original[1]==2 and self.limits[4]&1:
            check(call(self.control,4,[L,L,L],4,self.original[0],1))
            self.changed=True
        return self.read()
    def close(self):
        try:
            if getattr(self,'changed',False):
                check(call(self.control,4,[L,L,L],4,*self.original))
                self.changed=False
        finally:
            while self.ptrs:call(self.ptrs.pop(),2,[])
            if self.initialized:ole.CoUninitialize();self.initialized=False
if __name__=='__main__':
    import cv2 as c
    from cv2_enumerate_cameras import enumerate_cameras
    cam,=[x for x in enumerate_cameras(c.CAP_DSHOW) if 'C270' in x.name]
    ae=Exposure(cam)
    print(ae.limits,ae.original)
    ae.close()
