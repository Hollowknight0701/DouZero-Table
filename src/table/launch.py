"""Windows launcher. Keep model startup separate from the desktop shortcut."""
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data"
LOG = DATA / "startup.log"
URL = "http://127.0.0.1:18787/"

def check_runtime():
    # These are imports of the CPU Torch binaries shipped in the portable ZIP.
    if not (ROOT.parents[1] / 'runtime/python312._pth').exists():
        return
    import ctypes
    missing=[]
    for lib in ('msvcp140.dll','msvcp140_atomic_wait.dll','vcruntime140_threads.dll'):
        try:
            ctypes.WinDLL(lib,winmode=0x800)
        except OSError:
            missing.append(lib)
    if missing:
        print('缺少 Microsoft Visual C++ x64 运行库组件：' + ', '.join(missing))
        url='https://aka.ms/vc14/vc_redist.x64.exe'
        print('请安装最新 x64 运行库后重新双击 Start.cmd。离线时可在其他电脑下载后复制。')
        print(url)
        if input('是否用浏览器打开微软官方下载地址？[y/N] ').strip().lower()=='y':
            os.startfile(url)
        raise SystemExit(1)


def ready(timeout=4):
    # Connect directly to loopback even if the machine uses a system proxy.
    conn = HTTPConnection("127.0.0.1", 18787, timeout=timeout)
    try:
        try:
            conn.connect()
        except ConnectionRefusedError:
            # A closed Windows loopback port can take ~2s to refuse.
            return False
        conn.request("GET", "/")
        response = conn.getresponse()
        page = response.read(32768)
        if response.status != 200 or b"<title>DouZero" not in page:
            raise RuntimeError("本机端口 18787 被其他程序占用。")
        return True
    except (TimeoutError, ConnectionResetError, HTTPException):
        return None  # The server may still be loading model weights.
    finally:
        conn.close()


@contextmanager
def single_start():
    # The OS releases this lock even when a loading window is closed.
    with (DATA / "startup.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def ensure_server():
    DATA.mkdir(parents=True,exist_ok=True)
    with single_start() as owner:
        if not owner:
            print("已有启动窗口正在加载，请稍候。")
            return False
        print("正在检查本机牌桌…")
        status = ready(timeout=3)
        if status is None:
            print("本机牌桌暂未响应，正在复查…")
            status = ready(timeout=3)
            if status is None:
                raise RuntimeError("已有牌桌服务未响应。请勿反复启动，检查内存和 startup.log。")
        if status:
            print("牌桌已运行，正在打开现有对局。")
            return True
        print("正在加载识别和出牌模型，请保留此窗口，完成后会自动打开网页。")
        with LOG.open("wb") as stream:
            child = subprocess.Popen(
                [sys.executable, "-B", "-u", str(ROOT / "desk.py"), "--no-open"],
                cwd=ROOT.parent, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        start = time.monotonic()
        update = 4
        while time.monotonic() - start < 90:
            time.sleep(.3)
            if ready(timeout=.6):
                return True
            if child.poll() is not None:
                raise RuntimeError("牌桌进程未能启动。")
            elapsed = int(time.monotonic() - start)
            if elapsed >= update:
                print(f"仍在加载，已等待 {elapsed} 秒…")
                update = elapsed + 5
        raise RuntimeError("牌桌启动超时，请查看启动日志。")


if __name__ == "__main__":
    try:
        check_runtime()
        if ensure_server():
            print("牌桌已就绪", URL)
            os.startfile(URL)
    except Exception:
        traceback.print_exc()
        if LOG.exists():
            print(LOG.read_text(encoding="utf-8", errors="replace")[-1400:])
            print("启动日志", LOG)
        sys.exit(1)
