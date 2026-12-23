"""Create the release from a clean Git tree and a prepared runtime."""
from pathlib import Path
import hashlib,sys,zipfile,subprocess
ROOT=Path(__file__).resolve().parents[1]
def write_runtime(runtime,outfile):
    runtime=Path(runtime)
    assert (runtime/'python312.dll').exists()
    with zipfile.ZipFile(outfile,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(runtime.rglob('*')):
            if not path.is_file():continue
            rel=path.relative_to(runtime).as_posix()
            if '/torch/include/' in rel or path.suffix in ('.pyc','.lib','.pdb') or '__pycache__' in rel:continue
            if len(rel)>196:raise ValueError('Long Windows path: '+rel)
            z.write(path,'DouZero-Table/runtime/'+rel)
    print('Runtime archived',Path(outfile).stat().st_size)
def append_sources(outfile):
    files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    with zipfile.ZipFile(outfile,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in sorted(filter(None,files)):
            if name.startswith(('data/','runtime/','.git/','.venv/')):raise ValueError(name)
            z.write(ROOT/name,'DouZero-Table/'+name)
    with zipfile.ZipFile(outfile) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        assert z.testzip() is None
    with open(outfile,'rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    Path(str(outfile)+'.sha256').write_text(digest+'  '+Path(outfile).name+'\n',encoding='ascii')
    print(digest,Path(outfile).stat().st_size)
if __name__=='__main__':
    write_runtime(sys.argv[1],sys.argv[2])
    append_sources(sys.argv[2])
