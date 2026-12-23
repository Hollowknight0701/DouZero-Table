"""Assemble the x64 embedded CPython runtime from a clean Python 3.12 venv."""
from pathlib import Path
import sys, shutil, hashlib, zipfile, importlib.metadata as md

def build(embedded, destination):
    if sys.version_info[:2] != (3,12) or sys.prefix==sys.base_prefix:
        raise SystemExit('Run with a clean CPython 3.12 virtual environment.')
    root=Path(destination)/'runtime'
    root.mkdir(parents=True,exist_ok=False)
    if hashlib.sha256(Path(embedded).read_bytes()).hexdigest()!='4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3':
        raise ValueError('Expected official python-3.12.10-embed-amd64.zip')
    with zipfile.ZipFile(embedded) as z:z.extractall(root)
    (root/'python312._pth').write_text('python312.zip\n.\nLib/site-packages\n../src/table\n../src\n',encoding='ascii')
    site=Path(sys.prefix)/'Lib/site-packages'
    target=root/'Lib/site-packages'
    # Only wheel-managed package files, no venv launchers, .pth hooks, caches or pip configuration.
    versions=[]
    for dist in md.distributions(path=[str(site)]):
        name=dist.metadata['Name']
        if name.lower()=='pip':continue
        versions.append(f'{name}=={dist.version}')
        for file in dist.files or []:
            if '..' in file.parts or '__pycache__' in file.parts or file.suffix in ('.pyc','.pth') or file.name=='direct_url.json':continue
            src=Path(file.locate())
            if not src.is_file() or not src.resolve().is_relative_to(site.resolve()):continue
            dst=target/file
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
    (root/'packages.txt').write_text('\n'.join(sorted(versions))+'\n',encoding='utf-8')
    print('Runtime ready',root,len(versions))

if __name__=='__main__':build(*sys.argv[1:])
