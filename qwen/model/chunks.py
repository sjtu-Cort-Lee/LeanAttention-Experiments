"""Alternate resumable download for large weights."""
from download import *
from shutil import copyfileobj
import time
f=next(x for x in manifest['siblings'] if x['rfilename'].endswith('.safetensors'))
n=f['rfilename']
out=OUT/n
tmp=ROOT/'parts'
tmp.mkdir(exist_ok=True)
size=f['size']
unit=8<<20
def chunk(i):
    start=i*unit
    stop=min(start+unit,size)
    path=tmp/str(i)
    if path.exists() and path.stat().st_size==stop-start: return path
    for src in (MS,MS,SRC):
        try:
            subprocess.run(['curl.exe','-fsSL','--connect-timeout','5','--max-time','24','--max-filesize',str(stop-start),'-r',f'{start}-{stop-1}','-o',str(path),src+n],check=True)
        except subprocess.CalledProcessError:continue
        if path.stat().st_size==stop-start:
            print(i,round(time.time()),flush=True)
            return path
    raise IOError('Failed range '+str(i))
if __name__=='__main__' and not valid(f,out):
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        parts=list(pool.map(chunk,range((size+unit-1)//unit)))
    p=tmp/n
    with p.open('wb') as dst:
        for part in parts:
            with part.open('rb') as src:copyfileobj(src,dst)
    if not valid(f,p):raise IOError('bad weight hash')
    if not valid(f,out):p.replace(out)
    print('Model verified',flush=True)
