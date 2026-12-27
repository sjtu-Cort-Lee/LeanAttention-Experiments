"""Download a pinned official Qwen release, checking all HF blob IDs."""
from pathlib import Path
import json, subprocess, hashlib, concurrent.futures, sys
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Qwen3.5-0.8B'
OUT.mkdir(exist_ok=True)
REV = '2fc06364715b967f1860aea9cf38778875588b17'
SRC = 'https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/' + REV + '/'
MS = 'https://modelscope.cn/models/Qwen/Qwen3.5-0.8B/resolve/master/'
def get(cmd):
    subprocess.run(['curl.exe','--connect-timeout','8','--max-time','60','--retry','2','-sSfL',*cmd],check=True)
if not (ROOT/'manifest.json').exists():
    get(['-o',str(ROOT/'manifest.json'),'https://huggingface.co/api/models/Qwen/Qwen3.5-0.8B/revision/'+REV+'?blobs=true'])
manifest = json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
assert manifest['sha'] == REV
def valid(f,p):
    if not p.exists() or p.stat().st_size != f['size']: return False
    if 'lfs' in f:
        with p.open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest() == f['lfs']['sha256']
    return hashlib.sha1(('blob %d\0'%f['size']).encode()+p.read_bytes()).hexdigest() == f['blobId']
def load(f):
    n = f['rfilename']
    path = OUT/n
    if valid(f,path): return
    if n.endswith('.safetensors') and '--small' in sys.argv: return
    dst = OUT/(n+'.tmp')
    for prefix in [MS,SRC]:
        if valid(f,dst): break
        try:
            get(['--max-time','3600' if n.endswith('.safetensors') else '90','-o',str(dst),prefix+n])
        except subprocess.CalledProcessError: pass
    if not valid(f,dst):
        raise IOError('Failed to download or verify '+n)
    dst.replace(path)
    print(n,'OK',flush=True)
if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(load,manifest['siblings']))
