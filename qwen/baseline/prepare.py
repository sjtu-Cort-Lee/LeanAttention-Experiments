from pathlib import Path
import hashlib, zipfile, urllib.request
p=Path(__file__).resolve().parent/'vendor'
p.mkdir(exist_ok=True)
raw=p/'flashinfer.zip'
if not raw.exists(): urllib.request.urlretrieve('https://codeload.github.com/flashinfer-ai/flashinfer/zip/refs/tags/v0.2.5',raw)
if hashlib.sha256(raw.read_bytes()).hexdigest()!='e2f82d5e61baa3580a614d32b8eec64cf44b98f4d7afbe16ff1bd6a3b0543253':
    raise ValueError('unexpected FlashInfer source digest')
with zipfile.ZipFile(raw) as z:
    z.extractall(p, members=[x for x in z.namelist() if '/include/' in x or x.endswith('/LICENSE')])
for h in (p/'flashinfer-0.2.5/include/flashinfer').rglob('*.cuh'):
    s=h.read_text(encoding='utf8')
    t=s.replace('inline __attribute__((always_inline))', '__forceinline__')
    if h.name in ('cascade.cuh','decode.cuh'):
        t=t.replace('std::max(16UL / sizeof', 'std::max<size_t>(16UL / sizeof').replace('std::max(16U / sizeof', 'std::max<size_t>(16U / sizeof')
    t=t.replace('std::max(16 / sizeof', 'std::max<size_t>(16 / sizeof').replace('__attribute__((shared))','__shared__')
    if h.name=='pos_enc.cuh': t=t.replace('__restrict__','__restrict')
    if t!=s: h.write_text('// Adapted for MSVC + CUDA 12.6 (see prepare.py).\n'+t,encoding='utf8')
