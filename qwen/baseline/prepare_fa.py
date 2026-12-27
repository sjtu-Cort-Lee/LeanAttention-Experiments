"""Fetch only version-pinned, sha256-verified upstream source, build single-shape headers."""
from pathlib import Path
import hashlib, zipfile, urllib.request
p=Path(__file__).resolve().parent/'vendor'
p.mkdir(exist_ok=True)
for key,url,digest,subdir in [
('flashattn','Dao-AILab/flash-attention/zip/refs/tags/v2.7.4.post1','ff4f927b77267501a626e290ee2a6bc45fb42c00110341d256443f78e4c8420c','csrc/flash_attn/'),
('cutlass','NVIDIA/cutlass/zip/c506e16788cb08416a4a57e11a9067beeee29420','4e9e2c6c0253cfa2c207b834017effe2df7ae9daecc44be509dbee3ce99f27fd','include/')]:
    raw=p/(key+'.zip')
    if not raw.exists(): urllib.request.urlretrieve('https://codeload.github.com/'+url,raw)
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=digest:
        raise ValueError('unexpected '+key+' source digest')
    with zipfile.ZipFile(raw) as z:
        z.extractall(p,members=[x for x in z.namelist() if x.startswith(z.namelist()[0]+subdir) or x.endswith('/LICENSE')])
base=p/'flash-attention-2.7.4.post1/csrc/flash_attn'
s=(base/'flash_api.cpp').read_text(encoding='utf8')
k=s[s.index('inline int num_splits_heuristic'):s.index('std::tuple<at::Tensor, at::Tensor> set_params_splitkv')]
(p/'heuristic.inc').write_text(k,encoding='utf8')
h=base/'src/flash.h'
h.write_text(h.read_text(encoding='utf8').replace('ATen/cuda/CUDAGeneratorImpl.h','ATen/cuda/PhiloxCudaState.h'),encoding='utf8')
h=base/'src/flash_fwd_launch_template.h'
s=h.read_text(encoding='utf8')
s=s[:s.index('template<typename Kernel_traits, bool Is_dropout, bool Is_causal>\nvoid run_flash_fwd')]
s=s.replace('#include <c10/cuda/CUDAException.h>', '// Unneeded for direct kernel launches')
(p/'launch.inc').write_text(s+'\n}\n',encoding='utf8')
