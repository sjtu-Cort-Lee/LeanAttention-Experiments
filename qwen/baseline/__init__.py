"""Single-request Qwen3.5 decode, [8,256] Q and [2,L,256] K/V (possibly strided)."""
from pathlib import Path
from functools import lru_cache
from importlib.util import find_spec
import ctypes
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_fa_local=Path(__file__).with_name("fa.dll").exists()
NAMES = ("eager", "sdpa", "sdpa_grouped", "sdpa_flash", "flashinfer", "flash_attn")
# One buffer per device and stream. Keep captured workspace pointers live.
_WORK = {}

@lru_cache(None)
def _extension(dll):
    lib = ctypes.CDLL(str(Path(__file__).resolve().parent / dll))
    p,i = ctypes.c_void_p, ctypes.c_int
    lib.run.argtypes = [p,p,p,p,p,i,i,i,p,i]
    lib.run.restype = i
    return lib

def _decode(q,k,v,dll):
    if (q.shape!=(8,256) or k.shape!=v.shape or k.shape!=(2,k.size(1),256)
        or not 1<=k.shape[1]<=262144 or k.stride()!=v.stride() or k.stride(2)!=1
        or not q.is_cuda or not (q.device==k.device==v.device)
        or not (q.dtype==k.dtype==v.dtype) or q.dtype not in (torch.bfloat16,torch.float16)
        or any(x%8 for x in k.stride()[:2])):
        raise ValueError("Expected Q[8,256], K/V[2,L,256] on one CUDA device with matching aligned strides")
    q=q.contiguous()
    if any(x.data_ptr()%16 for x in (q,k,v)):
        raise ValueError("Decode requires 16-byte alignment")
    stream=torch.cuda.current_stream(q.device).cuda_stream
    key=q.device,stream
    if key not in _WORK:
        _WORK[key]=torch.empty(8*1024**2,dtype=torch.uint8,device=q.device)
    out=torch.empty_like(q)
    code=_extension(dll).run(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),
                   _WORK[key].data_ptr(),k.shape[1],k.stride(0),k.stride(1),
                   stream,int(q.dtype==torch.bfloat16))
    if code: raise RuntimeError(f"{dll} returned CUDA error {code}")
    return out

def _sdpa_args(name,q,k,v):
    grouped=name=="sdpa_grouped"
    return (q.reshape(1,2,4,256) if grouped else q.reshape(1,8,1,256),
            k.unsqueeze(0), v.unsqueeze(0), not grouped)

def attention(name,q,k,v):
    if name=="eager":
        scores=torch.bmm(q.reshape(2,4,256),k.transpose(1,2))*(1/16)
        weights=torch.softmax(scores,dim=-1,dtype=torch.float32).to(q.dtype)
        return torch.bmm(weights,v).reshape(8,256)
    if name=="flashinfer":
        return _decode(q,k,v,"fi.dll")
    if name=="flash_attn":
        if _fa_local:
            return _decode(q,k,v,"fa.dll")
        from flash_attn import flash_attn_with_kvcache
        return flash_attn_with_kvcache(q.reshape(1,1,8,256),k.transpose(0,1)[None],
                                       v.transpose(0,1)[None],causal=False).reshape(8,256)
    if name in ("sdpa","sdpa_grouped","sdpa_flash"):
        qt,kt,vt,gqa=_sdpa_args(name,q,k,v)
        if name=="sdpa_flash":
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                return F.scaled_dot_product_attention(qt,kt,vt,enable_gqa=gqa).reshape(8,256)
        return F.scaled_dot_product_attention(qt,kt,vt,enable_gqa=gqa).reshape(8,256)
    raise ValueError(name)

def describe(name,q,k,v):
    """Runtime preflight, outside the timed/captured region."""
    d=dict(available=False,actual="unavailable",name=name,torch=str(torch.__version__))
    try:
        if name=="flash_attn" and not _fa_local and find_spec("flash_attn") is None:
            raise ModuleNotFoundError("flash_attn not installed")
        if name=="sdpa_flash" and not torch.backends.cuda.is_flash_attention_available():
            raise RuntimeError("torch build has no Flash Attention support")
        if name in ("sdpa","sdpa_grouped","sdpa_flash"):
            qt,kt,vt,gqa=_sdpa_args(name,q,k,v)
            if name=="sdpa_flash":
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    idx=torch.ops.aten._fused_sdp_choice(qt,kt,vt,enable_gqa=gqa)
            else:
                idx=torch.ops.aten._fused_sdp_choice(qt,kt,vt,enable_gqa=gqa)
            d["backend_id"]=int(idx)
            d["actual"]=SDPBackend(int(idx)).name
            d["enable_gqa"]=gqa
        elif name=="flash_attn" and _fa_local:
            d["actual"]="FlashAttention v2.7.4.post1 SplitKV CUDA (direct)"
        elif name=="flashinfer":
            d["actual"]="FlashInfer v0.2.5 SingleDecodeWithKVCacheDispatched"
        else:
            d["actual"]=name
        attention(name,q,k,v)
        d["available"]=True
    except Exception as e:
        d["reason"]=repr(e)
    return d
