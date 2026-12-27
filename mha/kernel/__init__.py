"""CUDA 12 driver bindings for a stream-ordered, reusable decode plan."""
import ctypes as C
import numpy as np
import torch

from .build import compile_decode

P, I = C.c_void_p, C.c_int


def _array(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(x, dtype=np.int32)


def validate(tasks, cta, head, outputs, tokens, fused):
    """Reject bad cross-CTA dependencies before they can hang a kernel."""
    s = len(tasks)
    if tasks.shape != (s,4) or head.shape != (outputs+1,) or outputs < 1:
        raise ValueError("Invalid shape for tasks or head_offsets")
    if cta.ndim != 1 or len(cta)<2 or cta[0]!=0 or cta[-1]!=s or np.any(cta[1:]<cta[:-1]):
        raise ValueError("Invalid cta_offsets")
    if head[0]!=0 or head[-1]!=s or np.any(head[1:]<=head[:-1]):
        raise ValueError("Invalid head_offsets")
    if tokens<=0 or tokens>2**25-1:
        raise ValueError("Packed KV must fit 32-bit kernel indexing")
    order = np.argsort(tasks[:,3])
    h, lo, hi, slot = tasks[order].T
    if not np.array_equal(slot,np.arange(s)) or not np.array_equal(h,np.repeat(np.arange(outputs),np.diff(head))):
        raise ValueError("Expected one task per slot, with slots grouped by output")
    if lo[0]!=0 or hi[-1]!=tokens or np.any(hi<=lo) or np.any(lo[1:]!=hi[:-1]):
        raise ValueError("Expected contiguous token coverage by slot")
    if fused:
        if not np.array_equal(order,np.arange(s)):
            raise ValueError("Fused mode needs contiguous, globally ordered work")
        # A host may wait only on a later CTA. No same-CTA producer after it.
        if np.any((h[1:]==h[:-1]) & ~np.isin(np.arange(1,s),cta)):
            raise ValueError("Coalesce adjacent same-head tasks in each fused CTA")


class Kernels:
    def _call(self, name, *args):
        rc = getattr(self.cu,name)(*args)
        if rc:
            msg = C.c_char_p()
            self.cu.cuGetErrorString(rc,C.byref(msg))
            raise RuntimeError(name,rc,msg.value)

    def __init__(self):
        self.device = torch.cuda.current_device()
        torch.cuda.current_stream()
        self.cu = C.WinDLL("nvcuda.dll")
        dev = I()
        self._call("cuCtxGetDevice", C.byref(dev))
        coop = I()
        self._call("cuDeviceGetAttribute", C.byref(coop), 95, dev)
        if not coop.value:
            raise RuntimeError("Fused mode requires cooperative grid launch")
        sm = torch.cuda.get_device_properties(self.device)
        self.sm_count = sm.multi_processor_count
        binary, self.info = compile_decode(sm.major*10+sm.minor)
        self.module = P()
        self._call("cuModuleLoadData", C.byref(self.module), binary)
        self.functions = {}
        caps = {}
        for prefix in ("fused","split","direct","combine"):
            for suffix in ("","_diag"):
                name = prefix+suffix
                func = self.functions[name] = P()
                self._call("cuModuleGetFunction",C.byref(func),self.module,name.encode())
                n = I()
                threads = 32 if prefix=="combine" else 128
                self._call("cuOccupancyMaxActiveBlocksPerMultiprocessor",
                           C.byref(n),func,threads,C.c_size_t(0))
                caps[name] = n.value
        self.max_blocks = self.sm_count*min(caps["fused"],caps["fused_diag"])
        self.info.update(sm_count=self.sm_count,blocks_per_sm=caps,
                         max_blocks=self.max_blocks,cooperative_launch=True)

    def prepare(self, q, k, v, tasks, cta_offsets, head_offsets, fused=True, diagnostic=False):
        """Prepare outside capture. Keep fn alive during replays and use one ordered stream."""
        dev = torch.device("cuda",self.device)
        for x in (q,k,v):
            if x.device!=dev or x.dtype!=torch.float16 or not x.is_contiguous() or x.ndim!=2 or x.shape[1]!=128 or x.data_ptr()%8:
                raise ValueError("Expected aligned, contiguous CUDA fp16 [N,128]")
        if k.shape!=v.shape:
            raise ValueError("K/V dimensions differ")
        tasks, cta, head = map(_array,(tasks,cta_offsets,head_offsets))
        h, b, s = len(q), len(cta)-1, len(tasks)
        validate(tasks,cta,head,h,len(k),fused)
        if fused and b>self.max_blocks:
            raise ValueError(f"Cooperative grid exceeds {self.max_blocks} blocks")
        mode = "fused" if fused else ("direct" if s==h else "split")
        separate = mode=="split"
        trace = torch.empty((b+h*separate,4),dtype=torch.int64,device=dev) if diagnostic else None
        out = torch.empty((h,128),device=dev,dtype=torch.float32)
        partials = torch.empty((s,128),device=dev,dtype=torch.float32)
        stats = torch.empty((s,2),device=dev,dtype=torch.float32)
        ready = torch.zeros(s,device=dev,dtype=torch.int32)
        arrays = [q,k,v,*(torch.as_tensor(x,device=dev) for x in (tasks,cta,head)),
                  out,partials,stats,ready]
        dispatch = []
        def add(name,grid,threads,clock_buffer):
            values = [P(x.data_ptr()) if x is not None else P() for x in (*arrays,clock_buffer)]
            argv = (P*len(values))(*(C.addressof(x) for x in values))
            entry = self.functions[name+("_diag" if diagnostic else "")]
            dispatch.append((values,(entry,grid,1,1,threads,1,1,0),argv))
        add(mode,b,128,trace)
        if separate:
            add("combine",h,32,trace[b:] if diagnostic else None)

        def run():
            stream = P(torch.cuda.current_stream(self.device).cuda_stream)
            for values,launch,argv in dispatch:
                if fused:
                    self._call("cuLaunchCooperativeKernel",*launch,stream,argv)
                else:
                    self._call("cuLaunchKernel",*launch,stream,argv,None)
            return out
        run.trace = trace
        run.buffers = arrays
        run.mode = mode
        return run
