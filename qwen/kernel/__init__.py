"""BF16 GQA, batch=1, Hq=8, Hkv=2, D=256, tile=64, scale=1/16."""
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

    def prepare(self, plan, diagnostic=False):
        """Allocate once per tile count. Launch on one ordered stream. Output is reused.

        fn(q,k,v,L) expects BF16 Q [8,256] and KV [2,capacity,256] in HND
        layout. Unit batch and query sequence axes are allowed. L can be an
        int in the plan's 64-token bin or a CUDA int32 scalar for graph replay.
        Keep fn, input tensors and any CUDA length tensor alive during replay.
        """
        tasks, cta, head, low, high = localize(plan)
        b, s = len(cta)-1, len(tasks)
        fused = plan.fused
        if fused and b>self.max_blocks:
            raise ValueError(f"Cooperative grid exceeds {self.max_blocks} blocks")
        mode = "fused" if fused else ("direct" if s==8 else "split")
        separate = mode=="split"
        dev = torch.device("cuda", self.device)
        trace = torch.empty((b+8*separate,4),dtype=torch.int64,device=dev) if diagnostic else None
        out = torch.empty((8,256),device=dev,dtype=torch.bfloat16)
        partials = torch.empty((s,256),device=dev,dtype=torch.float32)
        stats = torch.empty((s,2),device=dev,dtype=torch.float32)
        ready = torch.zeros(s,device=dev,dtype=torch.int32)
        arrays = [*(torch.as_tensor(x,device=dev) for x in (tasks,cta,head)),
                  out,partials,stats,ready]

        # Driver copies launch arguments synchronously. Reuse storage while
        # rebinding pointers to the next layer or cache without allocations on GPU.
        qptr,kptr,vptr,lenptr = P(),P(),P(),P()
        qs,ks,vs,n,limit = I(),I(),I(),I(),I()
        dispatch = []
        def add(name,grid,threads,clock_buffer):
            values = [qptr,kptr,vptr,*(P(x.data_ptr()) for x in arrays),
                      P(clock_buffer.data_ptr()) if diagnostic else P(),
                      qs,ks,vs,n,lenptr,I(low),limit]
            argv = (P*len(values))(*(C.addressof(x) for x in values))
            entry = self.functions[name+("_diag" if diagnostic else "")]
            dispatch.append((values,(entry,grid,1,1,threads,1,1,0),argv))
        add(mode,b,128,trace)
        if separate:
            add("combine",8,32,trace[b:] if diagnostic else None)

        def run(q,k,v,L):
            # Shape checks only read CPU metadata, never GPU data.
            for x in (q,k,v):
                if x.device!=dev or x.dtype!=torch.bfloat16 or x.shape[-1]!=256 or x.stride(-1)!=1 or x.data_ptr()%16:
                    raise ValueError("Expected aligned CUDA BF16 tensors, last dimension 256 contiguous")
            if q.numel()!=8*256 or 8 not in q.shape:
                raise ValueError("Q must be [8,256] with optional unit axes")
            if k.shape!=v.shape or k.ndim<3 or k.shape[-3]!=2 or k.numel()!=2*k.shape[-2]*256 or k.stride(-2)!=256 or v.stride(-2)!=256:
                raise ValueError("K and V must be [2,capacity,256] HND caches")
            q_step,k_step,v_step=q.stride(q.shape.index(8)),k.stride(-3),v.stride(-3)
            if (q_step | k_step | v_step)%8 or min(q_step,k_step,v_step)<256:
                raise ValueError("Head strides must be positive multiples of eight elements")
            qs.value,ks.value,vs.value=q_step//8,k_step//8,v_step//8
            qptr.value,kptr.value,vptr.value=q.data_ptr(),k.data_ptr(),v.data_ptr()
            limit.value=min(k.shape[-2],high)
            if isinstance(L,torch.Tensor):
                if L.dtype!=torch.int32 or L.device!=dev or L.numel()!=1 or limit.value<low:
                    raise ValueError("L must be CUDA int32 scalar and the cache must cover the plan")
                lenptr.value=L.data_ptr()
            else:
                if not isinstance(L,(int,np.integer)) or not low<=L<=limit.value:
                    raise ValueError(f"Length outside valid range [{low}, {limit.value}]")
                n.value=int(L)
                lenptr.value=None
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
        run.min_length,run.max_length = low,high
        return run


def localize(plan):
    """Map global task bounds to each Q head's KV cache, without changing the plan."""
    tasks = _array(plan.tasks).copy()
    cta,head = _array(plan.cta_offsets),_array(plan.head_offsets)
    if plan.tile!=64 or tasks.ndim!=2 or tasks.shape[1]!=4 or len(tasks)<8:
        raise ValueError("Expected Qwen plan with 64-token tiles and eight query heads")
    tokens = int(tasks[:,2].max())
    validate(tasks,cta,head,8,tokens,plan.fused)
    length = tokens//8
    tasks[:,1:3] -= tasks[:,0:1]*length
    if tokens%8 or np.any(tasks[:,1]%64) or np.any(tasks[:,1]<0) or np.any(tasks[:,2]>length):
        raise ValueError("Expected equal KV lengths, with tile-aligned internal cuts")
    upper=(length+63)//64*64
    tasks[tasks[:,2]==length,2]=upper
    return tasks,cta,head,upper-63,upper
