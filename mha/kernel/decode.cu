// Decode attention on a precomputed task queue. All entry points launch 128 threads.
// NVRTC, sm_89. Each warp processes interleaved tokens, 4 channels per lane.
#include <cuda_fp16.h>
constexpr unsigned MASK = 0xffffffffu;
constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

struct State {
    float m, z;
    float4 u;
};
__device__ __forceinline__ State empty() {
    return {-__int_as_float(0x7f800000),0.f,{0.f,0.f,0.f,0.f}};
}
__device__ __forceinline__ float4 unpack(ushort4 x) {
    return {__half2float(__ushort_as_half(x.x)),__half2float(__ushort_as_half(x.y)),
            __half2float(__ushort_as_half(x.z)),__half2float(__ushort_as_half(x.w))};
}
__device__ __forceinline__ float4 mix(float4 x, float a, float4 y, float b) {
    return {x.x*a+y.x*b,x.y*a+y.y*b,x.z*a+y.z*b,x.w*a+y.w*b};
}
__device__ __forceinline__ void join(State &a, float m, float z, float4 u) {
    if (z==0.f) return;  // a warp can have no tokens on a ragged tail
    float M=fmaxf(a.m,m), alpha=__expf(a.m-M), beta=__expf(m-M);
    a.u=mix(a.u,alpha,u,beta);
    a.z=a.z*alpha+z*beta;
    a.m=M;
}
__device__ __forceinline__ float score(float4 q,float4 k) {
    float d=q.x*k.x+q.y*k.y+q.z*k.z+q.w*k.w;
    #pragma unroll
    for(int i=16;i;i>>=1) d+=__shfl_xor_sync(MASK,d,i);
    return d*SCALE;
}
// A scheduler tile is 64 tokens. Process each full tile as 4 groups of 16,
// retaining the running state in registers across groups and tile boundaries.
__device__ __forceinline__ State evaluate(const ushort4 *q,const ushort4 *k,
                                         const ushort4 *v,int4 task) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float4 query=unpack(q[task.x*32+lane]);
    State s=empty();
    int r=task.y+warp;
    for(; r+12<task.z; r+=16) {
        ushort4 keys[4],vals[4];
        float scores[4];
        #pragma unroll
        for(int i=0;i<4;++i) {
            keys[i]=k[(r+i*4)*32+lane];
            vals[i]=v[(r+i*4)*32+lane];
        }
        float M=s.m;
        #pragma unroll
        for(int i=0;i<4;++i) {
            scores[i]=score(query,unpack(keys[i]));
            M=fmaxf(M,scores[i]);
        }
        float a=__expf(s.m-M);
        s.z*=a;
        #pragma unroll
        for(int i=0;i<4;++i) {
            float w=__expf(scores[i]-M);
            s.z+=w;
            s.u=mix(s.u,i==0?a:1.f,unpack(vals[i]),w);
        }
        s.m=M;
    }
    for(;r<task.z;r+=4)
        join(s,score(query,unpack(k[r*32+lane])),1.f,unpack(v[r*32+lane]));
    __shared__ float4 sums[4][32];
    __shared__ float2 stats[4];
    sums[warp][lane]=s.u;
    if(lane==0) stats[warp]={s.m,s.z};
    __syncthreads();
    if(warp==0) {
        #pragma unroll
        for(int j=1;j<4;++j) join(s,stats[j].x,stats[j].y,sums[j][lane]);
    }
    return s; // Only warp 0 uses the result.
}
__device__ __forceinline__ void finish(float4 *out,int h,const State &s) {
    float a=1.f/s.z;
    out[h*32+threadIdx.x]={s.u.x*a,s.u.y*a,s.u.z*a,s.u.w*a};
}
// Single writer, single reader per non-host slot. Warp barriers hand off
// writes to lane 0 and distribute its acquire to all lanes of the reader.
__device__ __forceinline__ void signal(int *flag, int value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag),"r"(value) : "memory");
}
__device__ __forceinline__ void await_ready(int *flag) {
    int value;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(flag) : "memory");
    } while(!value);
    signal(flag,0); // The next launch on this stream cannot start until we finish.
}
struct Trace {
    long long start,end,wait,merge;
};
#define ARGS const ushort4 *q,const ushort4 *k,const ushort4 *v, \
    const int4 *tasks,const int *cta_offsets,const int *head_offsets, \
    float4 *out,float4 *partials,float2 *stats,int *ready,Trace *trace
#define PASS q,k,v,tasks,cta_offsets,head_offsets,out,partials,stats,ready,trace

enum Kind { FUSED, SPLIT, DIRECT };
template<Kind kind,bool diag>
__device__ __forceinline__ void attention(ARGS) {
    int b=blockIdx.x,t=threadIdx.x;
    long long start=0,waiting=0,merge=0;
    if constexpr(diag) start=clock64();
    int lo=cta_offsets[b],hi=cta_offsets[b+1];
    for(int j=lo;j<hi;j++) {
        int4 task=tasks[j];
        int h=task.x,slot=task.w;
        State s=evaluate(q,k,v,task);
        if(t<32) {
            if(kind==DIRECT || (kind==FUSED && slot==head_offsets[h])) {
                long long begin=0,stall=0;
                if constexpr(diag) begin=clock64();
                if constexpr(kind==FUSED) {
                    for(int x=slot+1;x<head_offsets[h+1];x++) {
                        long long before=0;
                        if constexpr(diag) before=clock64();
                        if(t==0) await_ready(ready+x);
                        __syncwarp();
                        if constexpr(diag) stall+=clock64()-before;
                        float2 mz=stats[x];
                        join(s,mz.x,mz.y,partials[x*32+t]);
                    }
                }
                finish(out,h,s);
                if constexpr(diag) {
                    waiting+=stall;
                    merge+=clock64()-begin-stall;
                }
            } else {
                partials[slot*32+t]=s.u;
                if(t==0) stats[slot]={s.m,s.z};
                if constexpr(kind==FUSED) {
                    __syncwarp();
                    if(t==0) signal(ready+slot,1);
                }
            }
        }
        // Prevent the next task from reusing shared memory while warp 0 reads.
        if(j+1<hi) __syncthreads();
    }
    if constexpr(diag) if(t==0) trace[b]={start,clock64(),waiting,merge};
}
template<bool diag>
__device__ __forceinline__ void reduce(ARGS) {
    int h=blockIdx.x,t=threadIdx.x;
    long long start=0;
    if constexpr(diag) start=clock64();
    int first=head_offsets[h];
    float2 mz=stats[first];
    State s={mz.x,mz.y,partials[first*32+t]};
    for(int x=first+1;x<head_offsets[h+1];x++) {
        mz=stats[x];
        join(s,mz.x,mz.y,partials[x*32+t]);
    }
    finish(out,h,s);
    if constexpr(diag) if(t==0) {
        long long end=clock64();
        trace[h]={start,end,0,end-start};
    }
}
extern "C" __global__ void fused(ARGS) {attention<FUSED,false>(PASS);}
extern "C" __global__ void split(ARGS) {attention<SPLIT,false>(PASS);}
extern "C" __global__ void direct(ARGS) {attention<DIRECT,false>(PASS);}
extern "C" __global__ void combine(ARGS) {reduce<false>(PASS);} // 32 threads
extern "C" __global__ void fused_diag(ARGS) {attention<FUSED,true>(PASS);}
extern "C" __global__ void split_diag(ARGS) {attention<SPLIT,true>(PASS);}
extern "C" __global__ void direct_diag(ARGS) {attention<DIRECT,true>(PASS);}
extern "C" __global__ void combine_diag(ARGS) {reduce<true>(PASS);} // 32 threads
