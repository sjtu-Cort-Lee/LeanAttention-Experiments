// Batch-one GQA for Qwen3.5-0.8B full attention, Hq=8 Hkv=2 D=256.
// 128-thread decode blocks, 32-thread standalone reduction. BF16 I/O, FP32 state.
#include <cuda_bf16.h>
constexpr unsigned MASK = 0xffffffffu;
constexpr float SCALE = 0.0625f;
struct Vec { float4 a,b; };
struct State { float m,z; Vec u; };
struct Trace { long long start,end,wait,merge; };

__device__ __forceinline__ float4 unpack4(unsigned a,unsigned b) {
    return {__uint_as_float(a<<16),__uint_as_float(a & 0xffff0000u),
            __uint_as_float(b<<16),__uint_as_float(b & 0xffff0000u)};
}
__device__ __forceinline__ Vec unpack(uint4 a) {
    return {unpack4(a.x,a.y),unpack4(a.z,a.w)};
}
__device__ __forceinline__ unsigned pack2(float a,float b) {
    return (unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(a)) |
           ((unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(b))<<16);
}
__device__ __forceinline__ float4 mix4(float4 x,float a,float4 y,float b) {
    return {x.x*a+y.x*b,x.y*a+y.y*b,x.z*a+y.z*b,x.w*a+y.w*b};
}
__device__ __forceinline__ Vec mix(Vec x,float a,Vec y,float b) {
    return {mix4(x.a,a,y.a,b),mix4(x.b,a,y.b,b)};
}
__device__ __forceinline__ float dot(float4 x,float4 y) {
    return x.x*y.x+x.y*y.y+x.z*y.z+x.w*y.w;
}
__device__ __forceinline__ float score(Vec q,Vec k) {
    float d=dot(q.a,k.a)+dot(q.b,k.b);
    #pragma unroll
    for(int i=16;i;i>>=1) d+=__shfl_xor_sync(MASK,d,i);
    return d*SCALE;
}
__device__ __forceinline__ void join(State &s,float m,float z,Vec u) {
    if(z==0.f) return;
    float M=fmaxf(s.m,m),a=__expf(s.m-M),b=__expf(m-M);
    s.u=mix(s.u,a,u,b);
    s.z=s.z*a+z*b;
    s.m=M;
}
// Quantities y and z are now token offsets within a KV head, not packed offsets.
// Head strides are in 16-byte uint4 units. Each group of four Q heads reuses
// the same K and V addresses. Nothing is expanded in device or host memory.
__device__ __forceinline__ State evaluate(const uint4 *q,const uint4 *k,
                                             const uint4 *v,int4 task) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    Vec query=unpack(q[lane]);
    State s={-__int_as_float(0x7f800000),0.f,{}};
    int r=task.y+warp;
    // 4 warps x 2 rows per iteration. A full schedule tile has 64 rows.
    for(;r+4<task.z;r+=8) {
        uint4 k0=k[r*32+lane], k1=k[(r+4)*32+lane];
        uint4 v0=v[r*32+lane], v1=v[(r+4)*32+lane];
        float d0=score(query,unpack(k0)),d1=score(query,unpack(k1));
        float M=fmaxf(s.m,fmaxf(d0,d1));
        float a=__expf(s.m-M), b=__expf(d0-M), c=__expf(d1-M);
        s.z=s.z*a+b+c;
        s.u=mix(mix(s.u,a,unpack(v0),b),1.f,unpack(v1),c);
        s.m=M;
    }
    if(r<task.z) join(s,score(query,unpack(k[r*32+lane])),1.f,unpack(v[r*32+lane]));
    __shared__ Vec sums[4][32];
    __shared__ float2 stats[4];
    sums[warp][lane]=s.u;
    if(lane==0) stats[warp]={s.m,s.z};
    __syncthreads();
    if(warp==0) {
        #pragma unroll
        for(int j=1;j<4;++j) join(s,stats[j].x,stats[j].y,sums[j][lane]);
    }
    return s;
}
__device__ __forceinline__ void finish(uint4 *out,int h,const State &s) {
    float a=1.f/s.z;
    float4 x=s.u.a,y=s.u.b;
    out[h*32+threadIdx.x]={pack2(x.x*a,x.y*a),pack2(x.z*a,x.w*a),
                           pack2(y.x*a,y.y*a),pack2(y.z*a,y.w*a)};
}
__device__ __forceinline__ void signal(int *flag,int value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag),"r"(value) : "memory");
}
__device__ __forceinline__ void await_ready(int *flag) {
    int value;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(flag) : "memory");
    } while(!value);
    signal(flag,0);
}
#define ARGS const uint4 *q,const uint4 *k,const uint4 *v, \
    const int4 *tasks,const int *cta_offsets,const int *head_offsets, \
    uint4 *out,Vec *partials,float2 *stats,int *ready,Trace *trace, \
    int q_stride,int k_stride,int v_stride,int static_len,const int *length, \
    int minlen,int maxlen
#define PASS q,k,v,tasks,cta_offsets,head_offsets,out,partials,stats,ready,trace, \
    q_stride,k_stride,v_stride,static_len,length,minlen,maxlen
enum Kind { FUSED, SPLIT, DIRECT };
template<Kind kind,bool diag>
__device__ __forceinline__ void attention(ARGS) {
    int b=blockIdx.x,t=threadIdx.x;
    long long start=0; unsigned waiting=0,merge=0;
    if constexpr(diag) start=clock64();
    int lo=cta_offsets[b],hi=cta_offsets[b+1];
    int L=length?*length:static_len;
    // The grid agrees on L. Never spin on a producer if the wrong plan is used.
    if(L<minlen || L>maxlen) {
        if(b==0 && t<32) {
            #pragma unroll
            for(int i=0;i<8;++i) out[i*32+t]={0x7fc07fc0u,0x7fc07fc0u,0x7fc07fc0u,0x7fc07fc0u};
        }
        return;
    }
    for(int j=lo;j<hi;j++) {
        int4 task=tasks[j];
        int h=task.x,slot=task.w,kv=h/4;
        task.z=min(task.z,L);
        State s=evaluate(q+h*q_stride,k+kv*k_stride,v+kv*v_stride,task);
        if(t<32) {
            if(kind==DIRECT || (kind==FUSED && slot==head_offsets[h])) {
                unsigned begin=0,stall=0;
                if constexpr(diag) begin=clock();
                if constexpr(kind==FUSED) {
                    for(int x=slot+1;x<head_offsets[h+1];x++) {
                        unsigned before=0;
                        if constexpr(diag) before=clock();
                        if(t==0) await_ready(ready+x);
                        __syncwarp();
                        if constexpr(diag) stall+=unsigned(clock())-before;
                        float2 mz=stats[x];
                        join(s,mz.x,mz.y,partials[x*32+t]);
                    }
                }
                finish(out,h,s);
                if constexpr(diag) {
                    waiting+=stall;
                    merge+=unsigned(clock())-begin-stall;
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
        if(j+1<hi) __syncthreads();
    }
    if constexpr(diag) if(t==0) trace[b]={start,clock64(),waiting,merge};
}
template<bool diag>
__device__ __forceinline__ void reduce(ARGS) {
    int h=blockIdx.x,t=threadIdx.x;
    long long start=0;
    if constexpr(diag) start=clock64();
    int L=length?*length:static_len;
    if(L<minlen || L>maxlen) return;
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
extern "C" __global__ void __launch_bounds__(128,9) fused(ARGS) {attention<FUSED,false>(PASS);}
extern "C" __global__ void split(ARGS) {attention<SPLIT,false>(PASS);}
extern "C" __global__ void direct(ARGS) {attention<DIRECT,false>(PASS);}
extern "C" __global__ void combine(ARGS) {reduce<false>(PASS);}
extern "C" __global__ void __launch_bounds__(128,9) fused_diag(ARGS) {attention<FUSED,true>(PASS);}
extern "C" __global__ void split_diag(ARGS) {attention<SPLIT,true>(PASS);}
extern "C" __global__ void direct_diag(ARGS) {attention<DIRECT,true>(PASS);}
extern "C" __global__ void combine_diag(ARGS) {reduce<true>(PASS);}
