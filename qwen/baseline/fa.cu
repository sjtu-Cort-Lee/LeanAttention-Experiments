#include <algorithm>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include "vendor/heuristic.inc"
#include "vendor/launch.inc"

using namespace flash;
template<typename T, bool split> int launch(Flash_fwd_params& p,cudaStream_t stream){
  using Traits=Flash_fwd_kernel_traits<256,64,64,4,false,false,T>;
  constexpr size_t smem=Traits::kSmemSize;
  auto f=&flash_fwd_splitkv_kernel<Traits,false,false,false,false,true,false,split,false>;
  auto rc=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
  if(rc!=cudaSuccess)return int(rc);
  dim3 grid(1,p.num_splits,2);
  f<<<grid,Traits::kNThreads,smem,stream>>>(p);
  rc=cudaGetLastError(); if(rc!=cudaSuccess) return int(rc);
  if constexpr(split){
#define MERGE(n) flash_fwd_splitkv_combine_kernel<Traits,4,n,true><<<2,Traits::kNThreads,0,stream>>>(p)
    if (p.num_splits<=2) MERGE(1);
    else if(p.num_splits<=4) MERGE(2);
    else if(p.num_splits<=8) MERGE(3);
    else if(p.num_splits<=16) MERGE(4);
    else if(p.num_splits<=32) MERGE(5);
    else MERGE(6);
#undef MERGE
  }
  return int(cudaGetLastError());
}
template<typename T> int dispatch(void* q,void* k,void* v,void* o,void* tmp,
                                  int len,int stride_h,int stride_n,void* stream) {
  Flash_fwd_params p{};
  p.q_ptr=q;p.k_ptr=k;p.v_ptr=v;p.o_ptr=o;
  p.q_batch_stride=p.o_batch_stride=8*256;
  p.k_batch_stride=p.v_batch_stride=2*stride_h;
  p.q_head_stride=p.o_head_stride=4*256;
  p.k_head_stride=p.v_head_stride=stride_h;
  p.q_row_stride=p.o_row_stride=256;
  p.k_row_stride=p.v_row_stride=stride_n;
  p.b=1;p.h=p.h_k=2;p.h_h_k_ratio=1;
  p.seqlen_q=4;p.seqlen_k=len;p.d=p.d_rounded=256;
  p.seqlen_q_rounded=128;p.seqlen_k_rounded=(len+127)/128*128;
  p.scale_softmax=1.f/16.f;p.scale_softmax_log2=1.4426950408889634f/16.f;
  p.p_dropout=p.rp_dropout=1;p.p_dropout_in_uint8_t=255;
  p.scale_softmax_rp_dropout=p.scale_softmax;
  p.window_size_left=p.window_size_right=-1;
  p.seqlenq_ngroups_swapped=true;
  p.is_bf16=std::is_same<T,cutlass::bfloat16_t>::value;
  p.num_splits=num_splits_heuristic(2,48,(len+63)/64,128);
  p.softmax_lse_ptr=tmp;p.softmax_lseaccum_ptr=((float*)tmp)+32;
  p.oaccum_ptr=((float*)tmp)+1024;
  if (p.num_splits>1) return launch<T,true>(p,(cudaStream_t)stream);
  return launch<T,false>(p,(cudaStream_t)stream);
}
extern "C" __declspec(dllexport) int run(void* q,void* k,void* v,void* o,void* tmp,
                                  int len,int stride_h,int stride_n,void* stream,int bf16) {
  try {
    if (bf16) return dispatch<cutlass::bfloat16_t>(q,k,v,o,tmp,len,stride_h,stride_n,stream);
    return dispatch<cutlass::half_t>(q,k,v,o,tmp,len,stride_h,stride_n,stream);
  } catch (...) {return -1;}
}
