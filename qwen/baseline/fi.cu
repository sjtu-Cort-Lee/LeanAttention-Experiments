#include <algorithm>
#include <sstream>
#include <cuda_runtime.h>
using ushort=unsigned short;
#include <flashinfer/utils.cuh>
// Build only this experiment's sm_89, D=256, GQA=4 specializations.
#undef DISPATCH_GQA_GROUP_SIZE
#define DISPATCH_GQA_GROUP_SIZE(val,N,...) { constexpr size_t N=4; __VA_ARGS__ }
#undef DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM
#define DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(val,N,...) { constexpr uint32_t N=2; __VA_ARGS__ }
#undef DISPATCH_HEAD_DIM
#define DISPATCH_HEAD_DIM(val,N,...) { constexpr uint32_t N=256; __VA_ARGS__ }
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/decode.cuh>

using namespace flashinfer;
template<typename T> int dispatch(void* q,void* k,void* v,void* o,void* tmp,
                                  int len,int stride_h,int stride_n,void* stream) {
  SingleDecodeParams<T,T,T> p((T*)q,(T*)k,(T*)v,(T*)o,nullptr,len,8,2,QKVLayout::kHND,
                                256,-1,0.f,1.f/16.f,1.f,10000.f);
  p.kv_stride_h=stride_h;
  p.kv_stride_n=stride_n;
  return (int)SingleDecodeWithKVCacheDispatched<256,PosEncodingMode::kNone,
      DefaultAttention<false,false,false,false>>(p,(T*)tmp,(cudaStream_t)stream);
}
extern "C" __declspec(dllexport) int run(void* q,void* k,void* v,void* o,void* tmp,
                                  int len,int stride_h,int stride_n,void* stream,int bf16) {
  try {
    if (bf16) return dispatch<nv_bfloat16>(q,k,v,o,tmp,len,stride_h,stride_n,stream);
    return dispatch<half>(q,k,v,o,tmp,len,stride_h,stride_n,stream);
  } catch (...) {return -1;}
}
