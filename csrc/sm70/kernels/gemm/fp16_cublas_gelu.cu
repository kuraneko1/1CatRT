// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — FP16 GEMM with fused exact tanh-approx GELU (+ bias)
// epilogue on the cached cuBLASLt TN path, with cuBLASGemmEx fallback.
// Zero getenv, lmem == 0.

#include "fp16_gemm_common.cuh"

#include <cublasLt.h>

#include "fp16_cublas_lt_bridge.cuh"

namespace {

using onecat::fp16_detail::fp16_cublaslt_tn_epilogue;
using onecat::fp16_detail::kLtEpiGelu;
using onecat::fp16_detail::kLtEpiGeluBias;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;

__device__ __forceinline__ float fp16_gemm_gelu_tanh_f32(float x) {
  const float k = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

__global__ void fp16_gemm_gelu_kernel(const half* __restrict__ in,
                                      const half* __restrict__ bias,
                                      half* __restrict__ out, int m, int n) {
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    float v = __half2float(in[idx]);
    if (bias != nullptr) {
      const int col = static_cast<int>(idx % static_cast<size_t>(n));
      v += __half2float(__ldg(bias + col));
    }
    out[idx] = __float2half_rn(fp16_gemm_gelu_tanh_f32(v));
  }
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16_gelu(OnecatSession sess,
                                              const OnecatGemmFp16Desc* desc,
                                              OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_gelu: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_fp16_gelu: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->out_fp32 || desc->beta != 0.0f) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_gelu: requires FP16 output and beta==0");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  if (desc->k == 0 || desc->c == nullptr || desc->a == nullptr ||
      desc->b == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_gelu: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_fp16_gelu");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int cur_dev = onecat::sm70::resolve_device(sess, stream);
  const int epilogue = desc->bias != nullptr ? kLtEpiGeluBias : kLtEpiGelu;
  const bool use_lt = desc->alpha == 1.0f && desc->m >= 9 &&
                      desc->n >= 8 && desc->k >= 64 &&
                      (desc->n & 7) == 0 && (desc->k & 7) == 0;
  bool lt_ok = false;
  if (use_lt) {
    lt_ok = fp16_cublaslt_tn_epilogue(
        sess, cur_dev, desc->n, desc->m, desc->k, desc->alpha, 0.0f, desc->b,
        desc->a, desc->c, desc->bias, epilogue, cu_stream);
  }
  if (!lt_ok) {
    cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
    OnecatStatus st = check_cublas(cublasSetStream(cublas, cu_stream),
                                   "onecat_gemm_fp16_gelu cublasSetStream");
    if (st != ONECAT_OK) {
      return st;
    }
    const float alpha = desc->alpha;
    const float beta = 0.0f;
    cublasStatus_t cb_st =
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                     desc->k, &alpha, desc->b, CUDA_R_16F, desc->k, desc->a,
                     CUDA_R_16F, desc->k, &beta, desc->c, CUDA_R_16F, desc->n,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                           desc->k, &alpha, desc->b, CUDA_R_16F, desc->k,
                           desc->a, CUDA_R_16F, desc->k, &beta, desc->c,
                           CUDA_R_16F, desc->n, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT);
    }
    st = check_cublas(cb_st, "onecat_gemm_fp16_gelu cublasGemmEx");
    if (st != ONECAT_OK) {
      return st;
    }
    const size_t total = static_cast<size_t>(desc->m) * desc->n;
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
    fp16_gemm_gelu_kernel<<<blocks, threads, 0, cu_stream>>>(
        static_cast<const half*>(desc->c),
        static_cast<const half*>(desc->bias), static_cast<half*>(desc->c),
        desc->m, desc->n);
    return check_kernel_launch("fp16_gemm_gelu_kernel");
  }
  return ONECAT_OK;
}
