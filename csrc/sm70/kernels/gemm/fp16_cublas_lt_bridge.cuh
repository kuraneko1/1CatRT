// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Internal bridge to the cached cuBLASLt FP16 TN GEMM path
// (shared by fp16_cublas.cu and fp16_cublas_gelu.cu).
#pragma once

#include "onecat/types.h"

#include <cuda_runtime.h>

namespace onecat::fp16_detail {

enum Fp16LtEpilogue : int {
  kLtEpiDefault = 0,
  kLtEpiBias = 1,
  kLtEpiGelu = 2,
  kLtEpiGeluBias = 3,
};

bool fp16_cublaslt_tn_epilogue(OnecatSession sess, int dev, int n, int m,
                               int k, float alpha, float beta,
                               const void* b_ptr, const void* a_ptr,
                               void* c_ptr, const void* bias_ptr,
                               int epilogue, cudaStream_t stream);

}  // namespace onecat::fp16_detail
