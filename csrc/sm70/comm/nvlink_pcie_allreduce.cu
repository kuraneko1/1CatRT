// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Host-mapped PCIe TP2 allreduce fast paths (SM70).
// Split from nvlink_allreduce.cu to respect the CUDA monolith LOC cap.
// SILICON HYGIENE: zero local-memory spill (lmem == 0), AOT sm_70.
#include "comm/nvlink_pcie_allreduce.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 1d: Host-Mapped PCIe Single-Barrier Peer-Read AllReduce FP16 ----
// Each rank writes its send buffer once to its own host-mapped slot, syncs
// once, then reads the peer's host slot while keeping its own partial in local
// GPU VRAM. This cuts PCIe traffic from 3N (write self + read self + read peer)
// to 2N and avoids host reads of the local partial. Graph-safe via per-block
// generation flags and double-buffered slots.
template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4)
void p2p_allreduce_host_peer_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ send_buf,
    __half* __restrict__ recv_buf, size_t count, int self) {
  static_assert(WORLD_SIZE == 2,
                "host peer-read allreduce supports TP2 only");
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const int peer = self ^ 1;
  const size_t vec_count = count >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
  uint4* dst_v = reinterpret_cast<uint4*>(recv_buf);
  uint4* self_stage = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
  const uint4* peer_stage =
      reinterpret_cast<const uint4*>(tbl->stage_in[slot][peer]);
  for (size_t i = tid; i < vec_count; i += stride) {
    st_cg_v4_u32(&self_stage[i], __ldg(src_v + i));
  }
  const size_t tail_base = vec_count << 3;
  if (blockIdx.x == 0 && tail_base < count) {
    uint16_t* self_tail = reinterpret_cast<uint16_t*>(self_stage) + tail_base;
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(send_buf);
    for (size_t i = threadIdx.x; tail_base + i < count; i += blockDim.x) {
      self_tail[i] = src_s[tail_base + i];
    }
  }
  p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, WORLD_SIZE, gen);
  for (size_t i = tid; i < vec_count; i += stride) {
    const uint4 own = __ldg(src_v + i);
    const uint4 peer_v = ld_global_cv_v4_u32(&peer_stage[i]);
    float a0, a1, a2, a3, a4, a5, a6, a7;
    unpack_u4_to_f8(own, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(peer_v, a0, a1, a2, a3, a4, a5, a6, a7);
    dst_v[i] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  }
  if (blockIdx.x == 0 && tail_base < count) {
    const uint16_t* peer_tail =
        reinterpret_cast<const uint16_t*>(peer_stage) + tail_base;
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(send_buf);
    for (size_t i = threadIdx.x; tail_base + i < count; i += blockDim.x) {
      float acc = __half2float(u16_to_half(src_s[tail_base + i]));
      acc += __half2float(u16_to_half(ld_global_cv_u16(&peer_tail[i])));
      recv_buf[tail_base + i] = __float2half_rn(acc);
    }
  }
  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 4b: Host-Mapped PCIe Peer-Copy VRAM Mirror AllReduce FP16 ----
// For large tensors on PCIe host-mapped topologies with peer memory access,
// each rank pushes its full send buffer directly into the peer's VRAM mirror
// (one outbound direction only) and then reduces from local HBM. Uses the
// existing host-mapped paired block barriers (no native P2P atomics required).
template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4)
void p2p_allreduce_device_mirror_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ send_buf,
    __half* __restrict__ recv_buf, size_t count, int self) {
  static_assert(WORLD_SIZE == 2,
                "device mirror allreduce supports TP2 host-mapped path only");
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  constexpr size_t kChunkElems = kP2PMirrorBytes / sizeof(__half);
  const int peer = self ^ 1;
  uint4* const peer_mirror =
      reinterpret_cast<uint4*>(tbl->p2p_mirror[peer]);
  const uint4* const own_mirror =
      reinterpret_cast<const uint4*>(tbl->p2p_mirror[self]);

  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  for (size_t offset = 0; offset < count; offset += kChunkElems, ++cur_gen) {
    const size_t chunk =
        (count - offset < kChunkElems) ? (count - offset) : kChunkElems;
    const size_t vec_count = chunk >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf + offset);
    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf + offset);
    const uint32_t slot = cur_gen & 1u;

    for (size_t i = tid; i < vec_count; i += stride) {
      peer_mirror[i] = __ldg(src_v + i);
    }
    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, WORLD_SIZE,
                                  cur_gen);

    for (size_t i = tid; i < vec_count; i += stride) {
      const uint4 own = __ldg(src_v + i);
      const uint4 peer_v = own_mirror[i];
      float a0, a1, a2, a3, a4, a5, a6, a7;
      unpack_u4_to_f8(own, a0, a1, a2, a3, a4, a5, a6, a7);
      add_u4_to_f8(peer_v, a0, a1, a2, a3, a4, a5, a6, a7);
      dst_v[i] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    }
    p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, WORLD_SIZE,
                                  cur_gen);
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

}  // namespace

void launch_p2p_allreduce_device_mirror_fp16(const P2PDevTable* tbl,
                                             const void* send_buf,
                                             void* recv_buf, size_t count,
                                             int self, int blocks,
                                             cudaStream_t stream) {
  p2p_allreduce_device_mirror_fp16_kernel<2><<<blocks, kThreadsPerBlock, 0,
                                               stream>>>(
      tbl, static_cast<const __half*>(send_buf),
      static_cast<__half*>(recv_buf), count, self);
}

void launch_p2p_allreduce_host_peer_fp16(const P2PDevTable* tbl,
                                         const void* send_buf, void* recv_buf,
                                         size_t count, int self, int blocks,
                                         cudaStream_t stream) {
  p2p_allreduce_host_peer_fp16_kernel<2><<<blocks, kThreadsPerBlock, 0,
                                           stream>>>(
      tbl, static_cast<const __half*>(send_buf),
      static_cast<__half*>(recv_buf), count, self);
}

void preload_pcie_host_allreduce_kernels() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr,
                              p2p_allreduce_device_mirror_fp16_kernel<2>);
  (void)cudaFuncGetAttributes(&attr,
                              p2p_allreduce_host_peer_fp16_kernel<2>);
}

}  // namespace onecat::comm
