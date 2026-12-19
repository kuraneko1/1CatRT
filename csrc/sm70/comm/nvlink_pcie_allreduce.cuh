// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Host-mapped PCIe allreduce fast paths (TP2).
#pragma once

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

void launch_p2p_allreduce_device_mirror_fp16(const P2PDevTable* tbl,
                                             const void* send_buf,
                                             void* recv_buf, size_t count,
                                             int self, int blocks,
                                             cudaStream_t stream);
void launch_p2p_allreduce_host_peer_fp16(const P2PDevTable* tbl,
                                         const void* send_buf, void* recv_buf,
                                         size_t count, int self, int blocks,
                                         cudaStream_t stream);
void preload_pcie_host_allreduce_kernels();

}  // namespace onecat::comm
