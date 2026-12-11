/* ====================================================================
 * Copyright (2024) Bytedance Ltd. and/or its affiliates
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ====================================================================
 */
#pragma once
#include <gflags/gflags.h>

#include <algorithm>
#include <iostream>

#include "generated/graph.cuh"
#include "util.cuh"

DECLARE_bool(umgraph);

class gpu_graph_base {
 public:
  vtx_t vtx_num;               // vertex number
  edge_t edge_num;             // edge number
  vtx_t* adjncy;               // edge list
  weight_t* adjwgt = nullptr;  // edge weight
  edge_t* xadj;                // vertex list (the offset of edge, csr)
  edge_t* label_off = nullptr;  // label index offsets (see graph_base)
  int label_num = 0;
  int label_stride = 0;
  AliasEntry* alias_tab = nullptr;  // alias tables (see graph_base)
  vtx_t* conn_tab = nullptr;        // connectivity table (see graph_base)

 public:
  ~gpu_graph_base() {
    if (label_off) cudaFree(label_off);
    if (alias_tab) cudaFree(alias_tab);
    if (conn_tab) cudaFree(conn_tab);
    if (xadj) cudaFree(xadj);
    if (adjncy) cudaFree(adjncy);
    if (adjwgt) cudaFree(adjwgt);
  }
  gpu_graph_base() {}
  explicit gpu_graph_base(graph* ginst) {
    vtx_num = ginst->vert_count;
    edge_num = ginst->edge_count;

    ll xadj_sz = sizeof(edge_t) * (ginst->vert_count + 1);
    ll edge_sz = sizeof(vtx_t) * ginst->edge_count;

    ll weight_sz = sizeof(weight_t) * ginst->edge_count;

    if (FLAGS_umgraph) {
      CUDA_RT_CALL(cudaMallocManaged(&xadj, xadj_sz));
      CUDA_RT_CALL(cudaMallocManaged(&adjncy, edge_sz));
      CUDA_RT_CALL(cudaMallocManaged(&adjwgt, weight_sz));
    } else {
      CUDA_RT_CALL(cudaMalloc(&xadj, xadj_sz));
      CUDA_RT_CALL(cudaMalloc(&adjncy, edge_sz));
      CUDA_RT_CALL(cudaMalloc(&adjwgt, weight_sz));
    }
    CUDA_RT_CALL(
        cudaMemcpy(xadj, ginst->xadj, xadj_sz, cudaMemcpyHostToDevice));
    CUDA_RT_CALL(
        cudaMemcpy(adjncy, ginst->adjncy, edge_sz, cudaMemcpyHostToDevice));
    CUDA_RT_CALL(
        cudaMemcpy(adjwgt, ginst->weight, weight_sz, cudaMemcpyHostToDevice));
    if (ginst->label_off) {
      label_num = ginst->label_num;
      label_stride = ginst->label_stride;
      ll off_sz = sizeof(edge_t) * (ll)ginst->vert_count * label_stride;
      if (FLAGS_umgraph) {
        CUDA_RT_CALL(cudaMallocManaged(&label_off, off_sz));
      } else {
        CUDA_RT_CALL(cudaMalloc(&label_off, off_sz));
      }
      CUDA_RT_CALL(cudaMemcpy(label_off, ginst->label_off, off_sz, cudaMemcpyHostToDevice));
    }
    if (ginst->alias_tab) {
      ll tab_sz = sizeof(AliasEntry) * (ll)ginst->edge_count;
      if (FLAGS_umgraph) {
        CUDA_RT_CALL(cudaMallocManaged(&alias_tab, tab_sz));
      } else {
        CUDA_RT_CALL(cudaMalloc(&alias_tab, tab_sz));
      }
      CUDA_RT_CALL(cudaMemcpy(alias_tab, ginst->alias_tab, tab_sz, cudaMemcpyHostToDevice));
    }
    if (ginst->conn_tab) {
      ll conn_sz = sizeof(vtx_t) * (ll)ginst->conn_buckets * CONN_BUCKET;
      if (FLAGS_umgraph) {
        CUDA_RT_CALL(cudaMallocManaged(&conn_tab, conn_sz));
      } else {
        CUDA_RT_CALL(cudaMalloc(&conn_tab, conn_sz));
      }
      CUDA_RT_CALL(cudaMemcpy(conn_tab, ginst->conn_tab, conn_sz, cudaMemcpyHostToDevice));
    }
  }

  __host__ __device__ vtx_t getDegree(vtx_t idx) { return xadj[idx + 1] - xadj[idx]; }
  __device__ void print_max_degree() {
    int gid = (blockDim.x * blockIdx.x) + threadIdx.x;
    if (gid == 0) {
      vtx_t max_degree = 0;
      vtx_t max_idx = 0;
      for (auto i = 0; i < vtx_num; i++) {
        vtx_t degree = xadj[i + 1] - xadj[i];
        if (degree > max_degree) {
          max_degree = degree;
          max_idx = i;
        }
      }
      printf("Max degree: %d, idx: %d\n", max_degree, max_idx);
    }
  }

  __host__ __device__ bool binarySearch(vtx_t* arr, vtx_t size, vtx_t target) {
    vtx_t l = 0;
    vtx_t r = size - 1;
    while (l <= r) {
      vtx_t m = l + (r - l) / 2;
      // Check if x is present at mid
      if (arr[m] == target) return true;
      // If x greater, ignore left half
      if (arr[m] < target) l = m + 1;
      // If x is smaller, ignore right half
      else
        r = m - 1;
    }
    // If we reach here, then element was not present
    return false;
  }
  // Looks dst up in src's buckets of the connectivity table: a hit, or a
  // bucket with a free slot (dst would have been put there), ends the search.
#ifndef __CUDA_ARCH__
  __attribute__((noinline))  // host: keep callers of check_connect() small
#endif
  __host__ __device__ bool conn_lookup(vtx_t src, vtx_t dst) {
    const size_t first = conn_first(xadj[src], src);
    const unsigned n = (unsigned)(conn_first(xadj[src + 1], src + 1) - first);
    unsigned b = conn_slot(dst, n);
    for (unsigned t = 0; t < n; t++) {
      const vtx_t* bk = conn_tab + (first + b) * CONN_BUCKET;
      bool free_slot = false;
      for (int j = 0; j < CONN_BUCKET; j++) {
        if (bk[j] == dst) return true;
        free_slot |= bk[j] == CONN_EMPTY;
      }
      if (free_slot) return false;
      b = b + 1 == n ? 0 : b + 1;
    }
    return false;
  }
  __host__ __device__ bool check_connect(vtx_t src, vtx_t dst) {
    if (conn_tab != nullptr) return conn_lookup(src, dst);
    // check whether vertex src and dst are connected using binary search
    vtx_t src_degree = getDegree(src);

    return binarySearch(adjncy + xadj[src], src_degree, dst);
  }

  __host__ __device__ bool binarySearch(vtx_t* arr, vtx_t size, vtx_t target, edge_t* prev_offset) {
    vtx_t l = 0;
    vtx_t r = size - 1;
    while (l <= r) {
      vtx_t m = l + (r - l) / 2;
      // Check if x is present at mid
      if (arr[m] == target) {
        *prev_offset = m;
        return true;
      }
      // If x greater, ignore left half
      if (arr[m] < target) l = m + 1;
      // If x is smaller, ignore right half
      else
        r = m - 1;
    }
    // If we reach here, then element was not present
    return false;
  }
  __host__ __device__ bool check_connect(vtx_t src, vtx_t dst, edge_t* prev_offset) {
    // check whether vertex src and dst are connected using binary search
    vtx_t src_degree = getDegree(src);
    return binarySearch(adjncy + xadj[src], src_degree, dst, prev_offset);
  }
};