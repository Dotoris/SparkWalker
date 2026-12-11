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
#include <algorithm>
#include <random>

#include <cub/cub.cuh>  // NOLINT

#include "app.cuh"
#include "gpu_task.cuh"
#include "myrand.cuh"

// Rejection test "y <= weight of neighbor i". The pipeline emits a non-template
// overload per walker in generated/device_fns.cuh that decides the test from
// weight bounds before doing graph lookups; overload resolution prefers it.
// This template is the fallback for walkers it could not rewrite. Build with
// -DFLEXI_NO_LAZY_ACCEPT to always evaluate get_weight() (for A/B runs).
//
// walker_consts(walker) returns the walker's run-constant subexpressions (also
// generated); kernels evaluate it once and hand the result to the sampler.
struct NoWalkerConsts {};
template <typename walker_t>
__host__ __device__ __forceinline__ NoWalkerConsts walker_consts(walker_t* walker) {
  return NoWalkerConsts();
}
// Fallbacks for the generated label-index functions (device_fns.cuh): a
// walker without a label index starts and advances its task the plain way.
template <typename walker_t, typename TaskType>
__host__ __device__ __forceinline__ void task_begin(walker_t* walker, TaskType* task,
                                                    vtx_t start, int id) {
  *task = TaskType(walker->graph, start, id);
}
template <typename walker_t, typename TaskType>
__host__ __device__ __forceinline__ void task_advance(walker_t* walker, TaskType* task,
                                                      vtx_t selected) {
  task->update(walker->graph, selected);
}
template <typename walker_t>
inline bool build_label_index_for(walker_t*, graph*) { return false; }
// Fallbacks for the generated alias functions: no static factor, no tables.
template <typename walker_t>
inline bool build_alias_for(walker_t*, graph*) { return false; }
template <typename walker_t, typename TaskType>
__host__ __device__ __forceinline__ weight_t scale_of(walker_t*, TaskType*, int) { return 1; }
// Turns a uniform slot j of the range starting at `off` into a neighbor drawn
// in proportion to the static factor; u is uniform in [0, 1).
__host__ __device__ __forceinline__ vtx_t alias_pick(const AliasEntry* tab, edge_t off,
                                                     vtx_t j, float u) {
  const AliasEntry e = tab[off + j];
  return u < e.prob ? j : (vtx_t)e.alias;
}
// weight_of(): the generated twin of get_weight() where there is one.
template <typename walker_t, typename TaskType>
__device__ __forceinline__ auto weight_of(walker_t* walker, TaskType* task, int i) {
  return walker->get_weight(task, i);
}

// step_consts(walker, consts, task) returns the subexpressions of the weight
// that depend on the task but not on the neighbor (also generated); a sampler
// evaluates it once per step and hands it to every rejection test.
struct NoStepConsts {};
template <typename walker_t, typename consts_t, typename TaskType>
__host__ __device__ __forceinline__ NoStepConsts step_consts(walker_t* walker,
                                                             const consts_t& consts,
                                                             TaskType* task) {
  return NoStepConsts();
}
template <typename walker_t, typename consts_t, typename step_t, typename TaskType>
__device__ __forceinline__ bool lazy_accept(walker_t* walker, const consts_t& consts,
                                            const step_t& step, TaskType* task, int i,
                                            weight_t y) {
  return !(y > walker->get_weight(task, i));
}
template <typename walker_t, typename consts_t, typename step_t, typename TaskType>
__device__ __forceinline__ bool rjs_accept(walker_t* walker, const consts_t& consts,
                                           const step_t& step, TaskType* task, int i,
                                           weight_t y) {
#ifdef FLEXI_NO_LAZY_ACCEPT
  return !(y > walker->get_weight(task, i));
#else
  return lazy_accept(walker, consts, step, task, i, y);
#endif
}

template <typename walker_t, typename state_t, typename TaskType = typename walker_t::TaskType>
__device__ inline vtx_t sampler_warp_exp_jump_stable(walker_t* walker, TaskType* task,
                                     state_t* state) {
  vtx_t size = task->degree;
  int lid = threadIdx.x % WARP_SIZE;
  vtx_t padded_size = ((size + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;

  ll selected_id = -1;
  ll global_selected_id = -1;

  weight_t global_min_key = FLT_MAX;
  int thresh_update_counter = 0;
  weight_t min_key = FLT_MAX; 
  weight_t temp_key = FLT_MAX;
  weight_t w;

  weight_t thresh = 0;

  // initialize global thresh 
  int i = lid;
  while (i < padded_size) {
    if (i < size) {
      w = weight_of(walker, task, i);
      if (w > 0) {
        selected_id = i + (ll)size * lid;
        min_key = -(logf(myrand_uniform(state)) / w);
      }
    }
    global_min_key = warpReduceMin(min_key);
    i += WARP_SIZE;
    if (global_min_key != FLT_MAX) {
      global_selected_id = warpReduceMax(((ll)(global_min_key==min_key))*selected_id);
      thresh = -logf(myrand_uniform(state))/global_min_key;
      break;
    }
  }
  // temporarily assume that the threshold will be computed in the first 32 elements
  // if (global_max_key == 0) assert(false); 

  for ( ; i < padded_size; i += WARP_SIZE) {
    if (i < size) {
      w = weight_of(walker, task, i);

      if (w > 0) {
        thresh -= w;
        if (thresh <= 0) {
          temp_key = exp((-global_min_key)*w);
          temp_key = temp_key + (myrand_uniform(state))*(1-temp_key);
          thresh = -logf(myrand_uniform(state))/global_min_key; 
          temp_key = -logf(temp_key)/w;
          if (temp_key < min_key) {
            min_key = temp_key;
            selected_id = i + (ll)size * lid;
          }
          
        }
      }

    }

    thresh_update_counter++;

    if (thresh_update_counter == UPDATE) {
      __syncwarp();
      temp_key = warpReduceMin(min_key);
      if (temp_key < global_min_key) {
        global_min_key = temp_key;
        global_selected_id = warpReduceMax(((ll)(temp_key==min_key))*selected_id);
      }
      thresh = -logf(myrand_uniform(state))/global_min_key;
      // reset  
      min_key = FLT_MAX;
      thresh_update_counter = 0;
      __syncwarp();
    }
  }

  // Output final edge
  __syncwarp();
  temp_key = warpReduceMin(min_key);
  if (temp_key < global_min_key) {
    global_min_key = temp_key;
    global_selected_id = warpReduceMax(((ll)(temp_key==min_key))*selected_id);
  }
  
  if (global_min_key == FLT_MAX) return -1;

  // selected_id = warpReduceMax(((int)(temp_key==max_key))*selected_id);
  return global_selected_id % size;
}



template <typename walker_t, typename state_t, typename consts_t, typename TaskType = typename walker_t::TaskType>
__device__ __forceinline__ vtx_t sampler_rjs_sample_only_select_algo(walker_t* walker, TaskType* task,
                                          state_t* state, weight_t max_weight, vtx_t size, int& reject_counter, bool& continue_rjs,
                                          const consts_t& consts) {
  vtx_t selected = -1;
  weight_t y;
  // Set when neighbors are proposed by the weight's static factor.
  const AliasEntry* alias_tab = walker->graph->alias_tab;
  const auto sconsts = step_consts(walker, consts, task);  // per-step weight terms

  do {
    selected = myrand(state) % size;
    if (alias_tab != nullptr)
      selected = alias_pick(alias_tab, task->neighbor_offset, selected, myrand_uniform(state));
    y = myrand_uniform(state) * max_weight;
    reject_counter++;
    if (reject_counter > REJ_SYNC) {
      continue_rjs = true;
      reject_counter = 0;
      return selected;
    }
  } while (!rjs_accept(walker, consts, sconsts, task, selected, y));

  continue_rjs = false;

  return selected;
}

template <typename walker_t, typename state_t, typename consts_t, typename TaskType = typename walker_t::TaskType>
__device__ inline unsigned int sampler_rjs_sample_only_profile(walker_t* walker, TaskType* task,
                                          state_t* state, weight_t max_weight, const consts_t& consts) {
  vtx_t size = task->degree;
  vtx_t selected = -1;
  weight_t y;
  bool original_skip; 
  unsigned int total_edges = 0;
  const AliasEntry* alias_tab = walker->graph->alias_tab;
  const auto sconsts = step_consts(walker, consts, task);

  if (max_weight > 0) {
    do {
      selected = myrand(state) % size;
      if (alias_tab != nullptr)
        selected = alias_pick(alias_tab, task->neighbor_offset, selected, myrand_uniform(state));
      y = myrand_uniform(state) * max_weight;
      total_edges++;
      original_skip = !rjs_accept(walker, consts, sconsts, task, selected, y);
    } while (total_edges < PROFILE_EDGE_LIMIT_REJ);
  }

  return total_edges;
}

template <typename walker_t, typename state_t, typename TaskType = typename walker_t::TaskType>
__device__ inline vtx_t sampler_warp_exp_jump_stable_profile(walker_t* walker, TaskType* task,
                                     state_t* state) {
  // Profiling scans PROFILE_EDGE_LIMIT entries starting at neighbor_offset;
  // bound by the edges remaining after the offset so the scan never reads past
  // the end of adjncy (vertices near the end of the CSR array).
  vtx_t size = walker->graph->edge_num - task->neighbor_offset;
  int lid = threadIdx.x % WARP_SIZE;
  vtx_t padded_size = PROFILE_EDGE_LIMIT;//((size + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE);

  ll selected_id = -1;
  ll global_selected_id = -1;

  weight_t global_min_key = FLT_MAX;
  int thresh_update_counter = 0;
  weight_t min_key = FLT_MAX; 
  weight_t temp_key = FLT_MAX;
  weight_t w;

  weight_t thresh = 0;

  // initialize global thresh 
  int i = lid;
  while (i < padded_size) {
    if (i < size) {
      w = weight_of(walker, task, i);
      if (w > 0) {
        selected_id = i + (ll)size * lid;
        min_key = -(logf(myrand_uniform(state)) / w);
      }
    }
    global_min_key = warpReduceMin(min_key);
    i += WARP_SIZE;
    if (global_min_key != FLT_MAX) {
      global_selected_id = warpReduceMax(((ll)(global_min_key==min_key))*selected_id);
      thresh = -logf(myrand_uniform(state))/global_min_key;
      break;
    }
  }
  // temporarily assume that the threshold will be computed in the first 32 elements
  // if (global_max_key == 0) assert(false); 

  for ( ; i < padded_size; i += WARP_SIZE) {
    if (i < size) {
      w = weight_of(walker, task, i);

      if (w > 0) {
        thresh -= w;
        if (thresh <= 0) {
          temp_key = exp((-global_min_key)*w);
          temp_key = temp_key + (myrand_uniform(state))*(1-temp_key);
          thresh = -logf(myrand_uniform(state))/global_min_key; 
          temp_key = -logf(temp_key)/w;
          if (temp_key < min_key) {
            min_key = temp_key;
            selected_id = i + (ll)size * lid;
          }
          
        }
      }

    }

    thresh_update_counter++;

    if (thresh_update_counter == UPDATE) {
      __syncwarp();
      temp_key = warpReduceMin(min_key);
      if (temp_key < global_min_key) {
        global_min_key = temp_key;
        global_selected_id = warpReduceMax(((ll)(temp_key==min_key))*selected_id);
      }
      thresh = -logf(myrand_uniform(state))/global_min_key;
      // reset  
      min_key = FLT_MAX;
      thresh_update_counter = 0;
      __syncwarp();
    }
  }

  // Output final edge
  __syncwarp();
  temp_key = warpReduceMin(min_key);
  if (temp_key < global_min_key) {
    global_min_key = temp_key;
    global_selected_id = warpReduceMax(((ll)(temp_key==min_key))*selected_id);
  }
  
  if (global_min_key == FLT_MAX) return -1;

  // selected_id = warpReduceMax(((int)(temp_key==max_key))*selected_id);
  return global_selected_id % size;
}


