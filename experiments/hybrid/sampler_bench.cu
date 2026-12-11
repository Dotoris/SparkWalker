// sampler_bench.cu — the four classic samplers for a dynamic walk step, each
// on the GPU alone and on the CPU alone (one method per run, --method).
//
//   ITS  inverse transform: every weight of the current vertex, their prefix
//        sums, then a search for one uniform draw.
//   ALS  alias method: every weight, an alias table over them (rebuilt every
//        step, since the weights depend on the walk's state), one O(1) draw.
//   RJS  rejection: uniform neighbor, accepted with weight / bound. The bound
//        is FlexiWalker's compiler-derived max weight; the test is the
//        generated lazy accept.
//   RVS  reservoir: one pass over every weight, no extra memory.
//
// GPU: RJS and RVS are FlexiWalker's own kernels (walker_select_algo with the
// RVS branch switched off, walker_ervs_only). ITS and ALS are written here in
// the same style: one warp per walker, the warp computes 32 weights at a time,
// per-warp scratch sized for the largest degree. "gpu-flexi" is FlexiWalker's
// default (per-vertex choice between RJS and RVS), for reference.
// CPU: one walker per thread at a time, OpenMP over walkers, same generated
// weight functions (weight_of, max_weight_of, lazy_accept) on a host view of
// the graph.
//
// Prints one RESULT line per timed repetition; walk statistics of the first
// walks serve as a cross-check that every method samples the same walk.
#include <gflags/gflags.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "app.cuh"
#include "gpu_task.cuh"
#include "util.cuh"
#include "walker.cuh"

#include "generated/gpu_graph.cuh"
#include "generated/walker_traits.cuh"

DEFINE_bool(Deepwalk, false, "");
DEFINE_bool(PPR, false, "");
DEFINE_bool(Node2vec, false, "");
DEFINE_bool(Node2vec_weighted, false, "");
DEFINE_bool(Metapath, false, "");
DEFINE_bool(Metapath_weighted, false, "");
DEFINE_bool(PPR_second, false, "");
DEFINE_bool(umgraph, false, "");
DEFINE_bool(lognorm, false, "");

DEFINE_string(walker, "Node2vec", "Node2vec | Node2vec_weighted | Metapath | Metapath_weighted | PPR_second");
DEFINE_string(config, "", "graph config file (config/graphs/*.config format)");
DEFINE_string(method, "gpu-rjs",
              "gpu-its | gpu-als | gpu-rjs | gpu-rvs | gpu-flexi | cpu-its | cpu-als | cpu-rjs | cpu-rvs");
DEFINE_int32(d, 80, "walk length (Metapath: schema length)");
DEFINE_double(p, 2.0, "node2vec p");
DEFINE_double(q, 0.5, "node2vec q");
DEFINE_double(alpha, 0.2, "second-order pagerank alpha");
DEFINE_int32(reps, 3, "timed repetitions (fewer once --rep_budget seconds are spent)");
DEFINE_double(rep_budget, 60, "stop repeating once this many seconds of timed walks are done");
DEFINE_int64(max_walkers, 0, "0 = one walker per vertex; else every k-th vertex (id order) so that "
                             "at most this many walk");
DEFINE_bool(stats, true, "print walk statistics of the first walks");
DEFINE_double(scratch_gb, 3.0, "GPU ITS/ALS: per-warp scratch beyond this goes to managed memory");
DEFINE_string(tag, "", "dataset name for the RESULT lines");

static const int kSchema[] = {0, 1, 2, 3, 4};
static const int kSchemaLen = 5;
enum { M_ITS = 0, M_ALS = 1 };

// ------------------------------------------------------------------ helpers
template <typename T>
static T* thp_alloc(size_t n) {
  size_t b = ((n * sizeof(T) + (1u << 21) - 1) >> 21) << 21;
  void* p = aligned_alloc(1u << 21, b);
  if (!p) { perror("aligned_alloc"); exit(1); }
  madvise(p, b, MADV_HUGEPAGE);
  return static_cast<T*>(p);
}
template <typename T>
static T* thp_copy(const T* src, size_t n) {
  T* dst = thp_alloc<T>(n);
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; i++) dst[i] = src[i];
  return dst;
}

struct Rng {  // splitmix64
  uint64_t s;
  inline uint64_t next64() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  inline uint32_t below(uint32_t n) { return (uint32_t)(((next64() >> 32) * (uint64_t)n) >> 32); }
  inline double u53() { return (next64() >> 11) * (1.0 / 9007199254740992.0); }          // [0, 1)
  inline double u53_open0() { return ((next64() >> 11) + 1) * (1.0 / 9007199254740992.0); } // (0, 1]
  inline float uf_open0() { return ((next64() >> 40) + 1) * (1.0f / 16777216.0f); }        // (0, 1]
};

template <typename WT>
static WT* make_walker(gpu_graph* g, int depth, int* schema) {
  if constexpr (std::is_same_v<WT, Node2vec> || std::is_same_v<WT, Node2vec_weighted>)
    return new WT(g, depth, (float)FLAGS_p, (float)FLAGS_q);
  else if constexpr (std::is_same_v<WT, Metapath> || std::is_same_v<WT, Metapath_weighted>)
    return new WT(g, depth, schema, kSchemaLen);
  else
    return new WT(g, depth, (float)FLAGS_alpha);
}

// check_connect() is a binary search, and the prepared files are not sorted.
static void sort_adjacency(graph* g) {
#pragma omp parallel
  {
    std::vector<std::tuple<vtx_t, weight_t, int>> tmp;
#pragma omp for schedule(dynamic, 4096)
    for (vtx_t v = 0; v < g->vert_count; v++) {
      edge_t lo = g->xadj[v], hi = g->xadj[v + 1];
      if (std::is_sorted(g->adjncy + lo, g->adjncy + hi)) continue;
      tmp.resize(hi - lo);
      for (edge_t e = lo; e < hi; e++)
        tmp[e - lo] = {g->adjncy[e], g->weight[e], g->edge_label ? g->edge_label[e] : 0};
      std::sort(tmp.begin(), tmp.end());
      for (edge_t e = lo; e < hi; e++) {
        g->adjncy[e] = std::get<0>(tmp[e - lo]);
        g->weight[e] = std::get<1>(tmp[e - lo]);
        if (g->edge_label) g->edge_label[e] = std::get<2>(tmp[e - lo]);
      }
    }
  }
}

// Statistics of the first M walks against the host graph (as in hybrid_walk).
static void walk_stats(const char* tag, const vtx_t* res, int M, int depth, const gpu_graph* g,
                       bool metapath) {
  u64 steps = 0, bad = 0, second = 0, ret = 0, conn = 0, badlabel = 0;
  double wsum = 0;
  auto edge = [&](vtx_t a, vtx_t b) -> int64_t {
    const vtx_t* lo = g->adjncy + g->xadj[a];
    const vtx_t* hi = g->adjncy + g->xadj[a + 1];
    const vtx_t* it = std::lower_bound(lo, hi, b);
    return (it != hi && *it == b) ? (it - g->adjncy) : -1;
  };
#pragma omp parallel for reduction(+ : steps, bad, second, ret, conn, badlabel, wsum) schedule(dynamic, 1024)
  for (int i = 0; i < M; i++) {
    const vtx_t* w = res + (u64)i * depth;
    for (int t = 1; t < depth && w[t] != -1; t++) {
      steps++;
      int64_t e = edge(w[t - 1], w[t]);
      if (e < 0) { bad++; continue; }
      if (g->adjwgt) wsum += g->adjwgt[e];
      if (metapath && g->edge_label[e] != kSchema[(t - 1) % kSchemaLen]) badlabel++;
      if (t >= 2) {
        second++;
        if (w[t] == w[t - 2]) ret++;
        else if (edge(w[t - 2], w[t]) >= 0) conn++;
      }
    }
  }
  printf("[stats %-9s] avg_len=%.3f non_edges=%llu wrong_labels=%llu  P(return)=%.4f  "
         "P(common-neighbor)=%.4f  mean_edge_weight=%.4f\n",
         tag, (double)steps / M, bad, badlabel, second ? (double)ret / second : 0.0,
         second ? (double)conn / second : 0.0, steps ? wsum / steps : 0.0);
}

static u64 count_steps(const vtx_t* res, u64 nwalk, int depth) {
  u64 c = 0;
#pragma omp parallel for reduction(+ : c) schedule(static)
  for (u64 i = 0; i < nwalk * depth; i++) c += (res[i] != -1);
  return c - nwalk;
}

// ------------------------------------------------------------- GPU: warp ops
template <typename T>
__device__ __forceinline__ T warp_incl_scan(T v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    T n = __shfl_up_sync(FULL_WARP_MASK, v, o);
    if (lane >= o) v += n;
  }
  return v;
}
template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_WARP_MASK, v, o);
  return v;
}

// ITS, one warp. The prefix sums are stored in two levels: L[i] (float) is
// the inclusive sum within i's group of 32, CE[c] (double) the running total
// at the end of group c, so P[i] = CE[c-1] + L[i] keeps double precision on
// hub-sized lists at about 4 bytes per neighbor. Returns the neighbor index,
// or -1 when every weight is 0.
template <typename WT, typename TT>
__device__ __forceinline__ int its_step(WT* walker, TT* task, double* CE, float* L,
                                        myrandStateArr* st) {
  const int lane = threadIdx.x & 31;
  const int d = task->degree;
  double base = 0;
  for (int b = 0; b < d; b += 32) {
    const int i = b + lane;
    float w = 0;
    if (i < d) {
      w = (float)weight_of(walker, task, i);
      if (!(w > 0)) w = 0;
    }
    const float s = warp_incl_scan(w);
    if (i < d) L[i] = s;
    base += (double)__shfl_sync(FULL_WARP_MASK, s, 31);
    if (lane == 0) CE[b >> 5] = base;
  }
  __syncwarp();
  if (!(base > 0)) return -1;
  double r = 0;
  if (lane == 0) {
    const u64 a = myrand(st) >> 5, c = myrand(st) >> 6;
    r = (a * 67108864.0 + c) * (1.0 / 9007199254740992.0) * base;
    if (r >= base) r = nextafter(base, 0.0);
  }
  r = __shfl_sync(FULL_WARP_MASK, r, 0);
  // First group c with CE[c] > r (exists: CE[last] == base > r), 32-way search.
  int lo = 0, hi = (d + 31) >> 5;
  while (hi - lo > 32) {
    const int step = (hi - lo + 31) >> 5;
    const int probe = min(lo + (lane + 1) * step - 1, hi - 1);
    const unsigned bal = __ballot_sync(FULL_WARP_MASK, CE[probe] > r);
    const int f = __ffs(bal) - 1;
    const int nlo = lo + f * step;
    hi = min(lo + (f + 1) * step, hi);
    lo = nlo;
  }
  {
    const int c = lo + lane;
    const unsigned bal = __ballot_sync(FULL_WARP_MASK, c < hi && CE[c] > r);
    lo += __ffs(bal) - 1;
  }
  // Within group lo: the first i with CE[lo-1] + L[i] > r (the group's last
  // valid entry equals CE[lo], so one exists).
  const double gb = lo ? CE[lo - 1] : 0.0;
  const int i = (lo << 5) + lane;
  const unsigned bal = __ballot_sync(FULL_WARP_MASK, i < d && gb + (double)L[i] > r);
  return (lo << 5) + __ffs(bal) - 1;
}

// ALS, one warp. Builds the full alias table of the current vertex in
// parallel, then draws once. Exact: weights are quantised to integers q_i
// (sum Q) and the table is built in integer units (a bucket holds Q), so the
// deficits of the light items and the surpluses of the heavy ones sum to the
// same value and nothing is left over to rounding. The construction is the
// sweep (two-pointer) form of the alias method, made parallel through prefix
// sums: light k (in index order) takes its alias from the heavy item current
// when it is reached, i.e. the first heavy m with E_m >= C_{k-1} (C: prefix
// sum of deficits, E: of surpluses); heavy m is used up by the first light k
// with C_k > E_m, keeps Q + E_m - C_k of its own bucket and gets heavy m+1 as
// alias.
// Scratch (>= degree entries each): C (u64), W (float, then the bucket
// probabilities), A (alias), I (indices: lights from the front, heavies from
// the back, C likewise).
template <typename WT, typename TT>
__device__ __forceinline__ int als_step(WT* walker, TT* task, u64* C, float* W, int* A, int* I,
                                        myrandStateArr* st) {
  const int lane = threadIdx.x & 31;
  const int d = task->degree;
  const unsigned lt = (1u << lane) - 1;
  double T = 0;
  for (int b = 0; b < d; b += 32) {
    const int i = b + lane;
    float w = 0;
    if (i < d) {
      w = (float)weight_of(walker, task, i);
      if (!(w > 0)) w = 0;
      W[i] = w;
    }
    T += (double)warp_sum(w);
  }
  if (!(T > 0)) return -1;
  // q_i = w_i * 2^K / T with d * sum(q) < 2^61.
  const int K = 60 - (32 - __clz(d));
  const float S = (float)(ldexp(1.0, K) / T);
  __syncwarp();
  u64 Q = 0;
  for (int b = 0; b < d; b += 32) {
    const int i = b + lane;
    const u64 q = i < d ? (u64)(W[i] * S) : 0;
    Q += warp_sum(q);
  }
  const u64 dd = (u64)d;
  u64 runL = 0, runH = 0;
  int nL = 0, nH = 0;
  for (int b = 0; b < d; b += 32) {
    const int i = b + lane;
    const bool valid = i < d;
    const u64 m = valid ? (u64)(W[i] * S) * dd : 0;
    const bool light = valid && m < Q, heavy = valid && !light;
    const u64 cl = warp_incl_scan(light ? Q - m : 0) + runL;
    const u64 ch = warp_incl_scan(heavy ? m - Q : 0) + runH;
    const unsigned lb = __ballot_sync(FULL_WARP_MASK, light);
    const unsigned hb = __ballot_sync(FULL_WARP_MASK, heavy);
    if (light) { const int k = nL + __popc(lb & lt); I[k] = i; C[k] = cl; }
    if (heavy) { const int k = d - 1 - (nH + __popc(hb & lt)); I[k] = i; C[k] = ch; }
    nL += __popc(lb);
    nH += __popc(hb);
    runL = __shfl_sync(FULL_WARP_MASK, cl, 31);
    runH = __shfl_sync(FULL_WARP_MASK, ch, 31);
  }
  __syncwarp();
  const float invQ = (float)(1.0 / (double)Q);
  // Both answers are monotone in the index, so each group of 32 gallops
  // forward from where the previous group ended: O(d) work in total, as in
  // the sequential sweep.
  int hint = 0;
  for (int b = 0; b < nL; b += 32) {  // lights
    const int k = b + lane;
    int a = hint;
    if (k < nL) {
      const u64 cex = k ? C[k - 1] : 0;  // first heavy m >= hint with E_m = C[d-1-m] >= cex
      int z = nH, step = 1;
      for (;;) {
        const int pr = a + step - 1;
        if (pr >= nH) break;
        if (C[d - 1 - pr] >= cex) { z = pr; break; }
        a = pr + 1;
        step <<= 1;
      }
      while (a < z) {
        const int mid = (a + z) >> 1;
        if (C[d - 1 - mid] >= cex) z = mid; else a = mid + 1;
      }
      if (a >= nH) a = nH - 1;
      const int i = I[k];
      W[i] = (float)((u64)(W[i] * S) * dd) * invQ;
      A[i] = I[d - 1 - a];
    }
    hint = __shfl_sync(FULL_WARP_MASK, a, min(31, nL - 1 - b));
  }
  hint = 0;
  for (int b = 0; b < nH; b += 32) {  // heavies
    const int m = b + lane;
    int a = hint;
    if (m < nH) {
      const u64 E = C[d - 1 - m];  // first light k >= hint with C[k] > E
      int z = nL, step = 1;
      for (;;) {
        const int pr = a + step - 1;
        if (pr >= nL) break;
        if (C[pr] > E) { z = pr; break; }
        a = pr + 1;
        step <<= 1;
      }
      while (a < z) {
        const int mid = (a + z) >> 1;
        if (C[mid] > E) z = mid; else a = mid + 1;
      }
      const int i = I[d - 1 - m];
      if (a < nL && m + 1 < nH) {
        W[i] = (float)(Q + E - C[a]) * invQ;
        A[i] = I[d - 2 - m];
      } else {
        W[i] = 1.0f;
        A[i] = i;
      }
    }
    hint = __shfl_sync(FULL_WARP_MASK, a, min(31, nH - 1 - b));
  }
  __syncwarp();
  int sel = 0;
  if (lane == 0) {
    const int j = (int)(((u64)myrand(st) * dd) >> 32);
    const float u = (myrand(st) >> 8) * (1.0f / 16777216.0f);
    sel = u < W[j] ? j : A[j];
  }
  return __shfl_sync(FULL_WARP_MASK, sel, 0);
}

// One warp per walker; warps claim walkers from a shared counter.
template <typename WT, int METHOD>
__global__ void k_warp_walk(WT* walker, const vtx_t* starts, vtx_t* res, int nwalk, int depth,
                            int* gci, char* scratch, size_t slot_bytes, int cap) {
  using TT = typename WT::TaskType;
  __shared__ myrandStateArr st;
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  myrand_init(4242 + METHOD, gid, 0, &st);
  const int lane = threadIdx.x & 31;
  char* my = scratch + (size_t)(gid >> 5) * slot_bytes;
  gpu_graph* g = walker->graph;
  for (;;) {
    int idx = 0;
    if (lane == 0) idx = atomicAdd(gci, 1);
    idx = __shfl_sync(FULL_WARP_MASK, idx, 0);
    if (idx >= nwalk) break;
    TT task;
    const vtx_t s = starts[idx];
    task_begin(walker, &task, s, idx);
    vtx_t* out = res + (u64)idx * depth;
    if (lane == 0) out[0] = s;
    while (task.length < depth) {
      if (task.degree == 0) break;
      int sel;
      if constexpr (METHOD == M_ITS) {
        double* CE = reinterpret_cast<double*>(my);
        sel = its_step(walker, &task, CE, reinterpret_cast<float*>(CE + ((cap + 31) >> 5)), &st);
      } else {
        u64* C = reinterpret_cast<u64*>(my);
        float* W = reinterpret_cast<float*>(C + cap);
        int* A = reinterpret_cast<int*>(W + cap);
        int* I = A + cap;
        sel = als_step(walker, &task, C, W, A, I, &st);
      }
      if (sel < 0) break;
      const vtx_t v = g->adjncy[task.neighbor_offset + sel];
      if (lane == 0) out[task.length] = v;
      task_advance(walker, &task, v);
    }
  }
}

// As in hybrid_walk / src/walk.cu: FlexiWalker's RJS-vs-RVS cost ratio.
template <typename WT>
static bool zero_scan_needed() { return WalkerTraits<WT>::POSSIBLE_ZERO; }

template <typename walker_t, typename TaskType = typename walker_t::TaskType>
static weight_t profile_ratio(walker_t* walker_ptr, int block_num) {
  unsigned int* rv = get_device_ptr<unsigned int>(1, 0);
  unsigned int* rj = get_device_ptr<unsigned int>(1, 0);
  unsigned int rv_h = 0, rj_h = 0;
  float rv_ms = 0, rj_ms = 0;
  cudaEvent_t start, stop;
  CUDA_RT_CALL(cudaEventCreate(&start));
  CUDA_RT_CALL(cudaEventCreate(&stop));
  warmup_kernel<<<1, 1>>>();
  cudaDeviceSynchronize();
  CUDA_RT_CALL(cudaEventRecord(start));
  walker_async_chunk_profile<walker_t>
      <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * (sizeof(TaskType) + sizeof(bool))>>>(walker_ptr, rv);
  CUDA_RT_CALL(cudaEventRecord(stop));
  CUDA_RT_CALL(cudaEventSynchronize(stop));
  CUDA_RT_CALL(cudaEventElapsedTime(&rv_ms, start, stop));
  CUDA_RT_CALL(cudaEventRecord(start));
  if (zero_scan_needed<walker_t>())
    walker_scattered_thread_profile<walker_t, WalkerTraits<walker_t>::UPDATE_FLAG, true>
        <<<block_num, BLOCK_SIZE, 0>>>(walker_ptr, rj);
  else
    walker_scattered_thread_profile<walker_t, WalkerTraits<walker_t>::UPDATE_FLAG, false>
        <<<block_num, BLOCK_SIZE, 0>>>(walker_ptr, rj);
  CUDA_RT_CALL(cudaEventRecord(stop));
  CUDA_RT_CALL(cudaEventSynchronize(stop));
  CUDA_RT_CALL(cudaEventElapsedTime(&rj_ms, start, stop));
  CUDA_RT_CALL(cudaMemcpy(&rv_h, rv, sizeof(unsigned int), cudaMemcpyDeviceToHost));
  CUDA_RT_CALL(cudaMemcpy(&rj_h, rj, sizeof(unsigned int), cudaMemcpyDeviceToHost));
  return (rj_ms / rj_h) / (rv_ms / rv_h);
}

// ------------------------------------------------------------------- CPU
template <typename WT, int METHOD>  // METHOD: 0 ITS, 1 ALS, 2 RJS, 3 RVS
static u64 cpu_walks(WT* walker, const vtx_t* starts, vtx_t* res, int nwalk, int depth, int maxdeg) {
  using TT = typename WT::TaskType;
  u64 trials = 0;
#pragma omp parallel reduction(+ : trials)
  {
    Rng rng{0x9E3779B97F4A7C15ull * (omp_get_thread_num() + 1) + METHOD};
    std::vector<double> P(METHOD <= 1 ? maxdeg : 0);
    std::vector<int> A(METHOD == 1 ? maxdeg : 0), sm, lg;
    if (METHOD == 1) { sm.reserve(maxdeg); lg.reserve(maxdeg); }
    const auto K = walker_consts(walker);
    gpu_graph* g = walker->graph;
#pragma omp for schedule(dynamic, 64)
    for (int idx = 0; idx < nwalk; idx++) {
      TT task;
      task_begin(walker, &task, starts[idx], idx);
      vtx_t* out = res + (u64)idx * depth;
      out[0] = starts[idx];
      while (task.length < depth) {
        const int d = task.degree;
        if (d == 0) break;
        int sel = -1;
        if constexpr (METHOD == 0) {  // ITS
          double s = 0;
          for (int i = 0; i < d; i++) {
            const double w = weight_of(walker, &task, i);
            if (w > 0) s += w;
            P[i] = s;
          }
          if (s > 0) {
            double r = rng.u53() * s;
            if (r >= s) r = std::nextafter(s, 0.0);
            sel = (int)(std::upper_bound(P.begin(), P.begin() + d, r) - P.begin());
          }
        } else if constexpr (METHOD == 1) {  // ALS (Vose)
          double s = 0;
          for (int i = 0; i < d; i++) {
            double w = weight_of(walker, &task, i);
            if (!(w > 0)) w = 0;
            P[i] = w;
            s += w;
          }
          if (s > 0) {
            const double sc = d / s;
            sm.clear();
            lg.clear();
            for (int i = 0; i < d; i++) {
              P[i] *= sc;
              (P[i] < 1.0 ? sm : lg).push_back(i);
            }
            while (!sm.empty() && !lg.empty()) {
              const int l = sm.back(), h = lg.back();
              sm.pop_back();
              A[l] = h;
              P[h] = (P[h] + P[l]) - 1.0;
              if (P[h] < 1.0) { lg.pop_back(); sm.push_back(h); }
            }
            for (int i : lg) { P[i] = 1.0; A[i] = i; }
            for (int i : sm) { P[i] = 1.0; A[i] = i; }  // rounding leftovers
            const int j = (int)rng.below((uint32_t)d);
            sel = rng.u53() < P[j] ? j : A[j];
          }
        } else if constexpr (METHOD == 2) {  // RJS
          const weight_t M = max_weight_of(walker, &task, 0);
          bool ok = M > 0;
          if constexpr (WalkerTraits<WT>::POSSIBLE_ZERO) {
            // As FlexiWalker: make sure some weight is non-zero first.
            if (ok) {
              ok = false;
              for (int i = 0; i < d && !ok; i++) ok = weight_of(walker, &task, i) > 0;
            }
          }
          if (ok) {
            const auto sc = step_consts(walker, K, &task);
            int i;
            weight_t y;
            do {
              i = (int)rng.below((uint32_t)d);
              y = rng.uf_open0() * M;
              trials++;
            } while (!lazy_accept(walker, K, sc, &task, i, y));
            sel = i;
          }
        } else {  // RVS: weighted reservoir of size 1 (Chao) with jumps:
          // the current pick survives up to prefix sum S_j with probability
          // S_a / S_j, so the next replacement is the first j with S_j > S_a / u.
          double S = 0, thr = 0;
          for (int i = 0; i < d; i++) {
            const double w = weight_of(walker, &task, i);
            if (!(w > 0)) continue;
            S += w;
            if (S > thr) {
              sel = i;
              thr = S / rng.u53_open0();
            }
          }
        }
        if (sel < 0) break;
        const vtx_t v = g->adjncy[task.neighbor_offset + sel];
        out[task.length] = v;
        task_advance(walker, &task, v);
      }
    }
  }
  return trials;
}

// ------------------------------------------------------------------- driver
template <typename WT>
static int run() {
  using TT = typename WT::TaskType;
  using DT = DeviceFnTraits<WT>;
  static_assert(DT::HAS_DEVICE_FNS && DT::HAS_BOUND_FNS, "no generated host functions for this walker");
  const bool metapath = std::is_same_v<WT, Metapath> || std::is_same_v<WT, Metapath_weighted>;
  const std::string meth = FLAGS_method;
  const bool on_gpu = meth.rfind("gpu-", 0) == 0;
  if (!on_gpu && meth.rfind("cpu-", 0) != 0) { fprintf(stderr, "bad --method\n"); return 1; }

  GraphConfig config(FLAGS_config);
  if (!config.is_loaded()) { fprintf(stderr, "cannot load --config\n"); return 1; }
  double t0 = wtime();
  graph* ginst = new graph(config.get_path("xadj").c_str(), config.get_path("adjncy").c_str(),
                           config.get_path("adjwgt").c_str(), FLAGS_config.c_str());
  const int N = ginst->vert_count;
  const u64 E = ginst->edge_count;
  const int depth = (metapath ? kSchemaLen : FLAGS_d) + 1;
  sort_adjacency(ginst);
  int maxdeg = 0;
  for (vtx_t v = 0; v < N; v++) maxdeg = std::max<int>(maxdeg, ginst->xadj[v + 1] - ginst->xadj[v]);

  // Walkers: every k-th vertex in id order.
  const int64_t stride = FLAGS_max_walkers > 0 ? (N + FLAGS_max_walkers - 1) / FLAGS_max_walkers : 1;
  std::vector<vtx_t> starts;
  for (int64_t v = 0; v < N; v += stride) starts.push_back((vtx_t)v);
  const int nwalk = (int)starts.size();
  printf("# %s walker=%s method=%s | %d vertices, %llu edges, max degree %d | %d walkers (every %ld-th "
         "vertex), depth %d | loaded+sorted in %.1f s\n",
         FLAGS_tag.c_str(), FLAGS_walker.c_str(), meth.c_str(), N, E, maxdeg, nwalk, (long)stride,
         depth - 1, wtime() - t0);

  // Host view for the CPU samplers and the statistics (huge-page copies).
  gpu_graph* hg = static_cast<gpu_graph*>(calloc(1, sizeof(gpu_graph)));
  hg->vtx_num = N;
  hg->edge_num = (edge_t)E;
  hg->xadj = thp_copy(ginst->xadj, (size_t)N + 1);
  hg->adjncy = thp_copy(ginst->adjncy, E);
  hg->adjwgt = thp_copy(ginst->weight, E);
  if (ginst->edge_label) hg->edge_label = thp_copy(ginst->edge_label, E);
  hg->adjwgt_MAX = thp_alloc<weight_t>(N);
  hg->adjwgt_SUM = thp_alloc<weight_t>(N);
#pragma omp parallel for schedule(dynamic, 4096)
  for (vtx_t v = 0; v < N; v++) {
    weight_t mx = -1, s = 0;
    for (edge_t e = hg->xadj[v]; e < hg->xadj[v + 1]; e++) { mx = std::max(mx, hg->adjwgt[e]); s += hg->adjwgt[e]; }
    hg->adjwgt_MAX[v] = mx;
    hg->adjwgt_SUM[v] = s;
  }

  const int M = std::min(nwalk, 200000);
  std::vector<vtx_t> sample((u64)M * depth);
  auto report = [&](int rep, double sec, u64 steps, const char* extra) {
    printf("RESULT dataset=%s walker=%s method=%s rep=%d walkers=%d steps=%llu time_ms=%.1f msteps=%.2f%s\n",
           FLAGS_tag.c_str(), FLAGS_walker.c_str(), meth.c_str(), rep, nwalk, steps, sec * 1e3,
           steps / sec / 1e6, extra);
    fflush(stdout);
  };

  if (on_gpu) {
    gpu_graph* gg = new gpu_graph(ginst);
    gpu_graph* gg_dev = get_device_ptr<gpu_graph>(gg, 1);
    int* schema_dev = get_device_ptr<int>(const_cast<int*>(kSchema), kSchemaLen);
    WT* wh = make_walker<WT>(gg_dev, depth, schema_dev);
    WT* wd = get_device_ptr<WT>(wh, 1);
    vtx_t* sd = get_device_ptr<vtx_t>(starts.data(), nwalk);
    vtx_t* rd = get_device_ptr<vtx_t>((u64)nwalk * depth, -1);
    int* gci = get_device_ptr<int>(1, 0);
    int* sptr = get_device_ptr<int>(1, 0);
    const int block_num = get_block_num(2);
    std::function<void(int)> launch;  // walkers [0, n)
    std::string extra;
    char* scratch = nullptr;
    if (meth == "gpu-rjs" || meth == "gpu-flexi") {
      weight_t ratio = 0;  // 0: pick_res() never chooses RVS
      if (meth == "gpu-flexi") ratio = profile_ratio<WT>(wd, block_num);
      extra = " cost_ratio=" + std::to_string(ratio);
      launch = [=](int n) {
        if (zero_scan_needed<WT>())
          walker_select_algo<WT, WalkerTraits<WT>::UPDATE_FLAG, true>
              <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * sizeof(int)>>>(wd, sd, sptr, rd, n, gci, ratio);
        else
          walker_select_algo<WT, WalkerTraits<WT>::UPDATE_FLAG, false>
              <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * sizeof(int)>>>(wd, sd, sptr, rd, n, gci, ratio);
      };
    } else if (meth == "gpu-rvs") {
      launch = [=](int n) {
        walker_ervs_only<WT><<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * (sizeof(TT) + sizeof(bool))>>>(
            wd, sd, sptr, rd, n, gci);
      };
    } else if (meth == "gpu-its" || meth == "gpu-als") {
      const bool its = meth == "gpu-its";
      int occ = 0;
      if (its) {
        CUDA_RT_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_warp_walk<WT, M_ITS>, BLOCK_SIZE, 0));
      } else {
        CUDA_RT_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_warp_walk<WT, M_ALS>, BLOCK_SIZE, 0));
      }
      cudaDeviceProp prop;
      CUDA_RT_CALL(cudaGetDeviceProperties(&prop, 0));
      const int grid = prop.multiProcessorCount * occ;  // persistent: exactly the resident blocks
      const int cap = maxdeg;
      const size_t slot = ((its ? (size_t)((cap + 31) >> 5) * 8 + (size_t)cap * 4 : (size_t)cap * 20) + 255) & ~(size_t)255;
      const size_t bytes = slot * (size_t)grid * (BLOCK_SIZE / WARP_SIZE);
      const bool managed = bytes > FLAGS_scratch_gb * 1e9;
      if (managed) {
        CUDA_RT_CALL(cudaMallocManaged(&scratch, bytes));
      } else {
        CUDA_RT_CALL(cudaMalloc(&scratch, bytes));
      }
      CUDA_RT_CALL(cudaMemset(scratch, 0, bytes));  // touch every page before timing
      CUDA_RT_CALL(cudaDeviceSynchronize());
      char buf[160];
      snprintf(buf, sizeof buf, " grid=%dx%d scratch=%.2fGB(%s)", grid, BLOCK_SIZE, bytes / 1e9,
               managed ? "managed" : "cudaMalloc");
      extra = buf;
      launch = [=](int n) {
        if (its)
          k_warp_walk<WT, M_ITS><<<grid, BLOCK_SIZE>>>(wd, sd, rd, n, depth, gci, scratch, slot, cap);
        else
          k_warp_walk<WT, M_ALS><<<grid, BLOCK_SIZE>>>(wd, sd, rd, n, depth, gci, scratch, slot, cap);
      };
    } else {
      fprintf(stderr, "bad --method %s\n", meth.c_str());
      return 1;
    }
    auto run_once = [&](int n) {
      CUDA_RT_CALL(cudaMemset(rd, -1, (u64)n * depth * sizeof(vtx_t)));
      CUDA_RT_CALL(cudaMemset(gci, 0, sizeof(int)));
      CUDA_RT_CALL(cudaDeviceSynchronize());
      const double t = wtime();
      launch(n);
      CUDA_RT_CALL(cudaGetLastError());
      CUDA_RT_CALL(cudaDeviceSynchronize());
      return wtime() - t;
    };
    run_once(std::min(nwalk, 65536));  // warm-up
    std::vector<vtx_t> hres((u64)nwalk * depth);
    double spent = 0;
    for (int rep = 0; rep < FLAGS_reps && (rep == 0 || spent < FLAGS_rep_budget); rep++) {
      const double t = run_once(nwalk);
      spent += t;
      CUDA_RT_CALL(cudaMemcpy(hres.data(), rd, hres.size() * sizeof(vtx_t), cudaMemcpyDeviceToHost));
      report(rep, t, count_steps(hres.data(), nwalk, depth), extra.c_str());
    }
    if (FLAGS_stats) walk_stats(meth.c_str(), hres.data(), M, depth, hg, metapath);
  } else {
    WT* walker = make_walker<WT>(hg, depth, const_cast<int*>(kSchema));
    vtx_t* res = thp_alloc<vtx_t>((u64)nwalk * depth);
    const int mi = meth == "cpu-its" ? 0 : meth == "cpu-als" ? 1 : meth == "cpu-rjs" ? 2 : meth == "cpu-rvs" ? 3 : -1;
    if (mi < 0) { fprintf(stderr, "bad --method %s\n", meth.c_str()); return 1; }
    auto go = [&](int n) -> u64 {
      switch (mi) {
        case 0: return cpu_walks<WT, 0>(walker, starts.data(), res, n, depth, maxdeg);
        case 1: return cpu_walks<WT, 1>(walker, starts.data(), res, n, depth, maxdeg);
        case 2: return cpu_walks<WT, 2>(walker, starts.data(), res, n, depth, maxdeg);
        default: return cpu_walks<WT, 3>(walker, starts.data(), res, n, depth, maxdeg);
      }
    };
    char extra[96];
    snprintf(extra, sizeof extra, " threads=%d", omp_get_max_threads());
    double spent = 0;
    for (int rep = 0; rep < FLAGS_reps && (rep == 0 || spent < FLAGS_rep_budget); rep++) {
#pragma omp parallel for schedule(static)
      for (u64 i = 0; i < (u64)nwalk * depth; i++) res[i] = -1;
      const double t = wtime();
      const u64 trials = go(nwalk);
      const double el = wtime() - t;
      spent += el;
      const u64 steps = count_steps(res, nwalk, depth);
      char e2[160];
      if (mi == 2) snprintf(e2, sizeof e2, "%s trials_per_step=%.3f", extra, (double)trials / steps);
      else snprintf(e2, sizeof e2, "%s", extra);
      report(rep, el, steps, e2);
    }
    if (FLAGS_stats) walk_stats(meth.c_str(), res, M, depth, hg, metapath);
  }
  return 0;
}

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  CUDA_RT_CALL(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
  const std::string& w = FLAGS_walker;
  if (w == "Node2vec") { FLAGS_Node2vec = true; return run<Node2vec>(); }
  if (w == "Node2vec_weighted") { FLAGS_Node2vec_weighted = true; return run<Node2vec_weighted>(); }
  if (w == "Metapath") { FLAGS_Metapath = true; return run<Metapath>(); }
  if (w == "Metapath_weighted") { FLAGS_Metapath_weighted = true; return run<Metapath_weighted>(); }
  if (w == "PPR_second") { FLAGS_PPR_second = true; return run<PPR_second>(); }
  fprintf(stderr, "unknown --walker %s\n", w.c_str());
  return 1;
}
