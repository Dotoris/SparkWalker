// hybrid_walk.cu — any shipped walker on the GPU, on the CPU, and on both.
//
// GPU side : the FlexiWalker kernel (walker_select_algo) with its startup
//            profiling; graph in cudaMalloc memory.
// CPU side : one generic kernel driven by the functions the pipeline emits in
//            include/generated/device_fns.cuh (weight_of, lazy_accept,
//            lazy_decide, max_weight_of, sum_weight_of). Each thread keeps W
//            walkers in a ring and moves to the next walker whenever the
//            current one is waiting for memory it has just prefetched.
//            lazy_decide() marks where a walker's weight needs a graph
//            lookup, which is where the kernel prefetches and yields.
// Hybrid   : the GPU takes queries from the front in one large launch, CPU
//            threads take small chunks from the back, until the two ends
//            meet. Whether the CPU takes part at all is decided by measurement
//            during that launch (GPU progress with the CPU working vs. paused).
//
// Build twice (see build.sh): hybrid_walk uses the generated lazy accept in
// the GPU rejection loop, hybrid_walk_nolazy (-DFLEXI_NO_LAZY_ACCEPT) the
// original get_weight() comparison.
#include <fcntl.h>
#include <unistd.h>
#include <gflags/gflags.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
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

DEFINE_string(walker, "Node2vec",
              "Node2vec | Node2vec_weighted | Metapath | Metapath_weighted | PPR_second");
DEFINE_string(config, "", "graph config file (config/graphs/*.config format)");
DEFINE_int32(d, 80, "walk length (Metapath: schema length)");
DEFINE_double(p, 2.0, "node2vec p");
DEFINE_double(q, 0.5, "node2vec q");
DEFINE_double(alpha, 0.2, "second-order pagerank alpha");
DEFINE_int32(reps, 3, "timed repetitions per mode");
DEFINE_string(modes, "gpu,cpu,hybrid,auto", "comma list of: gpu,cpu,hybrid,auto");
DEFINE_int32(W, 64, "CPU: interleaved walkers per thread");
DEFINE_bool(pre, true, "CPU: use the generated lazy_decide/lazy_accept");
DEFINE_double(cratio, 1.0,
              "CPU: cost of one rejection trial relative to scanning one edge; a "
              "vertex is scanned when cratio * max_weight > sum_weight");
DEFINE_double(reserve, -1,
              "hybrid: fraction of the walkers held back from the GPU's first launch; "
              "negative (default) = profile it with a short pilot run");
DEFINE_double(hybrid_margin, 1.03,
              "auto: run on both devices only if the pilot shows this gain over the better one");
DEFINE_int32(scan_deg, 32, "CPU, zero-weight walkers: scan lists up to this length directly");
DEFINE_int32(budget, 64, "CPU, zero-weight walkers: rejection trials before an exact scan");
DEFINE_bool(label_index, false,
            "group neighbor lists by edge label on both devices, for walkers the "
            "pipeline generated a label index for (Metapath walkers)");
DEFINE_string(prop, "none",
              "CPU, walkers with a static weight factor: how a trial proposes a neighbor. "
              "none (uniform, or alias with --alias) | uniform | its | alias | auto "
              "(profile a grid of policies) | ACC,DEG (uniform where mean/max of the "
              "factor >= ACC, ITS up to degree DEG, alias above)");
DEFINE_bool(precompact, false,
            "before the GPU allocates, make the kernel assemble that much memory into "
            "2 MB blocks (needed on a fragmented machine for graphs of several GB)");
DEFINE_bool(lowmem, false,
            "free the host copy of the graph once both devices have theirs and drop the "
            "input files from the page cache (for graphs near the memory limit)");
DEFINE_bool(fat, false,
            "CPU: keep each neighbor's CSR offset and degree next to its id (16 bytes "
            "per edge), saving the xadj fetch of every step");
DEFINE_string(conn, "none",
              "none | cpu | both: devices that answer connectivity lookups from the "
              "hash table with cache-line buckets instead of a binary search");
DEFINE_string(alias, "none",
              "none | cpu | both: devices that propose neighbors from alias tables over "
              "the weight's static factor (walkers the pipeline found one for)");
DEFINE_string(prof_out, "prof.txt", "PROFILE_STAGES builds: where to write PC samples");
DEFINE_bool(stats, true, "print walk statistics for cross-checking");
// pick_res uses reservoir sampling where ratio * max > sum, so 0 forces eRJS.
DEFINE_double(gpu_ratio, -1,
              "GPU: override the profiled RJS/RVS cost ratio (0 = eRJS only, <0 = profiled)");
DEFINE_bool(sort, true, "sort adjacency lists in memory (check_connect needs it)");
DEFINE_bool(shuffle, false, "start walkers in random order instead of id order");

static const int kSchema[] = {0, 1, 2, 3, 4};
static const int kSchemaLen = 5;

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
template <typename T>
static void par_fill(T* dst, T v, size_t n) {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; i++) dst[i] = v;
}
#ifdef PROFILE_STAGES
// Poor man's profiler for machines where perf is locked down: a CPU-time
// timer signal records the interrupted program counter; the samples are
// written (relative to the load address) to --prof_out for addr2line.
#include <link.h>
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
static uintptr_t* g_pcs;
static std::atomic<size_t> g_npc{0};
static const size_t kMaxPc = 1 << 22;
static void prof_handler(int, siginfo_t*, void* uc) {
  size_t k = g_npc.fetch_add(1, std::memory_order_relaxed);
  if (k < kMaxPc) g_pcs[k] = ((ucontext_t*)uc)->uc_mcontext.pc;
}
static void prof_start() {
  g_pcs = new uintptr_t[kMaxPc];
  g_npc = 0;
  struct sigaction sa{};
  sa.sa_sigaction = prof_handler;
  sa.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGPROF, &sa, nullptr);
  itimerval it{{0, 500}, {0, 500}};
  setitimer(ITIMER_PROF, &it, nullptr);
}
static void prof_stop(const char* path) {
  itimerval it{};
  setitimer(ITIMER_PROF, &it, nullptr);
  uintptr_t base = 0;
  dl_iterate_phdr([](dl_phdr_info* i, size_t, void* d) { *(uintptr_t*)d = i->dlpi_addr; return 1; }, &base);
  FILE* f = fopen(path, "w");
  size_t n = std::min(g_npc.load(), kMaxPc);
  for (size_t k = 0; k < n; k++) fprintf(f, "0x%lx\n", (unsigned long)(g_pcs[k] - base));
  fclose(f);
  printf("# profiler: %zu samples -> %s\n", n, path);
}
#endif
static inline void pf(const void* p) { __builtin_prefetch(p, 0, 3); }

struct Rng {  // splitmix64
  uint64_t s;
  inline uint32_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
  }
  inline float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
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

// Sorts each neighbor list by vertex id, carrying weights and labels along.
static u64 sort_adjacency(graph* g) {
  u64 unsorted = 0;
#pragma omp parallel reduction(+ : unsorted)
  {
    std::vector<std::tuple<vtx_t, weight_t, int>> tmp;
#pragma omp for schedule(dynamic, 4096)
    for (vtx_t v = 0; v < g->vert_count; v++) {
      edge_t lo = g->xadj[v], hi = g->xadj[v + 1];
      if (std::is_sorted(g->adjncy + lo, g->adjncy + hi)) continue;
      unsorted++;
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
  return unsorted;
}

// ------------------------------------------------------------- GPU plumbing
__global__ void k_count(const vtx_t* res, u64 n, unsigned long long* out) {
  u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  u64 T = (u64)gridDim.x * blockDim.x;
  unsigned long long c = 0;
  for (u64 i = tid; i < n; i += T) c += (res[i] != -1);
  atomicAdd(out, c);
}

// Same procedure as profile_kernels<> in src/walk.cu.
// True once the graph has been grouped by edge label (--label_index and a
// walker for which the pipeline generated a label index).
static bool g_grouped = false;
// As in src/walk.cu: on a grouped graph a task only covers matching edges, so
// the scan for a non-zero weight is needed only if a match can weigh 0.
template <typename WT>
static bool zero_scan_needed() {
  return WalkerTraits<WT>::POSSIBLE_ZERO &&
         !(g_grouped && DeviceFnTraits<WT>::LABEL_INNER_NONZERO);
}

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

template <typename WT>
struct GpuSide {
  WT* walker;
  vtx_t* starts;
  vtx_t* res;
  int* gci;
  int* sptr;
  unsigned long long* cnt;
  int block_num, depth;
  weight_t ratio;

  cudaStream_t run = nullptr, side = nullptr;  // kernel stream, polling stream
  int* gci_host = nullptr;
  void init_streams() {
    CUDA_RT_CALL(cudaStreamCreateWithFlags(&run, cudaStreamNonBlocking));
    CUDA_RT_CALL(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    CUDA_RT_CALL(cudaMallocHost(&gci_host, sizeof(int)));
  }
  void launch_async(int64_t lo, int64_t hi) {
    CUDA_RT_CALL(cudaMemsetAsync(gci, 0, sizeof(int), run));
    if (zero_scan_needed<WT>())
      walker_select_algo<WT, WalkerTraits<WT>::UPDATE_FLAG, true>
          <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * sizeof(int), run>>>(
            walker, starts + lo, sptr, res + (u64)lo * depth, (int)(hi - lo), gci, ratio);
    else
      walker_select_algo<WT, WalkerTraits<WT>::UPDATE_FLAG, false>
          <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * sizeof(int), run>>>(
            walker, starts + lo, sptr, res + (u64)lo * depth, (int)(hi - lo), gci, ratio);
  }
  bool running() { return cudaStreamQuery(run) == cudaErrorNotReady; }
  void wait() { CUDA_RT_CALL(cudaStreamSynchronize(run)); }
  // Walkers the running kernel has started so far (its shared claim counter).
  int64_t claimed() {
    CUDA_RT_CALL(cudaMemcpyAsync(gci_host, gci, sizeof(int), cudaMemcpyDeviceToHost, side));
    CUDA_RT_CALL(cudaStreamSynchronize(side));
    return *gci_host;
  }
  void launch(int64_t lo, int64_t hi) {  // blocking
    CUDA_RT_CALL(cudaMemset(gci, 0, sizeof(int)));
    if (zero_scan_needed<WT>())
      walker_select_algo<WT, WalkerTraits<WT>::UPDATE_FLAG, true>
          <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * sizeof(int)>>>(
            walker, starts + lo, sptr, res + (u64)lo * depth, (int)(hi - lo), gci, ratio);
    else
      walker_select_algo<WT, WalkerTraits<WT>::UPDATE_FLAG, false>
          <<<block_num, BLOCK_SIZE, BLOCK_SIZE / WARP_SIZE * sizeof(int)>>>(
            walker, starts + lo, sptr, res + (u64)lo * depth, (int)(hi - lo), gci, ratio);
    CUDA_RT_CALL(cudaDeviceSynchronize());
  }
  u64 steps(int64_t lo, int64_t hi) {  // steps taken by walkers [lo, hi)
    if (hi <= lo) return 0;
    unsigned long long c = 0;
    CUDA_RT_CALL(cudaMemset(cnt, 0, sizeof(c)));
    k_count<<<block_num, BLOCK_SIZE>>>(res + (u64)lo * depth, (u64)(hi - lo) * depth, cnt);
    CUDA_RT_CALL(cudaMemcpy(&c, cnt, sizeof(c), cudaMemcpyDeviceToHost));
    return c - (hi - lo);
  }
  u64 steps(int64_t walkers) { return steps(0, walkers); }
  void reset(int64_t n) { CUDA_RT_CALL(cudaMemset(res, -1, (u64)n * depth * sizeof(vtx_t))); }
};

// ---------------------------------------------------------------- CPU walker
struct FatEdge {
  vtx_t id;
  edge_t off;   // xadj[id]
  vtx_t deg;    // degree of id
  int pad;      // 16 bytes: four entries per cache line, none straddles two
};
template <typename WT>
struct CpuSide {
  WT* walker;        // host object; walker->graph is a host view of the graph
  const vtx_t* starts;
  vtx_t* res;
  int depth, W;
  bool pre;
  float ratio;
  int scan_deg, budget;  // zero-weight walkers: see choose() in cpu_walk
  // Optional (--fat): per edge, the neighbor's id together with its own CSR
  // offset and degree, so that moving to it needs no separate xadj fetch.
  const struct FatEdge* fat = nullptr;
  // Optional (--prop): per neighbor range (vertex, or vertex and label on a
  // label-grouped graph) the proposal method chosen for it, and the
  // normalised prefix sums of the static factor that ITS searches.
  const uint8_t* tag = nullptr;
  const float* prefix = nullptr;
  const uint8_t* acc = nullptr;  // per range: mean / max of the static factor (1/255)
  bool sorted = false;           // neighbor lists are sorted by id
  bool calib = false;            // count, per method, what the cost model charges
};

enum : uint8_t { ST_DONE, ST_INIT, ST_UPDATE, ST_SCAN, ST_CAND, ST_PICK, ST_BS, ST_ALIAS, ST_HASH, ST_ITS };
// How a rejection trial proposes a neighbor when the weight has a static
// per-edge factor s (see DeviceFnTraits<W>::HAS_ALIAS):
//   uniform: any neighbor, then test the full weight s * d
//   ITS:     by s, through a binary search in the list's prefix sums; test d
//   alias:   by s, through the alias table (one read); test d
//   scan:    no proposal; one pass over the list picks in proportion to the
//            full weight (inverse transform on weights computed on the spot)
enum : uint8_t { PROP_UNIFORM = 0, PROP_ITS = 1, PROP_ALIAS = 2, PROP_SCAN = 3 };
static inline int prop_dyn(uint8_t m) { return m == PROP_ITS || m == PROP_ALIAS; }
// Cache lines an ITS search touches beyond the first (16 floats per line).
static inline int its_lines(int n) { return n > 16 ? 27 - __builtin_clz((unsigned)n) : 0; }
// Per-step weight terms of a walker (empty for most): generated step_consts().
template <typename WT>
using StepOf = decltype(step_consts((WT*)nullptr, walker_consts((WT*)nullptr),
                                    (typename WT::TaskType*)nullptr));
// The step terms are a base class so that an empty set takes no space.
template <typename WT>
struct Slot : StepOf<WT> {
  StepOf<WT>& step() { return *this; }
  typename WT::TaskType task;
  vtx_t cand;      // vertex being moved to (or the start vertex in ST_INIT)
  edge_t poff;     // adjacency of the previous vertex, for the connectivity warm-up
  vtx_t pdeg;
  int lo, hi;
  int wid;
  uint32_t idx;
  float y, maxw;
  int16_t left;    // rejection trials left before falling back to a scan
  uint8_t stage;
  uint8_t meth;    // how this step proposes neighbors: PROP_UNIFORM / _ITS / _ALIAS
};

static u64 g_trials, g_checks, g_scans, g_scan_edges, g_fallbacks, g_turns;
static double g_mstep[4], g_mfeat[4];  // per method: steps, and the model's size term
// Per method and degree class (floor(log2 degree)): trials made, and the
// steps' share of them the model can explain (1 / flatness for uniform).
static double g_btr[4][32], g_bft[4][32], g_its_lines;
static inline int deg_class(int n) { return n > 0 ? 31 - __builtin_clz((unsigned)n) : 0; }

// Shared between the CPU walkers and whoever schedules them.
struct alignas(64) PaddedCount { std::atomic<u64> v{0}; };
struct CpuControl {
  std::vector<PaddedCount> steps;      // per thread, published every ring turn
  std::vector<PaddedCount> walks;      // walks completed, same cadence
  std::atomic<bool> abandon{false};    // stop now and hand back unfinished walkers
  std::atomic<bool> paused{false};     // idle (keep state) until cleared
  std::mutex m;
  std::vector<int> handed_back;        // walker ids the CPU did not finish
  CpuControl() : steps(omp_get_max_threads()), walks(omp_get_max_threads()) {}
  u64 walks_done() const {
    u64 t = 0;
    for (auto& c : walks) t += c.v.load(std::memory_order_relaxed);
    return t;
  }
  u64 done() const {
    u64 t = 0;
    for (auto& c : steps) t += c.v.load(std::memory_order_relaxed);
    return t;
  }
};

// claim(lo, hi) hands out a half-open range of walker ids, false when empty.
// CONN / FAT select the connectivity table and the fat edges at compile time:
// each combination is its own instantiation, so the code of one option never
// changes how another is compiled (cpu_walk() below picks the instantiation).
template <bool CONN, bool FAT, typename WT, typename Claim>
static u64 cpu_walk_impl(const CpuSide<WT>& c, Claim claim, CpuControl* ctl) {
  using TT = typename WT::TaskType;
  using DT = DeviceFnTraits<WT>;
  static_assert(DT::HAS_DEVICE_FNS && DT::HAS_BOUND_FNS,
                "the pipeline emitted no host functions for this walker");
  u64 total = 0, n_trials = 0, n_checks = 0, n_scans = 0, n_scan_edges = 0, n_fallbacks = 0, n_turns = 0;
  for (int k = 0; k < 4; k++) g_mstep[k] = g_mfeat[k] = 0;
  memset(g_btr, 0, sizeof g_btr); memset(g_bft, 0, sizeof g_bft); g_its_lines = 0;
#pragma omp parallel reduction(+ : total, n_trials, n_checks, n_scans, n_scan_edges, n_fallbacks, n_turns)
  {
    Rng rng{0x9E3779B97F4A7C15ull * (omp_get_thread_num() + 1)};
    std::vector<Slot<WT>> ring(c.W);
    WT* walker = c.walker;
    const auto K = walker_consts(walker);
    gpu_graph* g = walker->graph;
    const edge_t* xadj = g->xadj;
    const vtx_t* adj = g->adjncy;
    vtx_t* res = c.res;
    const int depth = c.depth, W = c.W;
    const bool pre = c.pre;
    const float ratio = c.ratio;
    int64_t lnext = 0, lend = 0;
    u64 steps = 0, walks = 0, trials = 0, checks = 0, scans = 0, scan_edges = 0;
    double ms[4] = {0, 0, 0, 0}, mf[4] = {0, 0, 0, 0};
    double btr[4][32] = {}, bft[4][32] = {}, itl = 0;
    int active = 0;

    const bool ZERO = WalkerTraits<WT>::POSSIBLE_ZERO && zero_scan_needed<WT>();
    const bool grouped = DT::HAS_LABEL_INDEX && g->label_off != nullptr;
    constexpr bool conn = CONN;
    constexpr bool fatm = FAT;
    edge_t fx[2] = {0, 0};
    gpu_graph* fg = static_cast<gpu_graph*>(calloc(1, sizeof(gpu_graph)));
    fg->xadj = fx;
    auto pf_nb = [&](edge_t e) { if (fatm) pf(c.fat + e); else pf(adj + e); };
    auto nb_id = [&](edge_t e) { return fatm ? c.fat[e].id : adj[e]; };
    constexpr bool FIXED_MAX = WalkerTraits<WT>::UPDATE_FLAG == 0;
    constexpr int SCAN_RULE_DEG = 16;
    TT no_task{};
    // Two views of the walker. On the "dynamic" one the generated functions
    // leave the static factor out (graph->alias_tab is set), as a step that
    // proposes by that factor needs; on the "full" one they return the whole
    // weight, as uniform proposals and scans need. wv[d] / Kv[d]: d = dynamic.
    auto view = [&](bool dynamic) {
      gpu_graph* gv = static_cast<gpu_graph*>(malloc(sizeof(gpu_graph)));
      memcpy(static_cast<void*>(gv), static_cast<void*>(g), sizeof(gpu_graph));
      if (!dynamic) gv->alias_tab = nullptr;
      else if (!gv->alias_tab) gv->alias_tab = reinterpret_cast<AliasEntry*>(const_cast<float*>(c.prefix));
      WT* wv = static_cast<WT*>(malloc(sizeof(WT)));
      memcpy(static_cast<void*>(wv), static_cast<void*>(walker), sizeof(WT));
      wv->graph = gv;
      return wv;
    };
    const bool can_dyn = DT::HAS_ALIAS && (g->alias_tab != nullptr || c.prefix != nullptr);
    WT* const wv[2] = {view(false), can_dyn ? view(true) : walker};
    const decltype(K) Kv[2] = {walker_consts(wv[0]), walker_consts(wv[1])};
    WT* const wf = wv[0];
    // Without per-range tags every step uses one method: alias if the graph
    // has tables, else uniform.
    const uint8_t fixed_meth = DT::HAS_ALIAS && g->alias_tab != nullptr ? PROP_ALIAS : PROP_UNIFORM;
    const bool may_full = c.tag != nullptr || fixed_meth == PROP_UNIFORM;
    const int tstride = grouped ? g->label_stride : 1;
    const float fixed_maxw = FIXED_MAX ? max_weight_of(wf, &no_task, 0) : 0.0f;
    // Lines the next task start will read: the label-index row or xadj, and
    // the per-vertex bounds of a weighted walker.
    auto pf_vertex = [&](vtx_t v, bool need_xadj = true) {
      if (grouped) pf(g->label_off + (size_t)v * g->label_stride);
      else if (need_xadj) pf(xadj + v);
      if (DT::USES_ADJWGT && may_full) { pf(g->adjwgt_MAX + v); if (!ZERO) pf(g->adjwgt_SUM + v); }
      if (c.tag) pf(c.tag + (size_t)v * tstride);
    };
    // A trial whose test reads no per-edge memory is decided in the same turn.
    // With alias tables the static factor is not read by the test at all.
    auto test_reads = [&](const Slot<WT>& s) {
      return DT::USES_ADJNCY || (DT::USES_ADJWGT && !prop_dyn(s.meth)) ||
             (DT::USES_EDGE_LABEL && !grouped);
    };
    u64 fallbacks = 0, turns = 0;
    auto refill = [&](Slot<WT>& s) -> bool {
      if (lnext == lend) {
        int64_t l, h;
        if (!claim(l, h)) { s.stage = ST_DONE; return false; }
        lnext = l; lend = h;
      }
      s.wid = (int)lnext++;
      s.cand = c.starts[s.wid];
      res[(u64)s.wid * depth] = s.cand;
      pf_vertex(s.cand);
      s.stage = ST_INIT;
      return true;
    };
    auto accept = [&](Slot<WT>& s) {
      pf_vertex(s.cand, !fatm);  // with fat edges the offsets come with the id
      s.stage = ST_UPDATE;
    };
    auto start_scan = [&](Slot<WT>& s) {
      edge_t e = s.task.neighbor_offset;
      pf(adj + e);
      if (DT::USES_ADJWGT) pf(g->adjwgt + e);
      if (DT::USES_EDGE_LABEL) pf(g->edge_label + e);
      if (SamplerModel<WT>::SCAN_MERGE && c.sorted && s.pdeg) pf(adj + s.poff);
      s.stage = ST_SCAN;
    };
    // Called once a candidate (s.idx) is proposed. Returns false if the
    // candidate was rejected on the spot and another proposal is needed.
    auto after_pick = [&](Slot<WT>& s) -> bool {
      const edge_t e = s.task.neighbor_offset + s.idx;
      const int d = prop_dyn(s.meth);
      if (test_reads(s)) {
        // The neighbor id is fetched now only if the weight reads it;
        // otherwise once, after a trial has been accepted (ST_PICK).
        if (DT::USES_ADJNCY) pf_nb(e);
        if (DT::USES_ADJWGT && !d) pf(g->adjwgt + e);
        if (DT::USES_EDGE_LABEL && !grouped) pf(g->edge_label + e);
        s.stage = ST_CAND;
        return true;
      }
      // The test reads no per-edge memory (and so makes no graph lookup
      // either): decide it here instead of waiting a turn.
      s.y = rng.uni() * s.maxw;
      const bool ok = pre ? lazy_decide(wv[d], Kv[d], s.step(), &s.task, (int)s.idx, s.y, 0) > 0
                          : !(s.y > weight_of(wv[d], &s.task, (int)s.idx));
      if (ok) { pf_nb(e); s.stage = ST_PICK; return true; }
      if (ZERO && --s.left <= 0) { fallbacks++; start_scan(s); return true; }
      return false;
    };
    // Proposes a neighbor: uniformly, or through the alias table (in
    // proportion to the weight's static factor), which costs one more turn.
    auto trial = [&](Slot<WT>& s) {
      for (;;) {
        s.idx = (uint32_t)(((uint64_t)rng.next() * (uint32_t)s.task.degree) >> 32);
        trials++;
        if (c.calib) {
          btr[s.meth][deg_class(s.task.degree)] += 1;
          if (s.meth == PROP_ITS) itl += its_lines(s.task.degree);
        }
        if (s.meth == PROP_ALIAS) {
          pf(g->alias_tab + s.task.neighbor_offset + s.idx);
          s.stage = ST_ALIAS;
          return;
        }
        if (s.meth == PROP_ITS) {
          // Inverse transform: find the first prefix sum above a uniform
          // draw (kept in s.y until the search ends).
          const int n = s.task.degree;
          s.y = rng.uni();
          s.lo = 0; s.hi = n;
          pf(c.prefix + s.task.neighbor_offset + (n > 1 ? (n >> 1) - 1 : 0));
          s.stage = ST_ITS;
          return;
        }
        if (after_pick(s)) return;
      }
    };
    // Pick the sampler for the vertex the walker now stands on.
    auto choose = [&](Slot<WT>& s) {
      if (s.task.degree == 0) { walks++; if (!refill(s)) active--; return; }
      // The bound is evaluated once per thread when it does not depend on
      // the task (UPDATE_FLAG == 0, as the GPU kernel does).
      if (c.tag) {
        size_t rid = (size_t)s.task.current_vertex * tstride;
        if constexpr (DT::HAS_LABEL_INDEX) {
          if (grouped) rid += (size_t)label_key_of(walker, &s.task, 0);
        }
        s.meth = c.tag[rid];
        if (c.calib) {
          const int n = s.task.degree;
          ms[s.meth] += 1;
          mf[s.meth] += s.meth == PROP_SCAN ? n : 0;
          bft[s.meth][deg_class(n)] += s.meth == PROP_UNIFORM ? 255.0 / std::max<int>(1, c.acc[rid]) : 1.0;
        }
        if (s.meth == PROP_SCAN) { start_scan(s); return; }
      } else {
        s.meth = fixed_meth;
      }
      const int d = prop_dyn(s.meth);
      s.maxw = FIXED_MAX ? fixed_maxw : max_weight_of(wv[d], &s.task, 0);
      s.step() = step_consts(wv[d], Kv[d], &s.task);  // once per step, not per trial
      bool scan;
      if (ZERO) {
        // Every weight may be zero, so rejection alone might never end. A
        // bounded number of trials followed by an exact scan is still an
        // exact sampler: a trial that accepts draws from the right
        // distribution, and so does the scan. Short lists are scanned
        // directly (they fit in a few cache lines); long ones get a budget
        // that grows with what the scan would cost.
        scan = !(s.maxw > 0) || s.task.degree <= c.scan_deg;
        s.left = (int16_t)std::min<int>(std::min(c.budget, 30000), s.task.degree / 4);
      } else {
        // Proposals by the static factor reject on the dynamic factor only,
        // whose acceptance rate does not depend on the list: never worth a
        // scan. Otherwise a scan can only win on a very short list, so the
        // cost rule (several divisions) is evaluated just for those.
        scan = !(s.maxw > 0) ||
               (!d && s.task.degree <= SCAN_RULE_DEG &&
                ratio * s.maxw > sum_weight_of(wf, &s.task, 0));
      }
      if (scan) start_scan(s); else trial(s);
    };
    auto finish_trial = [&](Slot<WT>& s, bool ok) {
      if (ok) {
        if (DT::USES_ADJNCY) accept(s);
        else { pf_nb(s.task.neighbor_offset + s.idx); s.stage = ST_PICK; }
      }
      else if (ZERO && --s.left <= 0) { fallbacks++; start_scan(s); }
      else trial(s);
    };
    // Finishes a trial whose connectivity lookup came out as `found`.
    auto resolve = [&](Slot<WT>& s, bool found) {
      const int d = prop_dyn(s.meth);
      bool ok;
      if constexpr (DT::HAS_RESOLVE) {
        // The generated test takes the lookup's result instead of
        // searching again.
        ok = pre ? lazy_resolve(wv[d], Kv[d], s.step(), &s.task, (int)s.idx, s.y, s.cand, found)
                 : !(s.y > weight_of(wv[d], &s.task, (int)s.idx));
      } else {
        ok = pre ? lazy_accept(wv[d], Kv[d], s.step(), &s.task, (int)s.idx, s.y)
                 : !(s.y > weight_of(wv[d], &s.task, (int)s.idx));
      }
      finish_trial(s, ok);
    };

    for (auto& s : ring) if (refill(s)) active++;
    constexpr int kStages = 10;
    std::vector<int> qa(kStages * W), qb(kStages * W);
    int *cur[kStages], *nxt[kStages], ca[kStages] = {0}, cb[kStages] = {0};
    int *nc = ca, *nn = cb;
    for (int st = 0; st < kStages; st++) { cur[st] = qa.data() + st * W; nxt[st] = qb.data() + st * W; }
    for (int id = 0; id < W; id++)
      if (ring[id].stage != ST_DONE) cur[ring[id].stage][nc[ring[id].stage]++] = id;
    const int tid = omp_get_thread_num();
    while (active > 0) {
      if (ctl) {
        ctl->steps[tid].v.store(steps, std::memory_order_relaxed);
        ctl->walks[tid].v.store(walks, std::memory_order_relaxed);
        while (ctl->paused.load(std::memory_order_relaxed) &&
               !ctl->abandon.load(std::memory_order_relaxed))
          std::this_thread::yield();
        if (ctl->abandon.load(std::memory_order_relaxed)) {
          // Hand back every walk in flight and every claimed but unstarted
          // one; their partial results are discarded by the scheduler.
          std::lock_guard<std::mutex> lk(ctl->m);
          for (auto& s : ring)
            if (s.stage != ST_DONE) {
              ctl->handed_back.push_back(s.wid);
              if (s.stage != ST_INIT) steps -= s.task.length - 1;
            }
          for (int64_t w = lnext; w < lend; w++) ctl->handed_back.push_back((int)w);
          break;
        }
      }
      // One round handles every active slot once, stage by stage: slots in
      // the same stage run back to back, so the stage dispatch and the
      // branches inside a stage are predictable, and a slot queued now is
      // not touched again before the next round (time for its prefetches).
      for (int st = 1; st < kStages; st++) {
        for (int k = 0; k < nc[st]; k++) {
          const int id = cur[st][k];
          Slot<WT>& s = ring[id];
          turns++;
          switch (st) {
          case ST_INIT: {
            task_begin(walker, &s.task, s.cand, s.wid);
            s.poff = 0; s.pdeg = 0;
            choose(s);
            break;
          }
          case ST_UPDATE: {
            s.poff = s.task.neighbor_offset;
            s.pdeg = s.task.degree;
            res[(u64)s.wid * depth + s.task.length] = s.cand;
            steps++;
            if (fatm) {
              // Task::update() reads xadj[next] and xadj[next + 1]; give it a
              // two-entry view holding the values that came with the edge.
              const FatEdge f = c.fat[s.task.neighbor_offset + s.idx];
              fx[0] = f.off; fx[1] = f.off + f.deg;
              s.task.update(fg, 0);
              s.task.current_vertex = s.cand;
            } else {
              task_advance(walker, &s.task, s.cand);
            }
            if (s.task.length >= depth) { walks++; if (!refill(s)) active--; }
            else choose(s);
            break;
          }
          case ST_SCAN: {  // one pass, pick neighbor k with probability w_k / sum
            const int deg = s.task.degree;
            float sum = 0;
            int sel = -1;
            bool merged = false;
            if constexpr (SamplerModel<WT>::SCAN_MERGE) {
              // Both lists are sorted by id, so every lookup "is neighbor j
              // adjacent to the previous vertex" is answered by one merge of
              // the two lists (the generated weight_given takes the answer).
              if (c.sorted && !grouped && s.task.prev_vertex != -1 && s.pdeg <= 8 * deg + 64) {
                merged = true;
                const vtx_t* a = adj + s.task.neighbor_offset;
                const vtx_t* b = adj + s.poff;
                const int nb = s.pdeg;
                int ib = 0;
                for (int j = 0; j < deg; j++) {
                  const vtx_t x = a[j];
                  while (ib < nb && b[ib] < x) ib++;
                  const float w = weight_given(wf, &s.task, j, x, ib < nb && b[ib] == x);
                  if (w > 0) {
                    sum += w;
                    if (rng.uni() * sum < w) sel = j;
                  }
                }
              }
            }
            if (!merged)
            for (int j = 0; j < deg; j++) {
              float w = weight_of(wf, &s.task, j);  // a scan needs the full weight
              if (w > 0) {
                sum += w;
                if (rng.uni() * sum < w) sel = j;
              }
            }
            scans++; scan_edges += deg;
            if (sel < 0) { walks++; if (!refill(s)) active--; break; }
            s.cand = adj[s.task.neighbor_offset + sel];
            s.idx = (uint32_t)sel;  // where ST_UPDATE finds the fat edge
            accept(s);
            break;
          }
          case ST_CAND: {
            if (DT::USES_ADJNCY) s.cand = nb_id(s.task.neighbor_offset + s.idx);
            s.y = rng.uni() * s.maxw;
            const int dm = prop_dyn(s.meth);
            if (pre) {
              int d = lazy_decide(wv[dm], Kv[dm], s.step(), &s.task, (int)s.idx, s.y, s.cand);
              if (d >= 0) { finish_trial(s, d != 0); break; }
            } else if (!DT::USES_CHECK_CONNECT || s.task.prev_vertex == -1) {
              finish_trial(s, !(s.y > weight_of(wv[dm], &s.task, (int)s.idx)));
              break;
            }
            // The weight needs a lookup in the previous vertex's neighbor list.
            // Walk that binary search here, one cache line per turn, so the
            // generated function finds every line it touches already cached.
            checks++;
            if (s.pdeg == 0) { finish_trial(s, lazy_accept(wv[dm], Kv[dm], s.step(), &s.task, (int)s.idx, s.y)); break; }
            if (conn) {
              // Connectivity table: the candidate's bucket among the previous
              // vertex's buckets (found from its CSR offsets, already at hand).
              const size_t first = conn_first(s.poff, s.task.prev_vertex);
              s.hi = (int)(conn_first(s.poff + s.pdeg, s.task.prev_vertex + 1) - first);
              s.lo = (int)conn_slot(s.cand, (unsigned)s.hi);
              pf(g->conn_tab + (first + s.lo) * CONN_BUCKET);
              s.stage = ST_HASH;
              break;
            }
            s.lo = 0; s.hi = s.pdeg;  // offset and length of the search range
            pf(adj + s.poff + (s.pdeg > 1 ? (s.pdeg >> 1) - 1 : 0));
            s.stage = ST_BS;
            break;
          }
          case ST_PICK: {
            s.cand = nb_id(s.task.neighbor_offset + s.idx);
            accept(s);
            break;
          }
          case ST_ITS: {
            // Branch-free search for the first prefix sum above the draw; the
            // walker gives up its turn when the next probe is not fetched yet.
            const float* base = c.prefix + s.task.neighbor_offset;
            const float* b = base + s.lo;
            int n = s.hi;
            const float u = s.y;
            auto line = [](const float* q) { return (uintptr_t)q >> 6; };
            const uintptr_t cur = line(n > 1 ? b + (n >> 1) - 1 : b);
            bool yield = false;
            while (n > 1) {
              const int half = n >> 1;
              const float* q = b + half - 1;
              if (line(q) != cur) { pf(q); yield = true; break; }
              b += (*q <= u) ? half : 0;
              n -= half;
            }
            if (!yield && line(b) != cur) { pf(b); yield = true; }
            if (yield) { s.lo = (int)(b - base); s.hi = n; break; }
            int pick = (int)(b - base) + (*b <= u ? 1 : 0);
            if (pick >= s.task.degree) pick = s.task.degree - 1;
            s.idx = (uint32_t)pick;
            if (!after_pick(s)) trial(s);
            break;
          }
          case ST_ALIAS: {
            s.idx = (uint32_t)alias_pick(g->alias_tab, s.task.neighbor_offset, (vtx_t)s.idx,
                                         rng.uni());
            if (!after_pick(s)) trial(s);
            break;
          }
          case ST_BS: {
            // Lower bound of the candidate in the previous vertex's list: one
            // compare per level and no data-dependent branch. The walker
            // gives up its turn whenever the next probe is on a line that has
            // not been fetched yet.
            const vtx_t cnd = s.cand;
            const vtx_t* b = adj + s.poff + s.lo;
            int n = s.hi;
            auto line = [](const vtx_t* q) { return (uintptr_t)q >> 6; };
            const uintptr_t cur = line(n > 1 ? b + (n >> 1) - 1 : b);
            bool yield = false;
            while (n > 1) {
              const int half = n >> 1;
              const vtx_t* q = b + half - 1;
              if (line(q) != cur) { pf(q); yield = true; break; }
              b += (*q < cnd) ? half : 0;
              n -= half;
            }
            if (!yield && line(b) != cur) { pf(b); yield = true; }
            if (yield) { s.lo = (int)(b - (adj + s.poff)); s.hi = n; break; }
            const bool found = *b == cnd;
            resolve(s, found);
            break;
          }
          case ST_HASH: {
            const vtx_t cnd = s.cand;
            bool found;
            {
              // One bucket (one line): a hit or a free slot settles it; a
              // full bucket without the candidate sends us to the next one.
              const size_t first = conn_first(s.poff, s.task.prev_vertex);
              const vtx_t* bk = g->conn_tab + (first + s.lo) * CONN_BUCKET;
              bool hit = false, free_slot = false;
              for (int j = 0; j < CONN_BUCKET; j++) {
                hit |= bk[j] == cnd;
                free_slot |= bk[j] == CONN_EMPTY;
              }
              if (!hit && !free_slot) {
                s.lo = s.lo + 1 == s.hi ? 0 : s.lo + 1;
                pf(g->conn_tab + (first + s.lo) * CONN_BUCKET);
                break;
              }
              found = hit;
            }
            resolve(s, found);
            break;
          }
          }
          // Queue the slot under the stage it will be handled in next round.
          if (s.stage != ST_DONE) nxt[s.stage][nn[s.stage]++] = id;
        }
        nc[st] = 0;
      }
      std::swap(cur, nxt);
      std::swap(nc, nn);
    }
#pragma omp critical
    {
      for (int k = 0; k < 4; k++) {
        g_mstep[k] += ms[k]; g_mfeat[k] += mf[k];
        for (int b = 0; b < 32; b++) { g_btr[k][b] += btr[k][b]; g_bft[k][b] += bft[k][b]; }
      }
      g_its_lines += itl;
    }
    total += steps;
    n_trials += trials; n_checks += checks; n_scans += scans; n_scan_edges += scan_edges; n_fallbacks += fallbacks; n_turns += turns;
  }
  g_trials = n_trials; g_checks = n_checks; g_scans = n_scans; g_scan_edges = n_scan_edges; g_fallbacks = n_fallbacks; g_turns = n_turns;
  return total;
}

template <typename WT, typename Claim>
static u64 cpu_walk(const CpuSide<WT>& c, Claim claim, CpuControl* ctl = nullptr) {
  using DT = DeviceFnTraits<WT>;
  const bool conn = c.walker->graph->conn_tab != nullptr;
  // Fat edges serve walkers whose tests take the neighbor id as an argument
  // (or do not need it); walkers with a label index have their own task hooks.
  const bool fat = c.fat != nullptr && !DT::HAS_LABEL_INDEX && !DT::DECIDE_READS_ADJNCY;
  if (conn && fat) return cpu_walk_impl<true, true>(c, claim, ctl);
  if (conn) return cpu_walk_impl<true, false>(c, claim, ctl);
  if (fat) return cpu_walk_impl<false, true>(c, claim, ctl);
  return cpu_walk_impl<false, false>(c, claim, ctl);
}

// Per neighbor range of the CPU graph: what a uniform proposal would cost
// there, and the structure ITS needs. Built once; a policy (two thresholds)
// then turns it into per-range tags in one cheap pass.
struct ProposalIndex {
  float* prefix = nullptr;    // per edge: normalised prefix sum of the static factor in its range
  uint8_t* acc = nullptr;     // per range: mean / max of the static factor, in 1/255
  uint8_t* tag = nullptr;     // per range: PROP_*
  size_t ranges = 0;
  int stride = 1;
  static constexpr int kItsCap = 1024;  // float prefix sums stay precise up to here

  // Uniform proposals where they are accepted often enough anyway (the static
  // factor is nearly flat), ITS for short ranges (the search stays within a
  // cache line or two and its table is half the size of an alias table),
  // alias for the rest.
  void set_policy(const gpu_graph* g, float min_acc, int its_deg, double* share = nullptr) {
    const int its = std::min(its_deg, kItsCap);
    const uint8_t thr = (uint8_t)std::min(255.0f, std::ceil(min_acc * 255));
    double cnt[3] = {0, 0, 0};
#pragma omp parallel for schedule(static) reduction(+ : cnt[:3])
    for (size_t r = 0; r < ranges; r++) {
      const edge_t n = len(g, r);
      const uint8_t t = (min_acc <= 1.0f && acc[r] >= thr) || n <= 1 ? PROP_UNIFORM
                        : (int)n <= its ? PROP_ITS : PROP_ALIAS;
      tag[r] = t;
      cnt[t] += n;
    }
    if (share) for (int k = 0; k < 3; k++) share[k] = cnt[k] / std::max(1.0, cnt[0] + cnt[1] + cnt[2]);
  }
  // Calibration policies: scan up to one degree, ITS up to another, `base`
  // (uniform or alias) for the rest.
  void set_forced(const gpu_graph* g, uint8_t base, int its_deg, int scan_deg) {
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < ranges; r++) {
      const int n = (int)std::min<edge_t>(len(g, r), INT32_MAX);
      tag[r] = n <= scan_deg || n <= 1 ? PROP_SCAN : n <= its_deg ? PROP_ITS : base;
    }
  }
  // The selector: per range, the method the walker's cost model predicts to
  // be cheapest. Costs are per step, in the units the calibration measured:
  //   uniform  trials * u.uni, trials = (measured for the degree class) / (mean/max of the static factor)
  //   alias    trials * u.alias, trials as measured for the degree class
  //   ITS      trials * (u.its0 + u.its1 * search lines past the first)
  //   scan     u.scan0 + u.scan1 * degree
  void set_plan(const gpu_graph* g, const struct CostUnits& u, unsigned methods, double* share = nullptr);
  edge_t len(const gpu_graph* g, size_t r) const {
    if (g->label_off) {
      const int l = (int)(r % stride);
      return l < g->label_num ? g->label_off[r + 1] - g->label_off[r] : 0;
    }
    return g->xadj[r + 1] - g->xadj[r];
  }
  edge_t begin(const gpu_graph* g, size_t r) const { return g->label_off ? g->label_off[r] : g->xadj[r]; }
};

// Unit costs measured by the calibration: time per trial of each proposal
// method, per scan and scanned edge, and the trials a step takes per degree
// class (tr[m][class], for uniform per unit of 1 / flatness).
struct CostUnits {
  double uni = 0, alias = 0, its0 = 0, its1 = 0, scan0 = 0, scan1 = 0;
  double tr[3][32];
  CostUnits() { for (auto& m : tr) for (double& x : m) x = 1; }
  // Fills one method's trials-per-step table from the last run's counters;
  // classes the run did not visit take the nearest visited one.
  void learn(int m) {
    int last = -1;
    for (int b = 0; b < 32; b++)
      if (g_bft[m][b] >= 64) { tr[m][b] = g_btr[m][b] / g_bft[m][b]; if (last < 0) for (int k = 0; k < b; k++) tr[m][k] = tr[m][b]; last = b; }
      else if (last >= 0) tr[m][b] = tr[m][last];
  }
};
void ProposalIndex::set_plan(const gpu_graph* g, const CostUnits& u, unsigned methods, double* share) {
  double cnt[4] = {0, 0, 0, 0};
#pragma omp parallel for schedule(static) reduction(+ : cnt[:4])
  for (size_t r = 0; r < ranges; r++) {
    const int n = (int)std::min<edge_t>(len(g, r), INT32_MAX);
    double best = 1e300;
    uint8_t t = methods & SM_UNIFORM ? PROP_UNIFORM : PROP_SCAN;
    auto offer = [&](uint8_t m, double cost) { if (cost < best) { best = cost; t = m; } };
    const int b = deg_class(n);
    if (methods & SM_UNIFORM)
      offer(PROP_UNIFORM, u.uni * u.tr[PROP_UNIFORM][b] * 255.0 / std::max<int>(1, acc[r]));
    if (n > 1) {
      if (methods & SM_ALIAS) offer(PROP_ALIAS, u.alias * u.tr[PROP_ALIAS][b]);
      if ((methods & SM_ITS) && n <= kItsCap)
        offer(PROP_ITS, (u.its0 + u.its1 * its_lines(n)) * u.tr[PROP_ALIAS][b]);
    }
    if (methods & SM_SCAN) offer(PROP_SCAN, u.scan0 + u.scan1 * n);
    if (n <= 1) t = PROP_SCAN;  // a single neighbor needs no trial
    tag[r] = t;
    cnt[t] += n;
  }
  if (share) {
    const double all = std::max(1.0, cnt[0] + cnt[1] + cnt[2] + cnt[3]);
    for (int k = 0; k < 4; k++) share[k] = cnt[k] / all;
  }
}

// The static factor of edge e is read through the generated scale_of(), so
// this works for whatever per-edge field the walker's weight is scaled by.
template <typename WT>
static ProposalIndex build_proposals(WT* walker, const gpu_graph* g, int N, u64 E) {
  using TT = typename WT::TaskType;
  ProposalIndex ix;
  ix.stride = g->label_off ? g->label_stride : 1;
  ix.ranges = (size_t)N * ix.stride;
  const bool with_prefix = DeviceFnTraits<WT>::HAS_ALIAS;
  if (with_prefix) ix.prefix = thp_alloc<float>(E);
  ix.acc = thp_alloc<uint8_t>(ix.ranges);
  ix.tag = thp_alloc<uint8_t>(ix.ranges);
#pragma omp parallel for schedule(dynamic, 4096)
  for (size_t r = 0; r < ix.ranges; r++) {
    const edge_t n = ix.len(g, r), b = ix.begin(g, r);
    if (!with_prefix) { ix.acc[r] = 255; continue; }
    TT t{};
    double sum = 0, mx = 0;
    for (edge_t k = 0; k < n; k++) {
      t.neighbor_offset = b + k;
      const double w = std::max(0.0, (double)scale_of(walker, &t, 0));
      sum += w;
      mx = std::max(mx, w);
    }
    ix.acc[r] = n && mx > 0 ? (uint8_t)(255.0 * sum / (n * mx)) : 255;
    double run = 0;
    for (edge_t k = 0; k < n; k++) {
      t.neighbor_offset = b + k;
      run += sum > 0 ? std::max(0.0, (double)scale_of(walker, &t, 0)) : 1.0;
      ix.prefix[b + k] = (float)(run / (sum > 0 ? sum : (double)n));
    }
    if (n) ix.prefix[b + n - 1] = 1.0f;  // the search must always find an entry
  }
  return ix;
}

struct TwoEnded {
  std::mutex m;
  int64_t front, back;
  int64_t n_total = 0;
  bool cpu_off = false;  // placement decision: leave everything to the GPU
  int64_t cpu_taken() { std::lock_guard<std::mutex> g(m); return n_total - back; }
  void stop_cpu() { std::lock_guard<std::mutex> g(m); cpu_off = true; }
  bool take_front(int64_t want, int64_t& lo, int64_t& hi) {
    std::lock_guard<std::mutex> g(m);
    if (front >= back) return false;
    lo = front; hi = std::min(front + want, back); front = hi;
    return true;
  }
  bool take_back(int64_t want, int64_t& lo, int64_t& hi) {
    std::lock_guard<std::mutex> g(m);
    if (cpu_off || front >= back) return false;
    hi = back; lo = std::max(back - want, front); back = lo;
    return true;
  }
  int64_t remaining() { std::lock_guard<std::mutex> g(m); return back - front; }
};

// ------------------------------------------------------------- cross-check
// Statistics of the first M walks, computed from ground truth on the host
// graph. CPU and GPU must agree on them up to sampling noise.
static void walk_stats(const char* tag, const vtx_t* res, int M, int depth,
                       const gpu_graph* g, bool metapath) {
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
      wsum += g->adjwgt[e];
      if (metapath && g->edge_label[e] != kSchema[(t - 1) % kSchemaLen]) badlabel++;
      if (t >= 2) {
        second++;
        if (w[t] == w[t - 2]) ret++;
        else if (edge(w[t - 2], w[t]) >= 0) conn++;
      }
    }
  }
  printf("[stats %-4s] avg_len=%.3f non_edges=%llu wrong_labels=%llu  P(return)=%.4f  "
         "P(common-neighbor)=%.4f  mean_edge_weight=%.4f\n",
         tag, (double)steps / M, bad, badlabel, second ? (double)ret / second : 0.0,
         second ? (double)conn / second : 0.0, steps ? wsum / steps : 0.0);
}

template <typename WT>
static int run_all() {
  const bool metapath = std::is_same_v<WT, Metapath> || std::is_same_v<WT, Metapath_weighted>;
  GraphConfig config(FLAGS_config);
  if (!config.is_loaded()) { fprintf(stderr, "cannot load --config\n"); return 1; }
  graph* ginst = new graph(config.get_path("xadj").c_str(), config.get_path("adjncy").c_str(),
                           config.get_path("adjwgt").c_str(), FLAGS_config.c_str());
  if (FLAGS_lowmem) {
    // The files just read sit in the page cache, which counts against what
    // the GPU can allocate on this machine; give those pages back.
    for (const char* key : {"xadj", "adjncy", "adjwgt", "edge_label"}) {
      int fd = open(config.get_path(key).c_str(), O_RDONLY);
      if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
    }
  }
  const int N = ginst->vert_count;
  const u64 E = ginst->edge_count;
  const int depth = (metapath ? kSchemaLen : FLAGS_d) + 1;
  if (FLAGS_sort) sort_adjacency(ginst);
  // The statistics look edges up by binary search, so they keep an id-sorted
  // view; grouping reorders the lists of the graph both devices walk on.
  gpu_graph* ref = nullptr;
  if (FLAGS_label_index && DeviceFnTraits<WT>::HAS_LABEL_INDEX) {
    if (FLAGS_stats) {
      ref = static_cast<gpu_graph*>(calloc(1, sizeof(gpu_graph)));
      ref->xadj = ginst->xadj;
      ref->adjncy = thp_copy(ginst->adjncy, E);
      ref->adjwgt = thp_copy(ginst->weight, E);
      if (ginst->edge_label) ref->edge_label = thp_copy(ginst->edge_label, E);
    }
    double tb = wtime();
    g_grouped = build_label_index_for((WT*)nullptr, ginst);
    printf("# label index %s in %.1f ms (%.1f MB of offsets)\n", g_grouped ? "built" : "not built",
           (wtime() - tb) * 1e3, g_grouped ? (double)N * ginst->label_stride * sizeof(edge_t) / 1e6 : 0.0);
  }

  std::vector<vtx_t> starts(N);
  std::iota(starts.begin(), starts.end(), 0);
  if (FLAGS_shuffle) std::shuffle(starts.begin(), starts.end(), std::mt19937(7524));
  // GPU side (as src/main.cu + src/walk.cu set it up).
  // Alias tables are built after the label index (one table per label group
  // then). The GPU copies them only if they exist when its graph is built.
  auto build_alias = [&]() {
#ifndef FLEXI_NO_LAZY_ACCEPT
    if (!DeviceFnTraits<WT>::HAS_ALIAS || WalkerTraits<WT>::ERVS_ONLY) return;
    double tb = wtime();
    bool ok = build_alias_for((WT*)nullptr, ginst);
    printf("# alias tables %s in %.1f ms (%.1f MB per device)\n", ok ? "built" : "not built",
           (wtime() - tb) * 1e3, ok ? (double)E * sizeof(AliasEntry) / 1e6 : 0.0);
#endif
  };
  auto build_conn = [&]() {
    double tb = wtime();
    bool ok = ginst->build_conn_table();
    printf("# connectivity table %s in %.1f ms (%.1f MB per device)\n", ok ? "built" : "not built",
           (wtime() - tb) * 1e3, ok ? (double)ginst->conn_buckets * CONN_BUCKET * sizeof(vtx_t) / 1e6 : 0.0);
  };
  if (FLAGS_conn == "both") build_conn();
  if (FLAGS_alias == "both") build_alias();
  if (FLAGS_precompact) {
    // The GPU's allocations are only fast if they land on 2 MB blocks, and
    // the driver takes what the kernel has free: once free memory is
    // fragmented, later arrays end up on 4 KB pages and random access to
    // them is tens of times slower. Allocating the same amount as
    // transparent huge pages makes the kernel compact memory for us; freeing
    // it right away leaves those 2 MB blocks for the driver.
    double tb = wtime();
    size_t need = (size_t)(N + 1) * sizeof(edge_t) + E * (sizeof(vtx_t) + sizeof(weight_t)) +
                  (ginst->edge_label ? E * sizeof(int) : 0) +
                  (ginst->alias_tab ? E * sizeof(AliasEntry) : 0) +
                  (ginst->conn_tab ? ginst->conn_buckets * CONN_BUCKET * sizeof(vtx_t) : 0) +
                  (ginst->label_off ? (size_t)N * ginst->label_stride * sizeof(edge_t) : 0) +
                  (size_t)N * depth * sizeof(vtx_t) + (size_t)N * 4 * sizeof(weight_t);
    need = (need + (need >> 4) + (1u << 21)) & ~(size_t)((1u << 21) - 1);
    char* blk = static_cast<char*>(aligned_alloc(1u << 21, need));
    madvise(blk, need, MADV_HUGEPAGE);
#pragma omp parallel for schedule(static)
    for (size_t o = 0; o < need; o += 4096) blk[o] = 1;
    free(blk);
    printf("# pre-compacted %.1f GB for the GPU in %.1f ms\n", need / 1e9, (wtime() - tb) * 1e3);
  }
  gpu_graph* gg = new gpu_graph(ginst);
  if (FLAGS_conn == "cpu") build_conn();
  // Per-range proposal methods need the CPU's alias tables too.
  const bool prop_on = FLAGS_prop != "none" && (DeviceFnTraits<WT>::HAS_ALIAS || FLAGS_prop == "model" ||
                                                FLAGS_prop.rfind("scan", 0) == 0);
  if (FLAGS_alias == "cpu" || (prop_on && FLAGS_alias == "none" && DeviceFnTraits<WT>::HAS_ALIAS)) build_alias();
  gpu_graph* gg_dev = get_device_ptr<gpu_graph>(gg, 1);
  int* schema_dev = get_device_ptr<int>(const_cast<int*>(kSchema), kSchemaLen);
  WT* wh = make_walker<WT>(gg_dev, depth, schema_dev);
  GpuSide<WT> G;
  G.walker = get_device_ptr<WT>(wh, 1);
  G.block_num = get_block_num(2);
  G.depth = depth;
  G.starts = get_device_ptr<vtx_t>(starts.data(), N);
  G.res = get_device_ptr<vtx_t>((u64)N * depth, -1);
  G.gci = get_device_ptr<int>(1, 0);
  G.sptr = get_device_ptr<int>(1, 0);
  G.cnt = get_device_ptr<unsigned long long>(1, 0);
  G.init_streams();
  G.ratio = profile_ratio<WT>(G.walker, G.block_num);
  if (FLAGS_gpu_ratio >= 0) G.ratio = (weight_t)FLAGS_gpu_ratio;  // e.g. 0: eRJS only
  CUDA_RT_CALL(cudaDeviceSynchronize());

  // CPU side: a host view of the graph (private huge-page copies) behind the
  // same gpu_graph type, so the generated functions run unchanged on it. The
  // view is never destroyed (its destructor would cudaFree host memory).
  const FatEdge* fat_edges = nullptr;
  gpu_graph* hg = static_cast<gpu_graph*>(calloc(1, sizeof(gpu_graph)));
  hg->vtx_num = N;
  hg->edge_num = (edge_t)E;
  hg->xadj = thp_copy(ginst->xadj, (size_t)N + 1);
  // The CPU gets private huge-page copies of what its kernel (or the
  // statistics) read. A run without CPU modes only borrows the host arrays.
  const std::string modes = "," + FLAGS_modes + ",";
  const bool need_cpu = modes.find(",cpu,") != std::string::npos ||
                        modes.find(",hybrid,") != std::string::npos ||
                        modes.find(",auto,") != std::string::npos;
  const bool cpu_wgt = DeviceFnTraits<WT>::USES_ADJWGT || FLAGS_stats;
  const bool cpu_lbl = (DeviceFnTraits<WT>::USES_EDGE_LABEL && !g_grouped) || FLAGS_stats;
  if (need_cpu) {
    hg->adjncy = thp_copy(ginst->adjncy, E);
    if (cpu_wgt) hg->adjwgt = thp_copy(ginst->weight, E);
    if (cpu_lbl && ginst->edge_label) hg->edge_label = thp_copy(ginst->edge_label, E);
  } else {
    hg->adjncy = ginst->adjncy;
    hg->adjwgt = ginst->weight;
    hg->edge_label = ginst->edge_label;
  }
  if (ginst->label_off) {
    hg->label_off = thp_copy(ginst->label_off, (size_t)N * ginst->label_stride);
    hg->label_num = ginst->label_num;
    hg->label_stride = ginst->label_stride;
  }
  if (ginst->alias_tab && need_cpu) hg->alias_tab = thp_copy(ginst->alias_tab, E);
  if (ginst->conn_tab && need_cpu)
    hg->conn_tab = thp_copy(ginst->conn_tab, ginst->conn_buckets * CONN_BUCKET);
  if (FLAGS_fat && need_cpu) {
    double tb = wtime();
    FatEdge* fat = thp_alloc<FatEdge>(E);
#pragma omp parallel for schedule(static)
    for (u64 e = 0; e < E; e++) {
      const vtx_t u = hg->adjncy[e];
      fat[e] = FatEdge{u, hg->xadj[u], (vtx_t)(hg->xadj[u + 1] - hg->xadj[u]), 0};
    }
    printf("# fat edges built in %.1f ms (%.1f MB, CPU only)\n", (wtime() - tb) * 1e3,
           (double)E * sizeof(FatEdge) / 1e6);
    fat_edges = fat;
  }
  if (!ref) ref = hg;
  hg->adjwgt_MAX = thp_alloc<weight_t>(N);
  hg->adjwgt_SUM = thp_alloc<weight_t>(N);
#pragma omp parallel for schedule(dynamic, 4096)
  for (vtx_t v = 0; v < N; v++) {
    weight_t mx = -1, sm = 0;
    for (edge_t e = hg->xadj[v]; hg->adjwgt && e < hg->xadj[v + 1]; e++) {
      mx = std::max(mx, hg->adjwgt[e]);
      sm += hg->adjwgt[e];
    }
    hg->adjwgt_MAX[v] = mx;
    hg->adjwgt_SUM[v] = sm;
  }
  if (FLAGS_lowmem && (need_cpu || !FLAGS_stats)) {
    // Both devices now hold what they need: drop the host originals.
    if (need_cpu || !FLAGS_stats) {
      free(ginst->adjncy); ginst->adjncy = nullptr;
      free(ginst->weight); ginst->weight = nullptr;
      if (ginst->edge_label) { free(ginst->edge_label); ginst->edge_label = nullptr; }
      if (!need_cpu) { hg->adjncy = nullptr; hg->adjwgt = nullptr; hg->edge_label = nullptr; }
    }
    delete[] ginst->alias_tab; ginst->alias_tab = nullptr;
    free(ginst->conn_tab); ginst->conn_tab = nullptr;
  }
  vtx_t* cres = thp_alloc<vtx_t>((u64)N * depth);
  CpuSide<WT> C;
  C.walker = make_walker<WT>(hg, depth, const_cast<int*>(kSchema));
  C.starts = starts.data(); C.res = cres;
  C.depth = depth; C.W = FLAGS_W; C.pre = FLAGS_pre; C.ratio = (float)FLAGS_cratio;
  C.scan_deg = FLAGS_scan_deg; C.budget = FLAGS_budget;
  C.fat = fat_edges;
  C.sorted = FLAGS_sort;
  ProposalIndex PX;
  auto set_policy = [&](float min_acc, int its_deg, bool say) {
    double sh[3];
    PX.set_policy(hg, min_acc, its_deg, sh);
    if (say)
      printf("# proposals: uniform where mean/max >= %.2f, ITS up to degree %d, alias above | "
             "edges: %.0f%% uniform, %.0f%% ITS, %.0f%% alias\n",
             min_acc, std::min(its_deg, ProposalIndex::kItsCap), 100 * sh[0], 100 * sh[1], 100 * sh[2]);
  };
  if (prop_on && need_cpu) {
    double tb = wtime();
    PX = build_proposals(C.walker, hg, N, E);
    C.prefix = PX.prefix; C.tag = PX.tag; C.acc = PX.acc;
    printf("# proposal index built in %.1f ms (%.1f MB of prefix sums)\n", (wtime() - tb) * 1e3,
           PX.prefix ? (double)E * sizeof(float) / 1e6 : 0.0);
    float a = 2; int d = 0;  // "alias"
    if (FLAGS_prop == "uniform") a = 0;
    else if (FLAGS_prop == "its") d = ProposalIndex::kItsCap;
    else if (sscanf(FLAGS_prop.c_str(), "%f,%d", &a, &d) != 2 && FLAGS_prop != "alias" &&
             FLAGS_prop != "auto" && FLAGS_prop != "model" && FLAGS_prop.rfind("scan", 0) != 0) {
      fprintf(stderr, "bad --prop %s\n", FLAGS_prop.c_str());
      return 1;
    }
    int force_scan = -1;
    if (sscanf(FLAGS_prop.c_str(), "scan%d", &force_scan) == 1) {
      C.ratio = 0; C.scan_deg = 0;
      PX.set_forced(hg, hg->alias_tab ? PROP_ALIAS : PROP_UNIFORM, 0, force_scan);
    } else if (FLAGS_prop == "model") {
      // The model's choice replaces the per-step scan rules.
      C.ratio = 0; C.scan_deg = 0;
      PX.set_forced(hg, hg->alias_tab ? PROP_ALIAS : PROP_UNIFORM, 0, 0);
    } else {
      set_policy(a, d, FLAGS_prop != "auto");
    }
  }
#ifdef FLEXI_NO_LAZY_ACCEPT
  const int glazy = 0;
#else
  const int glazy = 1;
#endif
  printf("# walker=%s graph: %d vertices, %llu edges | depth=%d | gpu grid=%d x %d "
         "cost_ratio=%.3f glazy=%d | cpu threads=%d W=%d pre=%d cratio=%.2f | "
         "guards=%d sort=%d shuffle=%d\n",
         FLAGS_walker.c_str(), N, E, depth - 1, G.block_num, BLOCK_SIZE, G.ratio, glazy,
         omp_get_max_threads(), FLAGS_W, (int)FLAGS_pre, FLAGS_cratio,
         DeviceFnTraits<WT>::LAZY_GUARDS, (int)FLAGS_sort, (int)FLAGS_shuffle);

  const int M = std::min(N, 200000);
  std::vector<vtx_t> sample((u64)M * depth);
  auto has = [&](const char* m) {
    return ("," + FLAGS_modes + ",").find(std::string(",") + m + ",") != std::string::npos;
  };
  auto report = [&](const char* mode, int rep, double t, u64 gsteps, u64 csteps,
                    int64_t gwalkers, int launches) {
    printf("%-8s rep=%d  time=%8.1f ms  steps=%llu  %8.1f Msteps/s  "
           "(gpu %5.1f%% of walkers, %d launch%s; gpu %.1f + cpu %.1f Msteps/s)\n",
           mode, rep, t * 1e3, gsteps + csteps, (gsteps + csteps) / t / 1e6,
           100.0 * gwalkers / N, launches, launches == 1 ? "" : "es",
           gsteps / t / 1e6, csteps / t / 1e6);
    fflush(stdout);
  };

  // Sampler selection from the walker's cost model (--prop model). The
  // compiler tells which methods can serve this walker (SamplerModel<WT>) and
  // so which cost terms exist; a few short runs of the real kernel, each
  // forcing one method, measure what a unit of each term costs here; then
  // every range gets the method with the lowest predicted cost.
  if (PX.tag && FLAGS_prop == "model") {
    using SMo = SamplerModel<WT>;
    const int64_t ns = std::max<int64_t>(1, std::min<int64_t>(N / 8, std::max<int64_t>(N / 32, 65536)));
    const int64_t stride = std::max<int64_t>(1, N / ns);
    std::vector<vtx_t> sa(ns);
    for (int64_t j = 0; j < ns; j++) sa[j] = starts[j * stride % N];
    CpuSide<WT> Cp = C;
    Cp.starts = sa.data();
    Cp.res = thp_alloc<vtx_t>((u64)ns * depth);
    Cp.calib = true;
    unsigned methods = SMo::METHODS;
    if (!hg->alias_tab) methods &= ~SM_ALIAS;
    if (!PX.prefix) methods &= ~SM_ITS;
    const uint8_t base = methods & SM_ALIAS ? PROP_ALIAS : PROP_UNIFORM;
    double tp0 = wtime(), T = 0, rate = 0, best_rate = 0;
    int best_run = -1, run_id = 0;
    auto run = [&](const char* what) {
      std::atomic<int64_t> next{0};
      double t0 = wtime();
      u64 st = cpu_walk(Cp, [&](int64_t& lo, int64_t& hi) {
        lo = next.fetch_add(256);
        if (lo >= ns) return false;
        hi = std::min<int64_t>(lo + 256, ns);
        return true;
      });
      T = (wtime() - t0) * 1e9 * omp_get_max_threads();  // thread-ns
      rate = st / (T / omp_get_max_threads()) * 1e3;
      if (what) {
        printf("[sampler model]   %-28s %8.1f M steps/s\n", what, rate);
        if (rate > best_rate) { best_rate = rate; best_run = run_id; }
      }
      run_id++;
    };
    printf("[sampler model] %s: methods%s%s%s%s | test reads %d (full) / %d (after a static proposal), "
           "%d lookup%s | scan by merge: %s\n", FLAGS_walker.c_str(),
           methods & SM_UNIFORM ? " uniform" : "", methods & SM_ITS ? " ITS" : "",
           methods & SM_ALIAS ? " alias" : "", methods & SM_SCAN ? " scan" : "",
           SMo::READS_FULL, SMo::READS_REST, SMo::LOOKUPS, SMo::LOOKUPS == 1 ? "" : "s",
           SMo::SCAN_MERGE && C.sorted ? "yes" : "no");
    CostUnits u;
    struct Forced { uint8_t b; int its, scan; };
    std::vector<Forced> forced;
    auto force = [&](uint8_t b, int its, int scan, const char* what) {
      PX.set_forced(hg, b, its, scan);
      forced.push_back({b, its, scan});
      run(what);
    };
    PX.set_forced(hg, base, 0, 0);
    run(nullptr);  // warm-up
    forced.push_back({base, 0, 0});
    // What the steps that are not under test cost in a mixed run.
    auto trials = [&](int m) { double t = 0; for (int b = 0; b < 32; b++) t += g_btr[m][b]; return t; };
    auto rest = [&] { return u.uni * trials(PROP_UNIFORM) + u.alias * trials(PROP_ALIAS); };
    if (methods & SM_UNIFORM) {
      force(PROP_UNIFORM, 0, 0, "uniform everywhere");
      u.uni = T / std::max(1.0, trials(PROP_UNIFORM));
      u.learn(PROP_UNIFORM);
    }
    if (methods & SM_ALIAS) {
      force(PROP_ALIAS, 0, 0, "alias everywhere");
      u.alias = T / std::max(1.0, trials(PROP_ALIAS));
      u.learn(PROP_ALIAS);
    }
    if (methods & SM_ITS) {
      force(base, 16, 0, "ITS up to degree 16");
      u.its0 = std::max(0.0, T - rest()) / std::max(1.0, trials(PROP_ITS));
      force(base, ProposalIndex::kItsCap, 0, "ITS up to degree 1024");
      u.its1 = std::max(0.0, T - rest() - u.its0 * trials(PROP_ITS)) / std::max(1.0, g_its_lines);
    }
    if (methods & SM_SCAN) {
      force(base, 0, 8, "scan up to degree 8");
      const double r1 = T - rest(), n1 = g_mstep[PROP_SCAN], e1 = g_mfeat[PROP_SCAN];
      force(base, 0, 64, "scan up to degree 64");
      const double r2 = T - rest(), n2 = g_mstep[PROP_SCAN], e2 = g_mfeat[PROP_SCAN];
      const double det = n1 * e2 - n2 * e1;
      if (det != 0) { u.scan0 = (r1 * e2 - r2 * e1) / det; u.scan1 = (n1 * r2 - n2 * r1) / det; }
      if (!(u.scan0 >= 0) || !(u.scan1 > 0) || det == 0) {
        // The two runs do not separate the terms: charge everything per edge.
        u.scan0 = 0;
        u.scan1 = std::max(0.0, r2) / std::max(1.0, e2);
      }
    }
    printf("[sampler model] trials per step by degree class (1, 2-3, 4-7, ... 512+):");
    for (int b = 0; b < 10; b++) printf(" %.2f", u.tr[base][b]);
    printf("\n[sampler model] unit costs (thread-ns): uniform %.1f per trial", u.uni);
    if (methods & SM_ALIAS) printf(" | alias %.1f per trial", u.alias);
    if (methods & SM_ITS) printf(" | ITS %.1f + %.1f per extra line", u.its0, u.its1);
    printf(" | scan %.1f + %.2f per edge\n", u.scan0, u.scan1);
    double sh[4];
    PX.set_plan(hg, u, methods, sh);
    const int plan_id = run_id;
    run("model's per-vertex choice");
    printf("[sampler model] choice by edges: %.0f%% uniform, %.0f%% ITS, %.0f%% alias, %.0f%% scan "
           "\n", 100 * sh[0], 100 * sh[1], 100 * sh[2], 100 * sh[3]);
    if (best_run != plan_id) {
      // A measured run beat the prediction: keep that policy instead.
      const Forced f = forced[best_run];
      PX.set_forced(hg, f.b, f.its, f.scan);
      printf("[sampler model] a single-method policy measured faster; keeping it\n");
    }
    printf("[sampler model] took %.1f ms\n", (wtime() - tp0) * 1e3);
    free(Cp.res);
  }

  // CPU profiling of the proposal policy: each candidate runs the real kernel
  // on the same sample of walkers (spread over the start order); the fastest
  // one is kept. This is the CPU's counterpart of the GPU's cost-ratio profile.
  if (PX.tag && FLAGS_prop == "auto") {
    const int64_t ns = std::max<int64_t>(1, std::min<int64_t>(N / 8, std::max<int64_t>(N / 32, 65536)));
    const int64_t stride = std::max<int64_t>(1, N / ns);
    std::vector<vtx_t> sa(ns);
    for (int64_t j = 0; j < ns; j++) sa[j] = starts[j * stride % N];
    CpuSide<WT> Cp = C;
    Cp.starts = sa.data();
    Cp.res = thp_alloc<vtx_t>((u64)ns * depth);
    const float accs[] = {2.0f, 0.9f, 0.7f};
    const int degs[] = {0, 16, 64, 256};
    double best = 0, tp0 = wtime();
    float best_a = 2; int best_d = 0;
    printf("[proposal profile] M steps/s on %lld walkers (rows: uniform where mean/max >= ..., "
           "columns: ITS up to degree 0 / 16 / 64 / 256)\n", (long long)ns);
    auto try_policy = [&](float a, int d) {
      set_policy(a, d, false);
      std::atomic<int64_t> next{0};
      double t0 = wtime();
      u64 st = cpu_walk(Cp, [&](int64_t& lo, int64_t& hi) {
        lo = next.fetch_add(256);
        if (lo >= ns) return false;
        hi = std::min<int64_t>(lo + 256, ns);
        return true;
      });
      const double rate = st / (wtime() - t0);
      if (rate > best) { best = rate; best_a = a; best_d = d; }
      return rate / 1e6;
    };
    try_policy(2, 0);  // warm-up, discarded
    best = 0;
    for (float a : accs) {
      printf("[proposal profile]   %-6s", a > 1 ? "never" : a > 0.8f ? "0.90" : "0.70");
      for (int d : degs) printf(" %8.1f", try_policy(a, d));
      printf("\n");
    }
    printf("[proposal profile]   %-6s %8.1f   (uniform everywhere)\n", "always", try_policy(0, 0));
    printf("[proposal profile] took %.1f ms\n", (wtime() - tp0) * 1e3);
    free(Cp.res);
    set_policy(best_a, best_d, true);
  }

  if (has("gpu")) {
    G.reset(N); G.launch(0, N);  // warm-up
    for (int r = 0; r < FLAGS_reps; r++) {
      G.reset(N);
      double t0 = wtime();
      G.launch(0, N);
      double t = wtime() - t0;
      report("gpu", r, t, G.steps(N), 0, N, 1);
    }
    if (FLAGS_stats) {
      CUDA_RT_CALL(cudaMemcpy(sample.data(), G.res, (u64)M * depth * sizeof(vtx_t), cudaMemcpyDeviceToHost));
      walk_stats("gpu", sample.data(), M, depth, ref, metapath);
    }
  }

  if (has("cpu")) {
#ifdef PROFILE_STAGES
    prof_start();
#endif
    for (int r = 0; r < FLAGS_reps; r++) {
      par_fill(cres, (vtx_t)-1, (u64)N * depth);
      std::atomic<int64_t> next{0};
      double t0 = wtime();
      u64 s = cpu_walk(C, [&](int64_t& lo, int64_t& hi) {
        lo = next.fetch_add(256);
        if (lo >= N) return false;
        hi = std::min<int64_t>(lo + 256, N);
        return true;
      });
      double t = wtime() - t0;
      report("cpu", r, t, 0, s, 0, 0);
      if (r == 0 && s)
        printf("[work cpu ] per step: %.2f turns, %.2f trials, %.2f connectivity lookups, "
               "%.3f scans (%.1f edges each, %.3f after a spent trial budget)\n",
               (double)g_turns / s, (double)g_trials / s, (double)g_checks / s, (double)g_scans / s,
               g_scans ? (double)g_scan_edges / g_scans : 0.0, (double)g_fallbacks / s);
    }
#ifdef PROFILE_STAGES
    prof_stop(FLAGS_prof_out.c_str());
#endif
    if (FLAGS_stats) walk_stats("cpu", cres, M, depth, ref, metapath);
  }

  // Runs walkers [0, n) of the given sides on both devices at once. The GPU
  // starts with `first` of them in one launch (small launches each pay the
  // kernel's slow tail); the CPU takes 64 at a time from the other end. The
  // rates seen during that launch size the GPU's next one so that both sides
  // finish together. CPU walkers run on this thread's warm OpenMP team, the
  // GPU is driven from a helper thread.
  struct HybridOut { double t, t_gpu, t_cpu; u64 gsteps, csteps; int64_t gw; int launches; };
  auto hybrid_run = [&](GpuSide<WT>& Gx, const CpuSide<WT>& Cx, int64_t n, double first,
                        bool verbose) {
    HybridOut o{};
    TwoEnded q{{}, 0, n, n};
    CpuControl ctl;
    const int64_t min_launch = std::min<int64_t>(262144, std::max<int64_t>(n / 16, 4096));
    const double t0 = wtime();
    std::thread gpu([&] {
      int64_t lo, hi;
      double rate_g = 1, rate_c = 0, t_prev = 0;
      int64_t c_prev = 0;
      int64_t want = std::max<int64_t>(1, (int64_t)(n * first));
      while (q.take_front(want, lo, hi)) {
        Gx.launch(lo, hi);
        o.gw += hi - lo;
        o.launches++;
        const double now = wtime() - t0;
        // Rates over the launch that just ended (walkers per second on each
        // device while both ran); they size the next one.
        const int64_t c_now = (int64_t)ctl.walks_done();
        if (now > t_prev) {
          rate_g = (hi - lo) / (now - t_prev);
          rate_c = (c_now - c_prev) / (now - t_prev);
        }
        t_prev = now; c_prev = c_now;
        if (verbose)
          printf("[launch] %lld walkers until %.1f ms (cpu has %lld walkers done)\n",
                 (long long)(hi - lo), now * 1e3, (long long)ctl.walks_done());
        want = std::max<int64_t>(min_launch,
                                 (int64_t)(q.remaining() * rate_g / (rate_g + rate_c)));
      }
      o.t_gpu = wtime() - t0;
    });
    o.csteps = cpu_walk(Cx, [&](int64_t& l, int64_t& h) { return q.take_back(64, l, h); }, &ctl);
    o.t_cpu = wtime() - t0;
    gpu.join();
    o.t = std::max(o.t_gpu, o.t_cpu);
    o.gsteps = Gx.steps(q.front);
    return o;
  };
  auto cpu_run = [&](const CpuSide<WT>& Cx, int64_t n, double& t) {
    std::atomic<int64_t> next{0};
    double t0 = wtime();
    u64 st = cpu_walk(Cx, [&](int64_t& lo, int64_t& hi) {
      lo = next.fetch_add(256);
      if (lo >= n) return false;
      hi = std::min<int64_t>(lo + 256, n);
      return true;
    });
    t = wtime() - t0;
    return st;
  };

  // Profiling for the split. Three pilots on disjoint samples of the walkers,
  // each spread evenly over the whole start order: CPU alone, GPU alone, and
  // both together. The last one says what share of the walkers the GPU ends
  // up serving when both run, which is what the real run should hand it up
  // front; all three together say whether using both is worth it at all.
  struct Pilot { double rc = 0, rg = 0, rb = 0, share = 0, ms = 0; int64_t walkers = 0; bool done = false; };
  Pilot pilot_result;
  auto pilot = [&]() -> const Pilot& {
    Pilot& P = pilot_result;
    if (P.done) return P;
    const int64_t ns = std::max<int64_t>(1, std::min<int64_t>(
        N / 8, std::max<int64_t>(N / 32, 65536)));
    const int64_t stride = std::max<int64_t>(1, N / (4 * ns));
    std::vector<vtx_t> sa(ns), sb(ns), sh(2 * ns);
    for (int64_t j = 0; j < ns; j++) {
      sa[j] = starts[(4 * j) * stride % N];
      sb[j] = starts[(4 * j + 1) * stride % N];
      sh[2 * j] = starts[(4 * j + 2) * stride % N];
      sh[2 * j + 1] = starts[(4 * j + 3) * stride % N];
    }
    GpuSide<WT> Gp = G;
    vtx_t* sb_dev = get_device_ptr<vtx_t>(sb.data(), ns);
    vtx_t* sh_dev = get_device_ptr<vtx_t>(sh.data(), 2 * ns);
    Gp.res = get_device_ptr<vtx_t>((u64)2 * ns * depth, -1);
    CpuSide<WT> Cp = C;
    Cp.res = thp_alloc<vtx_t>((u64)2 * ns * depth);
    Gp.starts = sb_dev;
    Gp.launch(0, std::min<int64_t>(ns, 4096));  // first-launch costs stay out of the pilot
    double tp0 = wtime(), tc, tg;
    Cp.starts = sa.data();
    P.rc = cpu_run(Cp, ns, tc) / tc;
    Gp.reset(ns);
    tg = wtime();
    Gp.launch(0, ns);
    tg = wtime() - tg;
    P.rg = Gp.steps(ns) / tg;
    Gp.starts = sh_dev; Cp.starts = sh.data();
    Gp.reset(2 * ns);
    HybridOut ph = hybrid_run(Gp, Cp, 2 * ns,
                              std::min(0.9, std::max(0.05, 0.8 * P.rg / (P.rg + P.rc))), false);
    P.rb = (ph.gsteps + ph.csteps) / ph.t;
    P.share = (double)ph.gw / (2 * ns);
    P.ms = (wtime() - tp0) * 1e3;
    P.walkers = 4 * ns;
    P.done = true;
    cudaFree(sb_dev); cudaFree(sh_dev); cudaFree(Gp.res);
    free(Cp.res);
    return P;
  };
  // The GPU's first launch: a fixed share (--reserve) or, by default, a bit
  // less than the share the pilot saw (if the GPU runs out early it simply
  // takes more; if it is given too much, the CPU ends up waiting for it).
  auto first_share = [&](bool verbose) {
    if (FLAGS_reserve >= 0) return 1.0 - FLAGS_reserve;
    const Pilot& P = pilot();
    const double first = std::min(0.95, std::max(0.02, 0.9 * P.share));
    if (verbose)
      printf("[split] pilot on %lld walkers took %.1f ms: CPU %.1f, GPU %.1f, both %.1f Msteps/s; "
             "GPU served %.0f%% -> first launch %.0f%% of the walkers\n",
             (long long)P.walkers, P.ms, P.rc / 1e6, P.rg / 1e6, P.rb / 1e6, 100 * P.share,
             100 * first);
    return first;
  };

  if (has("hybrid")) {
    const double first = first_share(true);
    for (int r = 0; r < FLAGS_reps; r++) {
      G.reset(N);
      par_fill(cres, (vtx_t)-1, (u64)N * depth);
      HybridOut o = hybrid_run(G, C, N, first, r == 0);
      report("hybrid", r, o.t, o.gsteps, o.csteps, o.gw, o.launches);
      if (r == 0) printf("[hybrid] gpu done at %.1f ms, cpu done at %.1f ms\n",
                         o.t_gpu * 1e3, o.t_cpu * 1e3);
    }
  }

  // Profile-guided placement: whichever of CPU alone, GPU alone or both gave
  // the most steps per second in the pilot runs the job.
  if (has("auto")) {
    const Pilot& P = pilot();
    const char* pick = P.rb > FLAGS_hybrid_margin * std::max(P.rg, P.rc) ? "hybrid"
                       : P.rg >= P.rc ? "gpu" : "cpu";
    const double first = std::min(0.95, std::max(0.02, 0.9 * P.share));
    printf("[placement] pilot on %lld walkers took %.1f ms: CPU %.1f, GPU %.1f, both %.1f "
           "Msteps/s (gpu share %.0f%%) -> %s\n",
           (long long)P.walkers, P.ms, P.rc / 1e6, P.rg / 1e6, P.rb / 1e6, 100 * P.share, pick);
    for (int r = 0; r < FLAGS_reps; r++) {
      G.reset(N);
      par_fill(cres, (vtx_t)-1, (u64)N * depth);
      if (pick[0] == 'h') {
        HybridOut o = hybrid_run(G, C, N, first, false);
        report("auto", r, o.t, o.gsteps, o.csteps, o.gw, o.launches);
      } else if (pick[0] == 'g') {
        double t0 = wtime();
        G.launch(0, N);
        double t = wtime() - t0;
        report("auto", r, t, G.steps(N), 0, N, 1);
      } else {
        double t;
        u64 st = cpu_run(C, N, t);
        report("auto", r, t, 0, st, 0, 0);
      }
    }
  }
  return 0;
}

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  CUDA_RT_CALL(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
  const std::string& w = FLAGS_walker;
  if (w == "Node2vec") { FLAGS_Node2vec = true; return run_all<Node2vec>(); }
  if (w == "Node2vec_weighted") { FLAGS_Node2vec_weighted = true; return run_all<Node2vec_weighted>(); }
  if (w == "Metapath") { FLAGS_Metapath = true; return run_all<Metapath>(); }
  if (w == "Metapath_weighted") { FLAGS_Metapath_weighted = true; return run_all<Metapath_weighted>(); }
  if (w == "PPR_second") { FLAGS_PPR_second = true; return run_all<PPR_second>(); }
  fprintf(stderr, "unknown --walker %s\n", w.c_str());
  return 1;
}
