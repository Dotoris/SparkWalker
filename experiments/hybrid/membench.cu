// membench.cu — CPU/GPU memory-contention probe for a unified-memory SoC.
//
// Question it answers: when the CPU and the GPU sit on the same DRAM, how much
// memory throughput does each get alone, and what is left for each when both
// run at once?  Two access patterns, matching FlexiWalker's two kernels:
//   seq   : streaming scan            (eRVS  — reservoir scan of an adj. list)
//   chase : dependent random loads    (eRJS  — one random probe per trial)
//
// Usage: membench <gpumem: pinned|regthp|device|managed> <cpumem: shared|thp> [log2n=30]
//   regthp  = huge-page host memory + cudaHostRegister, one buffer for both
//   pinned  = cudaHostAlloc, one buffer visible to both sides (zero-copy)
//   device  = cudaMalloc (what FlexiWalker does today); CPU gets its own copy
//   managed = cudaMallocManaged, one buffer visible to both sides
//   thp     = CPU reads a private transparent-huge-page copy instead
// CPU threads/affinity come from OMP_NUM_THREADS / GOMP_CPU_AFFINITY.
#include <cuda_runtime.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                         \
  do {                                                                \
    cudaError_t e_ = (x);                                             \
    if (e_ != cudaSuccess) {                                          \
      fprintf(stderr, "CUDA error %s at line %d\n",                   \
              cudaGetErrorString(e_), __LINE__);                      \
      exit(1);                                                        \
    }                                                                 \
  } while (0)

__host__ __device__ inline uint32_t mix(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
  return x;
}

// ---------------------------------------------------------------- GPU kernels
// Each warp streams its own contiguous slice, lanes interleaved (as eRVS does).
__global__ void k_seq(const uint32_t* a, uint64_t per, int reps,
                      unsigned long long* out) {
  uint64_t gtid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const uint32_t* base = a + (gtid / 32) * per;
  int lid = gtid % 32;
  unsigned long long acc = 0;
  for (int r = 0; r < reps; r++)
    for (uint64_t i = lid; i < per; i += 32) acc += base[i];
  atomicAdd(out, acc);
}

// Each thread follows one dependent chain (as one eRJS walker does).
__global__ void k_chase(const uint32_t* a, uint32_t mask, int steps,
                        unsigned long long* out) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t cur = mix(tid * 2654435761u + 12345u) & mask;
  uint32_t acc = 0;
  for (int s = 0; s < steps; s++) {
    uint32_t v = a[cur];
    acc += v;
    cur = mix(v + s) & mask;
  }
  atomicAdd(out, (unsigned long long)acc);
}

static double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// ------------------------------------------------------------------- CPU load
enum Mode { NONE, SEQ, CHASE };
struct alignas(64) Slot { std::atomic<uint64_t> v{0}; };
static std::atomic<uint64_t> g_sink{0};

struct CpuLoad {
  const uint32_t* a; uint64_t n; uint32_t mask;
  Mode mode; int W; bool pf;
  std::atomic<bool> stop{false};
  std::vector<Slot> slots;
  std::thread th;

  CpuLoad(const uint32_t* a_, uint64_t n_, Mode m, int W_ = 1, bool pf_ = false)
      : a(a_), n(n_), mask((uint32_t)(n_ - 1)), mode(m), W(W_), pf(pf_),
        slots(omp_get_max_threads()) {}

  void body() {
#pragma omp parallel
    {
      int t = omp_get_thread_num(), T = omp_get_num_threads();
      uint64_t local = 0, sink = 0;
      if (mode == SEQ) {
        uint64_t lo = n * t / T, hi = n * (t + 1) / T;
        const uint64_t CH = 1u << 20;
        while (!stop.load(std::memory_order_relaxed)) {
          for (uint64_t b = lo; b < hi; b += CH) {
            if (stop.load(std::memory_order_relaxed)) break;
            uint64_t e = std::min(b + CH, hi), s = 0;
#pragma omp simd reduction(+ : s)
            for (uint64_t i = b; i < e; i++) s += a[i];
            sink += s;
            local += e - b;
            slots[t].v.store(local, std::memory_order_relaxed);
          }
        }
      } else {
        // W interleaved dependent chains per thread (step interleaving).
        uint32_t cur[256];
        for (int k = 0; k < W; k++)
          cur[k] = mix((t * 1024 + k) * 2654435761u + 777u) & mask;
        uint32_t s = 0, acc = 0;
        while (!stop.load(std::memory_order_relaxed)) {
          for (int it = 0; it < 256; it++, s++) {
            for (int k = 0; k < W; k++) {
              uint32_t v = a[cur[k]];
              acc += v;
              cur[k] = mix(v + s) & mask;
              if (pf) __builtin_prefetch(a + cur[k]);
            }
          }
          local += 256ull * W;
          slots[t].v.store(local, std::memory_order_relaxed);
        }
        sink = acc;
      }
      g_sink += sink;
    }
  }
  void start() { th = std::thread([this] { body(); }); }
  uint64_t count() {
    uint64_t c = 0;
    for (auto& s : slots) c += s.v.load(std::memory_order_relaxed);
    return c;
  }
  void finish() { stop = true; th.join(); }
};

// ------------------------------------------------------------------- GPU load
struct Gpu {
  const uint32_t* a; uint64_t n; uint32_t mask;
  int blocks, bs;
  unsigned long long* out;
  uint64_t threads() const { return (uint64_t)blocks * bs; }
  uint64_t per() const { return (n / (threads() / 32)) & ~31ull; }

  // Launch `work` (reps for SEQ, steps for CHASE); returns units processed.
  uint64_t launch(Mode m, int work) {
    if (m == SEQ) {
      k_seq<<<blocks, bs>>>(a, per(), work, out);
      return (uint64_t)work * per() * (threads() / 32);
    }
    k_chase<<<blocks, bs>>>(a, mask, work, out);
    return (uint64_t)work * threads();
  }
  double rate(Mode m, int work) {  // units per second, blocking
    double t0 = now();
    uint64_t u = launch(m, work);
    CK(cudaDeviceSynchronize());
    return u / (now() - t0);
  }
  // Pick `work` so that the kernel runs for about `secs`.
  int calibrate(Mode m, double secs) {
    int w = (m == SEQ) ? 1 : 64;
    rate(m, w);  // warm-up
    double r = rate(m, w);
    double unit = (m == SEQ) ? (double)per() * (threads() / 32) : (double)threads();
    return std::max(1, (int)(secs * r / unit));
  }
};

static const char* unit(Mode m) { return m == SEQ ? "GB/s" : "Mload/s"; }
static double scale(Mode m, double r) { return m == SEQ ? r * 4 / 1e9 : r / 1e6; }

static double cpu_solo(const uint32_t* a, uint64_t n, Mode m, int W, bool pf) {
  CpuLoad L(a, n, m, W, pf);
  L.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  uint64_t c0 = L.count(); double t0 = now();
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  uint64_t c1 = L.count(); double t1 = now();
  L.finish();
  return (c1 - c0) / (t1 - t0);
}

int main(int argc, char** argv) {
  std::string gm = argc > 1 ? argv[1] : "pinned";
  std::string cm = argc > 2 ? argv[2] : "shared";
  int lg = argc > 3 ? atoi(argv[3]) : 30;
  uint64_t n = 1ull << lg;
  size_t bytes = n * sizeof(uint32_t);

  CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));

  uint32_t *g = nullptr, *c = nullptr;
  if (gm == "pinned") CK(cudaHostAlloc(&g, bytes, cudaHostAllocMapped));
  else if (gm == "regthp") {
    g = (uint32_t*)aligned_alloc(1 << 21, bytes);
    madvise(g, bytes, MADV_HUGEPAGE);
#pragma omp parallel for schedule(static)
    for (uint64_t i = 0; i < n; i += 1024) g[i] = 0;  // fault in before pinning
    CK(cudaHostRegister(g, bytes, cudaHostRegisterMapped));
  }
  else if (gm == "managed") CK(cudaMallocManaged(&g, bytes));
  else CK(cudaMalloc(&g, bytes));

  bool shared = (cm == "shared") && gm != "device";
  if (shared) {
    c = g;
  } else {
    c = (uint32_t*)aligned_alloc(1 << 21, bytes);
    if (cm == "thp") madvise(c, bytes, MADV_HUGEPAGE);
  }
#pragma omp parallel for schedule(static)
  for (uint64_t i = 0; i < n; i++) c[i] = mix((uint32_t)i);
  if (!shared) {
    if (gm == "device") CK(cudaMemcpy(g, c, bytes, cudaMemcpyHostToDevice));
    else memcpy(g, c, bytes);
  }

  Gpu G;
  G.a = g; G.n = n; G.mask = (uint32_t)(n - 1);
  G.blocks = p.multiProcessorCount * 6;  // FlexiWalker's default grid (288 on GB10)
  G.bs = 512;
  CK(cudaMalloc(&G.out, sizeof(unsigned long long)));
  CK(cudaMemset(G.out, 0, sizeof(unsigned long long)));

  printf("# gpumem=%s cpumem=%s%s  array=%.1f GiB  cpu_threads=%d  gpu_threads=%llu\n",
         gm.c_str(), cm.c_str(), shared ? "(same buffer)" : "(private copy)",
         bytes / 1073741824.0, omp_get_max_threads(),
         (unsigned long long)G.threads());

  // ---- solo
  double gseq = G.rate(SEQ, G.calibrate(SEQ, 2.0));
  double gcha = G.rate(CHASE, G.calibrate(CHASE, 2.0));
  printf("solo  GPU seq   %9.1f GB/s\n", scale(SEQ, gseq));
  printf("solo  GPU chase %9.1f Mload/s\n", scale(CHASE, gcha));

  double cseq = cpu_solo(c, n, SEQ, 1, false);
  printf("solo  CPU seq   %9.1f GB/s\n", scale(SEQ, cseq));
  int bestW = 1; bool bestPf = false; double ccha = 0;
  for (int pf = 0; pf < 2; pf++) {
    for (int W : {1, 4, 8, 16, 32, 64, 128}) {
      double r = cpu_solo(c, n, CHASE, W, pf);
      printf("solo  CPU chase %9.1f Mload/s  (W=%d chains/thread, prefetch=%d)\n",
             scale(CHASE, r), W, pf);
      if (r > ccha) { ccha = r; bestW = W; bestPf = pf; }
    }
  }

  // ---- co-run: CPU load runs continuously, GPU does a fixed ~2.5 s job.
  struct Pair { Mode cm, gm; };
  for (Pair pr : {Pair{SEQ, SEQ}, Pair{CHASE, CHASE}, Pair{SEQ, CHASE}, Pair{CHASE, SEQ}}) {
    int work = G.calibrate(pr.gm, 2.5);
    CpuLoad L(c, n, pr.cm, bestW, bestPf);
    L.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    uint64_t c0 = L.count(); double t0 = now();
    uint64_t gu = G.launch(pr.gm, work);
    CK(cudaDeviceSynchronize());
    double t1 = now(); uint64_t c1 = L.count();
    L.finish();
    double gr = gu / (t1 - t0), cr = (c1 - c0) / (t1 - t0);
    double gs = pr.gm == SEQ ? gseq : gcha, cs = pr.cm == SEQ ? cseq : ccha;
    printf("corun CPU %-5s %8.1f %-7s (%3.0f%% of solo) | GPU %-5s %8.1f %-7s (%3.0f%% of solo)\n",
           pr.cm == SEQ ? "seq" : "chase", scale(pr.cm, cr), unit(pr.cm), 100 * cr / cs,
           pr.gm == SEQ ? "seq" : "chase", scale(pr.gm, gr), unit(pr.gm), 100 * gr / gs);
  }
  printf("# sink=%llu\n", (unsigned long long)g_sink.load());
  return 0;
}
