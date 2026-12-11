// Probes GPU address translation on its own, with the data held in L2.
//
//   tlb_probe chase|tput|dram STRIDE_KB FOOTPRINT_MB [dev|managed|sys|sys4k|zero|zero4k]
//
// Lines are placed STRIDE_KB apart over FOOTPRINT_MB of address space, so the
// data read is small (one 32-byte sector per line, a few MB at most: it stays
// in the 24 MB L2) while the pages touched span the whole footprint. Loads use
// ld.global.cg (L2 only). If the time per access grows with the footprint,
// the cost is translation, not DRAM.
//   chase: one thread follows a random cycle through the lines; ns per hop
//          (latency of one dependent access).
//   tput:  every thread reads random lines independently; M reads/s.
//   dram:  like tput but at random 4-byte words anywhere in the footprint (data
//          from DRAM, as in gpu_footprint.cu).
// Memory: dev = cudaMalloc (default), managed = cudaMallocManaged, sys = malloc'd host memory on 2 MB
// transparent huge pages, sys4k = malloc'd host memory on 4 KB pages (the GPU
// reaches system memory through ATS on GB10).
// zero / zero4k (tput and dram only): an anonymous mapping that is only ever
// read, so every 2 MB (zero) or 4 KB (zero4k) virtual page maps the kernel's
// shared zero page. The footprint is virtual address space only and can be far
// larger than physical memory; all reads hit one physical page (in L2), so the
// time measures translation alone.
//
// Build: nvcc -O3 -arch=sm_121 -o tlb_probe tlb_probe.cu
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using u64 = unsigned long long;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

// Word index of line i: page i, at an offset inside the page that varies with
// i so that the lines do not all fall in the same L2 sets.
__host__ __device__ inline u64 line_word(u64 i, u64 stride_words) {
  u64 slots = stride_words / 32;  // 128-byte slots per stride (32 u32 words)
  return i * stride_words + ((i * 37) % (slots ? slots : 1)) * 32;
}

__global__ void link(unsigned* base, const unsigned* order, u64 p, u64 sw) {
  u64 k = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  if (k >= p) return;
  base[line_word(order[k], sw)] = order[(k + 1) % p];
}

__global__ void chase(const unsigned* base, u64 sw, u64 hops, unsigned start, u64* out) {
  unsigned i = start;
  for (u64 h = 0; h < hops; h++) i = __ldcg(base + line_word(i, sw));
  *out = i;
}

__global__ void tput(const unsigned* base, u64 sw, u64 p, int iters, u64* out) {
  u64 x = 88172645463325252ull + (blockIdx.x * (u64)blockDim.x + threadIdx.x) * 2654435761ull, s = 0;
  for (int k = 0; k < iters; k++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    s += __ldcg(base + line_word(x % p, sw));
  }
  if (s == 42) *out = s;
}

__global__ void dram(const unsigned* base, u64 n, int iters, u64* out) {
  u64 x = 88172645463325252ull + (blockIdx.x * (u64)blockDim.x + threadIdx.x) * 2654435761ull, s = 0;
  for (int k = 0; k < iters; k++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    s += __ldcg(base + x % n);
  }
  if (s == 42) *out = s;
}

static double secs() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s chase|tput|dram STRIDE_KB FOOTPRINT_MB [dev|managed|sys|sys4k|zero|zero4k]\n", argv[0]); return 1; }
  const char* mode = argv[1];
  const u64 stride = (u64)(atof(argv[2]) * 1024), foot = (u64)(atof(argv[3]) * (1 << 20));
  const char* mem = argc > 4 ? argv[4] : "dev";
  const u64 sw = stride / 4, p = foot / stride, n = foot / 4;
  unsigned* base;
  const bool zero = !strncmp(mem, "zero", 4);
  if (zero) {
    if (!strcmp(mode, "chase")) { fprintf(stderr, "chase writes; use tput or dram with %s\n", mem); return 1; }
    const size_t align = 2u << 20;
    char* m = (char*)mmap(nullptr, foot + align, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) { perror("mmap"); return 1; }
    base = (unsigned*)(((uintptr_t)m + align - 1) & ~(uintptr_t)(align - 1));
    const bool huge = !strcmp(mem, "zero");
    madvise(base, foot, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    // Read fault every page on the CPU so the GPU never faults.
    const size_t pg = huge ? align : 4096;
    volatile unsigned sink = 0;
    for (size_t o = 0; o < foot; o += pg) sink += *(volatile unsigned*)((char*)base + o);
    (void)sink;
  } else if (!strcmp(mem, "dev")) {
    CK(cudaMalloc(&base, foot));
    CK(cudaMemset(base, 0, foot));
  } else if (!strcmp(mem, "managed")) {
    CK(cudaMallocManaged(&base, foot));
    CK(cudaMemset(base, 0, foot));
  } else {
    const size_t align = 2u << 20;
    base = (unsigned*)aligned_alloc(align, (foot + align - 1) / align * align);
    if (!base) { fprintf(stderr, "alloc failed\n"); return 1; }
    madvise(base, foot, strcmp(mem, "sys") ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
    memset(base, 0, foot);
  }
  u64* out;
  CK(cudaMalloc(&out, 8));

  if (!strcmp(mode, "dram")) {
    const int grid = 288, block = 512, iters = 2000;
    dram<<<grid, block>>>(base, n, 200, out);
    CK(cudaDeviceSynchronize());
    double t = secs();
    dram<<<grid, block>>>(base, n, iters, out);
    CK(cudaDeviceSynchronize());
    t = secs() - t;
    printf("dram %s footprint %.2f GB: %.1f M reads/s\n", mem, foot / 1073741824.0, (double)grid * block * iters / t / 1e6);
    return 0;
  }

  if (zero) {  // tput without the cycle (nothing can be written)
    const int grid = 288, block = 512, iters = 2000;
    tput<<<grid, block>>>(base, sw, p, 200, out);
    CK(cudaDeviceSynchronize());
    double t = secs();
    tput<<<grid, block>>>(base, sw, p, iters, out);
    CK(cudaDeviceSynchronize());
    t = secs() - t;
    printf("tput %s stride %llu KB footprint %.3f GB (%llu lines): %.1f M reads/s\n", mem,
           stride / 1024, foot / 1073741824.0, p, (double)grid * block * iters / t / 1e6);
    return 0;
  }

  // A random cycle through the p lines.
  std::vector<unsigned> order(p);
  std::iota(order.begin(), order.end(), 0u);
  std::shuffle(order.begin(), order.end(), std::mt19937(1));
  unsigned* dorder;
  CK(cudaMalloc(&dorder, p * 4));
  CK(cudaMemcpy(dorder, order.data(), p * 4, cudaMemcpyHostToDevice));
  link<<<(p + 255) / 256, 256>>>(base, dorder, p, sw);
  CK(cudaDeviceSynchronize());

  if (!strcmp(mode, "chase")) {
    chase<<<1, 1>>>(base, sw, 2 * p, order[0], out);  // warm: lines into L2
    CK(cudaDeviceSynchronize());
    const u64 hops = 200000;
    double t = secs();
    chase<<<1, 1>>>(base, sw, hops, order[0], out);
    CK(cudaDeviceSynchronize());
    t = secs() - t;
    printf("chase %s stride %llu KB footprint %.3f GB (%llu pages): %.0f ns/hop\n", mem,
           stride / 1024, foot / 1073741824.0, p, t / hops * 1e9);
  } else {
    const int grid = 288, block = 512, iters = 2000;
    tput<<<grid, block>>>(base, sw, p, 200, out);
    CK(cudaDeviceSynchronize());
    double t = secs();
    tput<<<grid, block>>>(base, sw, p, iters, out);
    CK(cudaDeviceSynchronize());
    t = secs() - t;
    printf("tput %s stride %llu KB footprint %.3f GB (%llu lines): %.1f M reads/s\n", mem,
           stride / 1024, foot / 1073741824.0, p, (double)grid * block * iters / t / 1e6);
  }
  return 0;
}
