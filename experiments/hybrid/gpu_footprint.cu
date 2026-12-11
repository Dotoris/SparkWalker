// Build: nvcc -O2 -o gpu_footprint gpu_footprint.cu; run: ./gpu_footprint GB_PER_ARRAY ARRAYS
// Is GPU random access slow because one allocation is large, or because the
// total memory touched by a kernel is large? k arrays of gb GB, each thread
// reads from all of them in turn.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
__global__ void rnd(unsigned** a, int k, size_t n, unsigned long long* out, int iters) {
  unsigned long long x = 88172645463325252ull + (blockIdx.x * blockDim.x + threadIdx.x) * 2654435761ull, s = 0;
  for (int i = 0; i < iters; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; s += a[i % k][x % n]; }
  if (threadIdx.x == 0 && blockIdx.x == 0) *out = s;
}
int main(int argc, char** argv) {
  double gb = atof(argv[1]); int k = atoi(argv[2]);
  size_t n = (size_t)(gb * (1ull << 30) / 4);
  unsigned* a[16]; unsigned** ad; unsigned long long* out; cudaMalloc(&out, 8); cudaMalloc(&ad, 16 * sizeof(unsigned*));
  for (int i = 0; i < k; i++) { if (cudaMalloc(&a[i], n * 4) != cudaSuccess) { printf("alloc failed\n"); return 1; } cudaMemset(a[i], 1, n * 4); }
  cudaMemcpy(ad, a, k * sizeof(unsigned*), cudaMemcpyHostToDevice);
  rnd<<<288, 512>>>(ad, k, n, out, 200); cudaDeviceSynchronize();
  auto t0 = std::chrono::steady_clock::now();
  rnd<<<288, 512>>>(ad, k, n, out, 2000); cudaDeviceSynchronize();
  double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("%d x %.1f GB touched together (%.1f GB): %.0f M random reads/s\n", k, gb, k * gb, 288.0 * 512 * 2000 / t / 1e6);
}
