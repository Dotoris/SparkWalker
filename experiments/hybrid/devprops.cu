// Prints the CUDA device properties relevant to CPU/GPU memory sharing.
#include <cuda_runtime.h>
#include <cstdio>
int main() {
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { printf("no device\n"); return 1; }
  size_t fr = 0, tot = 0;
  cudaMemGetInfo(&fr, &tot);
  printf("name=%s cc=%d.%d\n", p.name, p.major, p.minor);
  printf("integrated=%d unifiedAddressing=%d canMapHostMemory=%d\n", p.integrated, p.unifiedAddressing, p.canMapHostMemory);
  printf("SMs=%d maxThreadsPerSM=%d warp=%d\n", p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.warpSize);
  printf("l2CacheSize=%d bytes memoryBusWidth=%d bits\n", p.l2CacheSize, p.memoryBusWidth);
  printf("totalGlobalMem=%.2f GiB memGetInfo free=%.2f GiB total=%.2f GiB\n", p.totalGlobalMem / 1073741824.0, fr / 1073741824.0, tot / 1073741824.0);
  printf("sharedMemPerBlock=%zu regsPerBlock=%d\n", p.sharedMemPerBlock, p.regsPerBlock);
  return 0;
}
