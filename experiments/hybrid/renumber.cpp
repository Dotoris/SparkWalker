// Renumbers the vertices of a CSR graph (the layout written by
// data/EdgeListToCSR*.cpp) to test how vertex order affects random-walk speed.
//
//   renumber IN_PREFIX OUT_PREFIX ORDER [SEED]
//
// IN_PREFIX/OUT_PREFIX name the four files <prefix>_{xadj,edge,label,weight}.bin.
// ORDER:
//   random  uniformly random permutation (seeded)
//   bfs     breadth-first order from the highest-degree vertex; further
//           components start from the lowest unvisited old id
//   degree  by decreasing degree (ties keep the old order)
// Edge labels and weights move with their edges, and every neighbor list is
// written sorted by new id (as hybrid_walk --sort would leave it).
//
// Build: g++ -O3 -std=c++17 -fopenmp -o renumber renumber.cpp
#include <fcntl.h>
#include <parallel/algorithm>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static const void* map_file(const std::string& path, size_t& bytes) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) { perror(path.c_str()); exit(1); }
  struct stat st;
  fstat(fd, &st);
  bytes = st.st_size;
  void* p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  madvise(p, bytes, MADV_WILLNEED);
  close(fd);
  return p;
}

template <typename T>
static void write_all(const std::string& path, const T* data, size_t n, const u32* header = nullptr) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { perror(path.c_str()); exit(1); }
  if (header && fwrite(header, sizeof(u32), 2, f) != 2) { perror("write"); exit(1); }
  const size_t chunk = (size_t)1 << 28;
  for (size_t o = 0; o < n; o += chunk) {
    size_t m = n - o < chunk ? n - o : chunk;
    if (fwrite(data + o, sizeof(T), m, f) != m) { perror("write"); exit(1); }
  }
  fclose(f);
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s IN_PREFIX OUT_PREFIX random|bfs|degree [SEED]\n", argv[0]);
    return 1;
  }
  const std::string in = argv[1], out = argv[2], order = argv[3];
  const u64 seed = argc > 4 ? std::stoull(argv[4]) : 12345;

  double t = now();
  size_t bytes;
  const u32* xf = (const u32*)map_file(in + "_xadj.bin", bytes);
  const u32 n = xf[0];
  const u64 m = xf[1];
  const u32* xadj = xf + 2;
  if (bytes != (size_t)(n + 3) * 4 || xadj[n] != m) { fprintf(stderr, "bad xadj file\n"); return 1; }
  const u32* adj = (const u32*)map_file(in + "_edge.bin", bytes);
  const int* label = (const int*)map_file(in + "_label.bin", bytes);
  const float* weight = (const float*)map_file(in + "_weight.bin", bytes);
  printf("%u vertices, %lu adjacency entries\n", n, (unsigned long)m);

  // inv[new] = old
  std::vector<u32> inv(n);
  if (order == "random") {
    std::iota(inv.begin(), inv.end(), 0u);
    std::shuffle(inv.begin(), inv.end(), std::mt19937_64(seed));
  } else if (order == "degree") {
    std::iota(inv.begin(), inv.end(), 0u);
    __gnu_parallel::stable_sort(inv.begin(), inv.end(), [&](u32 a, u32 b) {
      return xadj[a + 1] - xadj[a] > xadj[b + 1] - xadj[b];
    });
  } else if (order == "bfs") {
    std::vector<char> seen(n, 0);
    u32 root = 0;
    for (u32 v = 1; v < n; v++)
      if (xadj[v + 1] - xadj[v] > xadj[root + 1] - xadj[root]) root = v;
    size_t head = 0, tail = 0;
    u32 next_unseen = 0;
    for (;;) {
      inv[tail++] = root;
      seen[root] = 1;
      while (head < tail) {
        const u32 v = inv[head++];
        for (u64 e = xadj[v]; e < xadj[v + 1]; e++)
          if (!seen[adj[e]]) { seen[adj[e]] = 1; inv[tail++] = adj[e]; }
      }
      while (next_unseen < n && seen[next_unseen]) next_unseen++;
      if (next_unseen == n) break;
      root = next_unseen;
    }
  } else {
    fprintf(stderr, "unknown order %s\n", order.c_str());
    return 1;
  }
  std::vector<u32> perm(n);  // perm[old] = new
#pragma omp parallel for
  for (u32 i = 0; i < n; i++) perm[inv[i]] = i;
  printf("%s order (%.0f s)\n", order.c_str(), now() - t);
  fflush(stdout);

  t = now();
  std::vector<u32> nx((size_t)n + 1, 0);
  for (u32 i = 0; i < n; i++) nx[i + 1] = nx[i] + (xadj[inv[i] + 1] - xadj[inv[i]]);
  u32* nadj = (u32*)malloc(m * 4);
  int* nlab = (int*)malloc(m * 4);
  float* nwgt = (float*)malloc(m * 4);
  if (!nadj || !nlab || !nwgt) { fprintf(stderr, "out of memory\n"); return 1; }
#pragma omp parallel
  {
    std::vector<std::tuple<u32, float, int>> tmp;
#pragma omp for schedule(dynamic, 4096)
    for (u32 i = 0; i < n; i++) {
      const u32 v = inv[i];
      const u64 lo = xadj[v], d = xadj[v + 1] - lo, o = nx[i];
      tmp.resize(d);
      for (u64 k = 0; k < d; k++) tmp[k] = {perm[adj[lo + k]], weight[lo + k], label[lo + k]};
      std::sort(tmp.begin(), tmp.end());
      for (u64 k = 0; k < d; k++) {
        nadj[o + k] = std::get<0>(tmp[k]);
        nwgt[o + k] = std::get<1>(tmp[k]);
        nlab[o + k] = std::get<2>(tmp[k]);
      }
    }
  }
  printf("built CSR (%.0f s)\n", now() - t);
  fflush(stdout);

  t = now();
  const u32 header[2] = {n, (u32)m};
  write_all(out + "_xadj.bin", nx.data(), nx.size(), header);
  write_all(out + "_edge.bin", nadj, m);
  write_all(out + "_label.bin", nlab, m);
  write_all(out + "_weight.bin", nwgt, m);
  printf("wrote %s_{xadj,edge,label,weight}.bin (%.0f s)\n", out.c_str(), now() - t);
  return 0;
}
