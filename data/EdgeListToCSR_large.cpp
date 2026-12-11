// EdgeListToCSR for graphs that do not fit the original converter's memory.
//
// Produces the same CSR layout as EdgeListToCSR.cpp (same vertex relabelling,
// same neighbor order, one random label and weight per undirected edge) but
// keeps only the edge list and the output arrays in memory: about 8 bytes per
// input edge plus 24 bytes per undirected edge, instead of a std::set node for
// every direction of every edge. Reads the ASCII edge list from a file or from
// stdin ("-"), so a decompressor can be piped in without a temporary file:
//
//   zcat graph.txt.gz | EdgeListToCSR_large - OUTPUT NUM_LABELS [SEED]
//
// Build: g++ -O3 -std=c++17 -fopenmp -o EdgeListToCSR_large EdgeListToCSR_large.cpp
// Writes OUTPUT_xadj.bin, _edge.bin, _label.bin and _weight.bin (no .edgelist).
// Labels and weights are drawn like the original (uniform int in [0, labels),
// uniform real in [1, 5)); the original seeds from std::random_device, this
// one from SEED (default 12345) so that a conversion can be repeated.
#include <parallel/algorithm>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using u64 = uint64_t;
using u32 = uint32_t;

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Parses "a b" pairs, one per line; lines starting with '#' are comments.
// As in the original: the pair is ordered (smaller id first) and self loops
// are dropped.
static std::vector<u64> read_edges(FILE* f, int& max_id) {
  std::vector<u64> edges;
  const size_t cap = 64u << 20;
  std::vector<char> buf(cap + 1);
  size_t have = 0;
  long long vals[2];
  for (;;) {
    size_t got = fread(buf.data() + have, 1, cap - have, f);
    size_t end = have + got;
    if (end == 0) break;
    // Only complete lines are parsed; the tail moves to the front.
    size_t stop = end;
    if (got != 0) {
      while (stop > 0 && buf[stop - 1] != '\n') stop--;
      if (stop == 0) { fprintf(stderr, "line longer than the read buffer\n"); exit(1); }
    }
    size_t p = 0;
    while (p < stop) {
      size_t q = p;
      while (q < stop && buf[q] != '\n') q++;
      if (buf[p] != '#') {
        int n = 0;
        size_t k = p;
        while (k < q && n < 2) {
          while (k < q && (buf[k] < '0' || buf[k] > '9')) k++;
          if (k == q) break;
          long long v = 0;
          while (k < q && buf[k] >= '0' && buf[k] <= '9') v = v * 10 + (buf[k++] - '0');
          vals[n++] = v;
        }
        if (n == 2 && vals[0] != vals[1]) {
          long long a = vals[0] < vals[1] ? vals[0] : vals[1];
          long long b = vals[0] < vals[1] ? vals[1] : vals[0];
          if (b >= INT32_MAX) { fprintf(stderr, "vertex id %lld too large\n", b); exit(1); }
          if (b > max_id) max_id = (int)b;
          edges.push_back(((u64)a << 32) | (u64)b);
        }
      }
      p = q + 1;
    }
    have = end - stop;
    if (have) memmove(buf.data(), buf.data() + stop, have);
    if (got == 0) break;
  }
  return edges;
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

int main(int argc, char* argv[]) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s INPUT|- OUTPUT NUM_LABELS [SEED]\n", argv[0]);
    return 1;
  }
  const std::string in = argv[1], out = argv[2];
  const int num_labels = std::stoi(argv[3]);
  const u64 seed = argc > 4 ? std::stoull(argv[4]) : 12345;
  FILE* f = in == "-" ? stdin : fopen(in.c_str(), "rb");
  if (!f) { perror(in.c_str()); return 1; }

  double t = now();
  int max_id = -1;
  std::vector<u64> edges = read_edges(f, max_id);
  printf("read %zu edges, max vertex id %d (%.0f s)\n", edges.size(), max_id, now() - t);
  fflush(stdout);

  // Relabelling follows first appearance in (src, dst) order, so sort first.
  t = now();
  __gnu_parallel::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  edges.shrink_to_fit();
  const size_t m = edges.size();
  printf("%zu distinct undirected edges (%.0f s)\n", m, now() - t);
  fflush(stdout);
  if (2 * m > UINT32_MAX) { fprintf(stderr, "more than 2^32 - 1 adjacency entries\n"); return 1; }

  t = now();
  std::vector<int> id((size_t)max_id + 1, -1);
  int n = 0;
  for (size_t e = 0; e < m; e++) {
    int& a = id[edges[e] >> 32];
    if (a < 0) a = n++;
    int& b = id[(u32)edges[e]];
    if (b < 0) b = n++;
  }
  std::vector<u32> xadj((size_t)n + 1, 0);
  for (size_t e = 0; e < m; e++) {
    xadj[id[edges[e] >> 32] + 1]++;
    xadj[id[(u32)edges[e]] + 1]++;
  }
  for (int v = 0; v < n; v++) xadj[v + 1] += xadj[v];
  const size_t entries = xadj[n];
  printf("%d vertices, %zu adjacency entries (%.0f s)\n", n, entries, now() - t);
  fflush(stdout);

  // Neighbors are appended in edge order, as the original does.
  t = now();
  u32* adj = (u32*)malloc(entries * sizeof(u32));
  int* label = (int*)malloc(entries * sizeof(int));
  float* weight = (float*)malloc(entries * sizeof(float));
  if (!adj || !label || !weight) { fprintf(stderr, "out of memory\n"); return 1; }
  std::vector<u32> at(xadj.begin(), xadj.end() - 1);
  std::mt19937 gen(seed);
  std::uniform_int_distribution<> pick_label(0, num_labels - 1);
  std::uniform_real_distribution<> pick_weight(1.0, 5.0);
  for (size_t e = 0; e < m; e++) {
    const u32 a = (u32)id[edges[e] >> 32], b = (u32)id[(u32)edges[e]];
    const int l = pick_label(gen);
    const float w = (float)pick_weight(gen);
    const u32 pa = at[a]++, pb = at[b]++;
    adj[pa] = b; label[pa] = l; weight[pa] = w;
    adj[pb] = a; label[pb] = l; weight[pb] = w;
  }
  printf("built CSR (%.0f s)\n", now() - t);
  fflush(stdout);

  t = now();
  const u32 header[2] = {(u32)n, (u32)entries};
  write_all(out + "_xadj.bin", xadj.data(), xadj.size(), header);
  write_all(out + "_edge.bin", adj, entries);
  write_all(out + "_label.bin", label, entries);
  write_all(out + "_weight.bin", weight, entries);
  printf("wrote %s_{xadj,edge,label,weight}.bin (%.0f s)\n", out.c_str(), now() - t);
  return 0;
}
