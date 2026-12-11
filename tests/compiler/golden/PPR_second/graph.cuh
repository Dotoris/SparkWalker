#pragma once
#include <gflags/gflags.h>
#include <algorithm>
#include <iostream>
#include <vector>
#include "util.cuh"
#include "graph_base.cuh"
#include "graph_config.cuh"

// Auto-generated unified struct extensions
DECLARE_bool(Deepwalk);
DECLARE_bool(Metapath);
DECLARE_bool(Metapath_weighted);
DECLARE_bool(Node2vec);
DECLARE_bool(Node2vec_weighted);
DECLARE_bool(PPR);
DECLARE_bool(PPR_second);

// Extension for struct graph
class graph : public graph_base {
 public:
  int* edge_label = nullptr;

 public:
  ~graph() {
    if (edge_label) delete[] edge_label;
  }

  graph() : graph_base() {}

  explicit graph(const char* xadj_file, const char* adjncy_file,
                 const char* weight_file, const char* config_file = nullptr)
      : graph_base(xadj_file, adjncy_file, weight_file) {

    // Load runtime config for additional fields
    GraphConfig config;
    if (config_file != nullptr) {
      config.load(config_file);
    }
    // edge_label for Metapath, Metapath_weighted
    if (FLAGS_Metapath || FLAGS_Metapath_weighted) {
      // Load from file
      std::string field_path = config.get_path("edge_label");
      if (field_path.empty()) {
        std::cerr << "Error: edge_label path not configured for Metapath/Metapath_weighted" << std::endl;
        std::cerr << "Please add 'edge_label = /path/to/file' to your graph config" << std::endl;
        exit(1);
      }

      FILE* file = fopen(field_path.c_str(), "rb");
      if (file != NULL) {
        size_t array_size = edge_count;
        int* tmp_edge_label = NULL;
        if (posix_memalign(reinterpret_cast<void**>(&tmp_edge_label), getpagesize(),
                           sizeof(int) * array_size))
          perror("posix_memalign");

        size_t ret = fread(tmp_edge_label, sizeof(int), array_size, file);
        assert(ret == array_size);
        fclose(file);

        edge_label = reinterpret_cast<int*>(tmp_edge_label);
        std::cout << "Loaded edge_label from " << field_path << std::endl;
      } else {
        std::cerr << "Error: Cannot open edge_label file: " << field_path << std::endl;
        exit(1);
      }
    }
  }

  // Label index. Groups every neighbor list by `label` (a per-edge array of
  // small non-negative integers; ids stay ascending inside a group), applies
  // the same reordering to every per-edge array, and records where each
  // group starts in label_off. Must run before the gpu_graph is built.
  // Returns false, leaving the graph untouched, if the labels do not fit.
  template <typename L>
  bool build_label_index(const L* label, int max_labels = 15) {
    if (label_off) return true;
    if (!label) return false;
    long long mx = 0, bad = 0;
#pragma omp parallel for reduction(max : mx) reduction(+ : bad)
    for (long long e = 0; e < (long long)edge_count; e++) {
      if (label[e] < 0) bad++;
      else if ((long long)label[e] > mx) mx = (long long)label[e];
    }
    if (bad || mx >= max_labels) return false;
    const int num = (int)mx + 1;
    int stride = 1;
    while (stride < num + 1) stride *= 2;  // power of two: a row never straddles two cache lines
    edge_t* off = new edge_t[(size_t)vert_count * stride];
    edge_t* dest = new edge_t[edge_count];
#pragma omp parallel for schedule(dynamic, 4096)
    for (long long v = 0; v < (long long)vert_count; v++) {
      edge_t* o = off + (size_t)v * stride;
      edge_t cnt[64] = {0};
      for (edge_t e = xadj[v]; e < xadj[v + 1]; e++) cnt[(int)label[e]]++;
      edge_t at = xadj[v];
      for (int l = 0; l < stride; l++) {
        o[l] = at;
        if (l < num) at += cnt[l];
      }
      edge_t pos[64];
      for (int l = 0; l < num; l++) pos[l] = o[l];
      for (edge_t e = xadj[v]; e < xadj[v + 1]; e++) dest[e] = pos[(int)label[e]]++;
    }
    regroup_edges(adjncy, dest);
    regroup_edges(weight, dest);
    regroup_edges(edge_label, dest);
    delete[] dest;
    label_off = off;
    label_num = num;
    label_stride = stride;
    return true;
  }

  // Alias tables over the per-edge weight `w`: one per neighbor list, or one
  // per label group if build_label_index() ran first (so call that first).
  // A range whose weights sum to 0 gets a uniform table.
  template <typename W>
  bool build_alias(const W* w) {
    if (alias_tab) return true;
    if (!w) return false;
    AliasEntry* tab = new AliasEntry[edge_count];
#pragma omp parallel
    {
      std::vector<double> p;
      std::vector<unsigned int> small, large;
      auto build = [&](edge_t b, edge_t e) {
        const unsigned int n = e - b;
        if (n == 0) return;
        double sum = 0;
        for (edge_t k = b; k < e; k++) sum += w[k] > 0 ? (double)w[k] : 0.0;
        p.resize(n);
        small.clear();
        large.clear();
        for (unsigned int j = 0; j < n; j++) {
          p[j] = sum > 0 ? (w[b + j] > 0 ? (double)w[b + j] : 0.0) * n / sum : 1.0;
          tab[b + j].prob = 1.0f;
          tab[b + j].alias = j;
          (p[j] < 1.0 ? small : large).push_back(j);
        }
        while (!small.empty() && !large.empty()) {
          unsigned int s = small.back(), l = large.back();
          small.pop_back();
          tab[b + s].prob = (float)p[s];
          tab[b + s].alias = l;
          p[l] -= 1.0 - p[s];
          if (p[l] < 1.0) { large.pop_back(); small.push_back(l); }
        }
      };
#pragma omp for schedule(dynamic, 4096)
      for (long long v = 0; v < (long long)vert_count; v++) {
        if (label_off) {
          const edge_t* o = label_off + (size_t)v * label_stride;
          for (int l = 0; l < label_num; l++) build(o[l], o[l + 1]);
        } else {
          build(xadj[v], xadj[v + 1]);
        }
      }
    }
    alias_tab = tab;
    return true;
  }

 private:
  template <typename T>
  void regroup_edges(T* arr, const edge_t* dest) {
    if (!arr) return;
    T* tmp = new T[edge_count];
#pragma omp parallel for
    for (long long e = 0; e < (long long)edge_count; e++) tmp[dest[e]] = arr[e];
#pragma omp parallel for
    for (long long e = 0; e < (long long)edge_count; e++) arr[e] = tmp[e];
    delete[] tmp;
  }
};