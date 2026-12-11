// Fixtures for test_device_fns.py: shapes the device-function generator must
// handle (guard placement, constant hoisting) or refuse (unsafe bounds).

// Graph lookup guarded by a cheap test: one guard, bounds {1/q, 1}.
class TestLazyGuard : public WalkerMeta {
 public:
  float q;
  TestLazyGuard() {}
  LLVM_CTOR TestLazyGuard(gpu_graph* _graph, int _max_depth, float _q)
      : WalkerMeta(_graph, _max_depth) { this->q = _q; }
  __device__ weight_t get_weight(Task* task, int i) {
    if (task->prev_vertex == -1) return 1.0;
    vtx_t next = graph->adjncy[task->neighbor_offset + i];
    if (graph->check_connect(task->prev_vertex, next)) return 1.0;
    return 1.0 / q;
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};

// The value returned after the lookup is only computed after it, so no bound
// is available where a guard would have to sit: no guard may be emitted.
class TestLazyLateLocal : public WalkerMeta {
 public:
  float q;
  TestLazyLateLocal() {}
  LLVM_CTOR TestLazyLateLocal(gpu_graph* _graph, int _max_depth, float _q)
      : WalkerMeta(_graph, _max_depth) { this->q = _q; }
  __device__ weight_t get_weight(Task* task, int i) {
    vtx_t next = graph->adjncy[task->neighbor_offset + i];
    if (task->prev_vertex != -1 && graph->check_connect(task->prev_vertex, next)) {
      weight_t boost = 2.0 / q;
      return boost;
    }
    return 1.0;
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};

// Label index, guard form: zero unless the edge label equals a value that is
// the same for every neighbor of the step. The label goes through a local.
class TestLabelGuard : public WalkerMeta {
 public:
  TestLabelGuard() {}
  LLVM_CTOR TestLabelGuard(gpu_graph* _graph, int _max_depth)
      : WalkerMeta(_graph, _max_depth) {}
  __device__ weight_t get_weight(Task* task, int i) {
    int lbl = graph->edge_label[task->neighbor_offset + i];
    int want = task->length % 3;
    if (lbl != want) return 0.0;
    return graph->adjwgt[task->neighbor_offset + i];
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};

// The wanted label differs per neighbor, so no group serves a whole step.
class TestLabelPerEdgeKey : public WalkerMeta {
 public:
  TestLabelPerEdgeKey() {}
  LLVM_CTOR TestLabelPerEdgeKey(gpu_graph* _graph, int _max_depth)
      : WalkerMeta(_graph, _max_depth) {}
  __device__ weight_t get_weight(Task* task, int i) {
    return graph->edge_label[task->neighbor_offset + i] == (i % 2) ? 1.0 : 0.0;
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};

// A non-zero weight that is not behind the label test: edges with other
// labels can be chosen, so restricting the step to one group would be wrong.
class TestLabelUngatedReturn : public WalkerMeta {
 public:
  TestLabelUngatedReturn() {}
  LLVM_CTOR TestLabelUngatedReturn(gpu_graph* _graph, int _max_depth)
      : WalkerMeta(_graph, _max_depth) {}
  __device__ weight_t get_weight(Task* task, int i) {
    if (task->length == 1) return 1.0;
    return graph->edge_label[task->neighbor_offset + i] == 0 ? 1.0 : 0.0;
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};

// Alias proposal refused: the per-edge factor is added, not multiplied, so
// the weight is not "factor times something".
class TestScaleSum : public WalkerMeta {
 public:
  TestScaleSum() {}
  LLVM_CTOR TestScaleSum(gpu_graph* _graph, int _max_depth)
      : WalkerMeta(_graph, _max_depth) {}
  __device__ weight_t get_weight(Task* task, int i) {
    return graph->adjwgt[task->neighbor_offset + i] + 1.0;
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};

// Alias proposal refused: the factor also decides which branch is taken.
class TestScaleInCondition : public WalkerMeta {
 public:
  TestScaleInCondition() {}
  LLVM_CTOR TestScaleInCondition(gpu_graph* _graph, int _max_depth)
      : WalkerMeta(_graph, _max_depth) {}
  __device__ weight_t get_weight(Task* task, int i) {
    weight_t w = graph->adjwgt[task->neighbor_offset + i];
    if (w > 2.0) return w * 2.0;
    return w;
  }
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid);
  __device__ void fill_dummy(Task* task, Task* dummy_task, int lid, int target_tid, unsigned mask);
  __device__ weight_t get_max_weight(Task* task, int i);
  __device__ weight_t get_sum_weight(Task* task, int i);
  __device__ bool scan_thread(Task* task) { return true; }
};
