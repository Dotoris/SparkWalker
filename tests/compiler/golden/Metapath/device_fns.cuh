// Auto-generated host+device sampling functions

#include "app.cuh"
#include "generated/gpu_graph.cuh"

template <typename T>
struct DeviceFnTraits {
    static constexpr bool HAS_DEVICE_FNS = false;
    static constexpr bool HAS_BOUND_FNS = false;
    static constexpr int LAZY_GUARDS = 0;
    static constexpr bool USES_CHECK_CONNECT = false;
    static constexpr bool USES_ADJWGT = false;
    static constexpr bool USES_EDGE_LABEL = false;
    static constexpr bool USES_ADJNCY = false;
    static constexpr bool HAS_RESOLVE = false;
    static constexpr bool HAS_ALIAS = false;
    static constexpr bool HAS_LABEL_INDEX = false;
    static constexpr bool LABEL_INNER_NONZERO = false;
};

__host__ __device__ __forceinline__ weight_t weight_of(Deepwalk* walker, Task * task, int i) { const bool __als = walker->graph->alias_tab != nullptr;
    return (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
  }

struct Deepwalk_consts {
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ Deepwalk_consts walker_consts(Deepwalk* walker) {
    Deepwalk_consts __k;
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct Deepwalk_step {
};
__host__ __device__ __forceinline__ Deepwalk_step step_consts(Deepwalk* walker, const Deepwalk_consts& __k, Task * task) {
    Deepwalk_step __s;
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(Deepwalk* walker, const Deepwalk_consts& __k, const Deepwalk_step& __s, Task * task, int i, weight_t __y) { const bool __als = __k.als;
    return (__y <= (weight_t)(((__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]))));
  }

__host__ __device__ __forceinline__ int lazy_decide(Deepwalk* walker, const Deepwalk_consts& __k, const Deepwalk_step& __s, Task * task, int i, weight_t __y) { const bool __als = __k.als;
    return ((__y <= (weight_t)(((__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i])))) ? 1 : 0);
  }

// Deepwalk: no label index (weight is not gated by a per-step edge label)

// Static factor of the weight (what the alias tables are built over).
__host__ __device__ __forceinline__ weight_t scale_of(Deepwalk* walker, Task * task, int i) {
    return walker->graph->adjwgt[task->neighbor_offset + i];
}

// Host: builds the alias tables this walker proposes from.
inline bool build_alias_for(Deepwalk*, graph* g) {
    return g->build_alias(g->weight);
}

__host__ __device__ __forceinline__ weight_t max_weight_of(Deepwalk* walker, Deepwalk::TaskType* task, int i) {
    weight_t max_val = (walker->graph->alias_tab != nullptr ? (weight_t)1 : walker->graph->adjwgt_MAX[task->current_vertex]);
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(Deepwalk* walker, Deepwalk::TaskType* task, int i) {
    weight_t sum_val = walker->graph->adjwgt_SUM[task->current_vertex];
    return sum_val;
}

template <>
struct DeviceFnTraits<Deepwalk> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 0;
    static constexpr bool USES_CHECK_CONNECT = false;
    static constexpr bool USES_ADJWGT = true;
    static constexpr bool USES_EDGE_LABEL = false;
    static constexpr bool USES_ADJNCY = false;
    static constexpr bool HAS_RESOLVE = false;
    static constexpr bool HAS_ALIAS = true;
    static constexpr bool HAS_LABEL_INDEX = false;
    static constexpr bool LABEL_INNER_NONZERO = false;
};

__host__ __device__ __forceinline__ weight_t weight_of(Metapath* walker, Task * task, int i) { const bool __grp = walker->graph->label_off != nullptr;
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    return (__grp || (walker->graph->edge_label[offset] == expected_label)) ? 1.0 : 0.0;
  }

struct Metapath_consts {
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ Metapath_consts walker_consts(Metapath* walker) {
    Metapath_consts __k;
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct Metapath_step {
};
__host__ __device__ __forceinline__ Metapath_step step_consts(Metapath* walker, const Metapath_consts& __k, Task * task) {
    Metapath_step __s;
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(Metapath* walker, const Metapath_consts& __k, const Metapath_step& __s, Task * task, int i, weight_t __y) { const bool __grp = __k.grp;
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    return (__y <= (weight_t)(((__grp || (walker->graph->edge_label[offset] == expected_label)) ? 1.0 : 0.0)));
  }

__host__ __device__ __forceinline__ int lazy_decide(Metapath* walker, const Metapath_consts& __k, const Metapath_step& __s, Task * task, int i, weight_t __y) { const bool __grp = __k.grp;
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    return ((__y <= (weight_t)(((__grp || (walker->graph->edge_label[offset] == expected_label)) ? 1.0 : 0.0))) ? 1 : 0);
  }

__host__ __device__ __forceinline__ int label_key_of(Metapath* walker, Task * task, int i) {
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    return (expected_label);
  }

__host__ __device__ __forceinline__ void task_narrow(Metapath* walker, Metapath::TaskType* task) {
    gpu_graph* __g = walker->graph;
    const int __key = (int)label_key_of(walker, task, 0);
    if ((unsigned)__key >= (unsigned)__g->label_num) { task->degree = 0; return; }
    const edge_t* __o = __g->label_off + (size_t)task->current_vertex * __g->label_stride + __key;
    task->neighbor_offset = __o[0];
    task->degree = (vtx_t)(__o[1] - __o[0]);
}

__host__ __device__ __forceinline__ void task_begin(Metapath* walker, Metapath::TaskType* task, vtx_t start, int id) {
    if (walker->graph->label_off == nullptr) { *task = Metapath::TaskType(walker->graph, start, id); return; }
    task->walker_id = id;
    task->prev_vertex = -1;
    task->current_vertex = start;
    task->length = 1;
    task->neighbor_offset = 0;  // defined while label_key_of runs
    task_narrow(walker, task);
}

__host__ __device__ __forceinline__ void task_advance(Metapath* walker, Metapath::TaskType* task, vtx_t selected) {
    if (walker->graph->label_off == nullptr) { task->update(walker->graph, selected); return; }
    task->prev_vertex = task->current_vertex;
    task->current_vertex = selected;
    task->length++;
    task_narrow(walker, task);
}

// Host: groups the graph by the label this walker tests.
inline bool build_label_index_for(Metapath*, graph* g) {
    return g->build_label_index(g->edge_label);
}

// Metapath: no alias proposal (no per-edge floating-point factor)

__host__ __device__ __forceinline__ weight_t max_weight_of(Metapath* walker, Metapath::TaskType* task, int i) {
    weight_t max_val = 1.0;
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(Metapath* walker, Metapath::TaskType* task, int i) {
    weight_t sum_val = 1.0;
    sum_val /= 2.0;
    sum_val *= task->degree;
    return sum_val;
}

template <>
struct DeviceFnTraits<Metapath> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 0;
    static constexpr bool USES_CHECK_CONNECT = false;
    static constexpr bool USES_ADJWGT = false;
    static constexpr bool USES_EDGE_LABEL = true;
    static constexpr bool USES_ADJNCY = false;
    static constexpr bool HAS_RESOLVE = false;
    static constexpr bool HAS_ALIAS = false;
    static constexpr bool HAS_LABEL_INDEX = true;
    static constexpr bool LABEL_INNER_NONZERO = true;
};

__host__ __device__ __forceinline__ weight_t weight_of(Metapath_weighted* walker, Task * task, int i) { const bool __grp = walker->graph->label_off != nullptr; const bool __als = walker->graph->alias_tab != nullptr;
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[offset]);
    return (__grp || (walker->graph->edge_label[offset] == expected_label)) ? w : 0.0;
  }

struct Metapath_weighted_consts {
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ Metapath_weighted_consts walker_consts(Metapath_weighted* walker) {
    Metapath_weighted_consts __k;
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct Metapath_weighted_step {
};
__host__ __device__ __forceinline__ Metapath_weighted_step step_consts(Metapath_weighted* walker, const Metapath_weighted_consts& __k, Task * task) {
    Metapath_weighted_step __s;
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(Metapath_weighted* walker, const Metapath_weighted_consts& __k, const Metapath_weighted_step& __s, Task * task, int i, weight_t __y) { const bool __grp = __k.grp; const bool __als = __k.als;
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[offset]);
    return (__y <= (weight_t)(((__grp || (walker->graph->edge_label[offset] == expected_label)) ? w : 0.0)));
  }

__host__ __device__ __forceinline__ int lazy_decide(Metapath_weighted* walker, const Metapath_weighted_consts& __k, const Metapath_weighted_step& __s, Task * task, int i, weight_t __y) { const bool __grp = __k.grp; const bool __als = __k.als;
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[offset]);
    return ((__y <= (weight_t)(((__grp || (walker->graph->edge_label[offset] == expected_label)) ? w : 0.0))) ? 1 : 0);
  }

__host__ __device__ __forceinline__ int label_key_of(Metapath_weighted* walker, Task * task, int i) {
    edge_t offset = task->neighbor_offset + i;
    int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
    weight_t w = walker->graph->adjwgt[offset];
    return (expected_label);
  }

__host__ __device__ __forceinline__ void task_narrow(Metapath_weighted* walker, Metapath_weighted::TaskType* task) {
    gpu_graph* __g = walker->graph;
    const int __key = (int)label_key_of(walker, task, 0);
    if ((unsigned)__key >= (unsigned)__g->label_num) { task->degree = 0; return; }
    const edge_t* __o = __g->label_off + (size_t)task->current_vertex * __g->label_stride + __key;
    task->neighbor_offset = __o[0];
    task->degree = (vtx_t)(__o[1] - __o[0]);
}

__host__ __device__ __forceinline__ void task_begin(Metapath_weighted* walker, Metapath_weighted::TaskType* task, vtx_t start, int id) {
    if (walker->graph->label_off == nullptr) { *task = Metapath_weighted::TaskType(walker->graph, start, id); return; }
    task->walker_id = id;
    task->prev_vertex = -1;
    task->current_vertex = start;
    task->length = 1;
    task->neighbor_offset = 0;  // defined while label_key_of runs
    task_narrow(walker, task);
}

__host__ __device__ __forceinline__ void task_advance(Metapath_weighted* walker, Metapath_weighted::TaskType* task, vtx_t selected) {
    if (walker->graph->label_off == nullptr) { task->update(walker->graph, selected); return; }
    task->prev_vertex = task->current_vertex;
    task->current_vertex = selected;
    task->length++;
    task_narrow(walker, task);
}

// Host: groups the graph by the label this walker tests.
inline bool build_label_index_for(Metapath_weighted*, graph* g) {
    return g->build_label_index(g->edge_label);
}

// Static factor of the weight (what the alias tables are built over).
__host__ __device__ __forceinline__ weight_t scale_of(Metapath_weighted* walker, Task * task, int i) {
    return walker->graph->adjwgt[task->neighbor_offset + i];
}

// Host: builds the alias tables this walker proposes from.
inline bool build_alias_for(Metapath_weighted*, graph* g) {
    return g->build_alias(g->weight);
}

__host__ __device__ __forceinline__ weight_t max_weight_of(Metapath_weighted* walker, Metapath_weighted::TaskType* task, int i) {
    edge_t offset = task->current_vertex;
    weight_t w = (walker->graph->alias_tab != nullptr ? (weight_t)1 : walker->graph->adjwgt_MAX[offset]);
    weight_t max_val = w;
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(Metapath_weighted* walker, Metapath_weighted::TaskType* task, int i) {
    edge_t offset = task->current_vertex;
    weight_t w = walker->graph->adjwgt_SUM[offset];
    weight_t sum_val = w;
    sum_val /= 2.0;
    return sum_val;
}

template <>
struct DeviceFnTraits<Metapath_weighted> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 0;
    static constexpr bool USES_CHECK_CONNECT = false;
    static constexpr bool USES_ADJWGT = true;
    static constexpr bool USES_EDGE_LABEL = true;
    static constexpr bool USES_ADJNCY = false;
    static constexpr bool HAS_RESOLVE = false;
    static constexpr bool HAS_ALIAS = true;
    static constexpr bool HAS_LABEL_INDEX = true;
    static constexpr bool LABEL_INNER_NONZERO = true;
};

__host__ __device__ __forceinline__ weight_t weight_of(Node2vec* walker, Task * task, int i) {
    if (task->prev_vertex == -1) {
      return 1.0;  // First step: uniform
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return 1.0 / walker->p;  // Return to previous
    } else if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return 1.0 / walker->q;  // Move away
    }
    return 1.0;  // Stay in neighborhood
  }

struct Node2vec_consts {
    float c0;
    float c1;
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ Node2vec_consts walker_consts(Node2vec* walker) {
    Node2vec_consts __k;
    __k.c0 = (float)(1.0 / walker->p);
    __k.c1 = (float)(1.0 / walker->q);
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct Node2vec_step {
};
__host__ __device__ __forceinline__ Node2vec_step step_consts(Node2vec* walker, const Node2vec_consts& __k, Task * task) {
    Node2vec_step __s;
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(Node2vec* walker, const Node2vec_consts& __k, const Node2vec_step& __s, Task * task, int i, weight_t __y) {
    if (task->prev_vertex == -1) {
      return (__y <= (weight_t)((1.0)));  // First step: uniform
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return (__y <= (weight_t)((__k.c0)));  // Return to previous
    } else { weight_t __lo = (__k.c1), __hi = __lo; { weight_t __w = (1.0); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return true; if (__y > __hi) return false; if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return (__y <= (weight_t)((__k.c1)));  // Move away
    } }
    return (__y <= (weight_t)((1.0)));  // Stay in neighborhood
  }

__host__ __device__ __forceinline__ int lazy_decide(Node2vec* walker, const Node2vec_consts& __k, const Node2vec_step& __s, Task * task, int i, weight_t __y) {
    if (task->prev_vertex == -1) {
      return ((__y <= (weight_t)((1.0))) ? 1 : 0);  // First step: uniform
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return ((__y <= (weight_t)((__k.c0))) ? 1 : 0);  // Return to previous
    } else { weight_t __lo = (__k.c1), __hi = __lo; { weight_t __w = (1.0); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return 1; if (__y > __hi) return 0; return -1; if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return ((__y <= (weight_t)((__k.c1))) ? 1 : 0);  // Move away
    } }
    return ((__y <= (weight_t)((1.0))) ? 1 : 0);  // Stay in neighborhood
  }

// lazy_accept for a caller that already knows __cc = check_connect(prev_vertex, candidate).
__host__ __device__ __forceinline__ bool lazy_resolve(Node2vec* walker, const Node2vec_consts& __k, const Node2vec_step& __s, Task * task, int i, weight_t __y, bool __cc) {
    if (task->prev_vertex == -1) {
      return (__y <= (weight_t)((1.0)));  // First step: uniform
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return (__y <= (weight_t)((__k.c0)));  // Return to previous
    } else { weight_t __lo = (__k.c1), __hi = __lo; { weight_t __w = (1.0); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return true; if (__y > __hi) return false; if (!__cc) {
      return (__y <= (weight_t)((__k.c1)));  // Move away
    } }
    return (__y <= (weight_t)((1.0)));  // Stay in neighborhood
  }

// Node2vec: no label index (calls a graph method (needs the id-sorted layout))

// Node2vec: no alias proposal (no per-edge floating-point factor)

__host__ __device__ __forceinline__ weight_t max_weight_of(Node2vec* walker, Node2vec::TaskType* task, int i) {
    weight_t max_val = 1.0;
    max_val = max(max_val, 1.0 / walker->p);
    max_val = max(max_val, 1.0 / walker->q);
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(Node2vec* walker, Node2vec::TaskType* task, int i) {
    weight_t sum_val = 1.0;
    sum_val += 1.0 / walker->p;
    sum_val += 1.0 / walker->q;
    sum_val /= 3.0;
    sum_val *= task->degree;
    return sum_val;
}

template <>
struct DeviceFnTraits<Node2vec> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 1;
    static constexpr bool USES_CHECK_CONNECT = true;
    static constexpr bool USES_ADJWGT = false;
    static constexpr bool USES_EDGE_LABEL = false;
    static constexpr bool USES_ADJNCY = true;
    static constexpr bool HAS_RESOLVE = true;
    static constexpr bool HAS_ALIAS = false;
    static constexpr bool HAS_LABEL_INDEX = false;
    static constexpr bool LABEL_INNER_NONZERO = false;
};

__host__ __device__ __forceinline__ weight_t weight_of(Node2vec_weighted* walker, Task * task, int i) { const bool __als = walker->graph->alias_tab != nullptr;
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
    if (task->prev_vertex == -1) {
      return w;  // First step: use edge weight
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return w / walker->p;  // Return to previous
    } else if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return w / walker->q;  // Move away
    }
    return w;  // Stay in neighborhood
  }

struct Node2vec_weighted_consts {
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ Node2vec_weighted_consts walker_consts(Node2vec_weighted* walker) {
    Node2vec_weighted_consts __k;
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct Node2vec_weighted_step {
};
__host__ __device__ __forceinline__ Node2vec_weighted_step step_consts(Node2vec_weighted* walker, const Node2vec_weighted_consts& __k, Task * task) {
    Node2vec_weighted_step __s;
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(Node2vec_weighted* walker, const Node2vec_weighted_consts& __k, const Node2vec_weighted_step& __s, Task * task, int i, weight_t __y) { const bool __als = __k.als;
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
    if (task->prev_vertex == -1) {
      return (__y <= (weight_t)((w)));  // First step: use edge weight
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return (__y <= (weight_t)((w / walker->p)));  // Return to previous
    } else { weight_t __lo = (w / walker->q), __hi = __lo; { weight_t __w = (w); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return true; if (__y > __hi) return false; if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return (__y <= (weight_t)((w / walker->q)));  // Move away
    } }
    return (__y <= (weight_t)((w)));  // Stay in neighborhood
  }

__host__ __device__ __forceinline__ int lazy_decide(Node2vec_weighted* walker, const Node2vec_weighted_consts& __k, const Node2vec_weighted_step& __s, Task * task, int i, weight_t __y) { const bool __als = __k.als;
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
    if (task->prev_vertex == -1) {
      return ((__y <= (weight_t)((w))) ? 1 : 0);  // First step: use edge weight
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return ((__y <= (weight_t)((w / walker->p))) ? 1 : 0);  // Return to previous
    } else { weight_t __lo = (w / walker->q), __hi = __lo; { weight_t __w = (w); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return 1; if (__y > __hi) return 0; return -1; if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return ((__y <= (weight_t)((w / walker->q))) ? 1 : 0);  // Move away
    } }
    return ((__y <= (weight_t)((w))) ? 1 : 0);  // Stay in neighborhood
  }

// lazy_accept for a caller that already knows __cc = check_connect(prev_vertex, candidate).
__host__ __device__ __forceinline__ bool lazy_resolve(Node2vec_weighted* walker, const Node2vec_weighted_consts& __k, const Node2vec_weighted_step& __s, Task * task, int i, weight_t __y, bool __cc) { const bool __als = __k.als;
    weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
    if (task->prev_vertex == -1) {
      return (__y <= (weight_t)((w)));  // First step: use edge weight
    }

    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    if (next == task->prev_vertex) {
      return (__y <= (weight_t)((w / walker->p)));  // Return to previous
    } else { weight_t __lo = (w / walker->q), __hi = __lo; { weight_t __w = (w); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return true; if (__y > __hi) return false; if (!__cc) {
      return (__y <= (weight_t)((w / walker->q)));  // Move away
    } }
    return (__y <= (weight_t)((w)));  // Stay in neighborhood
  }

// Node2vec_weighted: no label index (calls a graph method (needs the id-sorted layout))

// Static factor of the weight (what the alias tables are built over).
__host__ __device__ __forceinline__ weight_t scale_of(Node2vec_weighted* walker, Task * task, int i) {
    return walker->graph->adjwgt[task->neighbor_offset + i];
}

// Host: builds the alias tables this walker proposes from.
inline bool build_alias_for(Node2vec_weighted*, graph* g) {
    return g->build_alias(g->weight);
}

__host__ __device__ __forceinline__ weight_t max_weight_of(Node2vec_weighted* walker, Node2vec_weighted::TaskType* task, int i) {
    weight_t w = (walker->graph->alias_tab != nullptr ? (weight_t)1 : walker->graph->adjwgt_MAX[task->current_vertex]);
    weight_t max_val = w;
    max_val = max(max_val, w / walker->p);
    max_val = max(max_val, w / walker->q);
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(Node2vec_weighted* walker, Node2vec_weighted::TaskType* task, int i) {
    weight_t w = walker->graph->adjwgt_SUM[task->current_vertex];
    weight_t sum_val = w;
    sum_val += w / walker->p;
    sum_val += w / walker->q;
    sum_val /= 3.0;
    return sum_val;
}

template <>
struct DeviceFnTraits<Node2vec_weighted> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 1;
    static constexpr bool USES_CHECK_CONNECT = true;
    static constexpr bool USES_ADJWGT = true;
    static constexpr bool USES_EDGE_LABEL = false;
    static constexpr bool USES_ADJNCY = true;
    static constexpr bool HAS_RESOLVE = true;
    static constexpr bool HAS_ALIAS = true;
    static constexpr bool HAS_LABEL_INDEX = false;
    static constexpr bool LABEL_INNER_NONZERO = false;
};

__host__ __device__ __forceinline__ weight_t weight_of(PPR* walker, Task * task, int i) { const bool __als = walker->graph->alias_tab != nullptr;
    return (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
  }

struct PPR_consts {
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ PPR_consts walker_consts(PPR* walker) {
    PPR_consts __k;
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct PPR_step {
};
__host__ __device__ __forceinline__ PPR_step step_consts(PPR* walker, const PPR_consts& __k, Task * task) {
    PPR_step __s;
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(PPR* walker, const PPR_consts& __k, const PPR_step& __s, Task * task, int i, weight_t __y) { const bool __als = __k.als;
    return (__y <= (weight_t)(((__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]))));
  }

__host__ __device__ __forceinline__ int lazy_decide(PPR* walker, const PPR_consts& __k, const PPR_step& __s, Task * task, int i, weight_t __y) { const bool __als = __k.als;
    return ((__y <= (weight_t)(((__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i])))) ? 1 : 0);
  }

// PPR: no label index (weight is not gated by a per-step edge label)

// Static factor of the weight (what the alias tables are built over).
__host__ __device__ __forceinline__ weight_t scale_of(PPR* walker, Task * task, int i) {
    return walker->graph->adjwgt[task->neighbor_offset + i];
}

// Host: builds the alias tables this walker proposes from.
inline bool build_alias_for(PPR*, graph* g) {
    return g->build_alias(g->weight);
}

__host__ __device__ __forceinline__ weight_t max_weight_of(PPR* walker, PPR::TaskType* task, int i) {
    weight_t max_val = (walker->graph->alias_tab != nullptr ? (weight_t)1 : walker->graph->adjwgt_MAX[task->current_vertex]);
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(PPR* walker, PPR::TaskType* task, int i) {
    weight_t sum_val = walker->graph->adjwgt_SUM[task->current_vertex];
    return sum_val;
}

template <>
struct DeviceFnTraits<PPR> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 0;
    static constexpr bool USES_CHECK_CONNECT = false;
    static constexpr bool USES_ADJWGT = true;
    static constexpr bool USES_EDGE_LABEL = false;
    static constexpr bool USES_ADJNCY = false;
    static constexpr bool HAS_RESOLVE = false;
    static constexpr bool HAS_ALIAS = true;
    static constexpr bool HAS_LABEL_INDEX = false;
    static constexpr bool LABEL_INNER_NONZERO = false;
};

__host__ __device__ __forceinline__ weight_t weight_of(PPR_second* walker, PPRSecondTask * task, int i) {
    if (task->prev_vertex == -1) {
      return (1.0 - walker->alpha);
    }
    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    vtx_t degree = task->degree;
    vtx_t prev_degree = task->prev_degree;
    vtx_t max_degree = max(degree, prev_degree);

    if (next == task->prev_vertex) {
      return (1.0 - walker->alpha) / degree * max_degree;
    } else if (walker->graph->check_connect(task->prev_vertex, next)) {
      return ((1.0 - walker->alpha) / degree + walker->alpha / prev_degree) * max_degree;
    } else {
      return (1.0 - walker->alpha) / degree * max_degree;
    }
  }

struct PPR_second_consts {
    float c0;
    double c1;
    bool grp;
    bool als;
};
__host__ __device__ __forceinline__ PPR_second_consts walker_consts(PPR_second* walker) {
    PPR_second_consts __k;
    __k.c0 = (float)((1.0 - walker->alpha));
    __k.c1 = (double)((1.0 - walker->alpha));
    __k.grp = walker->graph->label_off != nullptr;
    __k.als = walker->graph->alias_tab != nullptr;
    return __k;
}

struct PPR_second_step {
    float s0;
    float s1;
};
__host__ __device__ __forceinline__ PPR_second_step step_consts(PPR_second* walker, const PPR_second_consts& __k, PPRSecondTask * task) {
    PPR_second_step __s;
    __s.s0 = (float)(((__k.c1 / ((int)(task->degree))) * ((int)(max(((int)(task->degree)), ((int)(task->prev_degree)))))));
    __s.s1 = (float)(((((__k.c1 / ((int)(task->degree))) + (walker->alpha / ((int)(task->prev_degree))))) * ((int)(max(((int)(task->degree)), ((int)(task->prev_degree)))))));
    return __s;
}

__host__ __device__ __forceinline__ bool lazy_accept(PPR_second* walker, const PPR_second_consts& __k, const PPR_second_step& __s, PPRSecondTask * task, int i, weight_t __y) {
    if (task->prev_vertex == -1) {
      return (__y <= (weight_t)((__k.c0)));
    }
    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    vtx_t degree = task->degree;
    vtx_t prev_degree = task->prev_degree;
    vtx_t max_degree = max(degree, prev_degree);

    if (next == task->prev_vertex) {
      return (__y <= (weight_t)((__s.s0)));
    } else { weight_t __lo = (__s.s1), __hi = __lo; { weight_t __w = (__s.s0); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return true; if (__y > __hi) return false; if (walker->graph->check_connect(task->prev_vertex, next)) {
      return (__y <= (weight_t)((__s.s1)));
    } else {
      return (__y <= (weight_t)((__s.s0)));
    } }
  }

__host__ __device__ __forceinline__ int lazy_decide(PPR_second* walker, const PPR_second_consts& __k, const PPR_second_step& __s, PPRSecondTask * task, int i, weight_t __y) {
    if (task->prev_vertex == -1) {
      return ((__y <= (weight_t)((__k.c0))) ? 1 : 0);
    }
    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    vtx_t degree = task->degree;
    vtx_t prev_degree = task->prev_degree;
    vtx_t max_degree = max(degree, prev_degree);

    if (next == task->prev_vertex) {
      return ((__y <= (weight_t)((__s.s0))) ? 1 : 0);
    } else { weight_t __lo = (__s.s1), __hi = __lo; { weight_t __w = (__s.s0); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return 1; if (__y > __hi) return 0; return -1; if (walker->graph->check_connect(task->prev_vertex, next)) {
      return ((__y <= (weight_t)((__s.s1))) ? 1 : 0);
    } else {
      return ((__y <= (weight_t)((__s.s0))) ? 1 : 0);
    } }
  }

// lazy_accept for a caller that already knows __cc = check_connect(prev_vertex, candidate).
__host__ __device__ __forceinline__ bool lazy_resolve(PPR_second* walker, const PPR_second_consts& __k, const PPR_second_step& __s, PPRSecondTask * task, int i, weight_t __y, bool __cc) {
    if (task->prev_vertex == -1) {
      return (__y <= (weight_t)((__k.c0)));
    }
    vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
    vtx_t degree = task->degree;
    vtx_t prev_degree = task->prev_degree;
    vtx_t max_degree = max(degree, prev_degree);

    if (next == task->prev_vertex) {
      return (__y <= (weight_t)((__s.s0)));
    } else { weight_t __lo = (__s.s1), __hi = __lo; { weight_t __w = (__s.s0); if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; } if (__y <= __lo) return true; if (__y > __hi) return false; if (__cc) {
      return (__y <= (weight_t)((__s.s1)));
    } else {
      return (__y <= (weight_t)((__s.s0)));
    } }
  }

// PPR_second: no label index (calls a graph method (needs the id-sorted layout))

// PPR_second: no alias proposal (no per-edge floating-point factor)

__host__ __device__ __forceinline__ weight_t max_weight_of(PPR_second* walker, PPR_second::TaskType* task, int i) {
    vtx_t degree = task->degree;
    vtx_t prev_degree = task->prev_degree;
    vtx_t max_degree = max(degree, prev_degree);
    weight_t max_val = (1.0 - walker->alpha);
    max_val = max(max_val, (1.0 - walker->alpha) / degree * max_degree);
    max_val = max(max_val, ((1.0 - walker->alpha) / degree + walker->alpha / prev_degree) * max_degree);
    return max_val;
}

__host__ __device__ __forceinline__ weight_t sum_weight_of(PPR_second* walker, PPR_second::TaskType* task, int i) {
    vtx_t degree = task->degree;
    vtx_t prev_degree = task->prev_degree;
    vtx_t max_degree = max(degree, prev_degree);
    weight_t sum_val = (1.0 - walker->alpha);
    sum_val += (1.0 - walker->alpha) / degree * max_degree;
    sum_val += ((1.0 - walker->alpha) / degree + walker->alpha / prev_degree) * max_degree;
    sum_val /= 3.0;
    sum_val *= task->degree;
    return sum_val;
}

template <>
struct DeviceFnTraits<PPR_second> {
    static constexpr bool HAS_DEVICE_FNS = true;
    static constexpr bool HAS_BOUND_FNS = true;
    static constexpr int LAZY_GUARDS = 1;
    static constexpr bool USES_CHECK_CONNECT = true;
    static constexpr bool USES_ADJWGT = false;
    static constexpr bool USES_EDGE_LABEL = false;
    static constexpr bool USES_ADJNCY = true;
    static constexpr bool HAS_RESOLVE = true;
    static constexpr bool HAS_ALIAS = false;
    static constexpr bool HAS_LABEL_INDEX = false;
    static constexpr bool LABEL_INNER_NONZERO = false;
};

