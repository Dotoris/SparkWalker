# FlexiWalker 위에 추가한 최적화: ablation의 각 단계가 하는 일

이 문서는 ablation 그림(`experiments/hybrid/figures/ablation.png`)에서 측정한
최적화를 단계별로 설명한다. 각 단계마다 어떤 문제를 없애는지, 어떻게
동작하는지, 관련 코드는 무엇인지, 왜 결과가 여전히 정확한 샘플인지, 비용은
얼마인지, 그리고 어떤 walker에 적용되고 그 이유는 무엇인지를 다룬다.

생성되는 함수들의 레퍼런스는 `docs/WALKER_API.md`에 있다("Lazy accept and
run-constants", "Per-step constants and `lazy_resolve`", "Label index",
"Alias proposal" 절). 이 문서는 그 내용들을 하나의 흐름으로 이어 주는
설명이다. 영어 원문은 `docs/HYBRID_OPTIMIZATIONS.md`이다.

용어는 코드와 대응되도록 영어 이름을 그대로 쓰고, 처음 나올 때 한국어 뜻을
함께 적는다.

## 목차

1. [배경: FlexiWalker는 한 스텝을 어떻게 진행하는가](#1-배경-flexiwalker는-한-스텝을-어떻게-진행하는가)
2. [ablation 한눈에 보기](#2-ablation-한눈에-보기)
3. [1단계: lazy accept, 실행 상수, 스텝 상수](#3-1단계-lazy-accept-실행-상수-스텝-상수)
4. [2단계: label index](#4-2단계-label-index)
5. [3단계: alias proposal](#5-3단계-alias-proposal)
6. [4단계: GPU와 함께 CPU 실행](#6-4단계-gpu와-함께-cpu-실행)
7. [5단계: CPU 해시 테이블과 fat edge](#7-5단계-cpu-해시-테이블과-fat-edge)
8. [왜 어떤 단계는 특정 walker에만 적용되는가](#8-왜-어떤-단계는-특정-walker에만-적용되는가)
9. [수치에 포함된 것과 포함되지 않은 것](#9-수치에-포함된-것과-포함되지-않은-것)

---

## 1. 배경: FlexiWalker는 한 스텝을 어떻게 진행하는가

`include/app.cuh`의 walker 클래스는 현재 정점의 `i`번째 이웃으로 이동할
*정규화되지 않은* 확률(가중치)을 정의한다.

```cpp
// Node2vec (include/app.cuh)
__device__ weight_t get_weight(Task* task, int i) {
  if (task->prev_vertex == -1) return 1.0;          // 첫 스텝: 균등
  vtx_t next = graph->adjncy[task->neighbor_offset + i];
  if (next == task->prev_vertex) {
    return 1.0 / p;                                 // 되돌아감
  } else if (!graph->check_connect(task->prev_vertex, next)) {
    return 1.0 / q;                                 // 멀어짐
  }
  return 1.0;                                       // 이웃 안에 머무름
}
```

`task`는 walk의 상태를 담는다: `current_vertex`, `prev_vertex`, `length`,
그리고 현재 정점이 CSR 배열에서 차지하는 구간(`neighbor_offset`, `degree`).

가중치가 walk의 상태(여기서는 `prev_vertex`)에 따라 달라지므로 간선마다
미리 계산해 둘 수 없다. FlexiWalker는 두 가지 커널 중 하나로 샘플링하며,
실행 중에 정점마다 어느 쪽을 쓸지 고른다.

- **Rejection sampling(기각 샘플링, eRJS).** 이웃 `i`를 균등하게 뽑고,
  `y`를 `[0, max_weight)`에서 균등하게 뽑아 `y <= get_weight(i)`이면
  수락하고 아니면 다시 시도한다. 한 번의 시도(trial)는 싸지만, 기대 시도
  횟수는 `max_weight * degree / 가중치_합`이다.
- **Reservoir sampling(저수지 샘플링, eRVS).** 모든 이웃의 가중치를 한
  번씩 읽으면서 그중 하나를 올바른 확률로 남긴다. 항상 한 번의 순회로
  끝나지만, 그 순회가 가중치 계산을 `degree`번 요구한다.

`get_max_weight()`와 `get_sum_weight()`는 컴파일 타임 파이프라인이 생성한다.
rejection에 필요한 상한과, 두 커널 중 하나를 고를 때 쓰는 추정치를 준다.

이 baseline에 대한 두 가지 사실이 이후의 모든 최적화의 출발점이다.

1. rejection sampling에서는 **매 시도마다 가중치 전체를 계산한다.** 여기에는
   다른 정점의 이웃 리스트를 이진 탐색하는 `check_connect()`도 포함된다. 이
   탐색이 가장 비싸다. 후보 간선과 멀리 떨어진 메모리를 건드리기 때문이다.
2. 기각된 시도는 버려지는 일이다. 가중치가 자주 0이거나 편차가 큰 walker는
   대부분의 시도를 기각한다.

ablation의 각 단계는 이 낭비의 원인을 하나씩 제거한다.

---

## 2. ablation 한눈에 보기

여섯 개 데이터셋(com-youtube, cit-Patents, soc-LiveJournal1, com-orkut,
eu-2015-host, arabic-2005)에서 원래 FlexiWalker GPU 커널 대비 속도 향상의
기하평균이다. 각 열은 왼쪽 열에 한 단계를 더한 것이다. "n/a"는 그 단계가
해당 walker에 적용되지 않는다는 뜻이다(이유는 8절).

| Walker | FlexiWalker | 1: lazy accept, 상수 | 2: label index | 3: alias | 4: + CPU | 5: CPU 해시 테이블, fat edge |
|---|---|---|---|---|---|---|
| Node2vec | 1.00x | 1.31x | n/a | n/a | 1.65x | 1.76x |
| Node2vec_weighted | 1.00x | 1.22x | n/a | 1.84x | 2.13x | 2.20x |
| Metapath | 1.00x | 0.96x | 1.61x | n/a | 1.53x | n/a |
| Metapath_weighted | 1.00x | 1.00x | 2.74x | 3.54x | 3.01x | n/a |
| PPR_second | 1.00x | 2.31x | n/a | n/a | 2.57x | 2.49x |

1~3단계는 **컴파일러 최적화**다. 파이프라인이 `get_weight()`를 분석해
코드(`include/generated/device_fns.cuh`)를 생성하고, GPU 커널과 CPU 커널이
모두 그 코드를 쓴다. 4~5단계는 CPU와 GPU가 하나의 메모리를 공유하는
머신에서 **CPU를 두 번째 디바이스로 쓰는 것**에 관한 단계다.

각 단계를 켜는 방법:

| 단계 | 구현 위치 | 활성화 방법 |
|---|---|---|
| 1 | 생성 코드, `include/sampler.cuh` | 항상 켜짐. `-DFLEXI_NO_LAZY_ACCEPT`로 끔 |
| 2 | 생성 코드, graph 클래스, `include/walker.cuh` | `flowwalker --label_index` |
| 3 | 생성 코드, graph 클래스, `include/sampler.cuh` | `flowwalker --alias` |
| 4 | `experiments/hybrid/hybrid_walk.cu` | `hybrid_walk --modes hybrid` (또는 `auto`) |
| 5 | `experiments/hybrid/hybrid_walk.cu`, `include/gpu_graph_base.cuh` | `hybrid_walk --conn=cpu --fat` |

---

## 3. 1단계: lazy accept, 실행 상수, 스텝 상수

rejection 검사를 다시 쓰는 서로 관련된 세 가지 변환이다. 자료구조는 바꾸지
않고, 한 번의 시도를 더 싸게 만들 뿐이다.

### 3.1 Lazy accept (지연 수락)

**문제.** rejection 검사는 `y <= get_weight(i)`이다. Node2vec에서 가중치는
`1/p`, `1/q`, `1` 중 하나이고, 어느 것인지 알려면 `check_connect()`가
필요하다. 그런데 검사 자체는 그걸 몰라도 되는 경우가 많다.

- `y`가 그 이웃이 가질 수 있는 *가장 작은* 가중치 이하이면, 조회 결과와
  상관없이 수락된다.
- `y`가 *가장 큰* 가중치보다 크면, 조회 결과와 상관없이 기각된다.

`y`가 그 둘 사이에 떨어질 때만 조회 결과가 의미를 가진다.

**컴파일러가 하는 일.** 조건식에서 graph 메서드를 호출하는 `if`마다, 그
지점에서 아직 도달 가능한 `return` 값들을 모아 최솟값과 최댓값을 구하고, 그
`if` 앞에 두 개의 조기 종료를 삽입한다. 아래는 Node2vec에 대해 생성된
함수다(읽기 쉽게 줄을 나눔. `__k.c0`, `__k.c1`은 `1/p`, `1/q`이며 3.2절
참고).

```cpp
// include/generated/device_fns.cuh
bool lazy_accept(Node2vec* walker, const Node2vec_consts& __k,
                 const Node2vec_step& __s, Task* task, int i, weight_t __y) {
  if (task->prev_vertex == -1) return (__y <= 1.0);

  vtx_t next = walker->graph->adjncy[task->neighbor_offset + i];
  if (next == task->prev_vertex) {
    return (__y <= __k.c0);
  } else {
    // --- 삽입된 guard: 여기서 도달 가능한 값들의 하한/상한 ---
    weight_t __lo = __k.c1, __hi = __lo;
    { weight_t __w = 1.0; if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; }
    if (__y <= __lo) return true;    // 어느 쪽이든 수락
    if (__y >  __hi) return false;   // 어느 쪽이든 기각
    // --- 이제서야 조회 ---
    if (!walker->graph->check_connect(task->prev_vertex, next)) {
      return (__y <= __k.c1);
    }
  }
  return (__y <= 1.0);
}
```

원본의 모든 `return E;`가 `return (__y <= E);`로 바뀌었으므로, 이 함수는
검사의 답을 직접 돌려준다.

**왜 정확한가.** 이 함수는 모든 입력에 대해 `y <= get_weight(i)`와 같은
불리언을 반환한다. guard는 조회의 두 가지 결과가 같은 답을 내는 경우만
건너뛴다.

**호출 경로.** `include/sampler.cuh`는 rejection 커널이 `rjs_accept()`를
거치도록 한다.

```cpp
template <typename walker_t, typename consts_t, typename step_t, typename TaskType>
bool rjs_accept(walker_t* walker, const consts_t& consts, const step_t& step,
                TaskType* task, int i, weight_t y) {
#ifdef FLEXI_NO_LAZY_ACCEPT
  return !(y > walker->get_weight(task, i));          // 원래 동작
#else
  return lazy_accept(walker, consts, step, task, i, y);
#endif
}
```

생성된 `lazy_accept(Node2vec*, ...)`는 일반 함수이므로, 오버로드 해석에서
`sampler.cuh`의 템플릿 fallback(단순히 `get_weight()`를 호출)보다 우선한다.
생성기가 다시 쓰지 못하는 walker는 자동으로 fallback을 쓰게 된다.

**guard가 놓이는 조건.** 그 지점에서 상한/하한을 알 수 있을 때만 놓인다.
조회가 `if`의 조건식 안에 있어야 하고, 도달 가능한 모든 반환값이 호출이나
대입을 포함하지 않으며, 이미 최종 값을 가진 지역 변수만 써야 한다. 조회를
둘러싼 반복문, `switch`, `goto`가 있으면 guard를 넣지 않는다.
`DeviceFnTraits<W>::LAZY_GUARDS`가 삽입된 개수를 알려 준다.

두 번째 변형인 `lazy_decide()`도 있다. 상한/하한으로 검사가 결정되면 1 / 0을,
조회가 시작될 지점에서는 -1을 반환한다. CPU 커널은 이것으로 언제
prefetch해야 하는지 안다(6절).

### 3.2 실행 상수 끌어올리기 (hoisted run-constants)

**문제.** `1.0 / p`는 실행 중 `p`가 변하지 않는데도 매 시도마다 수행되는
배정밀도 나눗셈이다. lazy accept는 이를 더 악화시켰다. guard가 도달 가능한
*모든* 반환값을 미리 계산하므로, 끌어올리지 않으면 조회 전에 매번 두
나눗셈을 모두 수행한다. GPU에서는 이 때문에 이득이 거의 사라졌다
(soc-LiveJournal1 Node2vec에서 726 대신 546 M steps/s).

**컴파일러가 하는 일.** 리터럴과 walker 자신의 산술 멤버만으로 이루어진
가장 큰 부분식을 찾아 구조체로 옮기고, 원래 자리는 필드 읽기로 바꾼다.

```cpp
struct Node2vec_consts { float c0; float c1; bool grp; bool als; };

Node2vec_consts walker_consts(Node2vec* walker) {
  Node2vec_consts __k;
  __k.c0 = (float)(1.0 / walker->p);
  __k.c1 = (float)(1.0 / walker->q);
  __k.grp = walker->graph->label_off != nullptr;   // 2단계에서 사용
  __k.als = walker->graph->alias_tab != nullptr;   // 3단계에서 사용
  return __k;
}
```

커널은 시작할 때 `walker_consts(walker)`를 한 번 호출하고 그 결과를
sampler에 넘긴다.

### 3.3 스텝 상수 (per-step constants)

**문제.** 2차 PageRank(PPR_second)의 가중치에는 정점 차수로 나누는 연산이
들어 있다.

```cpp
// PPR_second (include/app.cuh)
vtx_t degree = task->degree;
vtx_t prev_degree = task->prev_degree;
vtx_t max_degree = max(degree, prev_degree);
if (next == task->prev_vertex) {
  return (1.0 - alpha) / degree * max_degree;
} else if (graph->check_connect(task->prev_vertex, next)) {
  return ((1.0 - alpha) / degree + alpha / prev_degree) * max_degree;
} else {
  return (1.0 - alpha) / degree * max_degree;
}
```

이 값들은 스텝마다 달라지므로 실행 상수가 아니다. 그러나 *한 스텝 안의 모든
시도*에 대해서는 같다. task에만 의존하고 이웃 `i`에는 의존하지 않기
때문이다. 한 스텝은 평균 약 2.4번의 시도를 하고, guard는 매번 두 식을 모두
계산한다. CPU 커널을 프로파일링해 보니 시간의 약 20%가 이 나눗셈에 쓰이고
있었다.

**컴파일러가 하는 일.** 리터럴, walker 파라미터, task 멤버, 그런 것들로만
초기화되고 이후 쓰이지 않는 지역 변수로 이루어진(`+ - * /`, `min` / `max`
허용) 가장 큰 부동소수점 부분식 중에서, task에 의존하고 나눗셈을 포함하는
것을 찾는다. 이들은 스텝당 한 번만 계산된다.

```cpp
struct PPR_second_step { float s0; float s1; };

PPR_second_step step_consts(PPR_second* walker, const PPR_second_consts& __k,
                            PPRSecondTask* task) {
  PPR_second_step __s;
  __s.s0 = (float)((__k.c1 / (int)task->degree)
                   * (int)max((int)task->degree, (int)task->prev_degree));
  __s.s1 = (float)(((__k.c1 / (int)task->degree) + (walker->alpha / (int)task->prev_degree))
                   * (int)max((int)task->degree, (int)task->prev_degree));
  return __s;
}
```

(`__k.c1`은 실행 상수 `1.0 - alpha`다.) 그러면 검사 안에는 산술 연산이
하나도 남지 않는다.

```cpp
if (next == task->prev_vertex) {
  return (__y <= __s.s0);
} else {
  weight_t __lo = __s.s1, __hi = __lo;
  { weight_t __w = __s.s0; if (__w < __lo) __lo = __w; if (__w > __hi) __hi = __w; }
  if (__y <= __lo) return true;
  if (__y >  __hi) return false;
  if (walker->graph->check_connect(task->prev_vertex, next)) return (__y <= __s.s1);
  else                                                        return (__y <= __s.s0);
}
```

rejection sampler는 진입할 때 이 구조체를 한 번 계산한다.

```cpp
// include/sampler.cuh, sampler_rjs_sample_only_select_algo()
const auto sconsts = step_consts(walker, consts, task);  // 스텝 단위 가중치 항
do {
  selected = myrand(state) % size;
  ...
} while (!rjs_accept(walker, consts, sconsts, task, selected, y));
```

**주의할 점.** 이 식들은 이제 그 스텝이 타지 않는 분기에 대해서도 계산된다.
따라서 차수 0으로 나누는 경우, 계산을 건너뛰는 대신 비교에 쓰이지 않는
슬롯에 `inf`가 들어간다. 정수 나눗셈은 trap을 일으킬 수 있으므로 절대
옮기지 않는다.

### 3.4 왜 walker마다 이득이 크게 다른가

- **PPR_second (2.31x):** baseline에서 스텝당 약 1.4번의 연결성 조회가
  있었는데 대부분 생략되고, 나눗셈도 사라졌다.
- **Node2vec (1.31x), Node2vec_weighted (1.22x):** 시도의 절반 정도가 조회를
  필요로 했다. guard는 결과가 영향을 주지 않는 조회를 없앤다.
- **Metapath, Metapath_weighted (0.96x, 1.00x):** 얻을 것이 없다. 이들의
  가중치에는 생략할 graph 조회도, 끌어올릴 나눗셈도 없다.

  ```cpp
  // Metapath (include/app.cuh)
  edge_t offset = task->neighbor_offset + i;
  int expected_label = schema[(task->length - 1) % schema_len];
  return graph->edge_label[offset] == expected_label ? 1.0 : 0.0;
  ```

  이 단계는 여전히 "적용"되지만(생성된 함수가 사용됨) 제거할 것이 없을
  뿐이다. 0.96x는 매우 짧은 실행에서의 실행 간 편차이며, 이 변경 때문이라고
  볼 만한 속도 저하는 확인하지 못했다.

---

## 4. 2단계: label index

### 4.1 문제

metapath walk에서는 모든 간선이 레이블을 가지며, `k`번째 스텝은 레이블이
`schema[k]`와 같은 간선만 따라갈 수 있다. 나머지 간선의 가중치는 모두 0이다.
레이블이 다섯 종류이면 어떤 스텝에서든 정점의 이웃 중 약 80%는 쓸모가 없고,
두 sampler 모두 그 비용을 치른다.

- rejection은 다섯 번 중 네 번꼴로 시도를 버린다.
- reservoir sampling은 맞는 5분의 1을 찾기 위해 모든 이웃을 읽는다.

게다가 맞는 간선이 *하나도 없는* 정점이 있을 수 있고, 그 경우 rejection은
끝나지 않는다. 그래서 FlexiWalker는 rejection을 시작하기 전에 0이 아닌
가중치가 있는지 리스트를 먼저 훑는다(`scan_thread()`).

### 4.2 아이디어

각 정점의 이웃 리스트를 같은 레이블끼리 붙어 있도록 재배열하고, 레이블마다
그룹이 어디서 시작하는지 저장한다.

```
원래 순서 (id 순):          12  15  23  31  40  57  68  90
레이블:                      3   0   4   0   1   3   2   0

레이블별로 묶은 순서:       15  31  90 | 40 | 68 | 12  57 | 23
레이블:                      0   0   0    1    2    3   3    4
v의 label_off 행:            0          3    4    5        7    8
```

레이블 0을 원하는 스텝은 0~2번 위치만 본다. 그 구간 안의 간선은 모두
조건에 맞으므로 sampler는 가중치 0인 간선을 아예 보지 않는다.

### 4.3 컴파일러가 패턴을 인식하는 방법

분석기(`tools/clang/type-analyzer/src/DeviceFnGenerator.cpp`)는 "간선별
정수 배열 하나가, 그 스텝의 모든 이웃에 대해 같은 어떤 값과 같지 않으면
가중치가 0"인 형태를 찾는다. 두 가지 모양을 받아들인다.

```cpp
return label == key ? W : 0;        // 또는: label != key ? 0 : W; 유일한 return
if (label != key) return 0;  ...    // 다른 return보다 앞선 최상위 문장
```

여기서 `label`은 `i`에 의존하는 인덱스로 접근하는 `graph-><field>[...]`이고,
`key`는 `i`에 의존하지 않아야 한다. Metapath에서는 `label`이
`graph->edge_label[offset]`, `key`가 `expected_label`이다.

### 4.4 생성되는 것

**원하는 레이블**을 task의 함수로 구한다(원본 본문에서 return만 바꾼 것).

```cpp
int label_key_of(Metapath* walker, Task* task, int i) {
  edge_t offset = task->neighbor_offset + i;
  int expected_label = walker->schema[(task->length - 1) % walker->schema_len];
  return (expected_label);
}
```

**Task hook.** 커널은 원래 `Task(graph, v, id)`와 `task.update(graph, next)`로
task를 만들고 진행시켰는데, 이들은 `neighbor_offset` / `degree`를 정점의
전체 리스트로 설정한다. 이제 커널은 `task_begin()` / `task_advance()`를
호출한다. label index가 있는 walker에서는 이 함수들이 task가 한 그룹만
가리키게 한다.

```cpp
void task_narrow(Metapath* walker, Metapath::TaskType* task) {
  gpu_graph* __g = walker->graph;
  const int __key = (int)label_key_of(walker, task, 0);
  if ((unsigned)__key >= (unsigned)__g->label_num) { task->degree = 0; return; }
  const edge_t* __o = __g->label_off + (size_t)task->current_vertex * __g->label_stride + __key;
  task->neighbor_offset = __o[0];
  task->degree = (vtx_t)(__o[1] - __o[0]);
}

void task_advance(Metapath* walker, Metapath::TaskType* task, vtx_t selected) {
  if (walker->graph->label_off == nullptr) { task->update(walker->graph, selected); return; }
  task->prev_vertex = task->current_vertex;
  task->current_vertex = selected;
  task->length++;
  task_narrow(walker, task);
}
```

핵심은 이것이 전부다. task가 이제 *조건에 맞는 간선만 기술*하므로, 기존의
rejection 커널, reservoir 커널, `get_max_weight()`, `fill_dummy()`가 모두
수정 없이 동작한다. 그 코드들은 레이블에 대해 아무것도 모른다. 그룹이
비어 있으면 `degree == 0`이 되어 walk가 끝난다.

label index가 없는 walker는 `sampler.cuh`의 템플릿 fallback을 쓰며, 이는
커널이 예전에 하던 것과 정확히 같은 일을 한다.

**레이블 읽기를 생략하는 가중치 함수.** 그룹 안에서는 레이블 검사가 항상
참이므로 레이블 배열을 읽는 것은 낭비되는 메모리 접근이다. 그래프가
그룹화되어 있으면 short-circuit되도록 비교식을 다시 쓴다.

```cpp
bool lazy_accept(Metapath_weighted* walker, const Metapath_weighted_consts& __k,
                 const Metapath_weighted_step& __s, Task* task, int i, weight_t __y) {
  const bool __grp = __k.grp;
  ...
  return (__y <= ((__grp || (walker->graph->edge_label[offset] == expected_label)) ? w : 0.0));
}
```

**인덱스 구축.** `graph::build_label_index()`는
`tools/codegen/templates/post/graph.j2`에서 생성되며, 그래프의 *모든* 간선별
배열(이웃 id, 가중치, 레이블, 그리고 `config/graph_fields.config`에 선언한
사용자 정의 간선별 필드)을 같은 방식으로 재배열한다.

```cpp
// 정점별 counting sort: 각 간선이 어디로 가는가?
for (edge_t e = xadj[v]; e < xadj[v + 1]; e++) cnt[(int)label[e]]++;
edge_t at = xadj[v];
for (int l = 0; l < stride; l++) { o[l] = at; if (l < num) at += cnt[l]; }
for (edge_t e = xadj[v]; e < xadj[v + 1]; e++) dest[e] = pos[(int)label[e]]++;
...
regroup_edges(adjncy, dest);
regroup_edges(weight, dest);
regroup_edges(edge_label, dest);   // 간선별 필드마다 한 줄
```

리스트는 제자리에서 재배열되므로 추가 메모리는 오프셋 테이블뿐이다. 정점당
`label_stride`개의 항목으로 이루어진 한 행이다. 이 값은 2의 거듭제곱이라
한 행이 두 캐시 라인에 걸치지 않으며, 레이블이 5개면 8개 항목이다.

**0 가중치 스캔 생략.** 인덱스가 있고, 조건에 맞는 간선의 가중치가 0이 될
수 없다면(`DeviceFnTraits<W>::LABEL_INNER_NONZERO`) task에는 가중치 0인
간선이 없다. 이때 `src/walk.cu`는 `scan_thread()` 사전 스캔 없이 rejection
커널을 실행한다.

```cpp
template <typename walker_t>
static bool zero_scan_needed() {
  return WalkerTraits<walker_t>::POSSIBLE_ZERO &&
         !(g_label_grouped && DeviceFnTraits<walker_t>::LABEL_INNER_NONZERO);
}
```

### 4.5 왜 정확한가

어떤 스텝에서 가중치가 0이 아닌 이웃의 집합은 정확히 원하는 레이블의
그룹이고, 그 가중치는 바뀌지 않는다. 따라서 그룹에서 원래 가중치로
샘플링하는 것은 전체 리스트에서 샘플링하는 것과 같은 분포다. 측정된 walk
통계(평균 길이, 평균 간선 가중치, 잘못된 레이블 비율 = 0)는 인덱스 없는
실행과 일치한다.

### 4.6 비용

- 로드 시 그래프를 한 번 순회한다(soc-LiveJournal1에서 약 0.3초,
  arabic-2005에서 2~3초). 보고된 커널 시간에는 포함되지 않는다.
- 정점당 `label_stride * 4` 바이트(arabic-2005에서 728 MB).
- 이웃 리스트가 더 이상 id 순으로 정렬되어 있지 않다. 그래서
  `check_connect()`를 호출하는 walker에는 인덱스를 만들지 않는다(8절).

### 4.7 결과

GPU에서 Metapath 1.00x -> 1.61x, Metapath_weighted 1.00x -> 2.74x. 가중치
버전의 이득이 더 큰 이유는 baseline이 더 나빴기 때문이다. 한 번의 시도가
레이블 검사와 가중치 검사를 모두 통과해야 했다.

---

## 5. 3단계: alias proposal

### 5.1 문제

rejection은 이웃을 *균등하게* 제안하고 `weight / max_weight`의 확률로
수락한다. 간선 가중치가 고르지 않으면 대부분의 제안이 가벼운 간선에 떨어져
기각된다. 가중치가 `[1, 5)`에서 균등할 때 가중치만으로 인한 수락률은 약
60%이고, 치우친 분포에서는 훨씬 낮아질 수 있다.

### 5.2 아이디어

많은 가중치는 두 요소의 곱이다.

```
weight(i) = s(i) * d(i)
            |      |
            |      +-- walk에 의존 (prev_vertex, 스텝 등)
            +--------- 간선마다 고정된 값
```

`Node2vec_weighted`에서 `s(i)`는 간선 가중치이고 `d(i)`는 1, `1/p`, `1/q` 중
하나다.

```cpp
// Node2vec_weighted (include/app.cuh)
weight_t w = graph->adjwgt[task->neighbor_offset + i];
if (task->prev_vertex == -1) return w;
vtx_t next = graph->adjncy[task->neighbor_offset + i];
if (next == task->prev_vertex) {
  return w / p;
} else if (!graph->check_connect(task->prev_vertex, next)) {
  return w / q;
}
return w;
```

정적인 부분은 [alias table](https://en.wikipedia.org/wiki/Alias_method)로
정확하게, 상수 시간에 샘플링할 수 있다. 그래서 다음과 같이 한다.

```
s(i) / sum(s) 의 확률로 i를 제안      <- alias table, 읽기 한 번
d(i) / max(d) 의 확률로 수락          <- 남은 부분에 대해서만 rejection
```

수락된 이웃은 `s(i) * d(i)`, 즉 가중치에 비례하는 분포를 따른다. 이제
rejection은 `d`의 불균등에 대해서만 비용을 치르는데, Node2vec에서 이는 간선
가중치가 아무리 치우쳐 있어도 최대
`max(1, 1/p, 1/q) / min(1, 1/p, 1/q)`배다.

### 5.3 컴파일러가 패턴을 인식하는 방법

단 하나의 부동소수점 load `graph-><field>[task->neighbor_offset + i]`가
있어서, 0이 아닌 모든 `return`이 "그 값에, 그 값을 쓰지 않는 식을 곱하거나
나눈 것"인 경우를 찾는다. 검사는 구조적이다. `w`, `w * a`, `a * w`,
`w / a`, 그리고 그런 가지들을 가진 `cond ? ... : ...`는 허용되고,
`w + 1`, `w * w`, 조건식에 쓰인 `w`는 허용되지 않는다.

### 5.4 생성되는 것

**그래프에 alias table이 있으면 정적 인자를 1로 읽는다.** 이렇게 하면 모든
가중치 함수가 "동적 인자만" 반환하게 된다.

```cpp
bool lazy_accept(Node2vec_weighted* walker, const Node2vec_weighted_consts& __k,
                 const Node2vec_weighted_step& __s, Task* task, int i, weight_t __y) {
  const bool __als = __k.als;
  weight_t w = (__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i]);
  if (task->prev_vertex == -1) return (__y <= w);
  ...
}
```

alias table이 있으면 검사에서 가중치 배열을 아예 읽지 않는다는 점에
주목하라.

**상한에서도 정적 인자를 뺀다.** rejection에 필요한 것은 `max(weight)`가
아니라 `max(d)`다. 생성된 상한은 해당 필드의 정점별 최댓값을 썼는데, 같은
경우에 이를 1로 읽는다.

```cpp
weight_t max_weight_of(Node2vec_weighted* walker, Node2vec_weighted::TaskType* task, int i) {
  weight_t w = (walker->graph->alias_tab != nullptr
                    ? (weight_t)1
                    : walker->graph->adjwgt_MAX[task->current_vertex]);
  weight_t max_val = w;
  max_val = max(max_val, w / walker->p);
  max_val = max(max_val, w / walker->q);
  return max_val;
}
```

**테이블.** `graph::build_alias()`는 Vose 알고리즘으로 이웃 리스트마다
테이블 하나를 만든다(label index를 먼저 만들었다면 레이블 그룹마다 하나).
항목 하나는 8바이트다.

```cpp
// include/util.cuh
struct AliasEntry {
  float prob;            // 슬롯 j는 이 확률로 이웃 j를 뜻하고,
  unsigned int alias;    // 아니면 이웃 `alias`를 뜻한다 (구간 시작 기준)
};

// include/sampler.cuh
vtx_t alias_pick(const AliasEntry* tab, edge_t off, vtx_t j, float u) {
  const AliasEntry e = tab[off + j];
  return u < e.prob ? j : (vtx_t)e.alias;
}
```

**Sampler.** rejection 루프에 한 줄이 추가된다.

```cpp
selected = myrand(state) % size;                       // 균등한 슬롯
if (alias_tab != nullptr)                              // -> s(i)에 비례해 뽑힌 이웃
  selected = alias_pick(alias_tab, task->neighbor_offset, selected, myrand_uniform(state));
y = myrand_uniform(state) * max_weight;                // max_weight는 이제 max(d)
```

**이런 그래프에서는 reservoir sampling을 끈다.** reservoir는 가중치 전체가
필요한데, 가중치 함수가 이제 `d`만 반환하기 때문이다.

```cpp
// include/walker.cuh, pick_res()
if (walker->graph->alias_tab != nullptr) return false;
```

속도 면에서도 문제가 없다. alias 제안을 쓰면 수락률이 차수나 가중치 분포에
더 이상 의존하지 않는데, 스캔을 선호하던 이유가 바로 그 둘이었다.

### 5.5 label index와의 결합

`Metapath_weighted`에서는 둘이 결합된다. label index가 스텝을 한 그룹으로
제한하고, alias table은 그룹별로 만들어지며, 그룹 안에서 가중치는 그냥 간선
가중치이므로 `d(i) = 1`이고 **모든 제안이 수락된다.** 한 스텝은 오프셋 행
읽기, alias 항목 하나 읽기, 이웃 id 읽기로 끝난다.

### 5.6 비용과 한계

- 디바이스마다 간선당 8바이트(arabic-2005에서 약 5 GB). 구축에는
  soc-LiveJournal1에서 약 60 ms, arabic-2005에서 약 650 ms가 걸리며 커널
  시간에는 포함되지 않는다.
- 가중치는 음수가 아니라고 가정한다. 정적 가중치의 합이 0인 리스트에는
  균등 테이블을 만든다.
- `-DFLEXI_NO_LAZY_ACCEPT` 빌드나 eRVS 전용 walker에서는 쓸 수 없다. 둘 다
  가중치 전체를 계산하기 때문이다.

### 5.7 결과

Node2vec_weighted 1.22x -> 1.84x, Metapath_weighted 2.74x -> 3.54x (GPU).
통계(되돌아갈 확률, 공통 이웃으로 갈 확률, 평균 간선 가중치)는 두 디바이스
모두에서 alias table 없는 실행과 일치한다.

---

## 6. 4단계: GPU와 함께 CPU 실행

이 머신은 NVIDIA GB10이다. CPU 코어 20개와 GPU가 121 GB의 메모리 하나를
공유한다. walk는 대부분 메모리 접근이므로, 원리적으로는 GPU가 walker의
일부를 처리하는 동안 CPU가 나머지를 처리할 수 있다. 이 단계는
`experiments/hybrid/hybrid_walk.cu`에 구현되어 있으며 아직 `src/`에는
들어 있지 않다.

### 6.1 walker 정의 하나, 디바이스 둘

파이프라인은 모든 생성 함수를 `__host__ __device__`로 내보낸다. 따라서 CPU
커널은 GPU와 *같은* `weight_of`, `lazy_decide`, `step_consts`,
`task_advance` 등을 호스트용으로 컴파일해 실행한다. walker에 관한 어떤 것도
두 번 작성되지 않는다.

### 6.2 CPU 커널

CPU 코어는 스레드 수는 적지만 동시에 대략 열두 개 남짓의 메모리 요청을
진행 중인 상태로 둘 수 있다. 커널은 **step interleaving**으로 이를
활용한다. 스레드 하나가 64개의 walker를 동시에 다룬다. 어떤 walker가 아직
캐시에 없는 메모리를 필요로 하면, 스레드는 prefetch를 내고 다른 walker로
넘어간다.

각 walker는 작은 상태 기계다. 약간 단순화하면 다음과 같다.

```cpp
enum : uint8_t { ST_DONE, ST_INIT, ST_UPDATE, ST_SCAN, ST_CAND, ST_PICK, ST_BS, ST_ALIAS, ST_HASH };

case ST_CAND: {                         // 후보 이웃이 prefetch된 상태
  s.cand = nb_id(s.task.neighbor_offset + s.idx);
  s.y = rng.uni() * s.maxw;
  int d = lazy_decide(walker, K, s.step(), &s.task, (int)s.idx, s.y, s.cand);
  if (d >= 0) { finish_trial(s, d != 0); break; }   // 상한/하한으로 결정됨
  // 검사에 연결성 조회가 필요: 첫 캐시 라인을 prefetch하고 양보한다.
  ...
  s.stage = ST_BS;
  break;
}
```

`lazy_decide()`(3.1절)가 의미를 갖는 곳이 여기다. 반환값 `-1`이 walker가
prefetch하고 차례를 넘겨야 하는 정확한 지점을 표시한다.

이 커널을 빠르게 만든 네 가지가 있으며, 모두 프로파일링으로 찾았다.

1. **탐색은 한 번만.** 커널은 이진 탐색을 직접, 한 턴에 캐시 라인 하나씩
   진행한다. 원래는 그 뒤에 `lazy_accept()`를 호출했는데, 이 함수가 탐색을
   다시 했다. 이제 컴파일러는 `lazy_resolve()`를 생성한다. 같은 검사이되
   유일한 `check_connect(prev_vertex, candidate)` 호출이 파라미터로 바뀐
   것이다.

   ```cpp
   bool lazy_resolve(Node2vec* walker, const Node2vec_consts& __k, const Node2vec_step& __s,
                     Task* task, int i, weight_t __y, vtx_t __nb, bool __cc) {
     ...
     vtx_t next = __nb;                       // 호출자가 넘겨준 이웃 id
     ...
       if (__y <= __lo) return true;
       if (__y >  __hi) return false;
       if (!__cc) {                           // 호출자가 넘겨준 조회 결과
         return (__y <= __k.c1);
       }
     ...
   }
   ```

   이중 탐색은 CPU 시간의 약 45%를 차지하고 있었다.

2. **데이터에 의존하는 분기가 없는 탐색.** 단계마다 비교 한 번이며,
   conditional move로 컴파일된다.

   ```cpp
   while (n > 1) {
     const int half = n >> 1;
     const vtx_t* q = b + half - 1;
     if (line(q) != cur) { pf(q); yield = true; break; }   // 아직 안 가져옴: 양보
     b += (*q < cnd) ? half : 0;
     n -= half;
   }
   ```

3. **Stage batching.** 한 라운드 안에서 같은 stage에 있는 walker들을 연달아
   처리하므로, stage를 고르는 분기가 예측 가능해진다.

   ```cpp
   for (int st = 1; st < kStages; st++)
     for (int k = 0; k < nc[st]; k++) {
       Slot<WT>& s = ring[cur[st][k]];
       switch (st) { ... }
       if (s.stage != ST_DONE) nxt[s.stage][nn[s.stage]++] = id;   // 다음 라운드 큐에 넣음
     }
   ```

4. **가중치가 0일 수 있는 walker를 위한 횟수 제한 rejection.** 모든
   가중치가 0일 수 있는 walker는 단순 rejection을 쓸 수 없다(끝나지 않을 수
   있다). 그래서 원래 CPU 커널은 모든 리스트를 스캔했다. 이제는 정해진
   횟수만큼 무작위로 뽑아 보고, 실패하면 정확한 스캔으로 넘어간다. 두 경로
   모두 올바른 분포에서 뽑으므로 그 혼합도 정확하다.

이들을 합쳐 soc-LiveJournal1에서 CPU 단독 Node2vec이 327에서 513 M steps/s로
빨라졌다.

### 6.3 일 나누기

- **그래프 사본 두 개.** GPU는 자신의 `cudaMalloc` 사본에서, CPU는 huge
  page로 뒷받침된 전용 사본에서 일한다. 사본 하나를 공유하는 것은 훨씬
  느린 것으로 측정되었다. pinned 4 KB 호스트 페이지는 GPU에서의 임의 접근이
  약 270배 느리다.
- **양쪽 끝이 있는 큐.** walker에는 번호가 매겨져 있다. GPU는 앞에서 큰
  단위로 가져가고, CPU는 뒤에서 64개씩 가져간다.
- **launch 크기 조절.** GPU 커널은 launch가 끝날 무렵 느려지는 꼬리가
  있어서, 적은 횟수의 큰 launch를 받아야 한다. 먼저 walker의 30%로
  시작하고, 그 launch 동안 관측된 속도로 다음 launch의 크기를 정해 두
  디바이스가 함께 끝나도록 한다.
- **배치 결정 (`--modes auto`).** 시작 순서 전체에서 고르게 뽑은 walker로
  짧은 pilot을 돌려 CPU 단독, GPU 단독, 둘 다를 실행해 보고, 가장 빠른
  방식으로 본 작업을 실행한다.

### 6.4 왜 어떤 walker에는 도움이 되고 어떤 walker에는 해가 되는가

두 디바이스의 처리량은 단순히 더해지지 않는다. 같은 메모리를 두고
경쟁한다. 이를 보여 주는 측정 하나: soc-LiveJournal1 Node2vec에서 시작
순서를 섞고 5단계의 CPU 레이아웃을 켰을 때, GPU 단독은 약 705 M steps/s,
CPU 단독은 약 606이지만, 함께 돌리면 약 890이 되고 GPU는 28%, CPU는 37%
느려진다. 합이 GPU 단독을 이기는지는 CPU가 방해 한 단위당 무엇을
기여하는지에 달려 있다.

- **Node2vec, Node2vec_weighted, PPR_second (+11% ~ +26%):** CPU가 하는 일의
  상당 부분이 연결성 탐색이고, 허브의 리스트를 탐색할 때 상위 단계들은
  CPU의 49 MB 캐시에 남아 있다. CPU는 공유 메모리에 큰 부담을 주지 않으면서
  실제 일을 한다.
- **Metapath, Metapath_weighted (-5%, -15%):** label index가 있으면 한
  스텝은 흩어진 메모리 읽기 두세 번이 전부다. CPU 캐시가 도울 것이 없으므로
  CPU의 모든 스텝이 GPU의 일을 밀어내고, 작업을 나누면 수십 밀리초밖에
  걸리지 않는 실행에 launch 꼬리가 더 붙는다. 이 둘에게는 GPU 단독이 가장
  좋은 구성이다.

ablation에서 Metapath walker들의 막대가 이 단계에서 *내려가는* 이유가
이것이다. 누락이 아니라 있는 그대로의 결과다.

---

## 7. 5단계: CPU 해시 테이블과 fat edge

조회가 많은 walker를 겨냥한, CPU 전용 데이터 레이아웃 두 가지다. 둘 다
CPU의 전용 그래프 사본에만 존재한다.

### 7.1 연결성 해시 테이블

**문제.** `check_connect(v, u)`는 `v`의 이웃 리스트를 이진 탐색한다. 서로
멀리 떨어진 캐시 라인 약 `log2(degree / 16)`개에 하나를 더 건드린다.

**레이아웃.** 모든 정점의 이웃을 id 16개짜리 버킷(각각 캐시 라인 하나)에
해싱한다. 요점은 정점의 버킷이 *어디에* 있는가다. 위치가 커널이 이미 가진
CSR 오프셋에서 바로 계산되므로 추가 인덱스를 읽을 필요가 없다.

```cpp
// include/util.cuh
#define CONN_BUCKET 16
inline size_t conn_first(edge_t offset, vtx_t v) {      // v의 첫 버킷
  return (size_t)(offset >> 3) + (size_t)v;
}
inline unsigned conn_slot(vtx_t id, unsigned buckets) { // v의 버킷 중 어느 것
  return (unsigned)(((unsigned long long)((unsigned)id * 2654435761u) * buckets) >> 32);
}
```

정점 `v`는 버킷 `[conn_first(xadj[v], v), conn_first(xadj[v+1], v+1))`을
가진다. 정점당 버킷 하나에 간선 8개당 하나가 더해지므로 테이블은 최대
절반까지만 찬다.

**조회** (`include/gpu_graph_base.cuh`):

```cpp
bool conn_lookup(vtx_t src, vtx_t dst) {
  const size_t first = conn_first(xadj[src], src);
  const unsigned n = (unsigned)(conn_first(xadj[src + 1], src + 1) - first);
  unsigned b = conn_slot(dst, n);
  for (unsigned t = 0; t < n; t++) {
    const vtx_t* bk = conn_tab + (first + b) * CONN_BUCKET;
    bool free_slot = false;
    for (int j = 0; j < CONN_BUCKET; j++) {
      if (bk[j] == dst) return true;
      free_slot |= bk[j] == CONN_EMPTY;
    }
    if (free_slot) return false;       // dst가 있었다면 여기에 저장됐을 것
    b = b + 1 == n ? 0 : b + 1;        // 버킷이 가득 참: 다음 버킷을 본다
  }
  return false;
}
```

찾았거나, 빈 슬롯이 있는 버킷을 만나면 탐색이 끝난다. 거의 항상 첫
버킷에서 끝난다. `check_connect()`는 테이블이 있으면 항상 그것을 쓰므로
생성 코드는 바꿀 필요가 없다. CPU 커널은 추가로 버킷을 prefetch하고
양보한다(stage `ST_HASH`).

**비용.** 정점당 64바이트에 간선당 8바이트(soc-LiveJournal1에서 1.0 GB).

### 7.2 Fat edge

**문제.** 이웃 `u`를 고른 뒤 walker는 `u` 자신의 CSR 오프셋(`xadj[u]`,
`xadj[u+1]`)이 필요한데, 이는 또 다른 곳의 메모리 읽기다.

**레이아웃.** 그것들을 id 옆에 저장한다.

```cpp
// experiments/hybrid/hybrid_walk.cu
struct FatEdge {
  vtx_t id;
  edge_t off;   // xadj[id]
  vtx_t deg;    // id의 차수
  int pad;      // 16바이트: 캐시 라인당 네 항목, 두 라인에 걸치는 항목 없음
};
```

그러면 후보의 id를 가져오는 캐시 라인이 다음 스텝에 필요한 것도 함께
가져온다.

**컴파일러 지원.** 생성된 검사 함수는 원래 `graph->adjncy[...]`에서 이웃
id를 직접 읽었고, 그러면 커널이 기본 배열을 계속 읽어야 한다. 이제
`lazy_decide()`와 `lazy_resolve()`는 id를 인자 `__nb`로 받으므로(6.2절의
`vtx_t next = __nb;` 줄 참고), 커널은 id를 자신만의 레이아웃에 둘 수 있다.

**`xadj` 없이 task 진행하기.** `Task::update()`는 `xadj`를 읽는다. 커널은
간선과 함께 온 값을 담은, 항목 두 개짜리 대용 배열을 넘겨준다.

```cpp
const FatEdge f = c.fat[s.task.neighbor_offset + s.idx];
fx[0] = f.off; fx[1] = f.off + f.deg;
s.task.update(fg, 0);                 // fg->xadj == fx
s.task.current_vertex = s.cand;
```

**비용.** 간선당 16바이트(soc-LiveJournal1에서 1.4 GB).

### 7.3 결과, 그리고 여기서 배운 것

이 옵션들이 없는 hybrid 대비 hybrid 처리량:

| Walker | 해시 테이블 | Fat edge | 둘 다 |
|---|---|---|---|
| Node2vec | 1.05x | 1.02x | 1.13x |
| Node2vec_weighted | 1.03x | 0.96x | 1.03x |
| PPR_second | 1.00x | 0.98x | 1.00x |

- 쓸모 있는 쪽은 해시 테이블이며, 주로 더 조밀하고 큰 그래프에서 그렇다.
- fat edge만으로는 효과가 없거나 오히려 손해다. Node2vec에서 해시 테이블과
  함께 쓸 때만 이득이 된다.
- PPR_second는 움직이지 않는다. hybrid 결과가 GPU에 의해 결정되기 때문이다.

CPU 단독으로는 이 수치보다 훨씬 큰 이득이 난다(soc-LiveJournal1 Node2vec:
359 -> 642 M steps/s). hybrid 이득이 작은 이유는 새 구조가 대체한 것보다
크기 때문이다. 예전의 이진 탐색과 19 MB짜리 오프셋 배열은 대부분 CPU
캐시에서 처리되었지만, 1 GB짜리 해시 테이블과 16바이트 간선은 그렇지 않다.
그래서 CPU가 건드리는 캐시 라인 수는 줄지만, 그중 더 많은 수가 GPU와
경쟁하는 실제 메모리 미스가 된다. 교훈: 공유 메모리에서는 "더 큰 구조에
대한 더 적은 접근"보다 "캐시에 머무는 작은 데이터"가 낫다. (이 해석은
타이밍 실험에서 나온 것이다. 이 머신에서는 하드웨어 카운터에 접근할 수
없다.)

GPU에서는 해시 테이블의 효과가 엇갈린다(soc-LiveJournal1에서 Node2vec +4%,
PPR_second -14%). 이 단계가 CPU 전용인 이유다.

---

## 8. 왜 어떤 단계는 특정 walker에만 적용되는가

walker별로 손으로 켜 주는 것은 없다. 파이프라인이 각 `get_weight()`를
분석해서, 전제 조건이 성립하는 곳에만 최적화를 생성한다. 거부한 이유는
모두 `include/generated/device_fns.cuh`에 주석으로, 그리고
`artifacts/type_analysis.json`에 기록된다.

| Walker | Lazy accept guard | 스텝 상수 | Label index | Alias proposal | CPU 해시 테이블 / fat edge |
|---|---|---|---|---|---|
| Node2vec | 있음 (guard 1개) | 없음 | 없음 | 없음 | 있음 |
| Node2vec_weighted | 있음 (guard 1개) | 없음 | 없음 | 있음 | 있음 |
| Metapath | guard할 조회 없음 | 없음 | 있음 | 없음 | 없음 |
| Metapath_weighted | guard할 조회 없음 | 없음 | 있음 | 있음 | 없음 |
| PPR_second | 있음 (guard 1개) | 있음 (항 2개) | 없음 | 없음 | 있음 |

최적화별 이유는 다음과 같다.

**Lazy accept guard: 가중치가 graph 조회를 하는 곳에만.**
guard는 조건식에서 graph 메서드를 호출하는 `if` 앞에 놓인다. 두 Metapath
walker는 그런 호출을 하지 않으므로 미룰 것이 없다.

**스텝 상수: 가중치가 task에 의존하는 값으로 나누는 곳에만.**
PPR_second만 그렇다(`/ degree`, `/ prev_degree`). Node2vec의 나눗셈은
walker 파라미터만 쓰므로 이미 실행 상수다. Node2vec_weighted의 `w / p`는
이웃마다 달라지는 간선 가중치를 포함하므로 아예 끌어올릴 수 없다.

**Label index: 간선 레이블이 가중치를 결정하는 곳에만, 그리고
`check_connect()`와는 절대 함께 쓰지 않는다.**

- Node2vec, Node2vec_weighted, PPR_second에는 레이블 검사가 없다. 기록되는
  이유는 더 강한 쪽이다: *"calls a graph method (needs the id-sorted
  layout)"*. `check_connect()`는 id 순으로 정렬된 이웃 리스트에 대한 이진
  탐색인데, 레이블로 묶으면 그 순서가 깨진다. 따라서 레이블 검사와 연결성
  검사를 둘 다 가진 walker라도 거부된다.
- 원하는 레이블이 이웃에 따라 달라지는 경우(한 그룹이 스텝 전체를 감당하지
  못함)와, 레이블 검사를 통과하지 않고도 0이 아닌 가중치가 반환될 수 있는
  경우(그룹 밖의 간선이 선택될 수 있음)에도 컴파일러는 거부한다.

**Alias proposal: 간선별 부동소수점 값이 0이 아닌 모든 가중치에 곱해지는
곳에만.**

- Node2vec, Metapath, PPR_second는 간선별 가중치를 읽지 않는다(기록되는
  이유: *"no per-edge floating-point factor"*). 이들의 정적 부분은 이미
  균등하므로 균등 제안이 이미 최적이다.
- Deepwalk와 PPR도 조건을 만족하지만, hybrid harness가 이 둘을 실행하지
  않으므로 ablation에는 없다.
- 그 인자가 곱해지지 않고 더해지거나, 조건식에 나타나거나, 두 번 이상
  읽히면 거부된다. 그러면 `weight = s(i) * d(i)`가 성립하지 않기 때문이다.

**GPU와 함께 CPU 실행: 모든 walker에 적용되지만, 이득이 되는 것은 셋뿐이다.**
생성된 호스트 함수가 있는 walker는 모두 CPU에서 실행할 수 있다. 두 Metapath
walker에서는 처리량이 낮아지므로(6.4절) 이들의 최선의 구성은 GPU에서
멈춘다.

**CPU 해시 테이블과 fat edge: 연결성을 조회하는 walker에만.**

- 해시 테이블은 `check_connect()`를 대체하는데, 이를 호출하는 것은
  Node2vec, Node2vec_weighted, PPR_second뿐이다.
- fat edge는 label index가 있는 walker에서는 꺼진다. 그런 walker는 생성된
  `task_advance()`로 task를 진행시키는데, 이 함수는 `xadj` 대신 레이블
  오프셋 행을 읽으므로 아낄 `xadj` 읽기가 없다.

---

## 9. 수치에 포함된 것과 포함되지 않은 것

- **커널 시간만.** 그래프 로딩, label index, alias table, 해시 테이블,
  fat edge, 배치 결정용 pilot은 시간 측정 구간 이전에 만들어지거나
  실행된다. 각각의 비용은 해당 절에 적혀 있다.
- **시작 순서.** walker는 `flowwalker --all`처럼 모든 정점에서 id 순으로
  시작한다. 섞인 순서로 시작하면 더 느리며, 웹 그래프에서 특히 그렇다.
- **정렬된 인접 리스트.** 준비된 데이터셋의 이웃 리스트는 정렬되어 있지
  않지만 `check_connect()`는 이진 탐색이다. harness는 실행 전에 메모리에서
  리스트를 정렬하며 데이터 파일은 바꾸지 않는다. 배포된 `flowwalker`를
  배포된 파일에 그대로 쓰면, `check_connect()`를 호출하는 세 walker는
  잘못된 분포에서 샘플링한다.
- **정확성 검사.** 1~4단계의 구성에 대해서는 여섯 데이터셋 모두에서 CPU와
  GPU의 walk 통계를 서로, 그리고 baseline과 비교했다: 평균 walk 길이,
  되돌아갈 확률, 공통 이웃으로 갈 확률, 평균 간선 가중치, 그리고 잘못된
  간선과 잘못된 레이블의 개수(둘 다 0). 5단계는 soc-LiveJournal1에서만 같은
  방식으로 확인했다(해시 테이블 단독, 해시 테이블 + fat edge). 5단계의 여섯
  데이터셋 실행은 통계 검사 없이 시간만 측정했다.
- **5단계는 1~4단계와 별도의 실행에서 측정했다.** 그 실행에서는 기본 CPU
  커널이 더 느렸기 때문에, 그림에서 4열에서 5열로의 변화는 Node2vec에
  대해서는 레이아웃 자체의 효과를 약간 과소평가하고(같은 실행 안에서는
  1.13x), PPR_second에 대해서는 작은 감소처럼 보인다(같은 실행 안에서는
  1.00x).
- **코드의 위치.** 1~3단계는 파이프라인과 런타임에 있으며 `flowwalker`로
  동작한다. 4~5단계는 실험용 harness
  `experiments/hybrid/hybrid_walk.cu`에 있다. 단, 해시 테이블 자체는
  `flowwalker --conn_table`로도 만들 수 있다.
