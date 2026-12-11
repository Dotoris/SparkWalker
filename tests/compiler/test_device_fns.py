"""
Device-function generation (tools/clang/type-analyzer DeviceFnGenerator +
CodeGenerator._generate_device_fns): lazy accept guards and hoisted
run-constants in include/generated/device_fns.cuh.
"""

import json
import re

import pytest

from tests.conftest import run_pipeline_clean


pytestmark = pytest.mark.compiler


@pytest.fixture(scope="module")
def device_fns(pipeline_workspace):
    repo_root = pipeline_workspace["repo_root"]
    app_cuh = repo_root / "include" / "app.cuh"
    fixture = repo_root / "tests" / "compiler" / "fixtures" / "device_fn_walkers.cuh"
    original = app_cuh.read_text()
    marker = "#ifndef LLVM_ANALYSIS\n#include \"generated/fill_dummy.cuh\""
    assert marker in original
    app_cuh.write_text(original.replace(
        marker,
        "// === appended by test_device_fns.py ===\n" + fixture.read_text() + "\n" + marker,
    ))
    try:
        r = run_pipeline_clean(repo_root)
        if r.returncode != 0:
            pytest.fail(f"pipeline failed:\n{r.stdout}\n{r.stderr}")
        yield {
            "header": (repo_root / "include" / "generated" / "device_fns.cuh").read_text(),
            "analysis": json.loads((repo_root / "artifacts" / "type_analysis.json").read_text()),
        }
    finally:
        app_cuh.write_text(original)


@pytest.mark.parametrize("walker,guards", [
    ("Node2vec", 1), ("Node2vec_weighted", 1), ("PPR_second", 1),
    ("Metapath", 0), ("Metapath_weighted", 0),
    ("TestLazyGuard", 1), ("TestLazyLateLocal", 0),
])
def test_guard_count(device_fns, walker, guards):
    d = device_fns["analysis"][walker]["device_fns"]
    assert d["ok"], d["reason"]
    assert d["guards"] == guards
    m = re.search(
        rf"struct DeviceFnTraits<{walker}> \{{.*?LAZY_GUARDS = (\d+);", device_fns["header"], re.S)
    assert m and int(m.group(1)) == guards


@pytest.mark.parametrize("walker,reads_adjncy", [
    ("Node2vec", True), ("PPR_second", True), ("Metapath", False), ("Metapath_weighted", False),
])
def test_adjncy_usage_trait(device_fns, walker, reads_adjncy):
    m = re.search(
        rf"struct DeviceFnTraits<{walker}> \{{.*?USES_ADJNCY = (\w+);", device_fns["header"], re.S)
    assert m and m.group(1) == ("true" if reads_adjncy else "false")


def test_guard_precedes_graph_lookup(device_fns):
    body = device_fns["analysis"]["Node2vec"]["device_fns"]["accept_body"]
    guard = body.index("if (__y <= __lo) return true; if (__y > __hi) return false;")
    assert guard < body.index("check_connect"), "bounds must be tested before the lookup"


def test_decide_never_reaches_lookup(device_fns):
    body = device_fns["analysis"]["Node2vec"]["device_fns"]["decide_body"]
    assert body.index("return -1;") < body.index("check_connect")


def test_weight_of_is_verbatim_with_explicit_walker(device_fns):
    body = device_fns["analysis"]["Node2vec"]["device_fns"]["weight_body"]
    assert "__y" not in body and "__k" not in body
    assert "return 1.0 / walker->p;" in body
    assert "walker->graph->check_connect(task->prev_vertex, next)" in body


def test_run_constants_are_hoisted(device_fns):
    consts = device_fns["analysis"]["Node2vec"]["device_fns"]["consts"]
    assert {c["init"] for c in consts} == {"1.0 / walker->p", "1.0 / walker->q"}
    accept = device_fns["analysis"]["Node2vec"]["device_fns"]["accept_body"]
    assert "walker->p" not in accept and "walker->q" not in accept
    assert "__k.c0" in accept and "__k.c1" in accept


def test_task_dependent_terms_are_not_hoisted(device_fns):
    consts = device_fns["analysis"]["PPR_second"]["device_fns"]["consts"]
    for c in consts:
        assert "task" not in c["init"] and "degree" not in c["init"]


def test_host_device_twins_emitted(device_fns):
    h = device_fns["header"]
    for name in ("weight_of", "lazy_accept", "lazy_decide", "max_weight_of",
                 "sum_weight_of", "walker_consts"):
        assert re.search(rf"__host__ __device__ __forceinline__ \w+ {name}\(Node2vec\* walker", h), name


# --- label index -------------------------------------------------------------

@pytest.mark.parametrize("walker,ok", [
    ("Metapath", True), ("Metapath_weighted", True), ("TestLabelGuard", True),
    ("Deepwalk", False), ("Node2vec", False), ("PPR_second", False),
    ("TestLabelPerEdgeKey", False), ("TestLabelUngatedReturn", False),
])
def test_label_index_detection(device_fns, walker, ok):
    li = device_fns["analysis"][walker]["device_fns"]["label_index"]
    assert li["ok"] == ok, li
    assert bool(li["reason"]) != ok, "a refusal must say why; a match must not"
    m = re.search(
        rf"struct DeviceFnTraits<{walker}> \{{.*?HAS_LABEL_INDEX = (\w+);", device_fns["header"], re.S)
    assert m and m.group(1) == ("true" if ok else "false")
    assert (f"task_advance({walker}* walker" in device_fns["header"]) == ok
    assert (f"build_label_index_for({walker}*" in device_fns["header"]) == ok


def test_label_index_refused_for_sorted_lookups(device_fns):
    # check_connect() binary-searches id-sorted lists; grouping would break it.
    li = device_fns["analysis"]["Node2vec"]["device_fns"]["label_index"]
    assert "graph method" in li["reason"]


def test_label_key_is_the_step_constant_side(device_fns):
    d = device_fns["analysis"]["Metapath"]["device_fns"]
    assert d["label_index"]["field"] == "edge_label"
    assert "return (expected_label)" in d["label_index"]["key_body"]
    assert "edge_label" not in d["label_index"]["key_body"]
    g = device_fns["analysis"]["TestLabelGuard"]["device_fns"]["label_index"]
    assert "return (want)" in g["key_body"] and g["inner_nonzero"]


def test_label_read_is_skipped_on_a_grouped_graph(device_fns):
    for walker, wrapped in (("Metapath", "(__grp || ("), ("TestLabelGuard", "(!__grp && (")):
        d = device_fns["analysis"][walker]["device_fns"]
        for body in (d["weight_body"], d["accept_body"], d["decide_body"]):
            assert ("const bool __grp = __k.grp;" if body is not d["weight_body"] else "const bool __grp = walker->graph->label_off != nullptr;") in body
            assert wrapped in body
    assert "__grp" not in device_fns["analysis"]["Node2vec"]["device_fns"]["weight_body"]


def test_label_task_hooks_fall_back_without_an_index(device_fns):
    h = device_fns["header"]
    start = h.index("void task_advance(Metapath* walker")
    body = h[start:h.index("\n}\n", start)]
    assert "if (walker->graph->label_off == nullptr) { task->update(walker->graph, selected); return; }" in body
    assert "task_narrow(walker, task);" in body


# --- alias proposal (static factor) -------------------------------------------

@pytest.mark.parametrize("walker,ok", [
    ("Deepwalk", True), ("Node2vec_weighted", True), ("Metapath_weighted", True),
    ("TestLabelGuard", True),
    ("Node2vec", False), ("Metapath", False), ("PPR_second", False),
    ("TestScaleSum", False), ("TestScaleInCondition", False),
])
def test_static_factor_detection(device_fns, walker, ok):
    sc = device_fns["analysis"][walker]["device_fns"]["scale"]
    assert sc["ok"] == ok, sc
    assert bool(sc["reason"]) != ok
    if ok:
        assert sc["field"] == "adjwgt"
    m = re.search(
        rf"struct DeviceFnTraits<{walker}> \{{.*?HAS_ALIAS = (\w+);", device_fns["header"], re.S)
    assert m and m.group(1) == ("true" if ok else "false")
    assert (f"build_alias_for({walker}*" in device_fns["header"]) == ok
    assert (f"scale_of({walker}* walker" in device_fns["header"]) == ok


def test_static_factor_reads_as_one_with_alias_tables(device_fns):
    d = device_fns["analysis"]["Node2vec_weighted"]["device_fns"]
    load = "(__als ? (weight_t)1 : walker->graph->adjwgt[task->neighbor_offset + i])"
    for body in (d["weight_body"], d["accept_body"], d["decide_body"]):
        assert ("const bool __als = __k.als;" if body is not d["weight_body"] else "const bool __als = walker->graph->alias_tab != nullptr;") in body
        assert body.count(load) == 1
    assert "__als" not in device_fns["analysis"]["Node2vec"]["device_fns"]["weight_body"]


def test_weight_bound_drops_the_static_factor_with_alias_tables(device_fns, pipeline_workspace):
    # Rejection then tests only the state-dependent factor, so its bound must
    # not include the factor's per-vertex maximum either.
    wrapped = "(walker->graph->alias_tab != nullptr ? (weight_t)1 : walker->graph->adjwgt_MAX[task->current_vertex])"
    h = device_fns["header"]
    start = h.index("weight_t max_weight_of(Node2vec_weighted* walker")
    assert wrapped in h[start:h.index("\n}\n", start)]
    methods = (pipeline_workspace["repo_root"] / "include" / "generated" / "get_max_weight.cuh").read_text()
    start = methods.index("Node2vec_weighted::get_max_weight")
    assert "(graph->alias_tab != nullptr ? (weight_t)1 : graph->adjwgt_MAX[task->current_vertex])" in \
        methods[start:methods.index("\n}\n", start)]


# --- per-step constants and lazy_resolve ---------------------------------------

def test_per_step_terms_are_hoisted(device_fns):
    d = device_fns["analysis"]["PPR_second"]["device_fns"]
    steps = d["step_consts"]
    assert len(steps) == 2 and all(c["type"] == "float" for c in steps)
    for c in steps:
        # free-standing text: locals replaced by their initialisers
        assert "task->degree" in c["init"] and "max(" in c["init"]
        assert "max_degree" not in c["init"] and "prev_degree)" in c["init"]
    for body in (d["accept_body"], d["decide_body"], d["resolve_body"]):
        assert "__s.s0" in body and "__s.s1" in body
        assert "/ degree" not in body.split("vtx_t max_degree")[1], "division left in the per-trial path"
    assert "__s." not in d["weight_body"], "weight_of stays verbatim"
    h = device_fns["header"]
    assert "PPR_second_step step_consts(PPR_second* walker, const PPR_second_consts& __k, PPRSecondTask * task)" in h


@pytest.mark.parametrize("walker", ["Node2vec", "Metapath", "Deepwalk", "TestLazyLateLocal"])
def test_no_per_step_terms_without_a_task_dependent_division(device_fns, walker):
    assert device_fns["analysis"][walker]["device_fns"]["step_consts"] == []
    assert f"struct {walker}_step {{\n}};" in device_fns["header"]


@pytest.mark.parametrize("walker,has", [
    ("Node2vec", True), ("Node2vec_weighted", True), ("PPR_second", True), ("TestLazyGuard", True),
    ("Metapath", False), ("Deepwalk", False),
])
def test_resolve_takes_the_lookup_result(device_fns, walker, has):
    body = device_fns["analysis"][walker]["device_fns"]["resolve_body"]
    assert bool(body) == has
    m = re.search(
        rf"struct DeviceFnTraits<{walker}> \{{.*?HAS_RESOLVE = (\w+);", device_fns["header"], re.S)
    assert m and m.group(1) == ("true" if has else "false")
    if has:
        assert "check_connect" not in body and "__cc" in body
        assert f"bool lazy_resolve({walker}* walker" in device_fns["header"]
