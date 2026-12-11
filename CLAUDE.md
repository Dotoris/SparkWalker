# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

FlexiWalker (EuroSys '26) is a GPU framework for *dynamic* random walks, built on the FlowWalker runtime (so the CMake project and binary are still named `flowwalker`). It has two halves:

1. **Compile-time pipeline** (Python + Clang/LLVM 17 tools) that analyzes the walker classes in `include/app.cuh` and generates specialized CUDA headers into `include/generated/`.
2. **CUDA runtime** (`src/`, `include/`) that compiles those headers in and runs the walks. At startup it profiles the rejection-sampling and reservoir-sampling kernels and uses the resulting cost ratio to pick a kernel per node at runtime. Walkers flagged `ERVS_ONLY` skip that choice and always use reservoir sampling.

The toolchain (CUDA 12.1, LLVM/Clang 17, gflags, nlohmann_json) is expected to come from the Docker image in `docker/Dockerfile`. `docker/run_command.sh <cmd>` runs one command inside it. Data is mounted at `/data` from `$FLEXIWALKER_DATA`.

## Commands

```bash
# Generate include/generated/*.cuh. Required before the first build and after any change to
# include/app.cuh, config/graph_fields.config, tools/, or pipeline/.
python3 run_pipeline.py              # incremental (skips up-to-date stages; Clang/LLVM tools rebuilt only when their sources change)
python3 run_pipeline.py --clean      # wipe artifacts/, include/generated/, and every build/ + output/ dir in the repo, then rebuild
python3 run_pipeline.py --force      # re-run all stages
python3 run_pipeline.py --stage type --verbose   # run only stages whose name contains "type"
python3 run_pipeline.py --list-stages

# Build the runtime -> build/bin/flowwalker
mkdir -p build && cd build && cmake .. && make -j

# Run the shipped walkers on one dataset (run from the repo root; the script cds into build/)
scripts/run_templ_one.sh <gpu_id> <dataset>    # e.g. 0 com-youtube; config from config/graphs/<dataset>.config
./build/bin/flowwalker --config config/graphs/wiki-Vote.config --all --Node2vec   # single walker

# Tests (pytest.ini sets testpaths=tests and --strict-markers)
python3 -m pytest tests/compiler/ -v           # no GPU needed; golden + analyzer regression tests
python3 -m pytest tests/e2e/ -v                # builds the binary, runs the 5 walkers on wiki-Vote; skipped without nvidia-smi
python3 -m pytest 'tests/compiler/test_golden.py::test_generated_file_matches_golden[walker_traits.cuh-Node2vec]' -v
python3 -m pytest tests/compiler/test_golden.py --update-golden   # regenerate snapshots, then review `git diff tests/compiler/golden/`

# Lint / format (run from lint/)
cd lint && make lint      # cpplint over src/ and include/
cd lint && make format    # clang-format (Google style, 80 cols, see .clang-format)
```

The compiler tests run `run_pipeline.py --clean` against the **live** repo. The fixture in `tests/conftest.py` backs up `include/generated/` and `artifacts/` and restores them afterwards. Don't run the pipeline by hand while those tests are running. Also note that `--clean` deletes the top-level `build/`, so a rebuild is needed after the tests run.

## Pipeline architecture

`run_pipeline.py` runs these stages in order. Each is a `PipelineStage` subclass in `pipeline/stages/` that declares its `dependencies`/`outputs`. All paths are centralized in `pipeline/config.py`.

1. **DummyGenerator** writes stub `graph.cuh`/`gpu_graph.cuh` (from `tools/codegen/templates/pre/`) and empty placeholder headers, so `app.cuh` compiles before the real code exists.
2. **MetadataExtractor** (`tools/clang/metadata-extractor`, Clang AST) extracts walker classes, methods, and ctor params into `artifacts/walker_metadata.json`.
3. **TemplateGenerator** emits `artifacts/walker_template.cu`, which instantiates every walker for analysis.
4. **LLVMAnalyzer** compiles that file to IR with `-DLLVM_ANALYSIS` (which makes `LLVM_CTOR` `__host__ __device__`) and runs the passes in `tools/llvm/analyzer` (complexity, return, synchronization, update). Output goes to `artifacts/llvm_analysis.json`.
5. **TypeExtractor** (`tools/clang/type-analyzer`) handles type and field-usage analysis plus **monotonicity rewriting** (`MonotonicityRewriter`). Where it can, it rewrites `graph->field[idx]` to `field_MAX`/`_MIN` so that `get_max_weight` runs in O(1) per vertex. If it can't, it records a `fallback_reason`, which leads to `ERVS_ONLY`. Output goes to `artifacts/type_analysis.json`. Its depth/branch budget is defined both in `pipeline/config.py` and in `MonotonicityRewriter`, and the two must stay in sync.
6. **GraphFieldDetectorStage** parses `config/graph_fields.config` (via `pipeline/graph_config_parser.py`) into `artifacts/graph_fields.json`.
7. **CodeGenerator** renders the Jinja2 templates in `tools/codegen/templates/post/` into `include/generated/{graph,gpu_graph,fill_dummy,get_max_weight,get_sum_weight,walker_traits}.cuh`.

Everything in `include/generated/` and `artifacts/` is gitignored and must never be hand-edited. To change generated code, edit the templates or the analyzers.

The full compiler contract is in `docs/WALKER_API.md` § "Compiler contract": the `graph_fields.config` syntax `field[Walkers] = source:dtype:scope[:init][:preprocess=max,min,sum]`, the monotonicity rules, the canonical-index requirement, and the triggers for the eRVS-only fallback.

## Runtime architecture

- `include/app.cuh` holds the user walker classes, which derive from `WalkerMeta`. A walker must define `get_weight(Task*, int)`. `is_stop`/`update` are optional. The generated `fill_dummy`/`get_max_weight`/`get_sum_weight` headers are included at the bottom of the file (only when `LLVM_ANALYSIS` is not defined).
- `include/walker.cuh` contains the kernels: `walker_select_algo` (per-node choice between rejection and reservoir sampling, warp-synchronous), `walker_ervs_only`, and the profiling kernels. `include/sampler.cuh` contains the sampling primitives.
- `src/main.cu` handles gflags definitions, graph loading (`graph_config.cuh` reads `config/graphs/*.config` at runtime), and multi-GPU setup. `src/walk.cu` uses `generated/walker_traits.cuh` to dispatch on the walker type.

## Adding a walker (manual steps, nothing auto-generated yet)

1. Add the class to `include/app.cuh` (starter: `docs/WALKER_TEMPLATE.cuh`), then run the pipeline.
2. Add `DEFINE_bool(MyWalker, ...)` in `src/main.cu` **and** `DECLARE_bool(MyWalker)` at the top of `src/walk.cu`. Without the declaration you get a link error.
3. Add an else-if branch to **all three** dispatch chains in `src/walk.cu`: `profile_current_walker()` (`profile_kernels<>`), `walk_test()` (`run_walker_test<>`), and `walk_batch()` (`run_walker<>`). `--all` uses `walk_batch`. Param-passing examples are in `docs/WALKER_API.md` §5.
4. If the walker needs extra graph arrays, declare them in `config/graph_fields.config` and add the file paths to each `config/graphs/<dataset>.config`.
5. Tests: add the walker to `SHIPPED_WALKERS` in `tests/compiler/conftest.py` and to `WALKERS` in `tests/e2e/test_walkers.py` (`"fixed"` or `"probabilistic"`), run `--update-golden`, and review the diff. Add it to `WALKERS` in `scripts/run_templ_one.sh` as well.

New eRVS-fallback regression cases go in `tests/compiler/fixtures/ervs_test_walkers.cuh`, with a matching entry in `ERVS_CASES` in `test_ervs_fallback.py`.

## Data

Graphs are CSR binaries (`<name>_xadj.bin`, `_edge.bin`, `_label.bin`, `_weight.bin`) produced by `data/EdgeListToCSR.cpp`. The format and download/convert steps are in `data/README.md`. Shipped configs point at `/data/...`. The e2e tests use `tests/e2e/fixtures/wiki-Vote-test.config`, which points at the repo's own `data/wiki-Vote_*.bin`.
