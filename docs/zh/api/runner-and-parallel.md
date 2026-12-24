# 运行器、鞍点与并行（`runner` / `utils` / `parallel`）

## 统一运行器（`rxnetgen.runner`）

::: rxnetgen.runner
    options:
      members:
        - run

::: rxnetgen.runner.base.otfkmc
    options:
      members:
        - OTFKMC
        - OTFKMCInfo
        - update_gas_number

::: rxnetgen.runner.base.rxngen
    options:
      members:
        - ReactionNetworkGenerator
        - MatchApplyRecorder

::: rxnetgen.runner.exploration
    options:
      members:
        - ExplorationBase
        - classify_clusters

## 鞍点搜索与吸附集成（`rxnetgen.utils`）

::: rxnetgen.utils.saddle_search
    options:
      members:
        - DerivativeGP
        - lanczos_min_mode
        - call_lanczos_saddle
        - call_gpr_dimer_saddle
        - call_artn_saddle
        - call_saddle_search

::: rxnetgen.utils.adsorption
    options:
      members:
        - generate_adsorption_candidates
        - generate_adsorption_structures

## 并行执行与自动解析（`rxnetgen.parallel`）

::: rxnetgen.parallel
    options:
      members:
        - BACKENDS
        - EXECUTOR_BACKENDS
        - ParallelExecutorABC
        - SerialExecutor
        - MultiprocessingExecutor
        - SharedSystemHandle
        - resolve_rxnetgen_parallel
        - get_executor
        - executor_map
        - get_executor_map
        - pin_worker_threads
