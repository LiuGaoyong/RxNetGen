# Runners, Saddles & Parallel (`runner` / `utils` / `parallel`)

## Unified Runners (`rxnetgen.runner`)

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

## Saddle Search & Adsorption Integration (`rxnetgen.utils`)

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

## Parallel Execution & Auto Resolver (`rxnetgen.parallel`)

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
