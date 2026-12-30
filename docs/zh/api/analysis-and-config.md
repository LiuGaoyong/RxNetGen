# 科学分析与配置（`analysis` / `config`）

## 路径分析与机理导出（`rxnetgen.analysis`）

::: rxnetgen.analysis.network_analysis
    options:
      members:
        - RateTableRow
        - PathwayResult
        - recalculate_rate_table
        - build_reaction_graph
        - find_bottleneck_pathways
        - prune_dead_end_branches

::: rxnetgen.analysis.export
    options:
      members:
        - export_network_json
        - export_to_pykmclib

## 稳态微动力学、DRC 与贝叶斯 UQ（`rxnetgen.analysis.kinetics_uq`）

::: rxnetgen.analysis.kinetics_uq
    options:
      members:
        - ElementaryStep
        - MKMResult
        - SensitivityResult
        - VarianceDecompositionResult
        - solve_steady_state_mkm
        - compute_campbell_drc_dsc
        - hierarchical_bayesian_variance_decomposition

## 动态催化演化观测量（`rxnetgen.analysis.dynamics`）

::: rxnetgen.analysis.dynamics
    options:
      members:
        - OxideSlowVariables
        - OscillationDiagnostics
        - DynamicEvolutionObserver
        - compute_coordination_and_gcn
        - compute_segregation_fractions
        - compute_warren_cowley_sro
        - compute_steinhardt_q4_q6
        - compute_oxide_slow_variables
        - compute_welch_oscillation_q
        - replay_with_category_ablation

## 结构化配置数据类（`rxnetgen.config`）

::: rxnetgen.config
    options:
      members:
        - Config
        - SiteConfig
        - GeometryConfig
        - ExplConfig
        - EventConfig
        - SaddleConfig
        - RecyclingConfig
        - SuperbasinConfig
        - OptConfig
        - AdsorptionSearchConfig
        - SubstrateConfig
        - RxnGenConfig
        - UncertaintyConfig
        - periodic_cell_heights
        - estimate_first_neighbor_radius
        - recommended_simplified_threshold
        - validate_simplified_threshold_for_structures
