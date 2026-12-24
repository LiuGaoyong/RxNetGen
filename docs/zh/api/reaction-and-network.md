# 反应事件与网络存储（`reaction` / `network`）

## 基元事件与速率模型（`rxnetgen.reaction`）

::: rxnetgen.reaction
    options:
      members:
        - EventBase
        - EventInfo
        - ReactionBase
        - Reaction
        - ReactionLH
        - ReactionER
        - Adsorption
        - ActivatedAdsorption
        - Desorption
        - ApplyPayload
        - compute_event_hash
        - compute_tunneling_kappa
        - simplify_rtgp_graphs
        - reaction_automorphism_order
        - count_distinct_reaction_pathways

## 反应网络、停止准则与超势阱（`rxnetgen.network`）

::: rxnetgen.network
    options:
      members:
        - ReactionNetwork
        - MetaData
        - Recorder
        - Scheduler
        - StoppingRule
        - LegacyXuWilliamsRule
        - RateWeightedCoverageRule
        - BatchPlateauRule
        - FixedBudgetRule
        - GoodTuringStoppingRule
        - CoverageStats
        - SuperbasinManager
        - SuperbasinDecision
        - MCAMCJump
        - build_stopping_rule
        - compute_coverage_stats
        - compute_rate_weighted_unseen_bound
