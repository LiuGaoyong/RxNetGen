# Reaction & Network (`reaction` / `network`)

## Elementary Events & Kinetics (`rxnetgen.reaction`)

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

## Reaction Network, Stopping & Superbasins (`rxnetgen.network`)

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
