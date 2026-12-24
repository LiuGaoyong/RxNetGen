# 探索策略、鞍点搜索与停止准则

在每一轮探索阶段，`rxnetgen` 提取待探索的表层局域团簇（或完整体系），并行发起最小本征模鞍点搜索、可选体相 NEB 搜索与基于 `Adsorption 0.4` 的自动吸附构型搜索，并依据统计学停止准则收敛退出。

## 四大原生鞍点搜索后端（`saddle.method`）

| 后端 | 算法实现 | 核心优势 |
| --- | --- | --- |
| `ase_dimer`（默认） | ASE `DimerControl` + `MinModeAtoms` | 经典稳健基线，兼容全部 ASE 计算器。 |
| `lanczos` | 纯 NumPy/SciPy 无矩阵 Lanczos 最小本征模搜索，支持 `lbfgs`、`fire` 或信赖域 `rfo`（`lanczos_translator=rfo`）平移与中心差分精修 | 轻量快速，避免 Dimer 有限差分旋转漂移。 |
| `gpr_dimer` | 导数增强高斯过程代理模型（`DerivativeGP`）配精确势能面核验、信赖域/方差护栏，且当 `3 * n_free > saddle.gpr_max_dof` 时自动回退 Lanczos | 在中等自由度活性子空间上显著降低 DFT/MLIP 受力评估次数。 |
| `artn` | Activation-Relaxation Technique nouveau（ARTn / r-ARTn），结合平滑重定向、热启动 Lanczos、自适应特征向量爬坡与渐进垂直 FIRE 弛豫 | 在无序/合金等复杂局部极小势能面上具备优异逃逸稳健性。 |

当开启体相/次表层扩散探索（`allow_explore_bulk=true`）时，基于 Voronoi 空隙引导的 NEB 搜索由 `ArrayFF` `BatchedNEB` 加速执行。

## 直接集成 `Adsorption 0.4`

气相吸附候选生成（`rxnetgen.utils.adsorption`）直接复用 `adsorption >= 0.4` 能力：

- 通过 `GraphAtomsSites(reduce_method="bliss", exclude_adsorbate_atoms=True)` 枚举对称约化空位；
- 通过 `RotamerEnsemble(dihedrals="auto")` 生成杂化感知的柔性分子构象；
- 通过 `Sampling.from_ladder` 控制等角覆盖度网格；
- 在调用 MLIP/DFT 优化前执行零 `Atoms` `GeometryFilter`、`AdsorbateStrainFilter` 与 `local_bliss_key` 去重。

## 图复用、`CatalogMatcher` 与 ITLEE 几何等价

`ReactionNetwork` 同时支持局域子图复用（`exploration.search_mode=cluster`、`event.reuse_mode=subgraph`）与全体系同构复用（`search_mode=system`、`reuse_mode=graph`），由 `GraphAtoms.CatalogMatcher` 批量匹配：

- **ITLEE 几何等价容差**（`geometry.tolerance > 0`）：区分键图拓扑相同但三维构型不同的异构体，并辅以滑动窗口 `delta_halving` 防止渐进表面重构导致的误差累积；
- **确定性跨纪元 IP-SPS**（`thetacutoff > 0`、`ip_sps_epoch_lag=true`）：依据冻结历史纪元的已知鞍点方向提前中止重复轨迹，避免并行竞态引入非确定性。

## 自适应停止准则与热可达窗口（TAW）

通过 `exploration.stopping_rule` 选择探索终止条件：

- `legacy`（`LegacyXuWilliamsRule`）：连续命中已知事件的置信计次准则；
- `batch_plateau`（`BatchPlateauRule`）：连续 `plateau_batches` 批次无新事件发现即停止；
- `fixed_budget`（`FixedBudgetRule`）：严格固定试探次数预算；
- `good_turing`（`GoodTuringStoppingRule`）：未观测概率质量上界 $\le \delta$；
- `rate_weighted`（`RateWeightedCoverageRule`）：Boltzmann 速率加权 Good–Turing 未观测逃逸通量上界，内置 Williams (2024) $S = 1$ 小样本保护与逆反应 `hint` 种子。

结合**热可达窗口**（`exploration.taw_kbt`、`taw_buffer_kbt`、`taw_zpe_margin_ev`），可防止动力学上不可达的高能垒事件不断重置停止计数或浪费过渡态/产物振动频率计算。
