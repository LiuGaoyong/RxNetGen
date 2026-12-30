# 命令行与 Hydra 配置

`rxnetgen` 提供三个命令行入口，由 `rxnetgen.config` 中的 Hydra/OmegaConf 结构化数据类统一驱动：

| 命令 | 入口模块 | 核心用途 |
| --- | --- | --- |
| `rxnetgen-config` | `rxnetgen.config:print_config` | 解析并打印生效的完整 YAML 配置 |
| `rxnetgen-run` | `rxnetgen.runner:run` | 在统一并行引擎上启动 `otfkmc` 或 `rxngen` |
| `rxnetgen-network` | `rxnetgen.network:main` | 检视、汇总并查询持久化的 `ReactionNetwork` |

## 配置分组一览

所有参数均可通过 Hydra 配置组（`atoms=`、`bonds=`、`calculator=`）或命令行点号路径覆盖：

| 配置分组 | 对应数据类 | 负责范围 |
| --- | --- | --- |
| `site` | `SiteConfig` | 局域反应团簇提取（`method=distance|hop`、`env_threshold`、`max_moved_threshold`） |
| `geometry` | `GeometryConfig` | ITLEE 几何等价容差（`tolerance`、`allow_reflection`、`relax_coordination`、`delta_halving`、`steric_clash_check`） |
| `exploration` | `ExplConfig` | 搜索粒度（`cluster`/`system`）、停止准则、`batch_size`、IP-SPS、TAW（`taw_kbt`、`taw_buffer_kbt`） |
| `event` | `EventConfig` | 数据库格式、`reuse_mode`（`subgraph`/`graph`）、`simplified_threshold`（启动前晶胞面间距预检）、`check_frequency`、`prefactor_mode`、`tunneling_mode` |
| `saddle` | `SaddleConfig` | 鞍点后端（`ase_dimer`、`lanczos`、`gpr_dimer`、`artn`）、平移器（`lbfgs`、`fire`、`rfo`）、`gpr_max_dof` |
| `recycling` | `RecyclingConfig` | 按需局域鞍点回收（`mode`、`active_radius`、`cluster_cutoff_radius`、`recompute_vib`、连通性校验） |
| `superbasin` | `SuperbasinConfig` | 快慢事件超势阱加速（`scheme=none|askmc|reaction_scaling|mcamc`、`mcamc_grouping`、状态持久化） |
| `opt` | `OptConfig` | 结构优化与 NEB 收敛阈值 |
| `adsorption_search` | `AdsorptionSearchConfig` | 直接复用 `Adsorption 0.4` 的采样阶梯、旋转异构体、位点约化与局域 BLISS 配置 |
| `substrate` | `SubstrateConfig` | 固定底物催化（`fix_mode`、`use_rigid_substrate_key`、`allow_adsorbate_substrate_bond_changes`） |
| `rxngen` | `RxnGenConfig` | 前沿并行调度（`frontier_mode=wave|streaming`）与深度/能量/分支剪枝护栏 |
| `uncertainty` | `UncertaintyConfig` | 机器学习势系综不确定度阈值与 OOD 结构隔离 |

## 高频命令行覆盖参数

| 参数键 | 默认值 | 说明 |
| --- | --- | --- |
| `parallel` | `auto` | `auto`、`serial`、`multiprocessing`、`ray`、`dask`、`dask-mpi` 或 `mpi` |
| `exploration.stopping_rule` | `legacy` | `legacy`、`batch_plateau`、`fixed_budget`、`good_turing` 或 `rate_weighted` |
| `exploration.taw_kbt` | `-1.0` | 热可达窗口宽度（单位 $k_B T$，`<= 0` 表示关闭） |
| `event.prefactor_mode` | `harmonic_tst` | `harmonic_tst`、`fixed`、`lazy_harmonic` 或 `vineyard` |
| `saddle.method` | `ase_dimer` | `ase_dimer`、`lanczos`、`gpr_dimer` 或 `artn` |
| `recycling.mode` | `off` | `off`、`rmsd_triggered`、`top_k` 或 `all` |
| `superbasin.scheme` | `none` | `none`、`askmc`、`reaction_scaling` 或 `mcamc` |

!!! tip "向后兼容的默认配置"
    所有高级特性（`taw_kbt`、`saddle.method`、`steric_clash_check`、`recycling.mode`、`superbasin.scheme`、`uncertainty`）均默认保持基线设定，除非显式启用，否则不会改变既有算例的数值口径。
