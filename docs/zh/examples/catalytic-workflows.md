# 催化体系工作流

## 固定底物表面催化：`PdZn-MSR` 与 `Pd2Cu-CO2-Ethanol`

`examples/PdZn-MSR/`（有序 $L1_0$ `PdZn(111)`）与 `examples/Pd2Cu-CO2-Ethanol/`（有序 `Pd2Cu(110)`）演示如何在固定催化底物平板的前提下自动探索多步反应网络并开展非晶格 KMC 模拟：

- **固定平板配置要点**：
  - 设置 `substrate.fix_mode=from_atoms`（或 `all` / `z_below`）锁定底物坐标，确保反应应用期间底物零漂移（`0.0 Å`）；
  - 开启 `substrate.use_rigid_substrate_key=true`，利用 `GraphAtoms.SubstrateReference` 加速状态重访判定；
  - 开启 `substrate.allow_adsorbate_substrate_bond_changes=true`，完整记录表层合金位点上的化学吸附与裂解成断键。
- **同体系双模式互补**：
  - 先通过 `run_type=rxngen`（配合 `rxngen.frontier_mode=wave` 或 `streaming`）在前沿状态上广度枚举中间体及竞争的 C–O / C–H / C–C 通道；
  - 再通过 `run_type=otfkmc`（可按需启用 `superbasin.scheme=mcamc` 或 `reaction_scaling`）运行有限温度非晶格动力学轨迹，或借助 `export_to_pykmclib` 导出机理至 `pykmclib`。

## 动态纳米颗粒演化：`Pd-Cluster` 与 `PdAu-Cluster`

针对反应条件下发生表面重构与合金偏析的纳米团簇：

- 保持默认 `substrate.fix_mode=none`，使金属扩散、棱角–平台迁移与元素偏析事件同表面反应一并被探索和采样；
- 启用 `geometry.tolerance > 0`（ITLEE）配合 `geometry.delta_halving=true` 及 `recycling.mode=rmsd_triggered`，防止晶面重构引起局域近似偏差；
- 挂载 `rxnetgen.analysis.dynamics.DynamicEvolutionObserver`，实时记录广义配位数（GCN）、表面偏析分数、Warren–Cowley 短程有序度与 Steinhardt $Q_4/Q_6$ 序参量。

## 后处理分析与机理导出

```python
from rxnetgen.analysis import (
    build_reaction_graph,
    export_network_json,
    find_bottleneck_pathways,
    recalculate_rate_table,
)
```

在 `rxngen` 或 `otfkmc` 任务结束后，可利用 `recalculate_rate_table` 扫描多组 $(T, P)$ 工况，经由 `find_bottleneck_pathways` 提取决速主路径，调用 `solve_steady_state_mkm` 求解稳态微动力学，并通过 `hierarchical_bayesian_variance_decomposition` 量化能垒误差对 TOF 与选择性的传播影响。
