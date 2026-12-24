# 固定底物、鞍点回收与超势阱加速

真实催化模拟横跨刚性平板表面反应与动态纳米颗粒/氧化物重构两大场景，并常伴随跨越数个数量级的快慢事件时间尺度分离。`rxnetgen 0.1` 为此提供三项核心机制。

## 原生固定底物表面催化（`substrate.*`）

针对金属或氧化物平板底物原子固定（或分层约束）、仅吸附质发生扩散与化学反应的体系：

- **五种约束模式（`substrate.fix_mode`）**：
  - `from_atoms`：直接沿用输入结构已挂载的 `FixAtoms`；
  - `all`：固定全部洁净底物原子；
  - `z_below`：固定 $z$ 坐标低于指定截断值的底物原子；
  - `indices`：显式指定固定原子索引列表；
  - `none`：全原子可动（默认）。
- **零漂移刚性平板保证**：
  - 0 自由度洁净平板走单点快路径，跳过冗余结构优化；
  - 固定平板上的鞍点探索自动保留吸附质 1-hop 自由度；
  - 事件应用严格保证底物坐标 `0.0 Å` 零漂移；
  - 开启 `substrate.use_rigid_substrate_key=true` 后自动采用微秒级 `GraphAtoms.SubstrateReference` $O(1)$ 状态键，配合 `allow_adsorbate_substrate_bond_changes=true` 精确追踪化学吸附成断键。

## 局域近似护栏与按需鞍点回收

在拥挤覆盖度或动态重构表面复用历史局域事件时，提供两道物理一致性护栏：

1. **BKL 前空间碰撞过滤（`geometry.steric_clash_check=true`）**：剔除经 Kabsch 映射后与周边原子距离小于共价半径和 `steric_clash_scale` 倍的冲突候选事件。
2. **按需局域鞍点回收（`recycling.mode`）**：在当前真实原子环境下对匹配鞍点重新收敛（`off`、`rmsd_triggered`、`top_k` 或 `all`），并由 LRU 缓存加速：
   - **Method A**（`cluster_cutoff_radius <= 0` 或 `inf`，默认 `-1.0`）：在完整 `System` 上对 `recycling.active_radius` 以外施加 `FixAtoms` 后重收敛；
   - **Method B**（`0 < cluster_cutoff_radius < inf`）：切出非周期性局域超团簇执行局域评估；
   - 默认通过热力学循环电子能修正更新速率（启用 `recycling.recompute_vib=true` 则重新计算局域谐振频率）；
   - 可选 `verify_connectivity`（$\pm$ FIRE 双向淬火验证）与 `verify_product_graph`（应用后产物子图拓扑核验与受限重采样）杜绝静默拓扑偏离。

## 快慢事件超势阱加速（`superbasin.scheme`）

低能垒表面扩散或构象翻转易使标准 BKL 陷入高频往返震荡。`SuperbasinManager` 提供三种互补加速方案，并将状态持久化至 `superbasin.json` 支持断点续算：

| 方案 | 算法机制与适用场景 |
| --- | --- |
| `none`（默认） | 标准精确 Bortz–Kalos–Lebowitz（BKL）动力学。 |
| `askmc` | 加速超势阱 KMC：对势阱内正逆反应速率施加对称阻尼、维持时间尺度分离下界（`askmc_gamma`），可选能垒上限，并在逃逸后重置。 |
| `reaction_scaling` | 针对不同表面构型间的催化准平衡反应通道缩放，特别适合快速吸附质表面扩散。 |
| `mcamc` | 精确吸收马尔可夫链超势阱逃逸（`MCAMCJump`）：解析求解瞬态子空间上的平均首次逃逸时间与出口概率分布，并将全部开放体系气相吸附/脱附通道严格设为吸收出口以保证气相化学计量守恒。 |
