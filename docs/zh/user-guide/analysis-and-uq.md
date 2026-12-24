# 后处理分析、不确定度量化与动态演化

`rxnetgen.analysis` 将探索得到的原始反应网络与 OTF-KMC 轨迹转化为机理主路径、稳态微动力学预测、误差方差分解与动态催化剂演化诊断指标。

## 多 `(T, P)` 路径分析与机理导出

- **`recalculate_rate_table`**：直接基于已存储的能量与振动信息在任意 $(T, P_i)$ 网格上重算正逆基元速率，无需重新搜索鞍点。
- **`build_reaction_graph` 与 `find_bottleneck_pathways`**：构建有向反应网络图，并利用 Dijkstra / Yen $k$ 短路算法提取目标反应物至产物之间的决速瓶颈路径。
- **`prune_dead_end_branches`**：剪除动力学不连通或无产出的死胡同支路。
- **`export_network_json` 与 `export_to_pykmclib`**：导出通用 JSON 机理文件，或直接生成可在 `pykmclib` 中运行的晶格 KMC 机理脚本。

## 稳态微动力学（MKM）、Campbell DRC/DSC 与贝叶斯 UQ

`rxnetgen.analysis.kinetics_uq` 连接自动反应网络探索与平均场微动力学及误差传播分析：

- **`solve_steady_state_mkm`**：基于 `ElementaryStep` 速率表执行刚性 ODE/代数稳态求解，输出稳态表面覆盖度与转换频率（TOF）。
- **`compute_campbell_drc_dsc`**：计算各过渡态与中间体的 Campbell 速率控制度（$X_{\mathrm{RC}, i}$）与选择性控制度（$X_{\mathrm{SC}, i}$）。
- **`hierarchical_bayesian_variance_decomposition`**：传播带相关性的 DFT/MLIP 泛函误差（全局系统偏移 + 物种相关误差 + 独立基元步误差），分解 TOF 与选择性的方差来源并定量刻画竞争路径间的误差抵消效应。

## 动态催化剂演化观测量与 MLIP OOD 隔离

面向反应条件下发生重构的纳米颗粒、偏析合金与可还原氧化物，`rxnetgen.analysis.dynamics` 沿 OTF-KMC 轨迹定量追踪结构慢变量：

- **配位与合金有序度**：`compute_coordination_and_gcn`（配位数 CN 与广义配位数 GCN）、`compute_segregation_fractions`（表面偏析分数）、`compute_warren_cowley_sro`（Warren–Cowley 短程有序参数）与 `compute_steinhardt_q4_q6`（Steinhardt 键取向序参量）。
- **氧化物与自持振荡诊断**：`compute_oxide_slow_variables`（氧空位与氧化还原慢变量）与 `compute_welch_oscillation_q`（Welch 功率谱品质因子 $Q$，用于刻画自主化学振荡）。
- **因果消融回放**：`DynamicEvolutionObserver` 在线记录演化观测量，`replay_with_category_ablation` 通过选择性屏蔽特定事件类别（如金属扩散 vs. 表面反应）解析结构演化反馈环路。
- **机器学习势 OOD 隔离（`uncertainty.*`）**：在探索中实时监测系综力/能量不确定度，自动隔离分布外结构供主动学习 DFT 补标。
