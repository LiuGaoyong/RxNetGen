# 示例总览

`RxNetGen` 仓库的 `examples/` 目录涵盖动态纳米颗粒演化与固定底物多相催化两类代表性工作流：

<div class="grid cards" markdown>

-   :material-cube-outline:{ .lg .middle } **`examples/Pd-Cluster/` 与 `PdAu-Cluster/`**

    ---

    全自由度金属与双金属纳米团簇 OTF-KMC 轨迹示例，演示表面扩散、合金偏析与动态配位观测量计算。

-   :material-layers-outline:{ .lg .middle } **`examples/Pd-Surface/`**

    ---

    周期性金属表面反应网络探索，展示局域团簇事件复用与 Slurm HPC 提交模板。

-   :material-molecule:{ .lg .middle } **`examples/PdZn-MSR/`**

    ---

    固定底物有序 $L1_0$ `PdZn(111)` 甲醇水蒸气重整（MSR）工作流，演示 `substrate.fix_mode`、`SubstrateReference` 快速键与直接集成 `Adsorption 0.4` 吸附搜索。

-   :material-flask-outline:{ .lg .middle } **`examples/Pd2Cu-CO2-Ethanol/`**

    ---

    固定底物有序 `Pd2Cu(110)` $\text{CO}_2$ 制乙醇反应网络与 OTF-KMC 案例，结合共吸附、C–C 偶联路径与后处理分析。

</div>

具体运行方式与配置要点请见[催化体系工作流](catalytic-workflows.md)。
