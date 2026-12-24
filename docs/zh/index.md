# RxNetGen 中文文档

**面向多相催化的反应网络自动探索与非晶格动力学蒙特卡洛（OTF-KMC）模拟框架。**

`rxnetgen` 在运行过程中通过最小本征模鞍点搜索与 NEB 路径计算实时发现表面反应、体相扩散、分子吸附与脱附事件，将其存入基于化学键图索引的可复用反应网络，并支持**非晶格 OTF-KMC 模拟**（`run_type=otfkmc`）与**反应网络自动生成**（`run_type=rxngen`）两种模式。本库直接构建于 [`GraphAtoms`](https://liugaoyong.github.io/GraphAtoms/)（`>=4.2.0`）、[`ArrayFF`](https://liugaoyong.github.io/ArrayFF/)（`>=0.4.1`）与 [`Adsorption`](https://liugaoyong.github.io/Adsorption/)（`>=0.4.0`）之上。

<div class="grid cards" markdown>

-   :material-chemical-weapon:{ .lg .middle } **基元事件、速率模型与热力学**

    ---

    表面反应与 Eley–Rideal 反应、基于 `IdealGasThermo` 的吸附/脱附细致平衡、Wigner/Eckart 量子隧穿、谐振/Vineyard/定值指前因子与多构象通道保留（`#p1`）。

    [:octicons-arrow-right-24: 基元事件、速率模型与热力学](user-guide/events-and-kinetics.md)

-   :material-compass-rose:{ .lg .middle } **多引擎鞍点搜索与自适应停止**

    ---

    内置四大鞍点搜索后端（`ase_dimer`、带 RFO/L-BFGS/FIRE 的 `lanczos`、`gpr_dimer` 与 `artn`）、Voronoi 引导 `BatchedNEB` 体相扩散、热可达窗口（TAW）与速率加权 Good–Turing 停止准则。

    [:octicons-arrow-right-24: 探索策略、鞍点搜索与停止准则](user-guide/exploration-and-saddles.md)

-   :material-layers-outline:{ .lg .middle } **固定底物、鞍点回收与超势阱加速**

    ---

    原生支持固定底物表面催化（`substrate.*`，零底物漂移与 `SubstrateReference` 快速键）、Method A/B 按需局域鞍点回收，以及 `askmc`、`reaction_scaling` 与精确 `mcamc` 超势阱逃逸加速。

    [:octicons-arrow-right-24: 固定底物、鞍点回收与超势阱加速](user-guide/fixed-substrate-and-recycling.md)

-   :material-server-network:{ .lg .middle } **自动并行 HPC 与科学后处理**

    ---

    默认 `parallel=auto`（工作站本地多核，`mpirun`/`srun` 下自动切换原生 RDMA `mpi`），统一 6 后端运行器、多 `(T, P)` 路径分析、MKM/DRC/贝叶斯不确定度量化与动态催化演化观测量。

    [:octicons-arrow-right-24: 自动并行与多节点 HPC 扩展](user-guide/parallel-and-hpc.md)

</div>

## 快速安装

```bash
pip install rxnetgen                 # 核心反应网络与 OTF-KMC
pip install "rxnetgen[mpi]"          # 原生 RDMA MPI 后端（mpi4py）
pip install "rxnetgen[dask-mpi]"     # 多节点 Slurm Dask-MPI 后端
pip install "rxnetgen[ray]"          # Ray 分布式后端
pip install "rxnetgen[nequip]"       # NequIP 机器学习势计算器
```

## 催化计算生态定位

`RxNetGen` 串联了完整的自动化催化模拟技术栈：直接复用 `Adsorption` 生成吸附位点与分子位姿，依托 `GraphAtoms` 提供化学键图、`CatalogMatcher`、ITLEE 几何等价与数据库持久化，并由 `ArrayFF` 提供统一多后端 HPC 并行、`BatchedNEB` 与势函数支持：

```mermaid
flowchart LR
    A["ArrayFF（势函数 · BatchedNEB · 并行引擎）"] --> R["RxNetGen（反应网络 · OTF-KMC · UQ）"]
    G["GraphAtoms（化学键图 · CatalogMatcher · ITLEE · DB）"] --> R
    AD["Adsorption（位点 · 旋转异构体 · 采样阶梯 · 局域 BLISS）"] --> R
    A --> AD
    G --> AD
```
