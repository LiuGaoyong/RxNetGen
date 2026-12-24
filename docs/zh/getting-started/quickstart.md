# 快速上手

`rxnetgen` 围绕同一套持久化键图索引的 `ReactionNetwork` 提供两种核心运行模式：

- **`run_type=otfkmc`**：非晶格实时动力学蒙特卡洛（OTF-KMC），每步推进单个原子构型，并将全部工作进程投入当前结构的深度事件探索与并行有限差分振动计算。
- **`run_type=rxngen`**：反应网络自动生成，以波次（`wave`）或流式（`streaming`）调度跨多个未探索前沿中间体并行拓展整个反应网络。

## 查看解析后的默认配置

查看任意计算器与初始体系对应的完整 Hydra/OmegaConf 配置树：

```bash
uv run rxnetgen-config calculator=emt atoms=octahedron
```

## 运行首个 OTF-KMC 模拟

使用 EMT 势函数、原生 Lanczos 鞍点搜索、定值指前因子、热可达窗口（TAW）剪枝、Method A 局域鞍点回收与精确 MCAMC 超势阱逃逸运行八面体纳米团簇 OTF-KMC：

```bash
uv run rxnetgen-run \
  calculator=emt \
  atoms=octahedron \
  run_type=otfkmc \
  parallel=auto \
  outputs=./kmc_out \
  event.temperature=500 \
  event.check_frequency=false \
  event.prefactor_mode=fixed \
  exploration.taw_kbt=15.0 \
  exploration.taw_buffer_kbt=3.0 \
  saddle.method=lanczos \
  geometry.steric_clash_check=true \
  recycling.mode=rmsd_triggered \
  recycling.cluster_cutoff_radius=-1.0 \
  superbasin.scheme=mcamc
```

## 自动生成固定底物反应网络（`run_type=rxngen`）

在固定金属/合金底物表面自动探索基元反应网络时，启用 `run_type=rxngen` 与 `substrate.fix_mode`：

```bash
uv run rxnetgen-run \
  calculator=emt \
  run_type=rxngen \
  parallel=auto \
  substrate.fix_mode=from_atoms \
  substrate.use_rigid_substrate_key=true \
  rxngen.frontier_mode=wave \
  outputs=./rxngen_out
```

## 检视已存储的反应网络

直接汇总输出目录中的态数量、基元反应与能垒分布：

```bash
uv run rxnetgen-network ./kmc_out
```

继续阅读：

- 了解全部 Hydra 配置分组与 CLI 覆盖项：[命令行与 Hydra 配置](cli-and-config.md)
- 深入了解速率模型、量子隧穿与细致平衡：[基元事件、速率模型与热力学](../user-guide/events-and-kinetics.md)
