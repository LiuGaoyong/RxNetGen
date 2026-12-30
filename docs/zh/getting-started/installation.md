# 安装指南

`rxnetgen` 要求 **Python 3.12–3.13**，核心依赖包括 `adsorption>=0.4.0`、`arrayff>=0.4.1`、`graphatoms[hdf5,hydra]>=4.2.0`、`ase>=3.28`、`hydra-core>=1.3`、`omegaconf`、`pydantic>=2.10`、`numpy>=2,<3`、`scipy`、`pandas>=2`、`loguru` 与 `typer`。

## 通过 PyPI 安装

```bash
pip install rxnetgen
```

按需安装多节点分布式后端、机器学习势计算器或本地文档构建扩展：

| 可选扩展 | 依赖包 | 适用场景 |
| --- | --- | --- |
| `rxnetgen[mpi]` | `mpi4py>=3.1` | 原生 RDMA `MPIWorkerPoolSession`（`parallel=mpi` 或 `mpirun`/`srun` 下 `parallel=auto` 自动选用） |
| `rxnetgen[ray]` | `ray>=2.52` | Ray 分布式工作池 |
| `rxnetgen[dask]` | `dask`, `distributed` | 独立 Dask 调度器 |
| `rxnetgen[dask-mpi]` | `dask-mpi`, `mpi4py`, `dask`, `distributed` | 多节点 Slurm Dask-MPI 并行 |
| `rxnetgen[nequip]` | `nequip` | NequIP 机器学习势计算器（会引入 PyTorch） |
| `rxnetgen[docs]` | `mkdocs`, `mkdocs-material`, `mkdocs-static-i18n`, `mkdocstrings[python]` | 本地构建中英双语文档站点 |

## 源码开发安装（`uv`）

```bash
git clone https://github.com/LiuGaoyong/RxNetGen.git
cd RxNetGen
uv sync                        # 核心依赖 + dev 组（含 ray、pytest、ruff、pyright）
uv sync --extra nequip         # 附加 NequIP 机器学习势计算器
uv sync --group notebook       # jupyterlab、chemiscope、nglview
uv run pytest -k "not ray_daemon"
```

!!! note "可选分布式后端严格延迟导入"
    即使环境中完全未安装 `ray` 与 `mpi4py`，`import rxnetgen.runner` 与 `import rxnetgen.parallel` 仍可正常执行；且单进程启动时 `parallel="auto"` 绝不会触发 `MPI_Init()`。

## 版本兼容性矩阵

| `rxnetgen` | Python | `adsorption` | `graphatoms` | `arrayff` | 主要变化 |
| --- | --- | --- | --- | --- | --- |
| `0.1.1` | `3.12–3.13` | `>=0.4.0` | `>=4.2.0` | `>=0.4.1` | 晶胞截断半径启动预检、严格宿主配位匹配、对数域量子隧穿、按陪集超势阱/鞍点回收、守恒不变量刚性 MKM 与无偏随机效应 ANOVA UQ |
| `0.1.0` | `3.12–3.13` | `>=0.3.3` | `>=4.2.0` | `>=0.4.1` | 直接复用 `Adsorption 0.4`、固定底物催化、`parallel=auto`、OTF-KMC/RxnGen 差异化并行调度、`rxnetgen.analysis` |
| `0.0.2` | `3.12–3.13` | `0.3.3` | `4.1.0` | `0.2.0–0.3.0` | 首次集成 `adsorption` 与 `graphatoms 4.1` |
| `0.0.1` | `3.12–3.13` | — | `3.0.0–3.1.1` | `0.0.1–0.1.0` | 初始版本（尚未引入 `adsorption`） |
