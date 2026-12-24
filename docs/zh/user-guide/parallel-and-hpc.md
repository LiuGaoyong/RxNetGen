# 自动并行与多节点 HPC 扩展

`rxnetgen.parallel` 基于 `arrayff.parallel` 封装统一运行器架构（`serial`、`multiprocessing`、`ray`、`dask`、`dask-mpi` 与原生 `mpi`），并严格坚持**单写者原则**：仅驱动进程修改 `ReactionNetwork` 持久化存储，常驻工作进程池仅执行纯计算与缓存查询任务。

## 自动后端解析（`parallel=auto`）

默认启用 `parallel=auto` 时，`resolve_rxnetgen_parallel` 根据运行环境自动选择最优并行后端，无需在本地工作站与 Slurm 集群间手动改写配置：

1. **多进程 MPI 启动**（已安装 `mpi4py` 且 `mpirun`/`srun` 通信域规模 $\ge 2$）：自动选用原生 RDMA **`mpi`**（`MPIWorkerPoolSession`），Rank 0 担任单写者驱动进程，Rank `1..N-1` 作为常驻 `_RxNetComputeWorker` 通过非阻塞 `MPI_Isend`/`Mprobe` 与分层 `MPI_Bcast` 通信。
2. **本地工作站或单进程启动**（`world_size <= 1` 或未安装 `mpi4py`）：自动选用本地多核 **`multiprocessing`**（采用两阶段并行握手快速拉起的 `LocalWorkerPool`），全程不调用 `MPI_Init()`。

在多 GPU 节点上，系统自动按轮询方式为工作进程绑定 `CUDA_VISIBLE_DEVICES`。

## 差异化任务调度：`otfkmc` 与 `rxngen`

`rxnetgen 0.1` 针对两种科学任务的并行特征采用截然不同的调度策略：

- **`run_type=otfkmc`（单状态深度并行）**：每个 KMC 步聚焦于单个当前构型，将全部 $P$ 个工作进程投入该构型的并行鞍点探索，并在计算谐振频率时通过 `run_parallel_vib_on_pool` 并行分发有限差分 Hessian 位移行。
- **`run_type=rxngen`（多前沿广度并行）**：跨多个尚未探索的前沿中间态并行分发探索任务（`rxngen.frontier_mode=wave` 或 `streaming`），并配深度、能量窗口与分支上限剪枝护栏以控制组合爆炸。

## 多节点 Slurm HPC 启动示例

```bash
#!/bin/bash
#SBATCH -J rxnetgen-hpc
#SBATCH -p <partition>
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
#SBATCH -t 02:00:00

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 原生 RDMA MPI（mpirun -np >= 2 时 parallel=auto 自动选中）
mpirun -np "$SLURM_NTASKS" rxnetgen-run \
  calculator=emt run_type=otfkmc parallel=auto \
  exploration.batch_size=64 outputs=./kmc_mpi_out

# 或经由高速互联（IPoIB / RoCE）运行 Dask-MPI
mpirun -np "$SLURM_NTASKS" rxnetgen-run \
  calculator=emt run_type=otfkmc parallel=dask-mpi \
  parallel_workers=0 parallel_interface=ib0 \
  exploration.batch_size=64 outputs=./kmc_dask_out
```

### 实测多节点扩展经验（1–4 节点，128 核 NUMA Slurm）

基于 `Cu(111) + Cu` 吸附原子（Lanczos/EMT，`OMP/OPENBLAS_NUM_THREADS=1`）实测：

- **单节点 `multiprocessing`（60 进程）**：两阶段并行启动与惰性导入将工作池初始化耗时由 `139.2 s` 压缩至 **`4.95 s`**（**28.1×**），吞吐达 `27.9 dimers/s`（墙钟时间 `27.5 s`，与单节点 `dask-mpi` 持平）。
- **多节点 `dask-mpi`（2–4 节点，126 工作进程）**：将 `maxtry/batch_size` 从 `128/32` 提至 `256/64` 后，吞吐由 `38` 提升至 **`58.2–59.4 dimers/s`**（4 节点弱扩展效率约 **89–90%**，Rank 1 驱动端开销 `< 5%`）。
- **调优建议**：保持 `exploration.batch_size >= 0.5 * n_workers` 避免进程饥饿，固定 BLAS/OpenMP 线程数为 `1`，并在多节点 Dask-MPI 作业中通过 `parallel_interface` 指定高速互联接口。
