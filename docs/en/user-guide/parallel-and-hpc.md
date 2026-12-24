# Parallelism & Multi-Node HPC

`rxnetgen.parallel` wraps `arrayff.parallel` behind a single unified runner
architecture (`Serial`, `Multiprocessing`, `Ray`, `Dask`, `Dask-MPI`, and
native `MPI`), maintaining a strict **single-writer rule**: only the driver
process mutates `ReactionNetwork` storage while persistent worker pools execute
stateless/cached compute tasks.

## Automatic Backend Resolution (`parallel=auto`)

By default (`parallel=auto`), `resolve_rxnetgen_parallel` selects the optimal
backend automatically without requiring manual edits between laptops and Slurm
clusters:

1. **Multi-rank MPI launch** (`mpi4py` installed and `mpirun`/`srun` world size
   $\ge 2$): automatically selects native RDMA **`mpi`**
   (`MPIWorkerPoolSession`), running Rank 0 as the single-writer driver and
   Ranks `1..N-1` as persistent `_RxNetComputeWorker` processes with
   non-blocking `MPI_Isend` / `Mprobe` and hierarchical `MPI_Bcast`.
2. **Workstation / single-rank launch** (`world_size <= 1` or `mpi4py` absent):
   automatically selects local multicore **`multiprocessing`**
   (`LocalWorkerPool` with fast parallel two-phase boot) without ever calling
   `MPI_Init()`.

Multi-GPU nodes automatically pin workers round-robin via
`CUDA_VISIBLE_DEVICES`.

## Differentiated Scheduling: `otfkmc` vs. `rxngen`

`rxnetgen 0.1` explicitly separates the parallel work distribution of its two
core workloads:

- **`run_type=otfkmc` (single-state depth)**: every KMC step focuses on one
  active atomic configuration. All $P$ workers explore that state concurrently
  and collaborate on parallel finite-difference Hessian rows
  (`run_parallel_vib_on_pool`) when evaluating harmonic vibrations.
- **`run_type=rxngen` (multi-state frontier breadth)**: distributes active
  undiscovered frontier states across workers (`rxngen.frontier_mode=wave` or
  `streaming`) with depth, energy-window, and branch-factor pruning guardrails
  to prevent combinatorial explosion.

## Multi-Node Slurm HPC Launch

```bash
#!/bin/bash
#SBATCH -J rxnetgen-hpc
#SBATCH -p <partition>
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
#SBATCH -t 02:00:00

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Native RDMA MPI (auto-selected when parallel=auto under mpirun -np >= 2)
mpirun -np "$SLURM_NTASKS" rxnetgen-run \
  calculator=emt run_type=otfkmc parallel=auto \
  exploration.batch_size=64 outputs=./kmc_mpi_out

# Or Dask-MPI across high-speed interconnect (IPoIB / RoCE)
mpirun -np "$SLURM_NTASKS" rxnetgen-run \
  calculator=emt run_type=otfkmc parallel=dask-mpi \
  parallel_workers=0 parallel_interface=ib0 \
  exploration.batch_size=64 outputs=./kmc_dask_out
```

### Measured Scaling Guidelines (1–4 Nodes, 128-Core NUMA Slurm)

On `Cu(111) + Cu` adatom (Lanczos/EMT, `OMP/OPENBLAS_NUM_THREADS=1`):

- **Single-node `multiprocessing` (60 workers)**: two-phase boot + lazy imports
  cut pool init from `139.2 s` to **`4.95 s`** (**28.1×**), achieving
  `27.9 dimers/s` (`27.5 s` wall time — matching single-node `dask-mpi`).
- **Multi-node `dask-mpi` (2–4 nodes, 126 workers)**: scaling
  `maxtry/batch_size` from `128/32` to `256/64` raises throughput from `38` to
  **`58.2–59.4 dimers/s`** (**~89–90% weak-scaling efficiency** across 4
  nodes, with Rank-1 driver overhead `< 5%`).
- **Best practices**: keep `exploration.batch_size >= 0.5 * n_workers`, pin
  BLAS/OpenMP threads to `1`, and pass `parallel_interface=<ib_or_roce>` on
  multi-node Dask-MPI jobs.
