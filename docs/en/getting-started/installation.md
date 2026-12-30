# Installation

`rxnetgen` requires **Python 3.12–3.13** and depends on `adsorption>=0.4.0`,
`arrayff>=0.4.1`, `graphatoms[hdf5,hydra]>=4.2.0`, `ase>=3.28`,
`hydra-core>=1.3`, `omegaconf`, `pydantic>=2.10`, `numpy>=2,<3`, `scipy`,
`pandas>=2`, `loguru`, and `typer`.

## From PyPI

```bash
pip install rxnetgen
```

Optional extras unlock distributed HPC execution, machine-learned potentials,
and bilingual documentation builds:

| Extra | Packages | Use Case |
| --- | --- | --- |
| `rxnetgen[mpi]` | `mpi4py>=3.1` | Native RDMA `MPIWorkerPoolSession` (`parallel=mpi` or `parallel=auto` under `mpirun`/`srun`) |
| `rxnetgen[ray]` | `ray>=2.52` | Ray distributed worker pool |
| `rxnetgen[dask]` | `dask`, `distributed` | Standalone Dask scheduler |
| `rxnetgen[dask-mpi]` | `dask-mpi`, `mpi4py`, `dask`, `distributed` | Multi-node Slurm Dask-MPI execution |
| `rxnetgen[nequip]` | `nequip` | NequIP MLIP calculator backend (pulls in PyTorch) |
| `rxnetgen[docs]` | `mkdocs`, `mkdocs-material`, `mkdocs-static-i18n`, `mkdocstrings[python]` | Local bilingual documentation builds |

## From Source (`uv`)

```bash
git clone https://github.com/LiuGaoyong/RxNetGen.git
cd RxNetGen
uv sync                        # core + dev group (includes ray, pytest, ruff, pyright)
uv sync --extra nequip         # add NequIP MLIP calculator
uv sync --group notebook       # jupyterlab, chemiscope, nglview
uv run pytest -k "not ray_daemon"
```

!!! note "Optional distributed backends are strictly lazy"
    `import rxnetgen.runner` and `import rxnetgen.parallel` work with zero
    optional distributed libraries installed (`ray` and `mpi4py` absent), and
    `parallel="auto"` never triggers `MPI_Init()` on single-rank launches.

## Version Compatibility

| `rxnetgen` | Python | `adsorption` | `graphatoms` | `arrayff` | Notes |
| --- | --- | --- | --- | --- | --- |
| `0.1.1` | `3.12–3.13` | `>=0.4.0` | `>=4.2.0` | `>=0.4.1` | Preflight cell-cutoff guardrails, strict host-CN matching, log-space tunneling, per-coset superbasin/recycling, conservation-invariant stiff MKM & random-effects ANOVA UQ |
| `0.1.0` | `3.12–3.13` | `>=0.3.3` | `>=4.2.0` | `>=0.4.1` | Direct `Adsorption 0.4` reuse, fixed-substrate catalysis, `parallel=auto`, differentiated OTF-KMC vs RxnGen scheduling, `rxnetgen.analysis` |
| `0.0.2` | `3.12–3.13` | `0.3.3` | `4.1.0` | `0.2.0–0.3.0` | First release integrating `adsorption` and `graphatoms 4.1` |
| `0.0.1` | `3.12–3.13` | — | `3.0.0–3.1.1` | `0.0.1–0.1.0` | Initial release (pre-`adsorption`) |
