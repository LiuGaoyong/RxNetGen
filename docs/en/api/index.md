# API Overview

The `rxnetgen` public API is organized into three reference sections mirroring
its architecture:

| Reference Page | Modules Covered |
| --- | --- |
| [Reaction & Network](reaction-and-network.md) | `rxnetgen.reaction`, `rxnetgen.network` |
| [Runners, Saddles & Parallel](runner-and-parallel.md) | `rxnetgen.runner`, `rxnetgen.runner.base.*`, `rxnetgen.runner.exploration`, `rxnetgen.utils.saddle_search`, `rxnetgen.utils.adsorption`, `rxnetgen.parallel` |
| [Analysis & Configuration](analysis-and-config.md) | `rxnetgen.analysis.network_analysis`, `rxnetgen.analysis.export`, `rxnetgen.analysis.kinetics_uq`, `rxnetgen.analysis.dynamics`, `rxnetgen.config` |

Optional distributed backends (`ray`, `mpi4py`, `dask`, `dask-mpi`) are
imported strictly lazily so core modules load cleanly in minimal environments.
