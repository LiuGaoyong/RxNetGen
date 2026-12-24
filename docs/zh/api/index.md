# API 总览

`rxnetgen` 的公共 API 按系统架构划分为三大参考页面：

| 参考页面 | 涵盖模块 |
| --- | --- |
| [反应事件与网络存储（reaction / network）](reaction-and-network.md) | `rxnetgen.reaction`、`rxnetgen.network` |
| [运行器、鞍点与并行（runner / utils / parallel）](runner-and-parallel.md) | `rxnetgen.runner`、`rxnetgen.runner.base.*`、`rxnetgen.runner.exploration`、`rxnetgen.utils.saddle_search`、`rxnetgen.utils.adsorption`、`rxnetgen.parallel` |
| [科学分析与配置（analysis / config）](analysis-and-config.md) | `rxnetgen.analysis.network_analysis`、`rxnetgen.analysis.export`、`rxnetgen.analysis.kinetics_uq`、`rxnetgen.analysis.dynamics`、`rxnetgen.config` |

所有可选分布式后端（`ray`、`mpi4py`、`dask`、`dask-mpi`）均采用严格惰性导入，确保核心模块在最小依赖环境中可直接加载。
