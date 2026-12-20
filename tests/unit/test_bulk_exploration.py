from pathlib import Path

import numpy as np
import pytest
from ase.cluster.octahedron import Octahedron
from graphatoms.system import Cluster, System
from hydra import compose, initialize

import rxnetgen.runner.exploration as expl_mod
from rxnetgen.config import CONFIG_DIR, Config
from rxnetgen.runner import OTFKMC
from rxnetgen.runner.common._helper_tasks import HelperNebResult
from rxnetgen.runner.common._orchestrator import build_bulk_specs

this_dir = Path(__file__).parent


def _fake_compute_neb(config, cluster, cluster_key, **kwargs):
    """Stand-in for compute_neb: report a deterministic failed search."""
    cand_key = str(kwargs.get("candidate_key", ""))
    return HelperNebResult(
        result=None,
        message=f"fake NEB failure for {cand_key}",
        candidate_key=cand_key,
        for_cluster=cluster_key,
        for_system=str(kwargs.get("for_system", "")),
        is_failed=True,
    )


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    tmp = tmp_path_factory.mktemp("bulk-exploration")
    with initialize(
        config_path=Path(CONFIG_DIR)
        .relative_to(this_dir, walk_up=True)
        .as_posix(),
        job_name="test-bulk-exploration",
        version_base=None,
    ):
        cfg: Config = compose(  # type: ignore
            config_name="run",
            overrides=["calculator=emt", "atoms=octahedron"],
        )
    cfg.outputs = tmp.as_posix()
    cfg.restart = False
    cfg.parallel = "serial"
    cfg.exploration.allow_explore_bulk = True
    return cfg


@pytest.fixture(scope="module")
def cluster() -> Cluster:
    system = System.from_ase(
        Octahedron("Cu", 6),
        parse_atoms_is_outer_or_not=True,
    )
    index = int(np.argmin(np.linalg.norm(system.positions, axis=1)))
    return Cluster.from_select(
        system,
        np.asarray([index]),
        method="distance",
    )


def test_bulk_exploration_flow(
    config: Config,
    cluster: Cluster,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active sliding-window bulk exploration records Voronoi candidates."""
    with OTFKMC(config=config) as runner:
        opt_cluster = cluster.model_copy(
            update={"energy": -10.0, "fmax": 0.001}
        )
        cluster_key = opt_cluster.get_key_for_metadata(False)
        runner.network.write_sysgraph(opt_cluster, "cluster")

        specs = build_bulk_specs(
            opt_cluster,
            runner.network.recorder.bulk,
            config=config,
        )
        assert len(specs) > 0

        calls: list[str] = []

        def tracked_neb(*args, **kwargs):
            calls.append(str(kwargs.get("candidate_key", "")))
            return _fake_compute_neb(*args, **kwargs)

        monkeypatch.setattr(expl_mod, "compute_neb", tracked_neb)
        monkeypatch.setattr(
            runner,
            "analysis",
            lambda system=None, **kw: (
                {(False, 1, opt_cluster.hash): opt_cluster},
                "sys-bulk",
                -10.0,
            ),
        )

        ok, _ = runner.explore(None)
        assert ok is True
        assert len(calls) == len(specs)
        for cand_key, _, _, _ in specs:
            assert f"{cluster_key}@{cand_key}" in runner.network.recorder.bulk

        # Second pass skips all already-explored bulk candidates
        calls.clear()
        ok2, _ = runner.explore(None)
        assert ok2 is True
        assert calls == []
        assert (
            build_bulk_specs(
                opt_cluster, runner.network.recorder.bulk, config=config
            )
            == []
        )
