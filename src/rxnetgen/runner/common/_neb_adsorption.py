"""Bulk Voronoi NEB transition-state search and gas adsorption helpers."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses as dc
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from graphatoms.system import Cluster, Gas, SysGraph, System

from rxnetgen.config import (
    Config,
    effective_simplified_threshold,
    event_requires_vibration,
    event_uses_lazy_vibration,
)
from rxnetgen.network._attempt import KnownEventFingerprint, compute_vib_indices
from rxnetgen.reaction import Adsorption, Reaction
from rxnetgen.runner.common._substrate import (
    apply_substrate_policy_to_atoms,
    apply_substrate_policy_to_graph,
    bond_change_violates_fixed_policy,
    resolve_substrate_policy,
)
from rxnetgen.utils import asetools
from rxnetgen.utils.adsorption import generate_adsorption_candidates

from ._calc_cache import _extract_cached_energy_and_fmax
from ._dimer_search import _matches_known_fingerprint, _provisional_event_hash
from ._errors import HelperException, OptimizationFailed

__all__ = [
    "AdsorptionComputeDetail",
    "helper_adsorption",
    "helper_adsorption_detailed",
    "helper_neb",
]


@dc.dataclass
class AdsorptionComputeDetail:
    """Detailed outcome of :func:`helper_adsorption_detailed`."""

    event_or_msg: Adsorption | str | None
    graph_label: Any
    trajectory: list[Atoms]
    cost_time: float
    matched_event_hash: str | None = None
    is_pre_vib_old: bool = False
    already_simplified: bool = False


def _extract_validated_neb_band(
    neb_lst: list[Atoms],
    nimages: int,
    *,
    converged: bool,
    max_steps: int,
    graph_label: Any,
) -> tuple[list[Atoms], int]:
    """Validate converged NEB band coordinates/energies and find TS index."""
    band: list[Atoms] = neb_lst[-int(nimages) :]
    if len(band) != int(nimages):
        raise HelperException(
            msg="the NEB band is incomplete", label=graph_label
        )
    for img in band:
        img_pos = img.get_positions()
        if np.any(np.isinf(img_pos)) or np.any(np.isnan(img_pos)):
            raise ValueError("NEB failed, positions contain inf/nan.")
    if not converged:
        raise OptimizationFailed(
            type="neb",
            max_steps=max(int(max_steps), len(neb_lst)),
            label=graph_label,
        )
    energies = np.asarray([i.get_potential_energy() for i in band], dtype=float)
    if not np.all(np.isfinite(energies)):
        raise ValueError("NEB failed, energies contain inf/nan.")
    idx_ts = int(np.argmax(energies[1:-1])) + 1
    max_end = max(float(energies[0]), float(energies[-1]))
    if float(energies[idx_ts]) <= max_end + 1e-6:
        raise HelperException(
            msg=(
                "NEB interior maximum is not above endpoints: "
                f"E(TS)={float(energies[idx_ts]):.4f} <= "
                f"max(E(R), E(P))={max_end:.4f} eV"
            ),
            label=graph_label,
        )
    return band, idx_ts


def _validate_neb_product(
    reactant: Cluster | System,
    product: SysGraph,
    *,
    allow_fixed_bonds_change: bool,
    graph_label: Any,
    allow_adsorbate_substrate_bond_changes: bool = True,
) -> None:
    """Check NEB product differs from reactant and preserves fixed bonds."""
    if reactant.hash == product.hash:
        key_r = reactant.get_key_for_metadata(use_positions_uuid=True)
        key_p = product.get_key_for_metadata(use_positions_uuid=True)
        if key_r == key_p:
            raise HelperException(
                msg="product uuid is same as reactant",
                label=graph_label,
            )
    if bond_change_violates_fixed_policy(
        reactant,
        product,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        allow_adsorbate_substrate_bond_changes=(
            allow_adsorbate_substrate_bond_changes
        ),
    ):
        kp = product.get_key_for_metadata()
        raise HelperException(
            msg="fixed bonds modified for product",
            label=f"{graph_label}, P={kp}",
        )


def _evaluate_neb_energetics(
    config: Config,
    ts: SysGraph,
    ts_atoms: Atoms,
    product: SysGraph,
    p_atoms: Atoms,
    vib_indices: np.ndarray | None,
    calc: Calculator,
    *,
    need_vib: bool,
    graph_label: Any,
    start: float,
    deep_copy: bool,
) -> tuple[SysGraph, SysGraph]:
    """Evaluate TS/product vibrations or reuse cached SPC energetics."""
    from rxnetgen.runner.common import _helper

    if need_vib:
        ts_checked, _ = _helper.__helper_vibration(
            result_atoms=ts_atoms,
            result_label=graph_label,
            deep_copy=deep_copy,
            check_minima=False,
            check_ts=True,
            config=config,
            start=start,
            result=ts,
            vib_indices=vib_indices,
        )
        p_checked, _ = _helper.__helper_vibration(
            result_atoms=p_atoms,
            result_label=graph_label,
            result=product,
            deep_copy=deep_copy,
            check_minima=True,
            check_ts=False,
            config=config,
            start=start,
            vib_indices=vib_indices,
        )
        return ts_checked, p_checked

    ts_e, ts_f = _extract_cached_energy_and_fmax(ts_atoms, calc)
    ts_checked = ts.update_energetics(
        energy=ts_e, fmax=ts_f, frequencies=None, deep=deep_copy
    )
    p_e, p_f = _extract_cached_energy_and_fmax(p_atoms, calc)
    p_checked = product.update_energetics(
        energy=p_e, fmax=p_f, frequencies=None, deep=deep_copy
    )
    return ts_checked, p_checked


def helper_neb(
    config: Config,
    graph: Cluster | System,
    intermediate_atoms: Atoms,
    final_atoms: Atoms,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    **kwargs: Any,
) -> tuple[Reaction | str, tuple[Any, list[Atoms]], float, str]:
    """NEB search for transition state of a bulk candidate path."""
    from rxnetgen.runner.common import _helper

    result_type = "neb"
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = _helper.get_calculator(config)
    ads_mask = getattr(graph, "is_adsorbate", None)
    initial_atoms: Atoms = apply_substrate_policy_to_atoms(
        config,
        graph.to_ase(
            exclude_bond_attributes=True,
            exclude_energetics=True,
        ).copy(),
        is_adsorbate=ads_mask,
    )
    inter_atoms_pol = apply_substrate_policy_to_atoms(
        config, intermediate_atoms.copy(), is_adsorbate=ads_mask
    )
    final_atoms_pol = apply_substrate_policy_to_atoms(
        config, final_atoms.copy(), is_adsorbate=ads_mask
    )
    neb_lst: list[Atoms] = []

    def _fail(
        exc: Exception,
    ) -> tuple[str, tuple[Any, list[Atoms]], float, str]:
        if raise_when_fail:
            raise exc
        return (
            str(exc),
            (graph_label, neb_lst),
            perf_counter() - start,
            result_type,
        )

    keep_traj = bool(
        getattr(config, "debug", False)
        or getattr(config.exploration, "record_trajectories", False)
    )
    initial_opt = (
        graph.energy is not None
        and graph.fmax is not None
        and float(graph.fmax) <= float(config.event.max_force)
    )
    try:
        # Share one underlying model across NEB images via lightweight proxies
        # to avoid duplicating GPU MLIP weights N times (OOM prevention).
        proxy_calcs = [
            asetools._SharedCalculatorProxy(calc) for _ in range(int(nimages))
        ]
        neb_lst, converged = asetools.call_neb(
            atoms=initial_atoms,
            calc=calc,
            final_atoms=final_atoms_pol,
            intermediate_atoms=inter_atoms_pol,
            nimages=int(nimages),
            max_steps=int(config.optimizer.steps),
            fmax=float(config.event.max_force),
            calc_factory=lambda: asetools._SharedCalculatorProxy(calc),
            calculators=proxy_calcs,
            initial_optimized=initial_opt,
            record_trajectory=keep_traj,
            **kwargs,
        )
        band, idx_ts = _extract_validated_neb_band(
            neb_lst,
            int(nimages),
            converged=converged,
            max_steps=int(config.optimizer.steps),
            graph_label=graph_label,
        )
        reactant: Cluster | System = graph
        ts = graph.update_geometry(
            new_positions=band[idx_ts].positions,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=deep_copy,
        )
        product = graph.update_geometry(
            new_positions=band[-1].positions,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=deep_copy,
        )
        sub_policy = resolve_substrate_policy(config)
        _validate_neb_product(
            reactant,
            product,
            allow_fixed_bonds_change=allow_fixed_bonds_change,
            graph_label=graph_label,
            allow_adsorbate_substrate_bond_changes=(
                sub_policy.allow_adsorbate_substrate_bond_changes
            ),
        )
        neb_need_vib = event_requires_vibration(
            config.event
        ) or event_uses_lazy_vibration(config.event)
        neb_vib_indices = compute_vib_indices(
            graph,
            vib_mode=str(getattr(config.event, "vib_mode", "all")),
            vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
        )
        ts, product = _evaluate_neb_energetics(
            config,
            ts,
            band[idx_ts],
            product,
            band[-1],
            neb_vib_indices,
            calc,
            need_vib=neb_need_vib,
            graph_label=graph_label,
            start=start,
            deep_copy=deep_copy,
        )
        rxn = Reaction(
            R=reactant,
            P=product,
            T=ts,
            check_frequency=neb_need_vib,
        )
    except Exception as exc:
        return _fail(exc)

    return (
        rxn,
        (graph_label, neb_lst),
        perf_counter() - start,
        result_type,
    )


def _prepare_adsorbate_atoms(
    gas: Gas,
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    irun: int | None,
    initial_atoms: Atoms | None,
    adsorbate_atoms: Atoms | None,
    core: np.ndarray | list[int] | None,
) -> Atoms:
    """Resolve adsorbate-only ``Atoms`` placed at the target site."""
    if adsorbate_atoms is not None:
        return adsorbate_atoms
    if initial_atoms is None:
        eff_core = (
            np.unique(np.asarray(core, dtype=int))
            if core is not None
            else np.unique(graph.idx_core)
        )
        if len(eff_core) == 0:
            raise ValueError("graph must have core")
        ads_cfg = getattr(config, "adsorption", None)
        poses = generate_adsorption_candidates(
            graph,
            [eff_core],
            gas,
            max_per_core=max(
                4,
                int(getattr(ads_cfg, "max_per_core", 8))
                if ads_cfg is not None
                else 8,
            ),
            nfibonacci=int(config.exploration.nfibonacci),
            filter_scale=(
                float(getattr(ads_cfg, "filter_scale", 0.85))
                if ads_cfg is not None
                else 0.85
            ),
            ladder=(
                str(getattr(ads_cfg, "ladder", "L2"))
                if ads_cfg is not None
                else None
            ),
            use_rotamers=(
                bool(getattr(ads_cfg, "use_rotamers", True))
                if ads_cfg is not None
                else False
            ),
            max_strain=(
                getattr(ads_cfg, "max_strain", None)
                if ads_cfg is not None
                else None
            ),
            dedup_method=(
                str(getattr(ads_cfg, "dedup_method", "local_bliss"))
                if ads_cfg is not None
                else "local_bliss"
            ),
            exclude_adsorbate_atoms=(
                bool(getattr(ads_cfg, "exclude_adsorbate_atoms", True))
                if ads_cfg is not None
                else True
            ),
            parse_bonds=config.bonds,  # type: ignore[arg-type]
        )
        if not poses:
            raise ValueError("No valid adsorption poses generated.")
        eff_irun = (
            int(np.random.randint(0, len(poses)))
            if irun is None
            else (int(irun) % len(poses))
        )
        return Atoms(
            numbers=np.asarray(gas.numbers, dtype=int),
            positions=np.asarray(poses[eff_irun], dtype=float),
        )
    if not isinstance(initial_atoms, Atoms):
        raise TypeError("Adsorption helper did not return an ASE Atoms object.")
    return Atoms(
        numbers=initial_atoms.numbers[graph.natoms :],
        positions=initial_atoms.positions[graph.natoms :],
    )


def helper_adsorption_detailed(
    gas: Gas,
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    irun: int | None = None,
    initial_atoms: Atoms | None = None,
    adsorbate_atoms: Atoms | None = None,
    core: np.ndarray | list[int] | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    graph_label: Any | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    simplify_in_worker: bool = False,
    **kwargs: Any,
) -> AdsorptionComputeDetail:
    """Adsorption search with optional pre-product-vib dedup & simplify."""
    from rxnetgen.runner.common import _helper

    start = perf_counter()
    if graph_label is None:
        graph_label = (
            f"{graph.get_key_for_metadata()}_{gas.get_key_for_metadata()}"
        )

    ads_only = _prepare_adsorbate_atoms(
        gas,
        config,
        graph,
        irun=irun,
        initial_atoms=initial_atoms,
        adsorbate_atoms=adsorbate_atoms,
        core=core,
    )
    init_graph = graph.update_adsorption(
        ads_only,
        parse_bonds=config.bonds,  # type: ignore[arg-type]
        **kwargs,
    )
    init_graph = apply_substrate_policy_to_graph(config, init_graph)

    base_ads_vib = compute_vib_indices(
        graph,
        vib_mode=str(getattr(config.event, "vib_mode", "all")),
        vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
    )
    ads_p_vib = (
        np.concatenate(
            [
                base_ads_vib,
                np.arange(len(graph), len(init_graph), dtype=int),
            ]
        )
        if base_ads_vib is not None
        else None
    )

    def _fail(exc: Exception, traj: list[Atoms]) -> AdsorptionComputeDetail:
        if raise_when_fail:
            raise exc
        return AdsorptionComputeDetail(
            event_or_msg=str(exc),
            graph_label=graph_label,
            trajectory=traj,
            cost_time=perf_counter() - start,
        )

    product_result, (_, lst), _ = _helper.helper_optimization(
        config=config,
        graph=init_graph,
        **(
            kwargs
            | {
                "graph_label": graph_label,
                "allow_hash_change": True,
                "raise_when_fail": False,
                "deep_copy": deep_copy,
                "run_vibration": False,
            }
        ),
    )
    if isinstance(product_result, str):
        return _fail(
            HelperException(msg=product_result, label=graph_label), lst
        )

    sub_policy = resolve_substrate_policy(config)
    if not allow_fixed_atoms_adsorption:
        # Check substrate–substrate fixed bonds; allow new adsorbate–substrate
        # bonds when substrate policy permits fixed-slab catalysis.
        allow_ads_sub = (
            sub_policy.allow_adsorbate_substrate_bond_changes
            and sub_policy.fix_mode != "from_atoms"
        )
        if bond_change_violates_fixed_policy(
            init_graph,
            product_result,
            allow_fixed_bonds_change=False,
            allow_adsorbate_substrate_bond_changes=allow_ads_sub,
        ) or (
            not allow_ads_sub
            and np.any(
                np.isin(
                    np.asarray(
                        list(graph.bond_difference(product_result)[0])
                        + list(graph.bond_difference(product_result)[1])
                    ),
                    product_result.idx_fix,
                )
            )
        ):
            kp = product_result.get_key_for_metadata()
            return _fail(
                HelperException(
                    msg="fixed bonds modified for product",
                    label=f"{graph_label}, P={kp}",
                ),
                lst,
            )

    if (
        bool(config.exploration.skip_product_vib_on_known)
        and known_events is not None
    ):
        prov_hash = _provisional_event_hash(
            r=graph,
            p=product_result,
            t=None,
            g=gas,
            simplified_threshold=effective_simplified_threshold(config.event),
        )
        if prov_hash is not None and _matches_known_fingerprint(
            prov_hash,
            known_events,
            r=graph,
            p=product_result,
            t=None,
            g=gas,
            energy_tol=float(config.exploration.pre_vib_energy_tol),
        ):
            return AdsorptionComputeDetail(
                event_or_msg=None,
                graph_label=graph_label,
                trajectory=lst,
                cost_time=perf_counter() - start,
                matched_event_hash=prov_hash,
                is_pre_vib_old=True,
            )

    ads_need_vib = event_requires_vibration(
        config.event
    ) or event_uses_lazy_vibration(config.event)
    try:
        if ads_need_vib:
            product_result, _ = _helper.__helper_vibration(
                result_atoms=lst[-1],
                result_label=graph_label,
                result=product_result,
                deep_copy=deep_copy,
                check_minima=True,
                check_ts=False,
                config=config,
                start=start,
                vib_indices=ads_p_vib,
            )
        else:
            calc = _helper.get_calculator(config)
            p_e, p_f = _extract_cached_energy_and_fmax(lst[-1], calc)
            product_result = product_result.update_energetics(
                energy=p_e, fmax=p_f, frequencies=None, deep=deep_copy
            )

        rxn = Adsorption(
            R=graph,
            P=product_result,
            G=gas,
            check_frequency=ads_need_vib,
        )
        already_simplified = False
        eff_thresh = effective_simplified_threshold(config.event)
        if simplify_in_worker and eff_thresh > 0:
            rxn = rxn.simplify(env_radius=eff_thresh)
            already_simplified = True
    except Exception as exc:
        return _fail(exc, lst)

    return AdsorptionComputeDetail(
        event_or_msg=rxn,
        graph_label=graph_label,
        trajectory=lst,
        cost_time=perf_counter() - start,
        already_simplified=already_simplified,
    )


def helper_adsorption(
    gas: Gas,
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    irun: int | None = None,
    initial_atoms: Atoms | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    graph_label: Any | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    **kwargs: Any,
) -> tuple[Adsorption | str, tuple[Any, list[Atoms]], float, str]:
    """Helper function for adsorption process."""
    detail = helper_adsorption_detailed(
        gas=gas,
        config=config,
        graph=graph,
        irun=irun,
        initial_atoms=initial_atoms,
        allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
        graph_label=graph_label,
        raise_when_fail=raise_when_fail,
        deep_copy=deep_copy,
        **kwargs,
    )
    val: Adsorption | str = (
        detail.event_or_msg
        if detail.event_or_msg is not None
        else f"pre-matched:{detail.matched_event_hash}"
    )
    return (
        val,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
        "adsorption",
    )
