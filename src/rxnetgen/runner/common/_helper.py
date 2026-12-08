"""The basic helper functions for exploration and optimization.

These helper functions only run calculation, and check the result.
They do not check whether the calculation is necessary and output logger.
"""

from collections.abc import Callable, Mapping
import dataclasses as dc
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io.extxyz import write_xyz as write_extxyz

from rxnetgen.config import Config
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._attempt import (
    AttemptSpec,
    KnownEventFingerprint,
    compute_dimer_mask,
    compute_event_fingerprint,
    generate_initial_displacement,
)
from rxnetgen.reaction import (
    Adsorption,
    Desorption,
    EventBase,
    Reaction,
    compute_event_hash,
    simplify_rtgp_graphs,
)
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.system.atoms import Structure
from rxnetgen.utils import asetools
from rxnetgen.utils.adsorption import Helper
from graphatoms.utils.bytestool import atomic_write
from graphatoms.utils.parser import hydra_parse

from ._errors import CheckVibrationFailed, HelperException, OptimizationFailed

_CALCULATOR_CACHE: dict[str, Calculator] = {}


def get_calculator(config: Config) -> Calculator:
    """Return this process's calculator for `config.calculator`.

    Building a calculator can be expensive (e.g. loading a NequIP model), and
    every helper builds one per call. All `asetools.call_*` functions call
    `calc.reset()` before use (NEB deep-copies it), so reusing one instance
    per process and per calculator config does not change results.
    """
    from omegaconf import OmegaConf

    key = OmegaConf.to_yaml(config.calculator, resolve=True)  # type: ignore
    calc = _CALCULATOR_CACHE.get(key)
    if calc is None:
        calc = hydra_parse(config.calculator, Calculator)  # type: ignore
        _CALCULATOR_CACHE[key] = calc
    return calc


def __helper_vibration(
    config: Config,
    result: Cluster | Gas | System | SysGraph,
    *,
    check_ts: bool = False,
    check_minima: bool = True,
    result_label: Any | None = None,
    result_atoms: Atoms | None = None,
    start: float | None = None,
    deep_copy: bool = True,
    **kwargs,
) -> tuple[Cluster | Gas | System | SysGraph, np.ndarray]:
    if start is None:
        start = perf_counter()
    if result_label is None:
        result_label = result.get_key_for_metadata()
    if result_atoms is None:
        result_atoms = result.to_ase(exclude_bond_attibutes=True).copy()
    else:
        result_atoms = result_atoms.copy()
    assert isinstance(result_atoms, Atoms)
    calc: Calculator = get_calculator(config)

    if check_ts and check_minima:
        raise ValueError("check_ts and check_minima cannot be both True")
    elif check_ts and (not check_minima):
        fqmin = float(config.event.min_frequency_for_ts)
    elif check_minima and (not check_ts):
        fqmin = float(config.event.min_frequency)
    else:
        fqmin = 1.0
    try:
        freq, modes = asetools.call_vib(result_atoms, calc, ignore_fqmin=fqmin)
    except Exception as e:
        raise RuntimeError(f"Failed to run vibration calculation: {e}")
    f: np.ndarray = result_atoms.get_forces(apply_constraint=True)
    result = result.update_energetics(
        energy=result_atoms.get_potential_energy(),
        fmax=np.linalg.norm(f, axis=1).max(),
        frequencies=freq,
        deep=deep_copy,
    )

    if check_ts and check_minima:
        raise ValueError("check_ts and check_minima cannot be both True")
    elif check_ts and (not check_minima):
        if not result.check_ts(fmax=float(config.event.max_force), fqmin=fqmin):
            k = result.get_key_for_metadata()
            raise CheckVibrationFailed(
                frequencies=freq[:2],
                label=f"Init={result_label}, TS={k}",
                fqmin=fqmin,
            )
    elif check_minima and (not check_ts):
        if not result.check_minima(fmax=config.event.max_force, fqmin=fqmin):
            k = result.get_key_for_metadata()
            raise CheckVibrationFailed(
                frequencies=freq[:1],
                label=f"Init={result_label}, Minima={k}",
                fqmin=fqmin,
            )

    return result, modes


def helper_optimization(
    config: Config,
    graph: Cluster | Gas | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_hash_change: bool = True,
    allow_not_connected: bool = False,
    raise_when_fail: bool = False,
    run_vibration: bool = True,
    deep_copy: bool = True,
    **kwargs,
) -> tuple[SysGraph | str, tuple[str | None, list[Atoms]], float]:
    """Optimize the input graph, analyze its vibrations and check it.

    Parameters:
        config: The configuration object.
        graph_label: The label of the graph.
        graph: The graph to optimization.
        allow_hash_change: Whether to allow the hash change after optimization.
        raise_when_fail: Whether to raise exception after optimization failed.
        run_vibration: Whether to run the vibration check after optimization.
        deep_copy: Whether to deep copy the optimized graph.

    Raises:
        OptimizationFailed: If the optimization failed.
        CheckVibrationFailed: If the check of vibration failed.
        HelperException: If the graph hash changed after optimization.

    Returns:
        the optimized graph,
        the tuple of (graph_id, optimization trajectory)
        and the time cost in seconds.
    """
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = get_calculator(config)

    # ---------------------------------------------
    #       call optimization
    # ---------------------------------------------
    try:
        lst, coveraged = asetools.call_optimization(
            atoms=graph.to_ase(
                exclude_bond_attibutes=True,
                exclude_energy=True,
            ).copy(),
            calc=calc,
            method=str(config.optimizer.method).upper(),
            max_steps=int(config.optimizer.steps),
            fmax=float(config.optimizer.fmax),
        )
    except Exception as e:
        msg = f"Failed to run optimization: {e}"
        if raise_when_fail:
            raise HelperException(msg)
        return (
            msg,
            (graph_label, []),
            perf_counter() - start,
        )
    last_pos: np.ndarray = lst[-1].get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        e = ValueError("Optimization failed, positions contain inf/nan.")
        if raise_when_fail:
            raise e
        else:
            return (
                str(e),
                (graph_label, lst),
                perf_counter() - start,
            )
    if not coveraged:
        e = OptimizationFailed(
            type="minima",
            max_steps=max(int(config.optimizer.steps), len(lst)),
            label=graph_label,
        )
        if raise_when_fail:
            raise e
        else:
            return (
                str(e),
                (graph_label, lst),
                perf_counter() - start,
            )

    # ---------------------------------------------
    #       check graph hash changed or not
    # ---------------------------------------------
    try:
        result = graph.update_geometry(
            new_positions=last_pos,
            parse_bonds=config.bonds,  # type: ignore
            deep=deep_copy,
        )
    except Exception as e:
        atomic_write(
            Path(f"debug-{graph_label}.xyz"),
            writer=lambda p: write_extxyz(p, lst),
        )
        raise e
    if (not allow_not_connected) and (not result.is_connected):
        e = HelperException(
            msg="graph is not connected after optimization",
            label=graph_label,
        )
        if raise_when_fail:
            raise e
        else:
            return (
                str(e),
                (graph_label, lst),
                perf_counter() - start,
            )
    if not allow_hash_change and graph.hash != result.hash:
        e = HelperException(
            msg="hash changed after optimization",
            label=graph_label,
        )
        if raise_when_fail:
            raise e
        else:
            return (
                str(e),
                (graph_label, lst),
                perf_counter() - start,
            )
    if not run_vibration:
        f: np.ndarray = lst[-1].get_forces(apply_constraint=True)
        result = result.update_energetics(
            energy=lst[-1].get_potential_energy(),
            fmax=np.linalg.norm(f, axis=1).max(),
            frequencies=None,
            deep=deep_copy,
        )
        return (
            result,
            (graph_label, lst),
            perf_counter() - start,
        )

    # ---------------------------------------------
    #       call vibration & return result
    # ---------------------------------------------
    try:
        result, _ = __helper_vibration(
            result_atoms=lst[-1].copy(),
            result_label=graph_label,
            deep_copy=deep_copy,
            check_minima=True,
            check_ts=False,
            config=config,
            result=result,
            start=start,
        )
        return (
            result,
            (graph_label, lst),
            perf_counter() - start,
        )
    except Exception as e:
        if raise_when_fail:
            raise e
        else:
            return (
                str(e),
                (graph_label, lst),
                perf_counter() - start,
            )


@dc.dataclass
class DimerComputeDetail:
    """Detailed outcome of :func:`helper_dimer_detailed`."""

    event_or_msg: Reaction | Desorption | str | None
    graph_label: Any
    trajectory: list[Atoms]
    cost_time: float
    matched_event_hash: str | None = None
    is_pre_vib_old: bool = False
    is_early_old: bool = False
    early_angle_deg: float | None = None
    audit_candidate_hash: str | None = None
    already_simplified: bool = False
    n_force_calls: int = 0
    ts_disp_flat: np.ndarray | None = None
    ts_mode_flat: np.ndarray | None = None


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


def _matches_known_fingerprint(
    prov_hash: str,
    known_events: Mapping[str, KnownEventFingerprint],
    *,
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
    energy_tol: float = 0.05,
) -> bool:
    """Return True if ``prov_hash`` matches ``known_events`` within tol."""
    fp = known_events.get(prov_hash)
    if fp is None:
        return False
    if fp.dE_elec is None and fp.Ea_elec is None:
        return True
    cand = compute_event_fingerprint(prov_hash, r=r, p=p, t=t, g=g)
    if (
        fp.dE_elec is not None
        and cand.dE_elec is not None
        and abs(cand.dE_elec - fp.dE_elec) > energy_tol
    ):
        return False
    if (
        fp.Ea_elec is not None
        and cand.Ea_elec is not None
        and abs(cand.Ea_elec - fp.Ea_elec) > energy_tol
    ):
        return False
    return True


def _provisional_event_hash(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None,
    g: Gas | None,
    *,
    simplified_threshold: float,
    env_hop: int = 1,
) -> str | None:
    """Compute simplified event hash without requiring frequencies on P."""
    try:
        if simplified_threshold > 0:
            r_s, t_s, g_s, p_s = simplify_rtgp_graphs(
                r=r,
                p=p,
                t=t,
                g=g,
                env_hop=env_hop,
                env_radius=simplified_threshold,
                exclude_energetics=False,
            )
        else:
            r_s, t_s, g_s, p_s = r, t, g, p
        return compute_event_hash(r=r_s, p=p_s, t=t_s, g=g_s)
    except Exception:
        return None


def helper_dimer_detailed(
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    displacement: np.ndarray | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    gas_lookup: Callable[[str], Gas | None] | None = None,
    allow_network_read: bool = True,
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None = None,
    attempt_spec: AttemptSpec | None = None,
    simplify_in_worker: bool = False,
    record_trajectory: bool = True,
    **kwargs,
) -> DimerComputeDetail:
    """Dimer search with optional IP-SPS pruning and pre-product-vib dedup."""
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = get_calculator(config)

    mask = compute_dimer_mask(graph)
    if displacement is None and attempt_spec is not None:
        displacement = generate_initial_displacement(graph, attempt_spec)

    thetacutoff = (
        float(attempt_spec.effective_thetacutoff)
        if attempt_spec is not None
        else float(config.exploration.thetacutoff)
    )
    audit_no_ip_sps = (
        bool(attempt_spec.audit_no_ip_sps)
        if attempt_spec is not None
        else False
    )
    random_seed = attempt_spec.seed if attempt_spec is not None else None
    n_force_calls = 0

    def _fail(
        e: Exception,
        traj: list[Atoms],
        *,
        audit_cand: str | None = None,
    ) -> DimerComputeDetail:
        if raise_when_fail:
            raise e
        return DimerComputeDetail(
            event_or_msg=str(e),
            graph_label=graph_label,
            trajectory=traj,
            cost_time=perf_counter() - start,
            audit_candidate_hash=audit_cand,
            n_force_calls=n_force_calls,
        )

    # -----------------------------------------
    #       call dimer for TS search
    # -----------------------------------------
    try:
        dimer_res = asetools.call_dimer_extended(
            atoms=graph.to_ase(
                exclude_bond_attibutes=True,
                exclude_energetics=True,
            ).copy(),
            calc=calc,
            append_trajectory=False,
            parse_mask_from_atoms=True,
            max_steps=int(config.optimizer.steps * 1.5),
            fmax=float(config.event.max_force) * 0.5,
            displacement=displacement,
            mask=mask,
            random_seed=random_seed,
            record_trajectory=record_trajectory,
            known_sps=known_sps,
            thetacutoff=thetacutoff,
            ip_sps_interval=int(config.exploration.ip_sps_interval),
            ip_sps_min_disp=float(config.exploration.ip_sps_min_disp),
            ip_sps_min_neg_steps=int(config.exploration.ip_sps_min_neg_steps),
            audit_no_ip_sps=audit_no_ip_sps,
            **kwargs,
        )
    except Exception as e:
        return _fail(e, [])

    dimer_lst = dimer_res.trajectory
    n_force_calls += dimer_res.n_force_calls

    if dimer_res.early_matched_hash is not None:
        return DimerComputeDetail(
            event_or_msg=None,
            graph_label=graph_label,
            trajectory=dimer_lst,
            cost_time=perf_counter() - start,
            matched_event_hash=dimer_res.early_matched_hash,
            is_early_old=True,
            early_angle_deg=dimer_res.early_angle_deg,
            n_force_calls=n_force_calls,
        )

    last_pos: np.ndarray = dimer_res.final_atoms.get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        return _fail(
            ValueError("Optimization failed, positions contain inf/nan."),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )
    if not dimer_res.converged:
        return _fail(
            OptimizationFailed(
                type="dimer",
                label=graph_label,
                max_steps=max(
                    int(config.optimizer.steps * 1.5),
                    dimer_res.n_steps,
                ),
            ),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )

    # -----------------------------------------
    #       check the fixed bond change or not
    # -----------------------------------------
    ts = graph.update_geometry(
        new_positions=last_pos,
        parse_bonds=config.bonds,  # type: ignore
        deep=deep_copy,
    )
    k = ts.get_key_for_metadata()
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(ts)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, graph.idx_fix)):
            return _fail(
                HelperException(
                    msg="fixed bonds modified after dimer",
                    label=f"{graph_label}, TS={k}",
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )

    # -----------------------------------------
    #       analyze frequencies & check (conservative: always validate TS)
    # -----------------------------------------
    try:
        with asetools._count_calculator_calls(calc) as vib_calls:
            ts, vib_modes = __helper_vibration(
                result_atoms=dimer_res.final_atoms.copy(),
                result_label=graph_label,
                deep_copy=deep_copy,
                check_minima=False,
                check_ts=True,
                config=config,
                start=start,
                result=ts,
            )
        n_force_calls += vib_calls[0]
    except Exception as e:
        return _fail(e, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)

    ts_disp_flat = (ts.positions - graph.positions)[mask].reshape(-1).copy()
    ts_mode_flat = (
        np.asarray(vib_modes[0], dtype=float)[mask].reshape(-1).copy()
    )

    # -----------------------------------------
    #        descend the minimum mode (normalized physical step)
    # -----------------------------------------
    raw_mode = np.asarray(vib_modes[0], dtype=float).copy()
    if len(graph.idx_fix) > 0:
        raw_mode[graph.idx_fix] = 0.0
    mode_norm = float(np.linalg.norm(raw_mode))
    if mode_norm < 1e-12:
        return _fail(
            HelperException(
                msg="zero imaginary mode norm for downhill kick",
                label=graph_label,
            ),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )
    kick_step = float(config.exploration.downhill_kick_step)
    mode = (raw_mode / mode_norm) * kick_step

    product_result: SysGraph | None = None
    product_atoms: Atoms | None = None
    opt_lst: list[Atoms] = []
    for sign in (1, -1):
        atoms = dimer_res.final_atoms.copy()
        atoms.info.pop("hashes", None)
        atoms.positions += sign * mode
        try:
            with asetools._count_calculator_calls(calc) as opt_calls:
                opt_lst, coveraged = asetools.call_optimization(
                    atoms=atoms,
                    calc=calc,
                    method=str(config.optimizer.method).upper(),
                    max_steps=int(config.optimizer.steps),
                    fmax=float(config.optimizer.fmax),
                )
            n_force_calls += opt_calls[0]
        except Exception:
            coveraged = False
        if coveraged:
            product_result = graph.update_geometry(
                opt_lst[-1].positions,
                parse_bonds=config.bonds,  # type: ignore
                deep=deep_copy,
            )
            if product_result.hash != graph.hash:  # type: ignore
                product_atoms = opt_lst[-1]
                break
    if product_result is None or product_atoms is None:
        return _fail(
            OptimizationFailed(
                type="product",
                label=graph_label,
                max_steps=max(int(config.optimizer.steps), len(opt_lst)),
            ),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )

    conn_comp = product_result.connected_components
    assert len(conn_comp) >= 1, "Impossible !!!!"
    gas = None

    # ------------------------------------------------------------
    #       return/check if the product is not connected
    # ------------------------------------------------------------
    if len(conn_comp) >= 3:
        msg = f"The `product` is not connected ({len(conn_comp)} blocks)."
        return _fail(
            HelperException(msg, label=graph_label),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )
    elif len(conn_comp) == 2:
        if not allow_desorption:
            msg = "but desorption event is not allowed."
            msg = f"The `product` is not connected ({msg})."
            return _fail(
                HelperException(msg, label=graph_label),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
        gas_z = product_result.numbers[conn_comp[1]]
        gas_r = product_result.positions[conn_comp[1]]
        gas_structure = Structure(numbers=gas_z, positions=gas_r)
        if not (allow_metal_element_in_gas or gas_structure.is_nonmetal):
            k_gas = gas_structure.symbols.get_chemical_formula("metal")
            msg = f"The second block of {k_gas} has metal atoms."
            return _fail(
                HelperException(msg, label=graph_label),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )

        # Split gas object from disconnected product, and optimize it
        gas_atoms = Atoms(numbers=gas_z, positions=gas_r)  # type: ignore
        gas_init = Gas.from_ase(gas_atoms, parse_bonds=config.bonds)  # type: ignore
        gas_key, _gas_complete = gas_init.get_key_for_metadata(), False
        if gas_lookup is not None:
            cached_gas = gas_lookup(gas_key)
            if cached_gas is not None:
                gas = cached_gas
                _gas_complete = True
        elif allow_network_read:
            try:
                network = ReactionNetwork.from_config(
                    config=config, remote_mode=True, restart=True
                )
                if network.contain_sysgraph(gas_key, "gas"):
                    _gas_complete = True
                    gas = network.read_sysgraph(gas_key, "gas")
                elif str(allow_desorption).lower() == "input":
                    raise NotImplementedError("Not implemented yet.")
            except Exception:
                pass
        if not _gas_complete:
            try:
                gas, _, _ = helper_optimization(
                    config=config,
                    graph=gas_init,
                    allow_hash_change=False,
                    raise_when_fail=True,
                    deep_copy=deep_copy,
                    run_vibration=True,
                    **kwargs,
                )
                _gas_complete = True
            except Exception as e:
                msg = f"The gas({gas_init.smiles}) is not optimized. "
                msg += f"Fail reason: {str(e)}"
                return _fail(
                    HelperException(msg, label=graph_label),
                    dimer_lst,
                    audit_cand=dimer_res.audit_candidate_hash,
                )
        assert isinstance(gas, Gas), "Impossible !!!!"
        assert _gas_complete, "Impossible !!!!"

        assert isinstance(product_result, Cluster), "Impossible !!!!"
        try:
            product, _, _ = helper_optimization(
                config=config,
                graph=Cluster.select(product_result, conn_comp[0]),
                allow_hash_change=True,
                raise_when_fail=True,
                deep_copy=deep_copy,
                run_vibration=False,
                **kwargs,
            )
            assert isinstance(product, Cluster), "Impossible !!!!"
        except Exception as e:
            key = product_result.get_key_for_metadata(use_positions_uuid=True)
            msg = f"The product({key}) is not optimized. Fail reason: {str(e)}"
            return _fail(
                HelperException(msg, label=graph_label),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
        product_atoms = product.to_ase()
        product_result = product

    # ------------------------------------------------------------
    #       check the fixed bond change or not for product
    # ------------------------------------------------------------
    if product_result.hash == graph.hash:  # type: ignore
        key_r = graph.get_key_for_metadata(use_positions_uuid=True)
        key_p = product_result.get_key_for_metadata(use_positions_uuid=True)
        if key_r == key_p:
            return _fail(
                HelperException(
                    msg="product uuid is same as reactant",
                    label=graph_label,
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(product_result)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, product_result.idx_fix)):
            kp = product_result.get_key_for_metadata()
            return _fail(
                HelperException(
                    msg="fixed bonds modified for product",
                    label=f"{graph_label}, P={kp}",
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )

    # -----------------------------------------
    #  conservative pre-product-vib dedup check
    # -----------------------------------------
    if (
        bool(config.exploration.skip_product_vib_on_known)
        and known_events is not None
    ):
        # Populate electronic energy on P from cached optimization result.
        if product_result.energy is None and product_atoms.calc is not None:
            try:
                f_p = product_atoms.get_forces(apply_constraint=True)
                product_result = product_result.update_energetics(
                    energy=product_atoms.get_potential_energy(),
                    fmax=float(np.linalg.norm(f_p, axis=1).max()),
                    frequencies=None,
                    deep=deep_copy,
                )
            except Exception:
                pass
        prov_hash = _provisional_event_hash(
            r=graph,
            p=product_result,
            t=None if gas is not None else ts,
            g=gas,
            simplified_threshold=float(config.event.simplified_threshold),
        )
        if prov_hash is not None and _matches_known_fingerprint(
            prov_hash,
            known_events,
            r=graph,
            p=product_result,
            t=None if gas is not None else ts,
            g=gas,
            energy_tol=float(config.exploration.pre_vib_energy_tol),
        ):
            return DimerComputeDetail(
                event_or_msg=None,
                graph_label=graph_label,
                trajectory=dimer_lst,
                cost_time=perf_counter() - start,
                matched_event_hash=prov_hash,
                is_pre_vib_old=True,
                early_angle_deg=dimer_res.early_angle_deg,
                audit_candidate_hash=dimer_res.audit_candidate_hash,
                n_force_calls=n_force_calls,
                ts_disp_flat=ts_disp_flat,
                ts_mode_flat=ts_mode_flat,
            )

    # -----------------------------------------
    # call vibration for product
    # -----------------------------------------
    try:
        with asetools._count_calculator_calls(calc) as p_vib_calls:
            product_result, _ = __helper_vibration(
                result_atoms=product_atoms,
                result_label=graph_label,
                result=product_result,
                deep_copy=deep_copy,
                check_minima=True,
                check_ts=False,
                config=config,
                start=start,
            )
        n_force_calls += p_vib_calls[0]
        rxn: Reaction | Desorption
        if gas is None:
            rxn = Reaction(R=graph, P=product_result, T=ts)
        else:
            rxn = Desorption(R=graph, P=product_result, G=gas)
        already_simplified = False
        if simplify_in_worker and float(config.event.simplified_threshold) > 0:
            rxn = rxn.simplify(
                env_radius=float(config.event.simplified_threshold),
            )
            already_simplified = True
        return DimerComputeDetail(
            event_or_msg=rxn,
            graph_label=graph_label,
            trajectory=dimer_lst,
            cost_time=perf_counter() - start,
            early_angle_deg=dimer_res.early_angle_deg,
            audit_candidate_hash=dimer_res.audit_candidate_hash,
            already_simplified=already_simplified,
            n_force_calls=n_force_calls,
            ts_disp_flat=ts_disp_flat,
            ts_mode_flat=ts_mode_flat,
        )
    except Exception as e:
        return _fail(e, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)


def helper_dimer(
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    displacement: np.ndarray | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    gas_lookup: Callable[[str], Gas | None] | None = None,
    allow_network_read: bool = True,
    **kwargs,
) -> tuple[Reaction | Desorption | str, tuple[Any, list[Atoms]], float, str]:
    """Dimer search for transition state (backward-compatible 4-tuple API)."""
    detail = helper_dimer_detailed(
        config=config,
        graph=graph,
        graph_label=graph_label,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        allow_desorption=allow_desorption,
        allow_metal_element_in_gas=allow_metal_element_in_gas,
        displacement=displacement,
        raise_when_fail=raise_when_fail,
        deep_copy=deep_copy,
        gas_lookup=gas_lookup,
        allow_network_read=allow_network_read,
        **kwargs,
    )
    val: Reaction | Desorption | str
    if detail.event_or_msg is not None:
        val = detail.event_or_msg
    else:
        val = f"pre-matched:{detail.matched_event_hash}"
    return (
        val,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
        "dimer",
    )


def helper_neb(
    config: Config,
    graph: Cluster,
    intermediate_atoms: Atoms,
    final_atoms: Atoms,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    **kwargs,
) -> tuple[Reaction | str, tuple[Any, list[Atoms]], float, str]:
    """NEB search for transition state of a bulk candidate path.

    The candidate path comes from
    `rxnetgen.utils.aseqhull.get_voronoi_candidates`: the initial state is
    the input `graph`, while the `intermediate_atoms` and the `final_atoms`
    are the two states of one Voronoi edge.  The band therefore goes
    `graph -> intermediate -> final`, and the intermediate state is used as
    the (unrelaxed) waypoint of the band.

    Parameters:
        config: The configuration object.
        graph: The graph which the candidate path belongs to
            (i.e. the initial state of the path).
        intermediate_atoms: The intermediate state of the band.
        final_atoms: The final state of the band.
        graph_label: The label of the graph.
        allow_fixed_bonds_change: Whether to
            allow the fixed bonds change after NEB.
        nimages: The number of images of the NEB band (must be >= 3).
        raise_when_fail: Whether to raise exception when failed.
        deep_copy: Whether to deep copy the optimized graph.

    Raises:
        OptimizationFailed: If the NEB failed.
        CheckVibrationFailed: If the check of vibration failed.
        HelperException: If the reactant/product is invalid.

    Returns:
        the reaction object,
        tuple of (graph_id and NEB trajectory),
        the time cost in seconds,
        and the result type.
    """
    result_type: str = "neb"
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = get_calculator(config)
    # the initial state is the input graph itself
    initial_atoms: Atoms = graph.to_ase(
        exclude_bond_attibutes=True,
        exclude_energetics=True,
    ).copy()

    def fail(e: Exception) -> tuple[str, tuple[Any, list[Atoms]], float, str]:
        if raise_when_fail:
            raise e
        return (
            str(e),
            (graph_label, neb_lst),
            perf_counter() - start,
            result_type,
        )

    # -----------------------------------------
    #       call NEB for TS search
    # -----------------------------------------
    neb_lst: list[Atoms] = []
    try:
        neb_lst, coveraged = asetools.call_neb(
            atoms=initial_atoms,
            calc=calc,
            final_atoms=final_atoms.copy(),
            intermediate_atoms=intermediate_atoms.copy(),
            nimages=int(nimages),
            max_steps=int(config.optimizer.steps),
            fmax=float(config.event.max_force),
            calc_factory=lambda: hydra_parse(config.calculator, Calculator),  # type: ignore
            **kwargs,
        )
    except Exception as e:
        return fail(e)

    # one band (i.e. `nimages` atoms objects) is recorded per NEB step,
    # so the last `nimages` records are the converged band.
    band: list[Atoms] = neb_lst[-int(nimages) :]
    if len(band) != int(nimages):
        e = HelperException(msg="the NEB band is incomplete", label=graph_label)
        return fail(e)
    last_pos: np.ndarray = band[-1].get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        return fail(ValueError("NEB failed, positions contain inf/nan."))
    if not coveraged:
        e = OptimizationFailed(
            type="neb",
            max_steps=max(int(config.optimizer.steps), len(neb_lst)),
            label=graph_label,
        )
        return fail(e)

    # -----------------------------------------
    #    get the reactant, transition state & product
    # -----------------------------------------
    # the highest-energy interior image is taken as the transition state
    energies: np.ndarray = np.asarray([i.get_potential_energy() for i in band])
    idx_ts: int = int(np.argmax(energies[1:-1])) + 1
    try:
        # the initial state of the band is the input graph, so the (already
        # checked) graph is used as the reactant for free.
        reactant: Cluster = graph
        ts = graph.update_geometry(
            new_positions=band[idx_ts].positions,
            parse_bonds=config.bonds,  # type: ignore
            deep=deep_copy,
        )
        product = graph.update_geometry(
            new_positions=band[-1].positions,
            parse_bonds=config.bonds,  # type: ignore
            deep=deep_copy,
        )
    except Exception as e:
        return fail(e)

    # -----------------------------------------
    #    check the reactant/product & fixed bonds
    # -----------------------------------------
    if reactant.hash == product.hash:
        key_r = reactant.get_key_for_metadata(use_positions_uuid=True)
        key_p = product.get_key_for_metadata(use_positions_uuid=True)
        if key_r == key_p:
            e = HelperException(
                msg="product uuid is same as reactant",
                label=graph_label,
            )
            return fail(e)
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(product)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, graph.idx_fix)):
            kp = product.get_key_for_metadata()
            e = HelperException(
                msg="fixed bonds modified for product",
                label=f"{graph_label}, P={kp}",
            )
            return fail(e)

    # -----------------------------------------
    #       analyze frequencies & check
    # -----------------------------------------
    try:
        ts, _ = __helper_vibration(
            result_atoms=band[idx_ts].copy(),
            result_label=graph_label,
            deep_copy=deep_copy,
            check_minima=False,
            check_ts=True,
            config=config,
            start=start,
            result=ts,
        )
    except Exception as e:
        return fail(e)
    try:
        product, _ = __helper_vibration(
            result_atoms=band[-1].copy(),
            result_label=graph_label,
            result=product,
            deep_copy=deep_copy,
            check_minima=True,
            check_ts=False,
            config=config,
            start=start,
        )
    except Exception as e:
        return fail(e)

    try:
        rxn = Reaction(R=reactant, P=product, T=ts)
    except Exception as e:
        return fail(e)
    return (
        rxn,
        (graph_label, neb_lst),
        perf_counter() - start,
        result_type,
    )


def helper_adsorption_detailed(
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
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    simplify_in_worker: bool = False,
    **kwargs,
) -> AdsorptionComputeDetail:
    """Adsorption search with optional pre-product-vib dedup & simplify."""
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
        graph_label += f"_{gas.get_key_for_metadata()}"

    assert graph.ncore > 0, "graph must have core"
    if initial_atoms is None:
        adsorption_helper = Helper(
            atoms=graph.to_ase(
                exclude_bond_attibutes=True,
                exclude_energetics=True,
            ).copy(),
            adsorbate=gas,
            core=np.unique(graph.idx_core),
            nfibonacci=int(config.exploration.nfibonacci),
            use_direct=True,
            use_raw=True,
        )
        if irun is None:
            irun = np.random.randint(0, adsorption_helper.nrun)
        initial_atoms = adsorption_helper.__call__(irun=irun)
    assert isinstance(initial_atoms, Atoms), "Impossible !"
    init_graph = graph.update_adsorption(
        Atoms(
            numbers=initial_atoms.numbers[graph.natoms :],
            positions=initial_atoms.positions[graph.natoms :],
        ),
        parse_bonds=config.bonds,  # type: ignore
        **kwargs,
    )

    use_pre_vib_dedup = (
        bool(config.exploration.skip_product_vib_on_known)
        and known_events is not None
    )

    product_result, (_, lst), _ = helper_optimization(
        config=config,
        graph=init_graph,
        **(
            kwargs
            | dict(
                graph_label=graph_label,
                allow_hash_change=True,
                raise_when_fail=False,
                deep_copy=deep_copy,
                run_vibration=not use_pre_vib_dedup,
            )
        ),
    )
    if isinstance(product_result, str):
        e = HelperException(msg=product_result, label=graph_label)
        if raise_when_fail:
            raise e
        return AdsorptionComputeDetail(
            event_or_msg=str(e),
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
        )

    if not allow_fixed_atoms_adsorption:
        break_bonds, make_bonds = graph.bond_difference(product_result)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, product_result.idx_fix)):
            kp = product_result.get_key_for_metadata()
            e = HelperException(
                msg="fixed bonds modified for product",
                label=f"{graph_label}, P={kp}",
            )
            if raise_when_fail:
                raise e
            return AdsorptionComputeDetail(
                event_or_msg=str(e),
                graph_label=graph_label,
                trajectory=lst,
                cost_time=perf_counter() - start,
            )

    if use_pre_vib_dedup and known_events is not None:
        prov_hash = _provisional_event_hash(
            r=graph,
            p=product_result,
            t=None,
            g=gas,
            simplified_threshold=float(config.event.simplified_threshold),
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
        try:
            product_result, _ = __helper_vibration(
                result_atoms=lst[-1].copy(),
                result_label=graph_label,
                result=product_result,
                deep_copy=deep_copy,
                check_minima=True,
                check_ts=False,
                config=config,
                start=start,
            )
        except Exception as e:
            if raise_when_fail:
                raise e
            return AdsorptionComputeDetail(
                event_or_msg=str(e),
                graph_label=graph_label,
                trajectory=lst,
                cost_time=perf_counter() - start,
            )

    try:
        rxn = Adsorption(R=graph, P=product_result, G=gas)
        already_simplified = False
        if simplify_in_worker and float(config.event.simplified_threshold) > 0:
            rxn = rxn.simplify(
                env_radius=float(config.event.simplified_threshold),
            )
            already_simplified = True
    except Exception as e:
        if raise_when_fail:
            raise e
        return AdsorptionComputeDetail(
            event_or_msg=str(e),
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
        )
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
    **kwargs,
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
    val: Adsorption | str
    if detail.event_or_msg is not None:
        val = detail.event_or_msg
    else:
        val = f"pre-matched:{detail.matched_event_hash}"
    return (
        val,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
        "adsorption",
    )


def _geometry_settings(config: Config) -> tuple[float, bool, int]:
    geometry = config.geometry
    return (
        float(geometry.tolerance),
        bool(geometry.allow_reflection),
        int(geometry.max_branches),
    )


def _tolerance_for_cluster(
    config: Config,
    network: ReactionNetwork,
    cluster_key: str,
) -> float:
    tolerance, _, _ = _geometry_settings(config)
    if tolerance <= 0:
        return 0.0
    return min(
        tolerance,
        network.equivalence.get_delta(cluster_key, default=tolerance),
    )


def record_reconstruction(
    config: Config,
    network: ReactionNetwork,
    for_cluster: str,
    rmsd: float,
    n_atoms: int,
) -> tuple[bool, float, float]:
    """Record an L3a reconstruction check and optionally halve delta.

    Returns:
        ``(success, delta, limit)``.  When tolerance is disabled or the
        check is turned off, returns ``(True, 0.0, inf)``.
    """
    geometry = config.geometry
    if not bool(geometry.reconstruction_check):
        return True, 0.0, float("inf")
    tolerance = float(geometry.tolerance)
    if tolerance <= 0:
        return True, 0.0, float("inf")
    delta = min(
        tolerance,
        network.equivalence.get_delta(for_cluster, default=tolerance),
    )
    limit = delta / float(np.sqrt(max(int(n_atoms), 1)))
    if rmsd > limit:
        network.equivalence.record_failure(for_cluster, default=tolerance)
        if bool(geometry.delta_halving):
            network.equivalence.halve(for_cluster, default=tolerance)
        network.persistence_equivalence()
        return False, delta, limit
    network.equivalence.record_attempt(for_cluster, default=tolerance)
    network.persistence_equivalence()
    return True, delta, limit


def compute_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
    pattern: SysGraph,
    tolerance: float = 0.0,
) -> tuple[str, bool, np.ndarray | None]:
    """Match a system against a pre-read reaction pattern.

    `tolerance` is the per-cluster ITLEE delta (0 disables tolerant
    matching); callers resolve it so that local and Ray paths agree.
    """
    _, allow_reflection, max_branches = _geometry_settings(config)
    result = system.get_match_mode(  # type: ignore
        pattern=pattern,
        algorithm="lad",
        return_match_target=True,
        only_number_color=False,
        only_count=False,
        tolerance=tolerance if tolerance > 0 else None,
        other_tolerance=tolerance if tolerance > 0 else None,
        allow_reflection=allow_reflection,
        max_branches=max_branches,
    )
    assert not isinstance(result, int)
    return rxn_key, rxn_is_forward, result


def compute_apply(
    config: Config,
    system: System | Atoms,
    rxn_key: str,
    forward: bool,
    match_mode: np.ndarray | None,
    rxn: EventBase,
    raise_when_fail: bool = True,
    tolerance: float = 0.0,
) -> tuple[str, bool, Atoms | str, float]:
    """Apply a pre-read reaction to a system.

    When `match_mode` is None and `tolerance > 0`, a tolerant graph match
    is performed first; see `compute_match` for `tolerance`.
    """
    if not forward:
        rxn = rxn.reversed
    try:
        if match_mode is None:
            if tolerance > 0:
                assert isinstance(system, System)
                _, allow_reflection, max_branches = _geometry_settings(config)
                match_mode = system.get_match_mode(  # type: ignore
                    pattern=rxn.R,
                    algorithm="lad",
                    return_match_target=True,
                    only_number_color=False,
                    only_count=False,
                    tolerance=tolerance,
                    other_tolerance=tolerance,
                    allow_reflection=allow_reflection,
                    max_branches=max_branches,
                )
                if match_mode is None:
                    return (
                        rxn_key,
                        forward,
                        "no tolerant graph match",
                        np.inf,
                    )
            else:
                atoms, rmsd = rxn.apply(system)
                return rxn_key, forward, atoms, rmsd
        atoms, rmsd = rxn.apply(system, matched_indxs=match_mode)
        return rxn_key, forward, atoms, rmsd
    except Exception as e:
        if raise_when_fail:
            raise e
        else:
            return rxn_key, forward, str(e), np.inf


def helper_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
) -> tuple[str, bool, np.ndarray | None]:
    """Helper function for matching process.

    Returns:
        1. the reaction key
        2. the reaction is forward or reversed
        3. the match result

    """
    network = ReactionNetwork.from_config(
        config=config, restart=True, remote_mode=True
    )
    info = network.read_event_info(rxn_key)
    pattern = network.read_sysgraph(
        info.key_r if rxn_is_forward else info.key_p,
        "minima",
        True,
    )
    return compute_match(
        config,
        system,
        rxn_is_forward,
        rxn_key,
        pattern,
        tolerance=_tolerance_for_cluster(config, network, info.for_cluster),
    )


def helper_apply(
    rxn_key: str,
    config: Config,
    system: System | Atoms,
    match_mode: np.ndarray | None,
    raise_when_fail: bool = True,
    forward: bool = True,
) -> tuple[str, bool, Atoms | str, float]:
    network = ReactionNetwork.from_config(
        config=config, restart=True, remote_mode=True
    )
    info = network.read_event_info(rxn_key)
    _, rxn = network.read_event(rxn_key)
    return compute_apply(
        config=config,
        system=system,
        rxn_key=rxn_key,
        forward=forward,
        match_mode=match_mode,
        rxn=rxn,
        raise_when_fail=raise_when_fail,
        tolerance=_tolerance_for_cluster(config, network, info.for_cluster),
    )
