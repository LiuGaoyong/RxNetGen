# ruff: noqa: D100, D101, D102, D103, D104
"""Unit tests for Lanczos min-mode search, GPR-Dimer, and saddle backends.

The Lanczos minimum-mode estimator is validated directly against ASE's
central finite-difference Cartesian Hessian (the exact finite-difference
Hessian underlying ``ase.vibrations.Vibrations`` / ``asetools.call_vib``).
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.vibrations.data import VibrationsData

from rxnetgen.config import SaddleConfig
from rxnetgen.utils import asetools
from rxnetgen.utils.saddle_search import (
    DerivativeGP,
    call_artn_saddle,
    call_gpr_dimer_saddle,
    call_lanczos_saddle,
    call_saddle_search,
    lanczos_min_mode,
)


class _AnalyticSaddleCalc(Calculator):
    """Smooth 2-atom 3D analytical double-well saddle potential.

    Atom 0 is fixed at origin; atom 1 moves in a quartic double well along x
    with harmonic confinement in y, z and mild x-y coupling:
        V(x, y, z) = a * (x^2 - 1)^2 + 0.5 * ky * (y - c * x^2)^2
                     + 0.5 * kz * z^2
    Minima at (±1, c, 0) with V = 0; exact saddle at (0, 0, 0) with V = a,
    Hessian diag(-4a, ky, kz), lowest eigenvalue = -4a along e_x.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        a: float = 0.5,
        ky: float = 3.0,
        kz: float = 4.5,
        coupling: float = 0.15,
    ) -> None:
        super().__init__()
        self.a = float(a)
        self.ky = float(ky)
        self.kz = float(kz)
        self.coupling = float(coupling)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(
            atoms, properties or ["energy", "forces"], system_changes
        )
        assert atoms is not None
        pos = atoms.get_positions()
        x, y, z = pos[1] - pos[0]
        a, ky, kz, c = self.a, self.ky, self.kz, self.coupling

        u = y - c * x * x
        energy = a * (x * x - 1.0) ** 2 + 0.5 * ky * u * u + 0.5 * kz * z * z
        dedx = 4.0 * a * x * (x * x - 1.0) - 2.0 * ky * c * x * u
        dedy = ky * u
        dedz = kz * z

        forces = np.zeros_like(pos)
        forces[1] = np.array([-dedx, -dedy, -dedz])
        forces[0] = -forces[1]
        self.results = {"energy": float(energy), "forces": forces}


def _ase_fd_cartesian_hessian(
    atoms: Atoms,
    calc: Calculator,
    *,
    free_mask: np.ndarray,
    delta: float = 1e-2,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute exact ASE central-FD Cartesian Hessian over free coordinates.

    Matches ASE's ``Vibrations`` finite-difference displacement stencil
    (``±delta`` on each free Cartesian coordinate) prior to mass-weighting.
    Returns ``(hess_free, min_eigenvalue, min_eigenvector_nx3)``.
    """
    free_idx = np.flatnonzero(free_mask)
    n_free = len(free_idx)
    dim = 3 * n_free
    hess = np.zeros((dim, dim), dtype=float)
    base_pos = atoms.get_positions().copy()

    def _forces_free(pos: np.ndarray) -> np.ndarray:
        work = atoms.copy()
        work.constraints = []
        work.set_positions(pos)
        work.calc = calc
        f = np.asarray(work.get_forces(apply_constraint=False), dtype=float)
        return f[free_idx].reshape(-1)

    for k in range(dim):
        atom_i = free_idx[k // 3]
        coord_j = k % 3
        p_plus = base_pos.copy()
        p_plus[atom_i, coord_j] += delta
        f_plus = _forces_free(p_plus)

        p_minus = base_pos.copy()
        p_minus[atom_i, coord_j] -= delta
        f_minus = _forces_free(p_minus)

        hess[:, k] = -(f_plus - f_minus) / (2.0 * delta)

    hess = 0.5 * (hess + hess.T)
    evals, evecs = np.linalg.eigh(hess)
    min_eval = float(evals[0])
    min_vec_free = evecs[:, 0]
    min_vec_nx3 = np.zeros((len(atoms), 3), dtype=float)
    min_vec_nx3[free_idx] = min_vec_free.reshape(-1, 3)
    return hess, min_eval, min_vec_nx3


def _make_pt100_adatom_near_bridge() -> tuple[Atoms, np.ndarray]:
    """Pt(100) slab + Pt adatom displaced toward the hollow->bridge saddle."""
    atoms = fcc100("Pt", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    fixed_mask = np.asarray([atom.tag > 0 for atom in atoms], dtype=bool)
    free_mask = ~fixed_mask
    atoms.set_constraint(FixAtoms(mask=fixed_mask.tolist()))
    cell_x = float(atoms.cell[0, 0])
    atoms.positions[-1, 0] += 0.25 * cell_x
    atoms.positions[-1, 2] += 0.25
    return atoms, free_mask


def test_lanczos_min_mode_matches_ase_fd_hessian_on_analytic_potential() -> (
    None
):
    atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.18, 0.04, -0.02]])
    atoms.set_constraint(FixAtoms(indices=[0]))
    free_mask = np.array([False, True])
    calc = _AnalyticSaddleCalc(a=0.6, ky=3.2, kz=4.8, coupling=0.2)

    hess, ref_eval, ref_mode = _ase_fd_cartesian_hessian(
        atoms, calc, free_mask=free_mask, delta=1e-2
    )
    assert ref_eval < 0.0

    # Cross-check VibrationsData constructed from the same FD Hessian against
    # asetools.call_vib so we verify exact equivalence with ASE's FD scheme.
    vib_data = VibrationsData.from_2d(atoms, hess, indices=[1])
    freqs_from_h = np.sort(
        np.where(
            np.imag(vib_data.get_frequencies()) > 0,
            -np.imag(vib_data.get_frequencies()),
            np.real(vib_data.get_frequencies()),
        )
    )
    freqs_call_vib, _ = asetools.call_vib(
        atoms.copy(), calc, ignore_fqmin=0.0, indices=[1]
    )
    np.testing.assert_allclose(freqs_from_h, np.sort(freqs_call_vib), atol=1.0)

    # Compare lanczos_min_mode against ASE FD Cartesian Hessian ground truth
    # (both forward FD and central FD).
    init_v = np.random.default_rng(11).standard_normal(3)
    for use_central in (False, True):
        curv, mode, n_calls = lanczos_min_mode(
            atoms.copy(),
            calc,
            free_mask,
            init_vec=init_v,
            max_iter=15,
            tol=1e-4,
            fd_step=1e-2,
            central_fd=use_central,
        )
        assert n_calls > 0
        rel_tol = 1e-4 if use_central else 1e-2
        assert curv == pytest.approx(ref_eval, rel=rel_tol, abs=rel_tol)
        cos_align = abs(float(np.dot(mode.reshape(-1), ref_mode.reshape(-1))))
        assert cos_align > (0.9999 if use_central else 0.998)
        np.testing.assert_allclose(mode[0], np.zeros(3), atol=1e-12)


def test_lanczos_min_mode_matches_ase_fd_hessian_on_emt_cluster() -> None:
    atoms, free_mask = _make_pt100_adatom_near_bridge()
    calc = EMT()

    hess, ref_eval, ref_mode = _ase_fd_cartesian_hessian(
        atoms, calc, free_mask=free_mask, delta=1e-2
    )
    assert ref_eval < -0.1

    # Cross-check with asetools.call_vib on the exact same EMT configuration.
    freqs_vib, _ = asetools.call_vib(
        atoms.copy(),
        calc,
        ignore_fqmin=0.0,
        indices=np.flatnonzero(free_mask),
    )
    assert np.min(freqs_vib) < -10.0

    vib_data = VibrationsData.from_2d(
        atoms, hess, indices=np.flatnonzero(free_mask)
    )
    freqs_h = np.sort(
        np.where(
            np.imag(vib_data.get_frequencies()) > 0,
            -np.imag(vib_data.get_frequencies()),
            np.real(vib_data.get_frequencies()),
        )
    )
    np.testing.assert_allclose(freqs_h, np.sort(freqs_vib), atol=1.5)

    # Validate lanczos_min_mode against ASE FD Cartesian Hessian ground truth.
    init_v = np.random.default_rng(7).standard_normal(3)
    curv, mode, n_calls = lanczos_min_mode(
        atoms.copy(),
        calc,
        free_mask,
        init_vec=init_v,
        max_iter=15,
        tol=1e-4,
        fd_step=1e-2,
        central_fd=True,
    )
    assert n_calls > 0
    assert curv < 0.0
    assert curv == pytest.approx(ref_eval, rel=2e-3, abs=2e-3)
    cos_align = abs(float(np.dot(mode.reshape(-1), ref_mode.reshape(-1))))
    assert cos_align > 0.999
    np.testing.assert_allclose(mode[~free_mask], 0.0, atol=1e-12)

    # Also test multi-atom free mask (adatom + 2 neighboring surface Pt atoms).
    multi = atoms.copy()
    multi_free = np.zeros(len(multi), dtype=bool)
    multi_free[[0, 1, len(multi) - 1]] = True
    multi.set_constraint(FixAtoms(indices=np.flatnonzero(~multi_free).tolist()))
    _, ref_eval_m, ref_mode_m = _ase_fd_cartesian_hessian(
        multi, calc, free_mask=multi_free, delta=1e-2
    )
    curv_m, mode_m, _ = lanczos_min_mode(
        multi.copy(),
        calc,
        multi_free,
        init_vec=np.random.default_rng(19).standard_normal(9),
        max_iter=15,
        tol=1e-4,
        fd_step=1e-2,
        central_fd=True,
    )
    assert curv_m == pytest.approx(ref_eval_m, rel=2e-3, abs=2e-3)
    assert (
        abs(float(np.dot(mode_m.reshape(-1), ref_mode_m.reshape(-1)))) > 0.999
    )


def test_all_saddle_backends_converge_to_same_analytic_saddle() -> None:
    calc = _AnalyticSaddleCalc(a=0.5, ky=3.0, kz=4.5, coupling=0.15)
    base = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.22, 0.05, -0.04]])
    base.set_constraint(FixAtoms(indices=[0]))
    free_mask = np.array([False, True])
    init_mode = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    # Exact saddle is at (0, 0, 0) with E = 0.5 eV, curvature = -4*0.5 = -2.0.
    configs = [
        (
            "lanczos_lbfgs",
            SaddleConfig(
                method="lanczos",
                lanczos_translator="lbfgs",
                lanczos_max_iter=15,
                lanczos_tol=1e-3,
            ),
        ),
        (
            "lanczos_fire",
            SaddleConfig(
                method="lanczos",
                lanczos_translator="fire",
                lanczos_max_iter=15,
                lanczos_tol=1e-3,
            ),
        ),
        (
            "gpr_dimer",
            SaddleConfig(
                method="gpr_dimer",
                gpr_max_train=40,
                gpr_length_scale=0.6,
                gpr_trust_radius=0.15,
            ),
        ),
    ]
    for name, scfg in configs:
        res = call_saddle_search(
            base.copy(),
            calc=calc,
            saddle_cfg=scfg,
            parse_mask_from_atoms=False,
            mask=free_mask,
            max_steps=80,
            fmax=0.02,
            init_mode=init_mode,
            apply_displacement=False,
        )
        assert res.converged, f"{name} did not converge"
        assert res.n_force_calls > 0
        assert res.curvature == pytest.approx(-2.0, abs=0.08)
        e_ts = float(res.final_atoms.get_potential_energy())
        assert e_ts == pytest.approx(0.5, abs=2e-3)
        np.testing.assert_allclose(
            res.final_atoms.positions[1], [0.0, 0.0, 0.0], atol=2e-2
        )


def test_all_saddle_backends_converge_on_emt_pt100_bridge() -> None:
    atoms, free_mask = _make_pt100_adatom_near_bridge()
    start = atoms.copy()
    start.positions[-1, 0] -= 0.15
    start.positions[-1, 1] += 0.08
    init_mode = np.zeros((len(start), 3))
    init_mode[-1] = np.array([1.0, 0.0, 0.0])

    # 1) ASE Dimer reference
    hollow = fcc100("Pt", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(hollow, "Pt", 1.611, "hollow")
    hollow.set_constraint(FixAtoms(mask=[a.tag > 0 for a in hollow]))
    disp = start.positions - hollow.positions
    res_ase = call_saddle_search(
        hollow.copy(),
        calc=EMT(),
        saddle_cfg=SaddleConfig(method="ase_dimer"),
        displacement=disp,
        parse_mask_from_atoms=False,
        mask=free_mask,
        max_steps=120,
        fmax=0.03,
    )
    assert res_ase.converged
    e_ase = float(res_ase.final_atoms.get_potential_energy())

    # 2) Lanczos saddle search
    res_lan = call_lanczos_saddle(
        start.copy(),
        calc=EMT(),
        parse_mask_from_atoms=False,
        mask=free_mask,
        max_steps=80,
        fmax=0.03,
        lanczos_translator="lbfgs",
        init_mode=init_mode,
        apply_displacement=False,
    )
    assert res_lan.converged
    assert res_lan.curvature < -0.1
    e_lan = float(res_lan.final_atoms.get_potential_energy())
    assert e_lan == pytest.approx(e_ase, abs=2e-3)

    # 3) GPR-Dimer saddle search
    res_gpr = call_gpr_dimer_saddle(
        start.copy(),
        calc=EMT(),
        parse_mask_from_atoms=False,
        mask=free_mask,
        max_steps=60,
        fmax=0.03,
        gpr_max_train=40,
        gpr_length_scale=0.6,
        gpr_trust_radius=0.15,
        init_mode=init_mode,
        apply_displacement=False,
    )
    assert res_gpr.converged
    assert res_gpr.curvature < -0.1
    e_gpr = float(res_gpr.final_atoms.get_potential_energy())
    assert e_gpr == pytest.approx(e_ase, abs=2e-3)


def test_lanczos_and_gpr_support_ip_sps_early_pruning() -> None:
    calc = _AnalyticSaddleCalc(a=0.5, ky=3.0, kz=4.5, coupling=0.1)
    base = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [-0.25, 0.04, 0.0]])
    base.set_constraint(FixAtoms(indices=[0]))
    free_mask = np.array([False, True])
    disp = np.array([[0.0, 0.0, 0.0], [0.22, -0.02, 0.0]])
    d_unit = disp[1] / np.linalg.norm(disp[1])
    known_sps = (
        ["sp-known-1"],
        d_unit.reshape(1, -1),
        d_unit.reshape(1, -1),
    )

    for method in ("lanczos", "gpr_dimer"):
        res = call_saddle_search(
            base.copy(),
            calc=calc,
            saddle_cfg=SaddleConfig(method=method),
            displacement=disp,
            parse_mask_from_atoms=False,
            mask=free_mask,
            max_steps=40,
            fmax=0.02,
            known_sps=known_sps,
            thetacutoff=25.0,
            ip_sps_interval=1,
            ip_sps_min_disp=0.1,
            ip_sps_min_neg_steps=1,
            ip_sps_mode_cos_min=0.7,
        )
        assert res.early_matched_hash == "sp-known-1"
        assert res.converged is False


def test_derivative_gp_predicts_quadratic_energy_and_forces() -> None:
    rng = np.random.default_rng(0)
    a_mat = np.diag([2.0, -1.5, 3.0])
    gp = DerivativeGP(length_scale=1.5, noise=1e-7)
    for _ in range(10):
        x = rng.uniform(-0.4, 0.4, size=3)
        e = 0.5 * float(x @ a_mat @ x)
        f = -(a_mat @ x)
        gp.add(x, e, f)
    assert gp.fit() is True

    x_test = np.array([0.1, -0.05, 0.08])
    e_true = 0.5 * float(x_test @ a_mat @ x_test)
    f_true = -(a_mat @ x_test)
    e_pred, f_pred, max_std = gp.predict(x_test)
    assert e_pred == pytest.approx(e_true, abs=5e-3)
    np.testing.assert_allclose(f_pred, f_true, atol=2e-2)
    assert max_std >= 0.0


def test_artn_escapes_harmonic_basin_to_exact_analytic_saddle() -> None:
    """ARTn leaves basin (-1, c, 0), crosses inflection, finds (0, 0, 0)."""
    calc = _AnalyticSaddleCalc(a=0.5, ky=3.0, kz=4.5, coupling=0.15)
    # Start directly at the local minimum (-1, c, 0) where Hessian evals > 0.
    atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [-1.0, 0.15, 0.0]])
    atoms.set_constraint(FixAtoms(indices=[0]))
    push = np.array([[0.0, 0.0, 0.0], [1.0, 0.05, -0.02]])

    res = call_saddle_search(
        atoms,
        calc=calc,
        saddle_cfg=SaddleConfig(
            method="artn",
            artn_ninit=2,
            artn_push_step_size=0.2,
            artn_eigen_step_size=0.2,
            artn_eigval_thr=-0.05,
            artn_nsmooth=3,
            artn_nperp_limitation=[2, 4, 8, -1],
        ),
        displacement=push,
        max_steps=120,
        fmax=1e-2,
        seed=0,
    )
    assert res.converged is True
    assert res.curvature == pytest.approx(-2.0, abs=0.08)
    pos = res.final_atoms.get_positions()
    np.testing.assert_allclose(pos[0], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pos[1], [0.0, 0.0, 0.0], atol=1.5e-2)
    assert float(res.final_atoms.get_potential_energy()) == pytest.approx(
        0.5, abs=1e-3
    )


def test_r_artn_refines_from_guessed_saddle_with_ninit_zero() -> None:
    """r-ARTn (artn_ninit=0 / apply_displacement=False) refines directly."""
    calc = _AnalyticSaddleCalc(a=0.6, ky=3.2, kz=4.8, coupling=0.2)
    atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.22, 0.08, -0.04]])
    atoms.set_constraint(FixAtoms(indices=[0]))

    res = call_artn_saddle(
        atoms,
        calc=calc,
        apply_displacement=False,
        artn_ninit=0,
        artn_nsmooth=0,
        artn_eigval_thr=-0.05,
        max_steps=80,
        fmax=1e-2,
        seed=1,
    )
    assert res.converged is True
    assert res.curvature == pytest.approx(-2.4, abs=0.1)
    np.testing.assert_allclose(
        res.final_atoms.get_positions()[1], [0.0, 0.0, 0.0], atol=1.5e-2
    )


def test_artn_pt100_adatom_diffusion_respects_fixatoms() -> None:
    """Ported & corrected from Alchemist test_artn_Pt_diffusion (EMT)."""
    from ase.optimize import LBFGS

    atoms = fcc100("Pt", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    fixed_mask = np.asarray([atom.tag > 0 for atom in atoms], dtype=bool)
    atoms.set_constraint(FixAtoms(mask=fixed_mask.tolist()))
    calc = EMT()
    atoms.calc = calc
    assert LBFGS(atoms, logfile=None).run(fmax=0.02)
    slab_pos0 = atoms.get_positions()[fixed_mask].copy()
    e_min = float(atoms.get_potential_energy())

    # Push adatom toward adjacent bridge site along [1, 0, 0.15] (cone/guess).
    push = np.zeros_like(atoms.get_positions())
    push[-1] = [1.0, 0.0, 0.15]
    res = call_saddle_search(
        atoms.copy(),
        calc=calc,
        saddle_cfg=SaddleConfig(
            method="artn",
            artn_ninit=2,
            artn_push_step_size=0.25,
            artn_eigen_step_size=0.2,
            artn_eigval_thr=-0.05,
            artn_nsmooth=2,
            artn_nperp_limitation=[2, 4, 8, -1],
        ),
        displacement=push,
        max_steps=160,
        fmax=0.05,
        seed=7,
    )
    assert res.converged is True
    assert res.curvature < -0.1
    e_sad = float(res.final_atoms.get_potential_energy())
    assert e_sad > e_min + 0.1
    # Fixed slab atoms must not move at all.
    np.testing.assert_allclose(
        res.final_atoms.get_positions()[fixed_mask], slab_pos0, atol=1e-12
    )
    # Cross-check against ASE FD Hessian at the converged saddle.
    _, fd_eval, _ = _ase_fd_cartesian_hessian(
        res.final_atoms, calc, free_mask=~fixed_mask, delta=1e-2
    )
    assert fd_eval < -0.1
    assert res.curvature == pytest.approx(fd_eval, rel=0.1, abs=0.05)


def test_artn_config_validation_rejects_invalid_parameters() -> None:
    from rxnetgen.config import (
        Config,
        _validate_saddle_recycling_superbasin_config,
    )

    cfg = Config()
    cfg.saddle = SaddleConfig(method="artn")
    _validate_saddle_recycling_superbasin_config(cfg)

    cfg.saddle = SaddleConfig(method="artn", artn_eigval_thr=0.1)
    with pytest.raises(ValueError, match="artn_eigval_thr"):
        _validate_saddle_recycling_superbasin_config(cfg)
