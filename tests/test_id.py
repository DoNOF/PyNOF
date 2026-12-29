"""Pruebas de regresion para la diagonalizacion iterativa."""

from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import scf
from scipy.linalg import eigh

import pynof
from conftest import make_h2, make_lih, make_params


def _trigonometric_state(p):
    gamma = pynof.compute_gammas_trigonometric(p.ndoc, p.ncwo)
    n, _ = pynof.ocupacion_trigonometric(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )
    cj12, ck12 = pynof.PNOFi_selector(n, p)
    return n, cj12, ck12


def _hf_residual(C, H, I, b_mnl, p):
    no1 = p.no1
    try:
        p.no1 = p.nbeta
        n = np.zeros(p.nbf5)
        n[: p.nbeta] = 1.0
        n[p.nbeta : p.nalpha] = 0.5
        cj12 = 2 * np.einsum("i,j->ij", n, n)
        ck12 = np.einsum("i,j->ij", n, n)
        if p.nsoc > 1:
            ck12[p.nbeta : p.nalpha, p.nbeta : p.nalpha] = 2 * np.einsum(
                "i,j->ij", n[p.nbeta : p.nalpha], n[p.nbeta : p.nalpha]
            )
        _, _, _, maxdiff = pynof.ENERGY1r(C, n, H, I, b_mnl, cj12, ck12, p)
        return maxdiff
    finally:
        p.no1 = no1


def test_fmiug_scaling_can_disable_decade_scaling():
    elag = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    fmiug0 = np.array([10.0, 11.0, 12.0])

    fmiug = pynof.fmiug_scaling(fmiug0, elag, 1, 0, 3, scaling=False)

    off_diagonal = elag - elag.T
    expected = np.tril(off_diagonal, -1) + np.tril(off_diagonal, -1).T
    np.fill_diagonal(expected, fmiug0)
    np.testing.assert_allclose(fmiug, expected, atol=1e-14)


def test_diagonalize_fmiug_uses_full_matrix():
    fmiug = np.array([[1.0, 0.2, 0.3], [0.2, 2.0, 0.4], [0.3, 0.4, 3.0]])

    eigval, W = pynof.diagonalize_fmiug(fmiug)

    assert eigval.shape == (3,)
    assert np.max(np.abs(W[2, :2])) > 1e-6
    np.testing.assert_allclose(W.T @ W, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(W @ np.diag(eigval) @ W.T, fmiug, atol=1e-14)


def test_validate_fmiug0_restart_length():
    assert pynof.validate_fmiug0(None, 3) is None
    assert pynof.validate_fmiug0(np.array([]), 3) is None
    fmiug0 = np.arange(3.0)
    assert pynof.validate_fmiug0(fmiug0, 3) is fmiug0

    with pytest.raises(ValueError, match="fmiug0"):
        pynof.validate_fmiug0(np.zeros(2), 3)


def test_compute_energy_rejects_reduced_fmiug0_before_integrals(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.orb_method = "ID"
    monkeypatch.setattr(
        pynof, "compute_integrals", lambda *args: pytest.fail("integrals should not be computed")
    )

    with pytest.raises(ValueError, match="fmiug0"):
        pynof.compute_energy(mol, p, fmiug0=np.zeros(p.nbf - 1), printmode=False)


@pytest.mark.parametrize("maker", [make_h2, make_lih])
@pytest.mark.parametrize("scaling", [False, True])
def test_hfidr_converges_energy_and_lagrange(workdir, maker, scaling):
    mol = maker()
    p = pynof.param(mol, "sto-3g")
    mf = scf.RHF(pynof.as_pyscf_mol(p.wfn))
    mf.verbose = 0
    E_pyscf = mf.kernel()
    assert mf.converged
    p.scaling = scaling
    S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
    _, C0 = eigh(H, S)

    E, C, fmiug0 = pynof.hfidr(
        C0, H, I, b_mnl, mol.nuclear_repulsion_energy(), p, printmode=False
    )

    maxdiff = _hf_residual(C, H, I, b_mnl, p)
    assert maxdiff < p.threshl
    assert E + mol.nuclear_repulsion_energy() == pytest.approx(E_pyscf, abs=2e-4)
    assert np.max(np.abs(C - C0)) > 1e-3
    assert fmiug0.shape == (p.nbf,)


def test_orboptr_uses_full_orbital_space(workdir):
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.set_ncwo(1)
    p.scaling = False
    p.diis = False
    p.maxloop = 1
    p.threshec = -1.0
    S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
    _, C = eigh(H, S)
    n, cj12, ck12 = _trigonometric_state(p)

    _, C1, nit, _, _, fmiug0 = pynof.orboptr(
        C, n, H, I, b_mnl, cj12, ck12, 0, 0, None, p, printmode=False
    )

    assert nit == 0
    assert fmiug0.shape == (p.nbf,)
    assert np.max(np.abs(C1 - C)) > 1e-6


def test_orboptr_adaptive_scaling_uses_reference_and_strict_iteration(monkeypatch):
    p = SimpleNamespace(
        nbf=2,
        threshl=1e-3,
        scaling=True,
        nzeros=0,
        sumdiff_old=1.0,
        itziter=10,
        nzerosm=5,
        nzerosr=2,
        maxloop=1,
        diis=False,
        threshec=-1.0,
    )

    def fake_energy(C, n, H, I, b_mnl, cj12, ck12, params):
        return 0.0, np.zeros((params.nbf, params.nbf)), 2.0, 1.0

    monkeypatch.setattr(pynof, "ENERGY1r", fake_energy)
    monkeypatch.setattr(
        pynof, "fmiug_scaling", lambda *args: np.zeros((p.nbf, p.nbf))
    )
    monkeypatch.setattr(
        pynof,
        "diagonalize_fmiug",
        lambda fmiug: (np.zeros(p.nbf), np.eye(p.nbf)),
    )
    C = np.eye(p.nbf)
    n = np.array([1.0, 0.0])
    cj12 = np.zeros((p.nbf, p.nbf))
    ck12 = np.zeros((p.nbf, p.nbf))

    *_, itlim, _ = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 2, 2, np.zeros(2), p, False
    )
    assert p.nzeros == 0
    assert p.sumdiff_old == 2.0

    p.sumdiff_old = 1.0
    *_, itlim, _ = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 3, itlim, np.zeros(2), p, False
    )
    assert p.nzeros == 1
    assert itlim == 13


def test_orboptr_early_return_checks_previous_energy(monkeypatch):
    p = SimpleNamespace(
        nbf=2,
        threshl=1e-3,
        threshe=1e-4,
        scaling=False,
        nzeros=0,
        sumdiff_old=0.0,
        itziter=10,
        nzerosm=5,
        nzerosr=2,
        maxloop=1,
        diis=False,
        threshec=-1.0,
    )
    diagonalizations = []

    def fake_energy(C, n, H, I, b_mnl, cj12, ck12, params):
        return 0.0, np.zeros((params.nbf, params.nbf)), 0.0, 0.0

    def fake_diagonalize(fmiug):
        diagonalizations.append(True)
        return np.arange(1.0, p.nbf + 1.0), np.eye(p.nbf)

    monkeypatch.setattr(pynof, "ENERGY1r", fake_energy)
    monkeypatch.setattr(pynof, "diagonalize_fmiug", fake_diagonalize)
    C = np.eye(p.nbf)
    n = np.array([1.0, 0.0])
    cj12 = np.zeros((p.nbf, p.nbf))
    ck12 = np.zeros((p.nbf, p.nbf))

    _, _, _, success, _, fmiug0 = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 1, 0, np.zeros(2), p, False,
        E_diff_prev=1e-3,
    )

    assert not success
    assert len(diagonalizations) == 1
    np.testing.assert_allclose(fmiug0, [1.0, 2.0], atol=0.0)

    _, C_legacy, _, success, _, fmiug0 = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 1, 0, np.zeros(2), p, False
    )

    assert success
    assert C_legacy is C
    assert len(diagonalizations) == 1
    np.testing.assert_allclose(fmiug0, [0.0, 0.0], atol=0.0)

    _, _, _, success, _, fmiug0 = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 1, 0, np.zeros(2), p, False,
        E_diff_prev=None,
    )

    assert not success
    assert len(diagonalizations) == 2
    np.testing.assert_allclose(fmiug0, [1.0, 2.0], atol=0.0)

    _, _, _, success, _, fmiug0 = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 1, 0, np.zeros(2), p, False,
        E_diff_prev=1e-5,
    )

    assert success
    assert len(diagonalizations) == 2
    np.testing.assert_allclose(fmiug0, [0.0, 0.0], atol=0.0)


def test_id_waits_for_measured_external_energy_change(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 4
    p.orb_method = "ID"
    p.occ_method = "Trigonometric"
    p.maxit = 5
    p.title = "id_measured_energy"
    C = np.eye(p.nbf)
    n = np.array([0.8, 0.2])
    state = {"energy": -1.0}
    energies = iter([-1.0, -1.0, -2.0, -2.0, -2.0, -2.0])
    occ_energies = []
    history = []

    monkeypatch.setattr(
        pynof,
        "compute_integrals",
        lambda *args: (np.eye(2), None, None, np.zeros((2, 2)), None, None, None),
    )
    monkeypatch.setattr(pynof, "check_ortho", lambda C, S, p, printmode=True: C)
    monkeypatch.setattr(pynof, "calcorbg", lambda *args: np.zeros(p.nvar))
    monkeypatch.setattr(pynof, "computeJKH_MO", lambda *args: (None, None, None))
    monkeypatch.setattr(pynof, "calcoccg", lambda *args: np.zeros(p.nv))
    monkeypatch.setattr(pynof, "fchk", lambda *args: None)

    def fake_energy(C, n, H, I, b_mnl, cj12, ck12, params):
        return state["energy"], np.zeros((params.nbf, params.nbf)), 0.0, 0.0

    def fake_occoptr(gamma, C, H, I, b_mnl, params):
        energy = next(energies)
        state["energy"] = energy
        occ_energies.append(energy)
        cj12, ck12 = pynof.PNOFi_selector(n, params)
        return energy, 0, True, gamma, n, cj12, ck12

    def fake_orboptr(
        C, n, H, I, b_mnl, cj12, ck12, i_ext, itlim, fmiug0, params,
        printmode, E_diff_prev=None,
    ):
        history.append(E_diff_prev)
        success = (
            (i_ext == 0 and E_diff_prev is None)
            or (E_diff_prev is not None and abs(E_diff_prev) < params.threshe)
        )
        return state["energy"], C, 0, success, itlim, fmiug0

    monkeypatch.setattr(pynof, "ENERGY1r", fake_energy)
    monkeypatch.setattr(pynof, "occoptr", fake_occoptr)
    monkeypatch.setattr(pynof, "orboptr", fake_orboptr)

    E, _, _, _ = pynof.compute_energy(mol, p, C=C, n=n, printmode=False, dipole=False)

    assert occ_energies == [-1.0, -1.0, -2.0, -2.0, -2.0]
    assert history == [None, 0.0, -1.0, 0.0]
    assert E == pytest.approx(mol.nuclear_repulsion_energy() - 2.0)


def test_orboptr_initializes_missing_fmiug0_after_early_exit(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.scaling = False
    p.diis = False
    C = np.eye(p.nbf)
    n, cj12, ck12 = _trigonometric_state(p)
    residuals = iter([0.0, 1.0, 1.0])

    def fake_energy(C, n, H, I, b_mnl, cj12, ck12, params):
        return 0.0, np.eye(params.nbf), 0.0, next(residuals)

    monkeypatch.setattr(pynof, "ENERGY1r", fake_energy)

    _, _, _, success, _, fmiug0 = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 0, 0, None, p, False
    )
    assert success
    assert fmiug0 is None

    _, _, _, success, _, fmiug0 = pynof.orboptr(
        C, n, None, None, None, cj12, ck12, 1, 0, fmiug0, p, False,
        E_diff_prev=0.0,
    )

    assert not success
    assert fmiug0 is not None
    assert fmiug0.shape == (p.nbf,)
    assert np.all(np.isfinite(fmiug0))


def test_softmax_order_returns_consistent_permutation():
    p = make_params(no1=2, ndoc=2, nsoc=2, ncwo=2, occ_method="Softmax")
    p.nbf = p.nbf5 + 2
    C = np.linalg.qr(np.random.default_rng(33).normal(size=(p.nbf, p.nbf)))[0]
    gamma = np.array([1.5, -0.5, 2.0, -1.2])
    n, _ = pynof.ocupacion_softmax(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )

    C1, gamma1, perm = pynof.order_occupations_softmax(
        C, gamma, None, None, None, p, return_permutation=True
    )
    n1, _ = pynof.ocupacion_softmax(
        gamma1, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )

    np.testing.assert_allclose(C1, C[:, perm], atol=1e-14)
    np.testing.assert_allclose(n1, n[perm[: p.nbf5]], atol=1e-14)
    D0 = C[:, : p.nbf5] @ np.diag(n) @ C[:, : p.nbf5].T
    D1 = C1[:, : p.nbf5] @ np.diag(n1) @ C1[:, : p.nbf5].T
    np.testing.assert_allclose(D1, D0, atol=1e-14)
    np.testing.assert_allclose(np.sort(perm), np.arange(p.nbf), atol=0.0)


def test_order_subspaces_returns_consistent_permutation(monkeypatch):
    p = make_params(no1=2, ndoc=2, nsoc=2, ncwo=2, occ_method="Softmax")
    p.nbf = p.nbf5 + 2
    C = np.linalg.qr(np.random.default_rng(33).normal(size=(p.nbf, p.nbf)))[0]
    gamma = np.array([1.5, -0.5, 2.0, -1.2])
    n, _ = pynof.ocupacion_softmax(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )
    elag = np.diag(np.arange(p.nbf, dtype=float)[::-1])
    monkeypatch.setattr(
        pynof,
        "ENERGY1r",
        lambda C, n, H, I, b_mnl, cj12, ck12, params: (
            0.0,
            np.zeros((params.nbf, params.nbf)),
            0.0,
            0.0,
        ),
    )

    C1, n1, _, perm = pynof.order_subspaces(
        C, n, elag, None, None, None, p, return_permutation=True
    )

    np.testing.assert_allclose(C1, C[:, perm], atol=1e-14)
    np.testing.assert_allclose(n1, n[perm[: p.nbf5]], atol=1e-14)
    D0 = C[:, : p.nbf5] @ np.diag(n) @ C[:, : p.nbf5].T
    D1 = C1[:, : p.nbf5] @ np.diag(n1) @ C1[:, : p.nbf5].T
    np.testing.assert_allclose(D1, D0, atol=1e-14)
    np.testing.assert_allclose(np.sort(perm), np.arange(p.nbf), atol=0.0)


def test_orboptr_diis_supports_maxloop_31(workdir):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.scaling = False
    p.diis = True
    p.thdiis = np.inf
    p.ndiis = 100
    p.perdiis = False
    p.maxloop = 31
    p.threshec = -1.0
    S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
    C = pynof.orthonormalize(
        np.random.default_rng(4).normal(size=(p.nbf, p.nbf)), S
    )
    n, cj12, ck12 = _trigonometric_state(p)
    _, elag, _, maxdiff = pynof.ENERGY1r(C, n, H, I, b_mnl, cj12, ck12, p)
    assert maxdiff > p.threshl

    _, _, nit, _, _, fmiug0 = pynof.orboptr(
        C,
        n,
        H,
        I,
        b_mnl,
        cj12,
        ck12,
        1,
        0,
        np.diag(elag).copy(),
        p,
        printmode=False,
    )

    assert nit == 30
    assert fmiug0.shape == (p.nbf,)


def test_early_converged_restart_serializes_empty_fmiug0(workdir):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 8
    p.occ_method = "Softmax"
    p.orb_method = "ID"
    p.title = "id_base"
    E, C, n, _ = pynof.compute_energy(mol, p, printmode=False)

    p = pynof.param(mol, "sto-3g")
    p.ipnof = 8
    p.occ_method = "Softmax"
    p.orb_method = "ID"
    p.title = "id_empty_restart"
    E1, _, _, fmiug0 = pynof.compute_energy(
        mol, p, C=C, n=n, fmiug0=None, printmode=False
    )

    assert E1 == pytest.approx(E, abs=1e-12)
    assert fmiug0 is None
    assert pynof.read_fmiug0(p.title) is None
    assert np.load(p.title + "_fmiug0.npy").size == 0


def test_hfidr_guess_initializes_id_diagonal(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.occ_method = "Softmax"
    p.orb_method = "ID"
    p.title = "id_hfidr_guess"
    expected = np.arange(1.0, p.nbf + 1.0)
    captured = []

    class StopCalculation(Exception):
        pass

    def fake_hfidr(Cguess, H, I, b_mnl, E_nuc, params, printmode):
        return 0.0, Cguess, expected

    def fake_orboptr(
        C, n, H, I, b_mnl, cj12, ck12, i_ext, itlim, fmiug0, params,
        printmode, E_diff_prev=None,
    ):
        captured.append(fmiug0)
        raise StopCalculation

    monkeypatch.setattr(pynof, "hfidr", fake_hfidr)
    monkeypatch.setattr(pynof, "orboptr", fake_orboptr)

    with pytest.raises(StopCalculation):
        pynof.compute_energy(mol, p, guess="HFIDr", printmode=False)

    assert len(captured) == 1
    np.testing.assert_allclose(captured[0], expected, atol=0.0)


def test_id_checks_residual_after_occupation_update(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 4
    p.orb_method = "ID"
    p.occ_method = "Trigonometric"
    p.maxit = 5
    p.title = "id_post_occ_residual"
    C = np.eye(p.nbf)
    n = np.array([0.8, 0.2])
    residuals = iter([0.0, 1.0, 0.0, 0.0])
    residual_calls = []
    occ_calls = []

    monkeypatch.setattr(
        pynof,
        "compute_integrals",
        lambda *args: (np.eye(2), None, None, np.zeros((2, 2)), None, None, None),
    )
    monkeypatch.setattr(pynof, "check_ortho", lambda C, S, p, printmode=True: C)
    monkeypatch.setattr(pynof, "calcorbg", lambda *args: np.zeros(p.nvar))
    monkeypatch.setattr(pynof, "computeJKH_MO", lambda *args: (None, None, None))
    monkeypatch.setattr(pynof, "calcoccg", lambda *args: np.zeros(p.nv))
    monkeypatch.setattr(pynof, "fchk", lambda *args: None)

    def fake_energy(C, n, H, I, b_mnl, cj12, ck12, params):
        residual = next(residuals)
        residual_calls.append(residual)
        return -1.0, np.zeros((params.nbf, params.nbf)), 0.0, residual

    def fake_occoptr(gamma, C, H, I, b_mnl, params):
        occ_calls.append(True)
        cj12, ck12 = pynof.PNOFi_selector(n, params)
        return -1.0, 0, True, gamma, n, cj12, ck12

    def fake_orboptr(
        C, n, H, I, b_mnl, cj12, ck12, i_ext, itlim, fmiug0, params,
        printmode, E_diff_prev=None,
    ):
        return -1.0, C, 0, True, itlim, fmiug0

    monkeypatch.setattr(pynof, "ENERGY1r", fake_energy)
    monkeypatch.setattr(pynof, "occoptr", fake_occoptr)
    monkeypatch.setattr(pynof, "orboptr", fake_orboptr)

    pynof.compute_energy(mol, p, C=C, n=n, printmode=False, dipole=False)

    assert len(occ_calls) == 4
    assert residual_calls == [0.0, 1.0, 0.0, 0.0]


def test_maxit_exhaustion_raises_without_saving_restart(workdir):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.orb_method = "ID"
    p.maxit = 0
    p.title = "id_exhausted"

    with pytest.raises(RuntimeError, match="no convergi"):
        pynof.compute_energy(mol, p, guess="Core", printmode=False)

    assert not (workdir / "id_exhausted_C.npy").exists()
    assert not (workdir / "id_exhausted_n.npy").exists()
    assert not (workdir / "id_exhausted_fmiug0.npy").exists()


def test_read_all_without_fmiug0_returns_none(workdir):
    title = "legacy_restart"
    C = np.eye(2)
    n = np.array([0.8, 0.2])
    np.save(workdir / f"{title}_C.npy", C)
    np.save(workdir / f"{title}_n.npy", n)

    C1, n1, fmiug0 = pynof.read_all(title)

    np.testing.assert_allclose(C1, C, atol=0.0)
    np.testing.assert_allclose(n1, n, atol=0.0)
    assert fmiug0 is None
