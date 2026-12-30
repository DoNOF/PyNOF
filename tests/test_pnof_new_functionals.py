"""Pruebas de PNOF0, PNOF1, PNOF2, PNOF3 y PNOF6."""

import numpy as np
import pytest

import pynof
from pynof.energy import _configure_ebi
from conftest import (
    finite_diff_gradient,
    finite_diff_jacobian,
    make_ebi_params,
    make_h2,
    make_lih,
    make_params,
    random_mo_integrals,
)


def physical_integrals(nbf5, seed):
    J, K, H = random_mo_integrals(nbf5, seed=seed)
    K[np.diag_indices(nbf5)] = np.diag(J)
    return J, K, H


def occupations(p, x):
    return pynof.ocupacion(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method, p.ipnof
    )


def without_diagonal(matrix):
    result = matrix.copy()
    np.fill_diagonal(result, 0.0)
    return result


@pytest.mark.parametrize("ipnof", [0, 1, 2, 3, 6])
def test_new_coefficient_derivatives_match_finite_differences(ipnof):
    if ipnof == 6:
        p = make_params(ipnof=6, ndoc=2, ncwo=2, occ_method="Softmax")
    else:
        p = make_ebi_params(ipnof, ndoc=2, nvirtual=4)
    n = np.array([0.90, 0.80, 0.10, 0.08, 0.07, 0.05])
    Dcj, Dck = pynof.der_PNOFi_selector(n, np.eye(n.size), p)
    cj, ck = pynof.PNOFi_selector(n, p)
    np.testing.assert_allclose(cj, cj.T, atol=1e-14)
    np.testing.assert_allclose(ck, ck.T, atol=1e-14)

    eps = 1e-6
    for k in range(n.size):
        step = np.zeros_like(n)
        step[k] = eps
        cj_plus, ck_plus = pynof.PNOFi_selector(n + step, p)
        cj_minus, ck_minus = pynof.PNOFi_selector(n - step, p)
        np.testing.assert_allclose(
            2 * Dcj[:, :, k], (cj_plus - cj_minus) / (2 * eps), atol=2e-6, rtol=2e-5
        )
        np.testing.assert_allclose(
            2 * Dck[:, :, k], (ck_plus - ck_minus) / (2 * eps), atol=2e-6, rtol=2e-5
        )


@pytest.mark.parametrize("ipnof", [0, 1, 2, 3])
def test_exact_two_electron_branch(ipnof):
    p = make_ebi_params(ipnof, ndoc=1, nvirtual=2)
    n = np.array([0.80, 0.15, 0.05])
    cj, ck = pynof.PNOFi_selector(n, p)

    root = np.sqrt(n)
    expected_ck = np.outer(root, root)
    expected_ck[1:, 1:] *= -1.0
    np.testing.assert_allclose(without_diagonal(cj), 0.0, atol=1e-14)
    np.testing.assert_allclose(without_diagonal(ck), without_diagonal(expected_ck), atol=1e-14)
    np.testing.assert_allclose(pynof.diagonal_coulomb_weights(n, p), n)

    J, K, H = physical_integrals(n.size, seed=80 + ipnof)
    energy = pynof.calce(n, cj.copy(), ck.copy(), J, K, H, p)
    expected = 2 * np.dot(n, H) + np.dot(n, np.diag(K))
    expected -= 2 * sum(np.sqrt(n[0] * n[q]) * K[0, q] for q in (1, 2))
    expected += sum(
        np.sqrt(n[p_] * n[q]) * K[p_, q]
        for p_ in (1, 2)
        for q in (1, 2)
        if p_ != q
    )
    assert energy == pytest.approx(expected, abs=1e-12)


def test_pnof01_practical_diagonal_and_hole_correction():
    n = np.array([0.90, 0.80, 0.15, 0.15])
    p0 = make_ebi_params(0, ndoc=2, nvirtual=2)
    p1 = make_ebi_params(1, ndoc=2, nvirtual=2)
    cj0, ck0 = pynof.PNOFi_selector(n, p0)
    cj1, ck1 = pynof.PNOFi_selector(n, p1)

    np.testing.assert_allclose(pynof.diagonal_coulomb_weights(n, p0), n**2)
    np.testing.assert_allclose(cj0, 2 * np.outer(n, n))
    np.testing.assert_allclose(cj1, cj0)
    difference = without_diagonal(ck1 - ck0)
    expected = np.zeros_like(difference)
    expected[:2, :2] = np.sqrt(np.outer(1 - n[:2], 1 - n[:2]))
    np.fill_diagonal(expected, 0.0)
    np.testing.assert_allclose(difference, expected, atol=1e-14)

    J, K, H = physical_integrals(n.size, seed=91)
    energy = pynof.calce(n, cj0.copy(), ck0.copy(), J, K, H, p0)
    expected_energy = (
        2 * np.dot(n, H)
        + np.dot(n**2, np.diag(K))
        + np.sum(without_diagonal(cj0) * J.T)
        - np.sum(without_diagonal(ck0) * K.T)
    )
    assert energy == pytest.approx(expected_energy, abs=1e-12)


def test_pnof2_and_pnof3_use_their_own_coefficient_conventions():
    n = np.array([0.90, 0.80, 0.10, 0.08, 0.07, 0.05])
    p2 = make_ebi_params(2, ndoc=2, nvirtual=4)
    p3 = make_ebi_params(3, ndoc=2, nvirtual=4)
    cj2, ck2 = pynof.PNOFi_selector(n, p2)
    cj3, ck3 = pynof.PNOFi_selector(n, p3)

    h = 1 - n
    S = np.sum(h[:2])
    T = (1 - S) / S
    Delta = np.zeros((n.size, n.size))
    Delta[:2, :2] = np.outer(h[:2], h[:2])
    Delta[2:, 2:] = np.outer(n[2:], n[2:])
    Delta[:2, 2:] = T * np.outer(h[:2], n[2:])
    Delta[2:, :2] = Delta[:2, 2:].T
    np.testing.assert_allclose(cj2, 2 * (np.outer(n, n) - Delta))
    np.testing.assert_allclose(cj3, 2 * np.outer(n, n) - Delta)

    root_n = np.sqrt(n)
    root_h = np.sqrt(h)
    np.testing.assert_allclose(ck2[2:, 2:], 0.0, atol=1e-14)
    np.testing.assert_allclose(ck3[2:, 2:], -np.outer(root_n[2:], root_n[2:]))
    cross2 = np.outer(root_n[:2], root_n[2:]) - np.outer(root_h[:2], root_n[2:])
    cross3 = np.outer(root_n[:2], root_n[2:]) + np.outer(root_h[:2], root_n[2:])
    np.testing.assert_allclose(ck2[:2, 2:], cross2)
    np.testing.assert_allclose(ck3[:2, 2:], cross3)


def reference_pnof6_alpha_beta(n, nbeta):
    h = 1 - n
    S = np.sum(h[:nbeta])
    G = np.empty_like(n)
    G[:nbeta] = h[:nbeta] * np.exp(-S)
    G[nbeta:] = n[nbeta:] * np.exp(-S)
    Phi = n * h + G * (G - np.sum(G[nbeta:]))
    sum_Phi = np.sum(Phi[nbeta:])
    if sum_Phi == 0.0:
        sum_Phi = 1e-6
    Delta = np.zeros((n.size, n.size))
    Delta[:nbeta, :nbeta] = np.outer(G[:nbeta], G[:nbeta])
    Delta[nbeta:, nbeta:] = np.outer(G[nbeta:], G[nbeta:])
    Delta[:nbeta, nbeta:] = np.outer(Phi[:nbeta], Phi[nbeta:]) / sum_Phi
    Delta[nbeta:, :nbeta] = Delta[:nbeta, nbeta:].T
    cj = np.outer(n, n) - Delta
    F1 = np.outer(n, h) + Delta
    F2 = np.outer(h, n) + Delta
    ck = np.zeros_like(cj)
    ck[:nbeta, :nbeta] = np.sqrt(np.outer(G[:nbeta], G[:nbeta]))
    ck[nbeta:, nbeta:] = -np.sqrt(np.outer(G[nbeta:], G[nbeta:]))
    cross = np.sqrt(F1[:nbeta, nbeta:] * F2[:nbeta, nbeta:])
    ck[:nbeta, nbeta:] = cross
    ck[nbeta:, :nbeta] = cross.T
    return cj, ck


@pytest.mark.parametrize(
    "ndoc, n",
    [
        (1, np.array([0.80, 0.15, 0.05])),
        (2, np.array([0.90, 0.80, 0.10, 0.08, 0.07, 0.05])),
    ],
)
def test_pnof6_aacomp_depends_on_electron_count(ndoc, n):
    p = make_params(ipnof=6, ndoc=ndoc, ncwo=2, occ_method="Softmax")
    cj, ck = pynof.PNOFi_selector(n, p)
    expected_cj, expected_ck = reference_pnof6_alpha_beta(n, ndoc)
    if ndoc > 1:
        expected_ck = expected_ck + expected_cj
        expected_cj = 2 * expected_cj
    np.testing.assert_allclose(cj, expected_cj, atol=1e-13)
    np.testing.assert_allclose(ck, expected_ck, atol=1e-13)


def test_pnof6_sum_phi_clamp_is_finite():
    p = make_params(ipnof=6, ndoc=2, ncwo=1, occ_method="Softmax")
    n = np.array([1.0, 1.0, 0.0, 0.0])
    cj, ck = pynof.PNOFi_selector(n, p)
    Dcj, Dck = pynof.der_PNOFi_selector(n, np.ones((4, 2)), p)
    assert all(np.all(np.isfinite(array)) for array in (cj, ck, Dcj, Dck))
    np.testing.assert_allclose(without_diagonal(cj), without_diagonal(2 * np.outer(n, n)))
    np.testing.assert_allclose(without_diagonal(ck), without_diagonal(np.outer(n, n)))


def test_pnof6_rejects_occupations_outside_pairing_domain():
    p = make_params(ipnof=6, ndoc=2, ncwo=2, occ_method="Softmax")
    x = np.array([-4.104515, 4.999608, 4.904542, -4.724096])
    n, _ = occupations(p, x)
    with pytest.raises(ValueError, match="PNOF6 requires strong occupations"):
        pynof.PNOFi_selector(n, p)


def test_bounded_ebi_preserves_collective_s_guard():
    n, _ = pynof.ocupacion_ebi(
        np.array([-2.0, -2.0, -2.0, 2.0, 2.0, 2.0]),
        3,
        enforce_strong_virtual=True,
    )
    assert np.sum(1 - n[:3]) > 1.0
    p = make_ebi_params(2, ndoc=3, nvirtual=3)
    with pytest.raises(ValueError, match="S <= 1"):
        pynof.PNOFi_selector(n, p)


@pytest.mark.parametrize("ipnof", [0, 1, 2, 3])
@pytest.mark.parametrize("no1", [0, 1])
def test_bounded_ebi_gradient_sum_rule_bounds_and_restart(ipnof, no1):
    p = make_ebi_params(ipnof, no1=no1, ndoc=2, nvirtual=3)
    x = np.concatenate((np.linspace(0.8, 1.1, p.ndoc), np.linspace(-1.4, -0.7, p.nv - p.ndoc)))
    n, _ = occupations(p, x)
    assert n.sum() == pytest.approx(p.nbeta, abs=1e-11)
    assert np.all(n[no1 : p.nbeta] >= 0.5)
    assert np.all(n[p.nbeta :] <= 0.5)
    assert np.sum(1 - n[: p.nbeta]) < 1.0

    J, K, H = physical_integrals(p.nbf5, seed=100 + 2 * ipnof + no1)
    analytic = pynof.calcoccg(x, J, K, H, p)
    numeric = finite_diff_gradient(lambda z: pynof.calcocce(z, J, K, H, p), x)
    np.testing.assert_allclose(analytic, numeric, atol=3e-6, rtol=2e-5)

    gamma = pynof.n_to_gammas_ebi(
        n, p.no1, p.ndoc, p.ndns, enforce_strong_virtual=True
    )
    restarted, _ = occupations(p, gamma)
    np.testing.assert_allclose(restarted, n, atol=1e-12)


def test_bounded_ebi_jacobian_and_legacy_default():
    p = make_ebi_params(0, no1=1, ndoc=2, nvirtual=3)
    x = np.array([0.8, 1.0, -1.2, -0.9, -1.4])
    _, analytic = occupations(p, x)
    numeric = finite_diff_jacobian(lambda z: occupations(p, z)[0], x)
    np.testing.assert_allclose(analytic, numeric, atol=2e-7, rtol=2e-5)

    default = pynof.ocupacion_ebi(x, 2)
    explicit_false = pynof.ocupacion_ebi(x, 2, enforce_strong_virtual=False)
    np.testing.assert_array_equal(default[0], explicit_false[0])
    np.testing.assert_array_equal(default[1], explicit_false[1])


@pytest.mark.parametrize("method", ["Softmax", "Trigonometric"])
@pytest.mark.parametrize("ndoc", [1, 2])
def test_pnof6_occupation_gradient(method, ndoc):
    p = make_params(ipnof=6, ndoc=ndoc, ncwo=2, occ_method=method)
    rng = np.random.default_rng(120 + ndoc)
    x = (
        rng.uniform(0.15, 0.55, size=p.nv)
        if method == "Trigonometric"
        else rng.normal(-1.5, 0.5, size=p.nv)
    )
    J, K, H = physical_integrals(p.nbf5, seed=130 + ndoc)
    analytic = pynof.calcoccg(x, J, K, H, p)
    numeric = finite_diff_gradient(lambda z: pynof.calcocce(z, J, K, H, p), x)
    np.testing.assert_allclose(analytic, numeric, atol=3e-6, rtol=2e-5)
    n, _ = occupations(p, x)
    assert n.sum() == pytest.approx(ndoc, abs=1e-12)


@pytest.mark.parametrize("ipnof", [2, 3])
def test_pnof2_and_pnof3_s_guards(ipnof):
    p = make_ebi_params(ipnof, ndoc=2, nvirtual=2)
    with pytest.raises(ValueError, match="S <= 1"):
        pynof.PNOFi_selector(np.array([0.4, 0.4, 0.6, 0.6]), p)

    n_hf = np.array([1.0, 1.0, 0.0, 0.0])
    cj, ck = pynof.PNOFi_selector(n_hf, p)
    Dcj, Dck = pynof.der_PNOFi_selector(n_hf, np.ones((4, 2)), p)
    assert all(np.all(np.isfinite(array)) for array in (cj, ck, Dcj, Dck))


@pytest.mark.parametrize("ipnof", [0, 1, 2, 3, 6])
def test_compute_2rdm_rejects_unsupported_functionals(ipnof):
    p = make_ebi_params(ipnof)
    with pytest.raises(ValueError, match="only implemented for PNOF5"):
        pynof.compute_2RDM(p, np.zeros(p.nbf5))


@pytest.mark.parametrize("ipnof", [0, 1, 2, 3])
def test_new_ebi_functionals_reject_pairing_before_integrals(workdir, monkeypatch, ipnof):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = ipnof
    p.occ_method = "Softmax"
    monkeypatch.setattr(pynof, "compute_integrals", lambda *args: pytest.fail("integrals called"))
    with pytest.raises(ValueError, match="require occ_method='EBI'"):
        pynof.compute_energy(mol, p, printmode=False)


@pytest.mark.parametrize("kwargs", [{"nofmp2": True}, {"mbpt": True}, {"erpa": True}, {"iter_erpa": 1}])
def test_pnof6_rejects_postprocessing_before_integrals(workdir, monkeypatch, kwargs):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 6
    p.occ_method = "Softmax"
    monkeypatch.setattr(pynof, "compute_integrals", lambda *args: pytest.fail("integrals called"))
    with pytest.raises(ValueError, match="pair-based post-processing"):
        pynof.compute_energy(mol, p, printmode=False, **kwargs)


def test_unknown_functional_is_rejected_before_integrals(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 9
    monkeypatch.setattr(pynof, "compute_integrals", lambda *args: pytest.fail("integrals called"))
    with pytest.raises(ValueError, match="Unsupported PNOF9"):
        pynof.compute_energy(mol, p, printmode=False)


def test_h2_new_functionals_share_exact_two_electron_limit(workdir):
    energies = []
    for ipnof in (0, 1, 2, 3):
        mol = make_h2()
        p = pynof.param(mol, "sto-3g")
        p.ipnof = ipnof
        p.occ_method = "EBI"
        p.orb_method = "ID"
        p.title = f"h2_new_p{ipnof}"
        energy, _, n, _ = pynof.compute_energy(mol, p, printmode=False)
        assert n.sum() == pytest.approx(1.0, abs=1e-10)
        assert n[0] >= 0.5 and np.all(n[1:] <= 0.5)
        energies.append(energy)
    np.testing.assert_allclose(energies, energies[0], atol=1e-9, rtol=0.0)
    assert energies[0] == pytest.approx(-1.13728383424845, abs=1e-8)


@pytest.mark.parametrize("method", ["Softmax", "Trigonometric"])
def test_h2_pnof6_pairing_methods(workdir, method):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 6
    p.occ_method = method
    p.orb_method = "ID"
    p.title = f"h2_new_p6_{method}"
    energy, _, n, _ = pynof.compute_energy(mol, p, printmode=False)
    assert energy == pytest.approx(-1.13728383424845, abs=1e-7)
    assert n.sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize(
    "ipnof, reference",
    [
        (0, -7.876192000446673),
        (1, -7.8761935982539155),
        (2, -7.883049056425217),
        (3, -7.8779461505949735),
    ],
)
def test_lih_new_ebi_functionals_n_greater_than_two(workdir, ipnof, reference):
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = ipnof
    p.occ_method = "EBI"
    p.orb_method = "ID"
    p.title = f"lih_new_p{ipnof}"
    energy, _, n, _ = pynof.compute_energy(mol, p, printmode=False)
    assert energy == pytest.approx(reference, abs=2e-5)
    assert n.sum() == pytest.approx(2.0, abs=1e-9)
    assert np.all(n[: p.nbeta] >= 0.5) and np.all(n[p.nbeta :] <= 0.5)


@pytest.mark.parametrize("method", ["Softmax", "Trigonometric"])
def test_lih_pnof6_matches_donof_reference(workdir, method):
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 6
    p.occ_method = method
    p.orb_method = "ID"
    p.title = f"lih_new_p6_{method}"
    energy, _, n, _ = pynof.compute_energy(mol, p, printmode=False)
    assert energy == pytest.approx(-7.8818434180, abs=1e-5)
    assert n.sum() == pytest.approx(2.0, abs=1e-9)


@pytest.mark.parametrize("use_ri", [False, True])
def test_pnof0_special_diagonal_orbital_energy_and_gradient(use_ri):
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 0
    p.occ_method = "EBI"
    p.RI = use_ri
    p.no1 = 1
    p.ndoc = p.nbeta - p.no1
    _configure_ebi(p)
    S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
    rng = np.random.default_rng(144)
    C = pynof.orthonormalize(rng.normal(size=(p.nbf, p.nbf)), S)
    x = pynof.compute_gammas_ebi(p.ndoc, p.nbf, p.no1, p.nsoc)
    x += rng.uniform(-0.05, 0.05, size=p.nv)
    n, _ = occupations(p, x)
    cj, ck = pynof.PNOFi_selector(n, p)

    J_MO, K_MO, H_core = pynof.computeJKH_MO(C, H, I, b_mnl, p)
    direct = pynof.calce(n, cj.copy(), ck.copy(), J_MO, K_MO, H_core, p)
    E_rc, elag_rc, _, _ = pynof.ENERGY1r(C, n, H, I, b_mnl, cj.copy(), ck.copy(), p)
    elag2, Hmat = pynof.computeLagrange2(n, cj.copy(), ck.copy(), C, H, I, b_mnl, p)
    E2 = np.trace(elag2[: p.nbf5, : p.nbf5]) + np.dot(n, np.diag(Hmat))
    assert E_rc == pytest.approx(direct, abs=1e-10)
    assert E2 == pytest.approx(direct, abs=1e-10)
    np.testing.assert_allclose(elag_rc, elag2, atol=1e-10)

    y0 = np.zeros(p.nvar)
    analytic = pynof.calcorbg(y0, n, cj.copy(), ck.copy(), C, H, I, b_mnl, p)
    numeric = finite_diff_gradient(
        lambda y: pynof.calcorbe(y, n, cj.copy(), ck.copy(), C, H, I, b_mnl, p),
        y0,
        eps=1e-6,
    )
    np.testing.assert_allclose(analytic, numeric, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("use_ri", [False, True])
def test_pnof0_special_diagonal_nuclear_lagrangian_gradient(use_ri):
    bohr_per_angstrom = 1.0 / 0.529177210903

    def state(r):
        mol = pynof.molecule(
            f"""
0 1
 Li  0.0  0.0  0.0
 H   0.0  0.0 {r}
"""
        )
        p = pynof.param(mol, "sto-3g")
        p.ipnof = 0
        p.occ_method = "EBI"
        p.RI = use_ri
        p.no1 = 1
        p.ndoc = p.nbeta - p.no1
        _configure_ebi(p)
        S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
        return mol, p, S, H, I, b_mnl

    r0 = 1.595
    mol, p, S, H, I, b_mnl = state(r0)
    rng = np.random.default_rng(155)
    C = pynof.orthonormalize(rng.normal(size=(p.nbf, p.nbf)), S)
    x = pynof.compute_gammas_ebi(p.ndoc, p.nbf, p.no1, p.nsoc)
    x += rng.uniform(-0.05, 0.05, size=p.nv)
    n, _ = occupations(p, x)
    cj, ck = pynof.PNOFi_selector(n, p)
    _, elag, _, _ = pynof.ENERGY1r(C, n, H, I, b_mnl, cj, ck, p)
    lag = 2 * np.einsum("mq,qp,np->mn", C, elag, C, optimize=True)
    cj_before, ck_before = cj.copy(), ck.copy()
    analytic = pynof.compute_geom_gradients(
        p.wfn, mol, n, C, cj, ck, elag, p
    )[1, 2]
    np.testing.assert_array_equal(cj, cj_before)
    np.testing.assert_array_equal(ck, ck_before)

    def lagrangian(r):
        mol_r, p_r, S_r, H_r, I_r, b_mnl_r = state(r)
        J, K, H_core = pynof.computeJKH_MO(C, H_r, I_r, b_mnl_r, p_r)
        cj_r, ck_r = pynof.PNOFi_selector(n, p_r)
        electronic = pynof.calce(n, cj_r, ck_r, J, K, H_core, p_r)
        return electronic + mol_r.nuclear_repulsion_energy() - np.einsum("mn,mn->", lag, S_r)

    dr = 1e-4
    numeric = (lagrangian(r0 + dr) - lagrangian(r0 - dr)) / (2 * dr * bohr_per_angstrom)
    assert analytic == pytest.approx(numeric, abs=2e-6)
