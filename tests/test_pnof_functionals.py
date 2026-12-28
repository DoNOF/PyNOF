"""Pruebas para los funcionales PNOF4, PNOF5, PNOF7, PNOF8 (GNOF) y la 2RDM."""

import numpy as np
import pytest

import pynof
from conftest import finite_diff_gradient, make_params, random_mo_integrals


# ---------------------------------------------------------------------------
# Simetria de CJ/CK y gradiente de ocupacion vs diferencias finitas
# ---------------------------------------------------------------------------

FUNCTIONAL_CASES = [
    # (ipnof, ista, no1, ndoc, nsoc, ncwo, mspin, high_spin, occ_method)
    (4, 0, 0, 3, 0, 1, 0, False, "Trigonometric"),
    (4, 0, 0, 3, 0, 2, 0, False, "Trigonometric"),
    (4, 0, 0, 2, 0, 2, 0, False, "Softmax"),
    (5, 0, 0, 3, 0, 2, 0, False, "Trigonometric"),
    (5, 0, 1, 2, 0, 2, 0, False, "Trigonometric"),
    (5, 0, 0, 2, 2, 2, 0, False, "Trigonometric"),
    (5, 0, 0, 2, 2, 2, 1, True, "Trigonometric"),
    (7, 0, 0, 3, 0, 2, 0, False, "Trigonometric"),
    (7, 1, 0, 3, 0, 2, 0, False, "Trigonometric"),
    (7, 0, 1, 2, 0, 2, 0, False, "Trigonometric"),
    (7, 0, 0, 2, 2, 2, 0, False, "Trigonometric"),
    (7, 0, 0, 2, 2, 2, 1, True, "Trigonometric"),
    (8, 0, 0, 3, 0, 1, 0, False, "Trigonometric"),
    (8, 0, 0, 3, 0, 2, 0, False, "Trigonometric"),
    (8, 0, 0, 3, 0, 2, 0, False, "Softmax"),
    (8, 0, 1, 2, 0, 2, 0, False, "Trigonometric"),
    (8, 0, 0, 2, 1, 2, 0, False, "Trigonometric"),
    (8, 0, 0, 2, 2, 2, 0, False, "Trigonometric"),
    (8, 0, 0, 2, 2, 2, 1, True, "Trigonometric"),
]


@pytest.mark.parametrize(
    "ipnof, ista, no1, ndoc, nsoc, ncwo, mspin, high_spin, occ_method",
    FUNCTIONAL_CASES,
)
def test_cjck_symmetry_and_occupation_gradient(
    ipnof, ista, no1, ndoc, nsoc, ncwo, mspin, high_spin, occ_method
):
    p = make_params(ipnof, ista, no1, ndoc, nsoc, ncwo, mspin, high_spin, occ_method)
    rng = np.random.default_rng(123)
    if occ_method == "Trigonometric":
        x = rng.uniform(0.15, 0.55 if ipnof == 4 else 0.8, size=p.nv)
    else:
        x = rng.normal(-3.0 if ipnof == 4 else -1.5, 0.6, size=p.nv)

    n, _ = pynof.ocupacion(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin, p.occ_method
    )
    cj, ck = pynof.PNOFi_selector(n, p)
    np.testing.assert_allclose(cj, cj.T, atol=1e-14)
    np.testing.assert_allclose(ck, ck.T, atol=1e-14)

    J_MO, K_MO, H_core = random_mo_integrals(p.nbf5, seed=ipnof + p.nbf5)
    grad_analytic = pynof.calcoccg(x, J_MO, K_MO, H_core, p)
    grad_fd = finite_diff_gradient(lambda g: pynof.calcocce(g, J_MO, K_MO, H_core, p), x)
    np.testing.assert_allclose(grad_analytic, grad_fd, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# Limites exactos, energia directa y 2RDM
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ipnof", [5, 7, 8])
def test_hf_limit_coefficients(ipnof):
    p = make_params(ipnof=ipnof, no1=0, ndoc=3, nsoc=0, ncwo=2)
    n = np.zeros(p.nbf5)
    n[: p.ndoc] = 1.0

    cj, ck = pynof.PNOFi_selector(n, p)
    expected_cj = 2.0 * np.outer(n, n)
    expected_ck = np.outer(n, n)
    for mat in (cj, ck, expected_cj, expected_ck):
        np.fill_diagonal(mat, 0.0)

    np.testing.assert_allclose(cj, expected_cj, atol=1e-14)
    np.testing.assert_allclose(ck, expected_ck, atol=1e-14)


@pytest.mark.parametrize("ipnof", [5, 7, 8])
def test_compute_2rdm_traces_and_antisymmetry(ipnof):
    p = make_params(ipnof=ipnof, no1=0, ndoc=2, nsoc=0, ncwo=2)
    x = np.random.default_rng(5).uniform(0.15, 0.6, size=p.nv)
    n, _ = pynof.ocupacion_trigonometric(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    Daa, Dab = pynof.compute_2RDM(p, n)
    N = n.sum()

    np.testing.assert_allclose(Daa, -np.transpose(Daa, (0, 1, 3, 2)), atol=1e-14)
    assert np.einsum("pqpq->", Daa) == pytest.approx(N * (N - 1), abs=1e-10)
    assert np.einsum("pqpq->", Dab) == pytest.approx(N * N, abs=1e-10)


def test_calce_matches_explicit_formula():
    p = make_params(ipnof=8, no1=0, ndoc=2, nsoc=0, ncwo=2)
    n = np.array([0.92, 0.85, 0.08, 0.04, 0.07, 0.04])
    cj, ck = pynof.PNOFi_selector(n, p)
    J_MO, K_MO, H_core = random_mo_integrals(p.nbf5, seed=42)

    E = pynof.calce(n, cj.copy(), ck.copy(), J_MO, K_MO, H_core, p)

    cj0, ck0 = cj.copy(), ck.copy()
    np.fill_diagonal(cj0, 0.0)
    np.fill_diagonal(ck0, 0.0)
    E_ref = (
        2.0 * np.dot(n, H_core)
        + np.dot(n, np.diag(J_MO))
        + np.sum(cj0 * J_MO.T)
        - np.sum(ck0 * K_MO.T)
    )
    assert E == pytest.approx(E_ref, abs=1e-12)


# ---------------------------------------------------------------------------
# Bugs conocidos en PNOF4
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="CJCKD4 divide en :ndoc/ndoc: en vez de :nbeta/nbeta:")
def test_cjckd4_with_no1_positive_treats_active_strong_as_occupied():
    p = make_params(ipnof=4, no1=1, ndoc=2, nsoc=0, ncwo=1)
    n = np.array([1.0, 0.95, 0.90, 0.10, 0.05])
    h = 1.0 - n

    cj, ck = pynof.CJCKD4(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo, p.MSpin)

    # El par (1, 2) es ocupado-ocupado: Delta_21 = h_2*h_1 y Pi_21 = -sqrt(h_2*h_1)
    expected_cj_21 = 2.0 * (n[2] * n[1] - h[2] * h[1])
    expected_ck_21 = n[2] * n[1] - h[2] * h[1] + np.sqrt(h[2] * h[1])
    assert cj[2, 1] == pytest.approx(expected_cj_21, abs=1e-12)
    assert ck[2, 1] == pytest.approx(expected_ck_21, abs=1e-12)


@pytest.mark.xfail(strict=True, reason="CJCKD4 no implementa la rama S_F > 1 (SUMS > 1) de DoNOF")
def test_cjckd4_sf_greater_than_one_keeps_delta_nonnegative():
    p = make_params(ipnof=4, no1=0, ndoc=4, nsoc=0, ncwo=1)
    x = np.full(4, 1.1)  # S_F ~ 1.59 > 1
    n, _ = pynof.ocupacion_trigonometric(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    cj, _ = pynof.CJCKD4(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo, p.MSpin)
    assert np.all(cj <= 2.0 * np.outer(n, n) + 1e-12)


@pytest.mark.xfail(strict=True, reason="der_CJCKD4 no anula D_S_F cuando S_F se recorta a 1e-7")
def test_der_cjckd4_matches_fd_when_sf_clamped():
    p = make_params(ipnof=4, no1=0, ndoc=2, nsoc=0, ncwo=1, occ_method="Trigonometric")
    x = np.array([1e-4, 1e-4])  # S_F ~ 2e-8 < 1e-7
    J_MO, K_MO, H_core = random_mo_integrals(p.nbf5, seed=11)

    grad_analytic = pynof.calcoccg(x, J_MO, K_MO, H_core, p)
    grad_fd = finite_diff_gradient(lambda g: pynof.calcocce(g, J_MO, K_MO, H_core, p), x)
    np.testing.assert_allclose(grad_analytic, grad_fd, atol=1e-6, rtol=1e-5)
