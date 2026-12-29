"""Pruebas para los funcionales PNOF4, PNOF5, PNOF7, PNOF8 (GNOF) y la 2RDM."""

import numpy as np
import pytest

import pynof
from conftest import finite_diff_gradient, make_params, random_mo_integrals


# ---------------------------------------------------------------------------
# Simetria de CJ/CK y gradiente de ocupacion vs diferencias finitas
# ---------------------------------------------------------------------------

FUNCTIONAL_CASES = [
    # (ipnof, ista, no1, ndoc, nsoc, ncwo, occ_method)
    (4, 0, 0, 3, 0, 1, "Trigonometric"),
    (4, 0, 0, 3, 0, 2, "Trigonometric"),
    (4, 0, 0, 2, 0, 2, "Softmax"),
    (4, 0, 1, 2, 0, 2, "Trigonometric"),
    (4, 0, 2, 2, 0, 2, "Softmax"),
    (5, 0, 0, 3, 0, 2, "Trigonometric"),
    (5, 0, 1, 2, 0, 2, "Trigonometric"),
    (5, 0, 0, 2, 2, 2, "Trigonometric"),
    (7, 0, 0, 3, 0, 2, "Trigonometric"),
    (7, 1, 0, 3, 0, 2, "Trigonometric"),
    (7, 0, 1, 2, 0, 2, "Trigonometric"),
    (7, 0, 0, 2, 2, 2, "Trigonometric"),
    (8, 0, 0, 3, 0, 1, "Trigonometric"),
    (8, 0, 0, 3, 0, 2, "Trigonometric"),
    (8, 0, 0, 3, 0, 2, "Softmax"),
    (8, 0, 2, 2, 0, 2, "Softmax"),
    (8, 0, 1, 2, 0, 2, "Trigonometric"),
    (8, 0, 0, 2, 1, 2, "Trigonometric"),
    (8, 0, 0, 2, 2, 2, "Trigonometric"),
]


@pytest.mark.parametrize("ipnof, ista, no1, ndoc, nsoc, ncwo, occ_method", FUNCTIONAL_CASES)
def test_cjck_symmetry_and_occupation_gradient(ipnof, ista, no1, ndoc, nsoc, ncwo, occ_method):
    p = make_params(ipnof, ista, no1, ndoc, nsoc, ncwo, occ_method)
    rng = np.random.default_rng(123)
    if occ_method == "Trigonometric":
        x = rng.uniform(0.15, 0.55 if ipnof == 4 else 0.8, size=p.nv)
    else:
        x = rng.normal(-3.0 if ipnof == 4 else -1.5, 0.6, size=p.nv)

    n, _ = pynof.ocupacion(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method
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
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )

    Daa, Dab = pynof.compute_2RDM(p, n)
    N = n.sum()

    np.testing.assert_allclose(Daa, -np.transpose(Daa, (0, 1, 3, 2)), atol=1e-14)
    assert np.einsum("pqpq->", Daa) == pytest.approx(N * (N - 1), abs=1e-10)
    assert np.einsum("pqpq->", Dab) == pytest.approx(N * N, abs=1e-10)


def test_compute_2rdm_pnof7_static_uses_interpair_static_fi():
    p = make_params(ipnof=7, ista=0, no1=0, ndoc=2, nsoc=0, ncwo=1)
    n = np.array([0.9, 0.8, 0.2, 0.1])

    Daa_dynamic, Dab_dynamic = pynof.compute_2RDM(p, n)
    _, ck_dynamic = pynof.PNOFi_selector(n, p)
    p.ista = 1
    Daa_static, Dab_static = pynof.compute_2RDM(p, n)
    _, ck_static = pynof.PNOFi_selector(n, p)

    np.testing.assert_allclose(Daa_static, Daa_dynamic, atol=1e-14)
    assert Dab_dynamic[0, 0, 1, 1] == pytest.approx(-0.12, abs=1e-14)
    assert Dab_static[0, 0, 1, 1] == pytest.approx(-0.0576, abs=1e-14)
    assert Dab_dynamic[0, 0, 3, 3] == pytest.approx(-0.3, abs=1e-14)
    assert Dab_static[0, 0, 3, 3] == pytest.approx(-0.3, abs=1e-14)
    assert np.max(np.abs(ck_static - ck_dynamic)) > 1e-3
    assert np.max(np.abs(Dab_static - Dab_dynamic)) > 1e-3

    J, K, _ = random_mo_integrals(4, seed=123)
    np.fill_diagonal(J, 0.0)
    np.fill_diagonal(K, 0.0)
    for ista, Daa, Dab in ((0, Daa_dynamic, Dab_dynamic), (1, Daa_static, Dab_static)):
        p.ista = ista
        cj, ck = pynof.PNOFi_selector(n, p)
        np.fill_diagonal(cj, 0.0)
        np.fill_diagonal(ck, 0.0)
        lhs = np.sum(cj * J.T) - np.sum(ck * K.T)
        rhs = np.sum(J * (np.einsum("pqpq->pq", Daa) + np.einsum("pqpq->pq", Dab)))
        rhs += np.sum(K * (np.einsum("pqqp->pq", Daa) + np.einsum("ppqq->pq", Dab)))
        assert lhs == pytest.approx(rhs, abs=1e-12)
        assert np.einsum("pqpq->", Daa) == pytest.approx(2.0, abs=1e-10)
        assert np.einsum("pqpq->", Dab) == pytest.approx(4.0, abs=1e-10)


def test_pnof7_rejects_invalid_ista():
    p = make_params(ipnof=7, ista=2, no1=0, ndoc=2, nsoc=0, ncwo=1)
    n = np.array([0.9, 0.8, 0.2, 0.1])

    with pytest.raises(ValueError, match="ista must be 0 or 1"):
        pynof.PNOFi_selector(n, p)
    with pytest.raises(ValueError, match="ista must be 0 or 1"):
        pynof.compute_2RDM(p, n)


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


@pytest.mark.parametrize("no1", [1, 2])
def test_cjckd4_with_no1_positive_treats_active_strong_as_occupied(no1):
    p = make_params(ipnof=4, no1=no1, ndoc=2, nsoc=0, ncwo=1)
    n = np.zeros(p.nbf5)
    n[:no1] = 1.0
    n[no1 : p.nbeta] = [0.95, 0.90]
    n[p.nalpha :] = [0.10, 0.05]
    h = 1.0 - n

    cj, ck = pynof.CJCKD4(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo)

    # Los dos orbitales activos fuertes deben tratarse como ocupados, sin desplazarlos por NO1.
    i, j = no1, no1 + 1
    expected_cj_ji = 2.0 * (n[j] * n[i] - h[j] * h[i])
    expected_ck_ji = n[j] * n[i] - h[j] * h[i] + np.sqrt(h[j] * h[i])
    assert cj[j, i] == pytest.approx(expected_cj_ji, abs=1e-12)
    assert ck[j, i] == pytest.approx(expected_ck_ji, abs=1e-12)


# ---------------------------------------------------------------------------
# Regresiones de los limites S_F > 1 y S_F recortado en PNOF4
# ---------------------------------------------------------------------------


def test_cjckd4_sf_greater_than_one_keeps_delta_nonnegative():
    p = make_params(ipnof=4, no1=0, ndoc=4, nsoc=0, ncwo=1)
    x = np.full(4, 1.1)  # S_F ~ 1.59 > 1
    n, _ = pynof.ocupacion_trigonometric(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )

    cj, _ = pynof.CJCKD4(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo)
    assert np.all(cj <= 2.0 * np.outer(n, n) + 1e-12)

    J_MO, K_MO, H_core = random_mo_integrals(p.nbf5, seed=11)
    grad_analytic = pynof.calcoccg(x, J_MO, K_MO, H_core, p)
    grad_fd = finite_diff_gradient(lambda g: pynof.calcocce(g, J_MO, K_MO, H_core, p), x)
    np.testing.assert_allclose(grad_analytic, grad_fd, atol=1e-6, rtol=1e-5)


def test_der_cjckd4_matches_fd_when_sf_clamped():
    p = make_params(ipnof=4, no1=0, ndoc=2, nsoc=0, ncwo=1, occ_method="Trigonometric")
    x = np.array([1e-4, 1e-4])  # S_F ~ 2e-8 < 1e-7
    J_MO, K_MO, H_core = random_mo_integrals(p.nbf5, seed=11)

    grad_analytic = pynof.calcoccg(x, J_MO, K_MO, H_core, p)
    grad_fd = finite_diff_gradient(lambda g: pynof.calcocce(g, J_MO, K_MO, H_core, p), x)
    np.testing.assert_allclose(grad_analytic, grad_fd, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("no1", [0, 1])
@pytest.mark.parametrize("strong_x, high_sf", [(2.0, False), (0.2, True)])
def test_ebi_pnof4_gradient_with_no1_in_both_sf_regimes(no1, strong_x, high_sf):
    p = make_params(ipnof=4, no1=no1, ndoc=4, nsoc=0, ncwo=2, occ_method="EBI")
    p.nbf5 = no1 + 8
    p.nv = 8
    x = np.concatenate((np.full(4, strong_x), np.full(4, -strong_x)))

    n, _ = pynof.ocupacion(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method
    )
    sf = np.sum(1.0 - n[no1 : p.nbeta])
    assert (sf > 1.0) == high_sf
    assert np.all(n[no1 : p.nbeta] >= 0.5)
    assert np.all(n[p.nbeta :] <= 0.5)

    J_MO, K_MO, H_core = random_mo_integrals(p.nbf5, seed=19 + no1)
    grad_analytic = pynof.calcoccg(x, J_MO, K_MO, H_core, p)
    grad_fd = finite_diff_gradient(lambda g: pynof.calcocce(g, J_MO, K_MO, H_core, p), x)
    assert np.all(np.isfinite(grad_analytic))
    assert np.all(np.isfinite(grad_fd))
    np.testing.assert_allclose(grad_analytic, grad_fd, atol=2e-6, rtol=1e-5, equal_nan=False)
