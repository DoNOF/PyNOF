"""Pruebas para las parametrizaciones de numeros de ocupacion y su ordenamiento."""

import numpy as np
import pytest

import pynof
from conftest import finite_diff_jacobian, make_params


# ---------------------------------------------------------------------------
# Parametrizacion trigonometrica
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "no1, ndoc, nsoc, ncwo, high_spin",
    [
        (0, 3, 0, 1, False),
        (0, 3, 0, 2, False),
        (1, 3, 0, 2, False),
        (2, 2, 1, 3, False),
        (1, 2, 2, 2, True),
    ],
)
def test_trigonometric_sum_rule_bounds_and_jacobian(no1, ndoc, nsoc, ncwo, high_spin):
    p = make_params(no1=no1, ndoc=ndoc, nsoc=nsoc, ncwo=ncwo, high_spin=high_spin)
    x = np.random.default_rng(10).uniform(0.15, 0.85, size=p.nv)

    n, dn = pynof.ocupacion_trigonometric(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    expected_sum = p.no1 + p.ndoc + (p.nsoc if p.HighSpin else 0.5 * p.nsoc)
    assert n.sum() == pytest.approx(expected_sum, abs=1e-12)
    np.testing.assert_allclose(n[: p.no1], 1.0, atol=1e-14)
    assert np.all((n[p.no1 : p.nbeta] >= 0.5 - 1e-14) & (n[p.no1 : p.nbeta] <= 1.0 + 1e-14))
    assert np.all((n[p.nalpha :] >= -1e-14) & (n[p.nalpha :] <= 0.5 + 1e-14))

    jac_fd = finite_diff_jacobian(
        lambda g: pynof.ocupacion_trigonometric(
            g, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
        )[0],
        x,
    )
    np.testing.assert_allclose(dn, jac_fd, atol=1e-7)


@pytest.mark.parametrize("no1, ndoc, nsoc, ncwo", [(0, 3, 0, 1), (0, 3, 0, 2), (1, 2, 0, 3), (1, 3, 1, 2)])
def test_trigonometric_guess_and_round_trip(no1, ndoc, nsoc, ncwo):
    p = make_params(no1=no1, ndoc=ndoc, nsoc=nsoc, ncwo=ncwo)

    gamma_0 = pynof.compute_gammas_trigonometric(ndoc, ncwo)
    assert gamma_0.shape == (p.nv,)

    n_0, _ = pynof.ocupacion_trigonometric(
        gamma_0, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )
    np.testing.assert_allclose(n_0[no1 : no1 + ndoc], 0.999, atol=1e-12)

    gamma_1 = pynof.n_to_gammas_trigonometric(n_0, no1, ndoc, p.ndns, ncwo)
    n_1, _ = pynof.ocupacion_trigonometric(
        gamma_1, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )
    np.testing.assert_allclose(n_1, n_0, atol=1e-10)


# ---------------------------------------------------------------------------
# Parametrizacion softmax
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "ndoc, nsoc, ncwo, high_spin",
    [
        (3, 0, 1, False),
        (3, 0, 2, False),
        (2, 1, 3, False),
        (2, 2, 2, True),
    ],
)
def test_softmax_sum_rule_bounds_and_jacobian(ndoc, nsoc, ncwo, high_spin):
    p = make_params(no1=0, ndoc=ndoc, nsoc=nsoc, ncwo=ncwo, high_spin=high_spin)
    x = np.random.default_rng(20).normal(-1.5, 0.9, size=p.nv)

    n, dn = pynof.ocupacion_softmax(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    expected_sum = p.ndoc + (p.nsoc if p.HighSpin else 0.5 * p.nsoc)
    assert n.sum() == pytest.approx(expected_sum, abs=1e-12)
    assert np.all((n >= 0.0) & (n <= 1.0))

    jac_fd = finite_diff_jacobian(
        lambda g: pynof.ocupacion_softmax(
            g, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
        )[0],
        x,
    )
    np.testing.assert_allclose(dn, jac_fd, atol=1e-7)


@pytest.mark.parametrize("ndoc, nsoc, ncwo", [(3, 0, 1), (3, 0, 2), (2, 1, 3)])
def test_softmax_guess_and_round_trip(ndoc, nsoc, ncwo):
    p = make_params(no1=0, ndoc=ndoc, nsoc=nsoc, ncwo=ncwo)

    gamma_0 = pynof.compute_gammas_softmax(ndoc, ncwo)
    assert gamma_0.shape == (p.nv,)

    n_0, _ = pynof.ocupacion_softmax(
        gamma_0, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )
    np.testing.assert_allclose(n_0[:ndoc], 0.999, atol=1e-12)

    gamma_1 = pynof.n_to_gammas_softmax(n_0, 0, ndoc, p.ndns, ncwo)
    n_1, _ = pynof.ocupacion_softmax(
        gamma_1, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )
    np.testing.assert_allclose(n_1, n_0, atol=1e-12)


def test_order_occupations_softmax_preserves_1rdm():
    p = make_params(no1=0, ndoc=3, nsoc=0, ncwo=2)
    p.nbf = 10

    C = np.linalg.qr(np.random.default_rng(33).normal(size=(p.nbf, p.nbf)))[0]
    gamma = np.array([1.5, -0.5, 2.0, -1.2, 0.8, 3.0])

    n_before, _ = pynof.ocupacion_softmax(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )
    dm_before = C[:, : p.nbf5] @ np.diag(n_before) @ C[:, : p.nbf5].T

    C_after, gamma_after = pynof.order_occupations_softmax(C, gamma, None, None, None, p)
    n_after, _ = pynof.ocupacion_softmax(
        gamma_after, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )
    dm_after = C_after[:, : p.nbf5] @ np.diag(n_after) @ C_after[:, : p.nbf5].T

    # El reordenamiento solo permuta orbitales: la 1RDM no debe cambiar
    np.testing.assert_allclose(dm_after, dm_before, atol=1e-12)
    assert np.all(gamma_after <= 1e-15)
    for i in range(p.ndoc):
        ll = p.no1 + p.ndns + (p.ndoc - i - 1)
        ul = ll + p.ndoc * p.ncwo
        assert np.all(n_after[i] >= n_after[ll : ul : p.ndoc] - 1e-14)


# ---------------------------------------------------------------------------
# Parametrizacion EBI
# ---------------------------------------------------------------------------

def test_ebi_sum_rule_and_jacobian():
    x = np.random.default_rng(99).normal(0.0, 0.7, size=6)
    N = 3

    n, dn = pynof.ocupacion_ebi(x, N)

    assert n.sum() == pytest.approx(N, abs=1e-5)
    assert np.all((n >= 0.0) & (n <= 1.0))

    jac_fd = finite_diff_jacobian(lambda g: pynof.ocupacion_ebi(g, N)[0], x, eps=1e-6)
    np.testing.assert_allclose(dn, jac_fd, atol=1e-4)


def test_ebi_guess_and_round_trip():
    x_0 = pynof.compute_gammas_ebi(ndoc=2, nbf=6)
    n_0, _ = pynof.ocupacion_ebi(x_0, 2)
    x_1 = pynof.n_to_gammas_ebi(n_0)
    n_1, _ = pynof.ocupacion_ebi(x_1, 2)
    np.testing.assert_allclose(n_1, n_0, atol=1e-5)


# ---------------------------------------------------------------------------
# Bugs conocidos (cuando se corrijan, pytest marcara XPASS y se quita xfail)
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="ocupacion_softmax usa n[i] en vez de n[no1+i] y no fija n[:no1]=1")
def test_ocupacion_softmax_with_no1_positive():
    p = make_params(no1=1, ndoc=3, nsoc=0, ncwo=2)
    x = np.full(p.nv, -2.0)

    n, _ = pynof.ocupacion_softmax(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    np.testing.assert_allclose(n[: p.no1], 1.0, atol=1e-12)
    assert n.sum() == pytest.approx(p.no1 + p.ndoc, abs=1e-12)


@pytest.mark.xfail(strict=True, reason="n_to_gammas_softmax usa np.log(n[i]) en vez de np.log(n[no1+i])")
def test_n_to_gammas_softmax_with_no1_positive():
    p = make_params(no1=1, ndoc=3, nsoc=0, ncwo=2)
    gamma_trig = np.array([0.3, 0.4, 0.25, 0.5, 0.7, 0.6])
    n_0, _ = pynof.ocupacion_trigonometric(
        gamma_trig, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    gamma_sm = pynof.n_to_gammas_softmax(n_0, p.no1, p.ndoc, p.ndns, p.ncwo)
    n_weak_0 = n_0[p.no1 + p.ndns + (p.ndoc - 1)]
    expected = np.log(n_weak_0) - np.log(n_0[p.no1])
    assert gamma_sm[p.ndoc - 1] == pytest.approx(expected, abs=1e-12)


@pytest.mark.xfail(strict=True, reason="ocupacion_softmax llama np.exp(x) sin desplazar por el maximo")
def test_ocupacion_softmax_large_logits_are_finite():
    p = make_params(no1=0, ndoc=2, nsoc=0, ncwo=2)
    x = np.array([800.0, 0.0, 750.0, -5.0])

    n, dn = pynof.ocupacion_softmax(
        x, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin
    )

    assert np.all(np.isfinite(n))
    assert np.all(np.isfinite(dn))
