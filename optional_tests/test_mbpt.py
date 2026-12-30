"""Pruebas de indexacion y energias para los postprocesadores MBPT."""

import numpy as np
import pytest

import pynof
from conftest import make_lih, make_params

pytest_plugins = ["conftest"]


def test_ecorrnondyn_uses_current_pair_sorting(monkeypatch):
    p = make_params(ipnof=7, no1=0, ndoc=2, nsoc=0, ncwo=2)
    n = np.array([0.99, 0.96, 0.01, 0.02, 0.015, 0.005])
    rng = np.random.default_rng(19)
    K_MO = rng.normal(size=(p.nbf5, p.nbf5))
    K_MO = 0.5 * (K_MO + K_MO.T)
    J_MO = np.zeros_like(K_MO)
    H_core = np.zeros(p.nbf5)
    monkeypatch.setattr(pynof, "computeJKH_MO", lambda *args: (J_MO, K_MO, H_core))

    ECndHF, ECndl = pynof.ECorrNonDyn(n, None, None, None, None, p)

    fi = 2 * n * (1 - n)
    beta = np.sqrt((1 - abs(1 - 2 * n)) * n)
    ck = np.outer(fi, fi)
    for strong, weak in ((0, np.array([3, 5])), (1, np.array([2, 4]))):
        ck[strong, weak] = beta[strong] * beta[weak]
        ck[weak, strong] = beta[weak] * beta[strong]
        ck[np.ix_(weak, weak)] = -np.outer(beta[weak], beta[weak])

    expected = -np.einsum("ij,ji->", ck, K_MO) + np.einsum("ii,ii->", ck, K_MO)
    assert ECndHF == pytest.approx(0.0, abs=1e-14)
    assert ECndl == pytest.approx(expected, abs=1e-12)


def test_ecorrnondyn_pnof8_special_blocks(monkeypatch):
    p = make_params(ipnof=8, no1=0, ndoc=2, nsoc=1, ncwo=2)
    n = np.array([0.99, 0.96, 0.5, 0.01, 0.02, 0.015, 0.005])
    rng = np.random.default_rng(23)
    K_MO = rng.normal(size=(p.nbf5, p.nbf5))
    K_MO = 0.5 * (K_MO + K_MO.T)
    monkeypatch.setattr(
        pynof,
        "computeJKH_MO",
        lambda *args: (np.zeros_like(K_MO), K_MO, np.zeros(p.nbf5)),
    )

    ECndHF, ECndl = pynof.ECorrNonDyn(n, None, None, None, None, p)

    fi = 2 * n * (1 - n)
    beta = np.sqrt((1 - abs(1 - 2 * n)) * n)
    ck = np.outer(fi, fi)
    ck[p.no1 : p.nbeta, p.no1 : p.nbeta] = 0.0
    ck[p.no1 : p.nbeta, p.nbeta : p.nalpha] *= 0.5
    ck[p.nbeta : p.nalpha, p.no1 : p.nbeta] *= 0.5
    for strong, weak in ((0, np.array([4, 6])), (1, np.array([3, 5]))):
        ck[strong, weak] = beta[strong] * beta[weak]
        ck[weak, strong] = beta[weak] * beta[strong]
        ck[np.ix_(weak, weak)] = -np.outer(beta[weak], beta[weak])

    expected_hf = -np.einsum(
        "ii,ii->",
        ck[p.nbeta : p.nalpha, p.nbeta : p.nalpha],
        K_MO[p.nbeta : p.nalpha, p.nbeta : p.nalpha],
    )
    expected_nd = -np.einsum("ij,ji->", ck, K_MO) + np.einsum("ii,ii->", ck, K_MO)
    assert ECndHF == pytest.approx(expected_hf, abs=1e-12)
    assert ECndl == pytest.approx(expected_nd, abs=1e-12)


def test_build_b_uses_current_pair_labels():
    ndoc = ndns = 2
    ncwo = 2
    nvir = 4
    rng = np.random.default_rng(42)
    iajb = rng.normal(size=(ndns, nvir, ndns, nvir))
    FI1 = rng.uniform(0.2, 0.9, size=ndns + nvir)
    FI2 = rng.uniform(0.2, 0.9, size=ndns + nvir)

    B = pynof.build_B(iajb, FI1, FI2, ndoc, ndns, nvir, ncwo)

    npair = np.zeros(nvir, dtype=int)
    for i in range(ndoc):
        ll = ndoc - i - 1
        ul = ll + ncwo * ndoc
        npair[ll:ul:ndoc] = i + 1
    assert np.array_equal(npair, [2, 1, 2, 1])

    B_ref = np.zeros_like(B)
    for i in range(ndns):
        for j in range(ndns):
            for k in range(nvir):
                for l in range(nvir):
                    kn, ln = k + ndns, l + ndns
                    if i == j:
                        intra = npair[k] == i + 1 and npair[l] == i + 1
                        if intra:
                            coeff = FI1[kn] * FI1[ln] * FI1[i] * FI1[i]
                        else:
                            coeff = FI2[kn] * FI2[ln] * FI2[i] * FI2[i]
                        index = i + i * ndns + k * ndns**2 + l * ndns**2 * nvir
                        B_ref[index] = -coeff * iajb[i, k, i, l]
                    else:
                        coeff = FI2[kn] * FI2[ln] * FI2[i] * FI2[j]
                        index = i + j * ndns + k * ndns**2 + l * ndns**2 * nvir
                        B_ref[index] = -coeff * iajb[j, k, i, l]

    np.testing.assert_allclose(B, B_ref, atol=1e-12)


def test_canonicalize_fock_preserves_occupied_and_virtual_spaces():
    from pynof.postpnof import _canonicalize_fock

    F_MO = np.array(
        [
            [2.0, 0.5, 0.0, 0.0],
            [0.5, -1.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.2],
            [0.0, 0.0, 0.2, -2.0],
        ]
    )

    eig, U = _canonicalize_fock(F_MO, nalpha=2)

    expected_occ = np.linalg.eigvalsh(F_MO[:2, :2])
    expected_vir = np.linalg.eigvalsh(F_MO[2:, 2:])
    np.testing.assert_allclose(eig, np.concatenate((expected_occ, expected_vir)))
    np.testing.assert_allclose(U[:2, 2:], 0.0, atol=1e-14)
    np.testing.assert_allclose(U[2:, :2], 0.0, atol=1e-14)
    np.testing.assert_allclose(U.T @ F_MO @ U, np.diag(eig), atol=1e-12)


def test_gw_gm_eq_normalization():
    eig = np.array([-1.0, 1.0])
    bigomega = np.array([0.5])
    XpY = np.array([[2.0]])
    wmn_at = np.zeros((2, 2, 1))
    wmn_at[0, 1, 0] = 3.0
    pqrt = np.zeros((2, 2, 2, 2))
    pqrt[0, 1, 0, 1] = 5.0

    direct, sosex = pynof.gw_gm_eq(wmn_at, pqrt, eig, bigomega, XpY, 1, 1, 1, 2)

    assert direct == pytest.approx(-12.0)
    assert sosex == pytest.approx(12.0)
    assert sosex / (2 * direct) == pytest.approx(-0.5)


def test_rpa_sosex_frequency_integral_and_spin_factors():
    from scipy.integrate import quad
    from scipy.special import roots_legendre

    order = 160
    freqs, weights, sumw = roots_legendre(order, mu=True)
    eig = np.array([-1.0, 1.0])
    bigomega = np.array([0.5])
    wmn_at = np.zeros((2, 2, 1))
    wmn_at[0, 1, 0] = 4.0
    pqrt = np.zeros((2, 2, 2, 2))
    pqrt_at = np.zeros_like(pqrt)
    pqrt[0, 1, 0, 1] = 2.0
    pqrt_at[0, 1, 0, 1] = 3.0

    direct, sosex = pynof.rpa_sosex(
        freqs, weights, sumw, order, wmn_at, eig, pqrt, pqrt_at, bigomega, 1, 1, 1, 2
    )

    def integrand(omega):
        cfreq = 1j * omega
        screened = 0.5 * (3.0 + 16.0 * (1 / (cfreq - 0.5) - 1 / (cfreq + 0.5)))
        propagator = 2 * (-2.0) / (4.0 + omega**2)
        return (screened * propagator**2).real

    integral = quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12)[0]
    assert direct == pytest.approx(-2 * 2.0 * integral / np.pi, abs=1e-11)
    assert sosex == pytest.approx(2.0 * integral / np.pi, abs=1e-11)
    assert sosex / direct == pytest.approx(-0.5)


def test_rpa_sosex_without_screening_reproduces_mp2():
    from scipy.special import roots_legendre

    nbeta = nalpha = 2
    nbf = 4
    nab = nalpha * (nbf - nalpha)
    eig = np.array([-1.0, -0.7, 0.4, 0.9])
    rng = np.random.default_rng(2021)
    pqrt = rng.normal(scale=0.2, size=(nbf, nbf, nbf, nbf))
    pqrt_at = rng.normal(scale=0.2, size=(nbf, nbf, nbf, nbf))
    wmn_at = np.zeros((nbf, nbf, nab))
    bigomega = np.ones(nab)
    freqs, weights, sumw = roots_legendre(160, mu=True)

    direct, sosex = pynof.rpa_sosex(
        freqs, weights, sumw, 160, wmn_at, eig, pqrt, pqrt_at, bigomega, nab, nbeta, nalpha, nbf
    )

    direct_ref = 0.0
    sosex_ref = 0.0
    for i in range(nalpha):
        for j in range(nalpha):
            for a in range(nalpha, nbf):
                for b in range(nalpha, nbf):
                    denominator = eig[a] - eig[i] + eig[b] - eig[j]
                    direct_ref -= 2 * pqrt[i, a, j, b] * pqrt_at[i, a, j, b] / denominator
                    sosex_ref += pqrt[i, a, j, b] * pqrt_at[i, b, j, a] / denominator

    assert direct == pytest.approx(direct_ref, abs=2e-9)
    assert sosex == pytest.approx(sosex_ref, abs=2e-9)
    assert direct + sosex == pytest.approx(pynof.mp2_eq(eig, pqrt, pqrt_at, nbeta, nalpha, nbf), abs=2e-9)


def test_rpa_frequency_quadrature_adapts_to_small_gap():
    eig = np.array([-0.005, 0.005])
    pqrt = np.zeros((2, 2, 2, 2))
    pqrt[0, 1, 0, 1] = 1.0
    pqrt_at = pqrt.copy()
    wmn_at = np.zeros((2, 2, 1))
    args = (wmn_at, eig, pqrt, pqrt_at, np.array([0.5]), 1, 1, 1, 2)

    direct, sosex = pynof.integrate_rpa_sosex(*args)

    assert direct == pytest.approx(-100.0, abs=2e-6)
    assert sosex == pytest.approx(50.0, abs=2e-6)
    assert direct + sosex == pytest.approx(pynof.mp2_eq(eig, pqrt, pqrt_at, 1, 1, 2), abs=2e-6)
    with pytest.raises(RuntimeError, match="did not converge"):
        pynof.integrate_rpa_sosex(*args, max_order=40)


def test_canonicalize_fock_uses_formal_restricted_occupied_block():
    from pynof.postpnof import _canonicalize_fock

    F_MO = np.array(
        [
            [-2.0, 0.4, 0.1, 0.0],
            [0.4, -1.0, 0.3, 0.0],
            [0.1, 0.3, -0.5, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    eig, U = _canonicalize_fock(F_MO, nalpha=3)

    np.testing.assert_allclose(eig[:3], np.linalg.eigvalsh(F_MO[:3, :3]))
    np.testing.assert_allclose(U[:3, :3].T @ F_MO[:3, :3] @ U[:3, :3], np.diag(eig[:3]), atol=1e-12)
    np.testing.assert_allclose(U[:3, 3:], 0.0, atol=1e-14)
    np.testing.assert_allclose(U[3:, :3], 0.0, atol=1e-14)


def test_no0_external_orbitals_are_never_intrapair():
    F_MO = np.arange(16, dtype=float).reshape(4, 4) / 10
    F_MO = 0.5 * (F_MO + F_MO.T)
    Cintra = np.full(4, 0.1)
    Cinter = np.full(4, 0.2)

    attenuated = pynof.F_MO_attenuated(F_MO, Cintra, Cinter, 0, 1, 1, 0, 1, 1, 2, 4)

    assert attenuated[2, 3] == pytest.approx(F_MO[2, 3] * 0.2**2)
    assert attenuated[3, 2] == pytest.approx(F_MO[3, 2] * 0.2**2)


def test_no0_external_labels_use_intersubspace_factors_in_nofmp2():
    ndns = 1
    nvir = 3
    nbf = 4
    F_MO = np.zeros((nbf, nbf))
    F_MO[2, 3] = F_MO[3, 2] = 0.7
    FI1 = np.array([0.9, 0.8, 0.1, 0.2])
    FI2 = np.array([0.7, 0.6, 0.3, 0.4])
    B = np.zeros(ndns**2 * nvir**2)
    T = np.zeros_like(B)
    T[1] = 0.6

    residual = pynof.build_R(T, B, F_MO, FI1, FI2, 0, 1, ndns, nvir, 1, nbf)
    assert residual[2] == pytest.approx(-FI2[2] * FI2[3] * 0.7 * T[1])


def test_single_singly_occupied_orbital_has_no_pair_correlation():
    eig = np.array([-1.0, 1.0])
    bigomega = np.array([0.5])
    XpY = np.array([[2.0]])
    wmn_at = np.zeros((2, 2, 1))
    wmn_at[0, 1, 0] = 3.0
    pqrt = np.zeros((2, 2, 2, 2))
    pqrt[0, 1, 0, 1] = 5.0
    pqrt_at = pqrt.copy()

    assert pynof.mp2_eq(eig, pqrt, pqrt_at, 0, 1, 2) == pytest.approx(0.0)
    direct_gw, sosex_gw = pynof.gw_gm_eq(wmn_at, pqrt, eig, bigomega, XpY, 1, 0, 1, 2)
    assert direct_gw == pytest.approx(0.0)
    assert sosex_gw == pytest.approx(0.0)

    direct_rpa, sosex_rpa = pynof.rpa_sosex(
        np.array([0.0]), np.array([2.0]), 2.0, 1, wmn_at, eig, pqrt, pqrt_at, bigomega, 1, 0, 1, 2
    )
    assert direct_rpa == pytest.approx(0.0)
    assert sosex_rpa == pytest.approx(0.0)


def test_mp2_rejects_zero_denominator():
    eig = np.zeros(2)
    pqrt = np.zeros((2, 2, 2, 2))
    pqrt[0, 1, 0, 1] = 1.0

    with pytest.raises(ValueError, match="Zero denominator in the MP2 energy expression"):
        pynof.mp2_eq(eig, pqrt, pqrt, 1, 1, 2)


def test_gw_gm_eq_mixed_spin_block_analytic():
    eig = np.array([-1.0, -0.5, 1.0])
    bigomega = np.array([0.5, 0.7])
    XpY = np.zeros((2, 2))
    XpY[0, 0] = 2.0
    XpY[1, 0] = 3.0
    wmn_at = np.zeros((3, 3, 2))
    wmn_at[0, 2, 0] = 5.0
    wmn_at[1, 2, 0] = 7.0
    pqrt = np.zeros((3, 3, 3, 3))
    pqrt[0, 2, 1, 2] = 11.0
    pqrt[1, 2, 0, 2] = 13.0
    pqrt[1, 2, 1, 2] = 17.0

    direct, sosex = pynof.gw_gm_eq(wmn_at, pqrt, eig, bigomega, XpY, 2, 1, 2, 3)

    expected = 0.5 * 5.0 * 11.0 * 3.0 / (-2.5 + 1e-10) + 0.5 * 7.0 * 13.0 * 2.0 / (-2.0 + 1e-10)
    assert expected == pytest.approx(-78.5, abs=1e-8)
    assert direct == pytest.approx(expected, abs=1e-12)
    assert sosex == pytest.approx(-expected, abs=1e-12)


def test_gw_gm_eq_multiplet_weights_and_open_closed_blocks():
    nbeta, nalpha, nbf = 1, 3, 4
    nvir = nbf - nalpha
    nab = nalpha * nvir
    rng = np.random.default_rng(123)
    eig = np.array([-1.2, -0.8, -0.5, 0.7])
    bigomega = np.array([0.3, 0.5, 0.8])
    XpY = rng.normal(scale=0.2, size=(nab, nab))
    wmn_at = rng.normal(scale=0.2, size=(nbf, nbf, nab))
    pqrt = rng.normal(scale=0.2, size=(nbf, nbf, nbf, nbf))

    direct, sosex = pynof.gw_gm_eq(wmn_at, pqrt, eig, bigomega, XpY, nab, nbeta, nalpha, nbf)

    direct_ref = 0.0
    sosex_ref = 0.0
    for i in range(nalpha):
        for j in range(nalpha):
            if i >= nbeta and j >= nbeta:
                weight = 0.25 if i != j else 0.0
            elif i >= nbeta or j >= nbeta:
                weight = 0.5
            else:
                weight = 1.0
            for a in range(nalpha, nbf):
                for b in range(nalpha, nbf):
                    ell = j * nvir + b - nalpha
                    for s in range(nab):
                        denominator = eig[i] - eig[a] - bigomega[s] + 1e-10
                        residue = wmn_at[i, a, s] * XpY[ell, s] / denominator
                        direct_ref += weight * residue * pqrt[i, a, j, b]
                        sosex_ref -= weight * residue * pqrt[i, b, j, a]

    assert direct == pytest.approx(direct_ref, abs=1e-12)
    assert sosex == pytest.approx(sosex_ref, abs=1e-12)


def _symmetric_eri(rng, nbf, scale=0.2):
    raw = rng.normal(scale=scale, size=(nbf, nbf, nbf, nbf))
    permutations = [
        (0, 1, 2, 3),
        (1, 0, 2, 3),
        (0, 1, 3, 2),
        (1, 0, 3, 2),
        (2, 3, 0, 1),
        (3, 2, 0, 1),
        (2, 3, 1, 0),
        (3, 2, 1, 0),
    ]
    return sum(np.transpose(raw, permutation) for permutation in permutations) / len(permutations)


@pytest.mark.parametrize("nbeta,nalpha,nbf", [(2, 2, 4), (1, 3, 4), (1, 2, 3)])
def test_ccsd_energy_initial_amplitudes_reproduce_mp2(nbeta, nalpha, nbf):
    from pynof.postpnof import slbasis, spin_int

    rng = np.random.default_rng(26)
    pqrt = _symmetric_eri(rng, nbf)
    pqrt_at = _symmetric_eri(rng, nbf)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    permuted_at = np.einsum("pqsr->sqpr", pqrt_at)
    eig = np.linspace(-1.0, 1.0, nbf)
    nocc2 = 2 * nalpha
    nvir2 = 2 * (nbf - nalpha)
    ts = np.zeros((nocc2, nvir2))
    td = np.zeros((nocc2, nocc2, nvir2, nvir2))

    for i in range(nocc2):
        for j in range(nocc2):
            for aidx in range(nvir2):
                for bidx in range(nvir2):
                    a = nocc2 + aidx
                    b = nocc2 + bidx
                    denominator = (
                        eig[slbasis(i)] + eig[slbasis(j)] - eig[slbasis(a)] - eig[slbasis(b)] + 1e-10
                    )
                    td[i, j, aidx, bidx] = spin_int(i, j, a, b, permuted_at) / denominator

    energy = pynof.ccsd_energy(ts, td, permuted, nbeta, nalpha, nbf)

    assert energy == pytest.approx(pynof.mp2_eq(eig, pqrt, pqrt_at, nbeta, nalpha, nbf), abs=1e-12)


def test_ccsd_energy_eq26_with_nonzero_t1():
    nbeta, nalpha, nbf = 1, 3, 4
    nocc2 = 2 * nalpha
    nvir2 = 2 * (nbf - nalpha)
    rng = np.random.default_rng(27)
    pqrt = _symmetric_eri(rng, nbf)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    ts = rng.normal(scale=0.05, size=(nocc2, nvir2))
    td = rng.normal(scale=0.05, size=(nocc2, nocc2, nvir2, nvir2))

    expected = 0.0
    for i in range(nalpha):
        for j in range(nalpha):
            if i >= nbeta and j >= nbeta:
                weight = 0.25 if i != j else 0.0
            elif i >= nbeta or j >= nbeta:
                weight = 0.5
            else:
                weight = 1.0
            for a in range(nbf - nalpha):
                for b in range(nbf - nalpha):
                    direct = pqrt[i, nalpha + a, j, nalpha + b]
                    t2 = td[2 * i, 2 * j + 1, 2 * a, 2 * b + 1]
                    t2_exchange = td[2 * j, 2 * i + 1, 2 * a, 2 * b + 1]
                    t1 = ts[2 * i, 2 * a] * ts[2 * j, 2 * b]
                    t1_exchange = ts[2 * j, 2 * a] * ts[2 * i, 2 * b]
                    expected += weight * direct * (2 * (t2 + t1) - (t2_exchange + t1_exchange))

    assert pynof.ccsd_energy(ts, td, permuted, nbeta, nalpha, nbf) == pytest.approx(expected, abs=1e-14)


def test_ccsd_energy_t1_only_analytic():
    pqrt = _symmetric_eri(np.random.default_rng(28), 2)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    ts = np.zeros((2, 2))
    ts[0, 0] = ts[1, 1] = 0.2
    td = np.zeros((2, 2, 2, 2))

    energy = pynof.ccsd_energy(ts, td, permuted, 1, 1, 2)

    assert energy == pytest.approx(0.04 * pqrt[0, 1, 0, 1], abs=1e-14)


# Reference: PySCF 2.7 RCCSD with a custom diagonal Fock matrix and nonzero T1.
def test_ccsd_eq_matches_restricted_reference_with_nonzero_t1(capsys):
    pqrt = _symmetric_eri(np.random.default_rng(26), 2)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    eig = np.array([-0.8, 0.7])

    energy = pynof.ccsd_eq(eig, permuted, permuted.copy(), 1, 1, 2)

    assert energy == pytest.approx(-0.0003115929015746248, abs=2e-10)
    capsys.readouterr()


def test_ccsd_eq_pyscf_matches_manual(capsys):
    from conftest import make_h2

    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    pqrt = _symmetric_eri(np.random.default_rng(26), 2)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    eig = np.array([-0.8, 0.7])
    expected = pynof.ccsd_eq(eig, permuted, permuted.copy(), 1, 1, 2)
    actual = pynof.ccsd_eq_pyscf(eig, pqrt, pqrt, 1, 1, 2, mol=p.wfn)

    assert actual == pytest.approx(expected, abs=2e-10)
    capsys.readouterr()


def test_ccsd_eq_scaling_preserves_amplitude_update_convergence(capsys):
    pqrt = _symmetric_eri(np.random.default_rng(26), 2)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    eig = np.array([-0.8, 0.7])

    energy = pynof.ccsd_eq(eig, permuted, permuted.copy(), 1, 1, 2)
    scaled_energy = pynof.ccsd_eq(10 * eig, 10 * permuted, 10 * permuted.copy(), 1, 1, 2)

    assert scaled_energy == pytest.approx(10 * energy, abs=2e-9)
    capsys.readouterr()


# Reference: PySCF 2.7 RCCSD with diis=False; eq. (26) was evaluated independently
# with unattenuated ERIs and the restricted open-shell occupation factors.
def test_ccsd_eq_nof_open_shell_matches_restricted_reference(capsys):
    rng = np.random.default_rng(42)
    pqrt_at = _symmetric_eri(rng, 4, scale=0.05)
    pqrt = _symmetric_eri(rng, 4, scale=0.05)
    eig = np.array([-1.2, -0.8, -0.4, 0.7])

    energy = pynof.ccsd_eq_nof(eig, pqrt, pqrt_at, 1, 3, 4)

    assert energy == pytest.approx(0.00048729474829821017, abs=2e-11)
    capsys.readouterr()


def test_ccsd_eq_nof_pyscf_multiplet_matches_manual_with_nonzero_t1(monkeypatch, capsys):
    from pyscf import gto
    import pynof.postpnof as post

    nbeta, nalpha, nbf = 1, 3, 4
    rng = np.random.default_rng(42)
    pqrt_at = _symmetric_eri(rng, nbf, scale=0.05)
    pqrt = _symmetric_eri(rng, nbf, scale=0.05)
    eig = np.array([-1.2, -0.8, -0.4, 0.7])
    permuted = np.einsum("pqsr->sqpr", pqrt)
    permuted_at = np.einsum("pqsr->sqpr", pqrt_at)

    manual_amplitudes = {}
    original_update = post.ccsd_update_t1_t2

    def capture_update(ts, td, *args):
        result = original_update(ts, td, *args)
        manual_amplitudes["t1"] = result[0].copy()
        manual_amplitudes["t2"] = result[1].copy()
        return result

    monkeypatch.setattr(post, "ccsd_update_t1_t2", capture_update)
    expected = post.ccsd_eq(
        eig, permuted, permuted_at, nbeta, nalpha, nbf,
        maxiter=1000, tol=1e-10, energy_tol=1e-12,
    )
    monkeypatch.setattr(post, "ccsd_update_t1_t2", original_update)
    assert np.linalg.norm(manual_amplitudes["t1"]) > 1e-8

    pyscf_amplitudes = {}
    original_energy = post.ccsd_energy

    def capture_energy(ts, td, *args):
        pyscf_amplitudes["t1"] = ts.copy()
        pyscf_amplitudes["t2"] = td.copy()
        return original_energy(ts, td, *args)

    monkeypatch.setattr(post, "ccsd_energy", capture_energy)
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
    actual = post.ccsd_eq_nof(
        eig, pqrt, pqrt_at, nbeta, nalpha, nbf, mol=mol,
        maxiter=1000, tol=1e-10, energy_tol=1e-12,
    )

    np.testing.assert_allclose(pyscf_amplitudes["t1"], manual_amplitudes["t1"], atol=2e-9, rtol=2e-7)
    np.testing.assert_allclose(pyscf_amplitudes["t2"], manual_amplitudes["t2"], atol=2e-9, rtol=2e-7)
    assert actual == pytest.approx(expected, abs=2e-10)
    capsys.readouterr()


def test_ccsd_eq_rejects_zero_denominators():
    pqrt = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError, match="Zero denominator"):
        pynof.ccsd_eq(np.zeros(2), pqrt, pqrt, 1, 1, 2)


def test_ccsd_eq_rejects_nonconvergence(capsys):
    pqrt = _symmetric_eri(np.random.default_rng(26), 2)
    permuted = np.einsum("pqsr->sqpr", pqrt)
    with pytest.raises(RuntimeError, match="did not converge"):
        pynof.ccsd_eq(np.array([-0.8, 0.7]), permuted, permuted.copy(), 1, 1, 2, maxiter=1)
    capsys.readouterr()


def test_nofmp2_guess_rejects_zero_denominator():
    iajb = np.ones((1, 1, 1, 1))
    with pytest.raises(ValueError, match="Zero denominator"):
        pynof.Tijab_guess(iajb, np.zeros(2), 1, 1, 1)


@pytest.mark.parametrize("success", [False, True])
def test_caltijab_rejects_failure_and_large_residual(monkeypatch, capsys, success):
    from types import SimpleNamespace

    p = make_params(no1=0, ndoc=1, nsoc=0, ncwo=1)
    p.nvir = 1
    p.nbf = 2
    iajb = np.ones((1, 1, 1, 1))
    F_MO = np.diag([-1.0, 1.0])
    eig = np.array([-1.0, 1.0])
    factors = np.ones(2)
    result = SimpleNamespace(success=success, x=np.zeros(1), nit=1, message="forced failure")
    monkeypatch.setattr("pynof.postpnof.root", lambda *args, **kwargs: result)

    with pytest.raises(RuntimeError, match="did not converge"):
        pynof.CalTijab(iajb, F_MO, eig, factors, factors, p)
    capsys.readouterr()


def test_caltijab_converges_to_diagonal_solution(capsys):
    p = make_params(no1=0, ndoc=1, nsoc=0, ncwo=1)
    p.nvir = 1
    p.nbf = 2
    iajb = np.full((1, 1, 1, 1), 0.2)
    F_MO = np.diag([-1.0, 1.0])
    eig = np.array([-1.0, 1.0])
    FI1 = np.array([0.9, 0.8])
    FI2 = np.array([0.7, 0.6])
    B = pynof.build_B(iajb, FI1, FI2, p.ndoc, p.ndns, p.nvir, p.ncwo)
    expected = B[0] / 4.0

    amplitudes = pynof.CalTijab(iajb, F_MO, eig, FI1, FI2, p)

    assert amplitudes[0] == pytest.approx(expected, abs=1e-10)
    capsys.readouterr()


def test_caltijab_zero_diagonal_solves_full_nonsingular_system(capsys):
    p = make_params(no1=0, ndoc=2, nsoc=0, ncwo=1)
    p.nvir = 2
    p.nbf = 4
    F_MO = np.array(
        [
            [-1.0, 0.2, 0.0, 0.0],
            [0.2, -0.5, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.1],
            [0.0, 0.0, 0.1, 1.0],
        ]
    )
    eig = np.diag(F_MO).copy()
    iajb = np.random.default_rng(74).normal(scale=0.1, size=(2, 2, 2, 2))
    factors = np.ones(4)

    amplitudes = pynof.CalTijab(iajb, F_MO, eig, factors, factors, p)

    B = pynof.build_B(iajb, factors, factors, p.ndoc, p.ndns, p.nvir, p.ncwo)
    A = np.zeros((B.size, B.size))
    for column in range(B.size):
        T = np.zeros_like(B)
        T[column] = 1.0
        A[:, column] = -pynof.build_R(
            T, np.zeros_like(B), F_MO, factors, factors,
            p.no1, p.ndoc, p.ndns, p.nvir, p.ncwo, p.nbf,
        )
    expected = np.linalg.solve(A, B)
    residual_args = (B, F_MO, factors, factors, p.no1, p.ndoc, p.ndns, p.nvir, p.ncwo, p.nbf)

    assert abs(np.linalg.det(A)) > 1e-6
    np.testing.assert_allclose(amplitudes, expected, atol=1e-8)
    assert np.linalg.norm(pynof.build_R(amplitudes, *residual_args)) < 1e-8
    capsys.readouterr()


def test_occupation_weight_defines_all_restricted_spin_blocks():
    from pynof.postpnof import _occupation_weight

    weights = np.array([[_occupation_weight(i, j, 1) for j in range(3)] for i in range(3)])

    np.testing.assert_array_equal(weights, [[1.0, 0.5, 0.5], [0.5, 0.0, 0.25], [0.5, 0.25, 0.0]])


def test_subspace_labels_preserve_reversed_strided_sorting_and_no0():
    from pynof.postpnof import _subspace_labels

    labels = _subspace_labels(no1=1, ndoc=2, nsoc=1, ndns=3, ncwo=2, nbf5=8, nbf=10)

    np.testing.assert_array_equal(labels, [0, 1, 2, 3, 2, 1, 2, 1, -1, -1])


def test_tijab_guess_matches_explicit_flat_indexing():
    ndoc, ndns, nvir = 1, 2, 2
    eig = np.array([-1.2, -0.8, 0.4, 0.7])
    iajb = np.random.default_rng(74).normal(size=(ndns, nvir, ndns, nvir))

    amplitudes = pynof.Tijab_guess(iajb, eig, ndoc, ndns, nvir)

    expected = np.zeros(ndns**2 * nvir**2)
    for ia in range(nvir):
        for i in range(ndns):
            for ib in range(nvir):
                for j in range(ndns):
                    index = i + j * ndns + ia * ndns**2 + ib * ndns**2 * nvir
                    denominator = eig[ib + ndns] + eig[ia + ndns] - eig[j] - eig[i]
                    expected[index] = -iajb[j, ia, i, ib] / denominator
    np.testing.assert_allclose(amplitudes, expected, atol=1e-15)


def test_nofmp2_dynamic_energy_matches_spin_block_reference():
    from pynof.postpnof import _nofmp2_dynamic_energy

    ndoc, ndns, nvir = 1, 3, 2
    rng = np.random.default_rng(75)
    iajb = rng.normal(size=(ndns, nvir, ndns, nvir))
    amplitudes = rng.normal(size=ndns**2 * nvir**2)

    energy = _nofmp2_dynamic_energy(iajb, amplitudes, ndoc, ndns, nvir)

    def index(i, j, a, b):
        return i + j * ndns + a * ndns**2 + b * ndns**2 * nvir

    expected = 0.0
    for a in range(nvir):
        for b in range(nvir):
            for i in range(ndoc):
                for j in range(ndoc):
                    expected += iajb[j, a, i, b] * (
                        2 * amplitudes[index(i, j, a, b)] - amplitudes[index(i, j, b, a)]
                    )
                for j in range(ndoc, ndns):
                    expected += iajb[j, a, i, b] * (
                        amplitudes[index(i, j, a, b)] - 0.5 * amplitudes[index(i, j, b, a)]
                    )
            for i in range(ndoc, ndns):
                for j in range(ndoc):
                    expected += iajb[j, a, i, b] * (
                        amplitudes[index(i, j, a, b)] - 0.5 * amplitudes[index(i, j, b, a)]
                    )
                for j in range(ndoc, ndns):
                    if i != j:
                        expected += iajb[j, a, i, b] * (
                            amplitudes[index(i, j, a, b)] - 0.5 * amplitudes[index(i, j, b, a)]
                        ) / 2
    assert energy == pytest.approx(expected, abs=1e-14)


def test_mbpt_open_shell_reaches_eri_resolution(monkeypatch):
    from types import SimpleNamespace

    class StopMBPT(Exception):
        pass

    p = SimpleNamespace(nalpha=1, nbeta=0)

    def stop_before_fock(*args):
        raise StopMBPT

    monkeypatch.setattr("pynof.postpnof._resolve_eri", stop_before_fock)
    with pytest.raises(StopMBPT):
        pynof.mbpt(
            np.array([0.5]),
            np.eye(1),
            None,
            None,
            None,
            None,
            0.0,
            0.0,
            p,
        )


def test_mbpt_reconstructs_four_index_eri_from_ri(monkeypatch, capsys):
    class StopMBPT(Exception):
        pass

    p = make_params(no1=0, ndoc=1, nsoc=0, ncwo=1)
    p.nbf = 4
    p.nvir = 2
    p.RI = True
    rng = np.random.default_rng(31)
    b_mnl = rng.normal(size=(4, 4, 3))
    captured = {}

    def stop_before_fock(C, H, I, b_mnl, params):
        captured["I"] = I
        raise StopMBPT

    monkeypatch.setattr("pynof.postpnof.build_F_MO", stop_before_fock)
    with pytest.raises(StopMBPT):
        pynof.mbpt(
            np.array([0.9, 0.1]),
            np.eye(4),
            np.zeros((4, 4)),
            [],
            b_mnl,
            np.zeros((3, 4, 4)),
            0.0,
            0.0,
            p,
        )

    expected = np.einsum("mnR,slR->mnsl", b_mnl, b_mnl, optimize=True)
    np.testing.assert_allclose(captured["I"], expected, atol=1e-14)
    capsys.readouterr()


def test_mbpt_full_and_ri_end_to_end_with_same_orbitals(workdir, capfd):
    import re

    mol = make_lih()
    p_full = pynof.param(mol, "sto-3g")
    p_full.ipnof = 7
    p_full.ista = 1
    p_full.RI = False
    p_full.orb_method = "ID"
    p_full.occ_method = "Trigonometric"
    p_full.set_ncwo(2)
    total_energy, C, n, _ = pynof.compute_energy(mol, p_full, printmode=False)
    _, _, _, H, I, _, Dipole = pynof.compute_integrals(p_full.wfn, mol, p_full)

    p_ri = pynof.param(mol, "sto-3g")
    p_ri.ipnof = 7
    p_ri.ista = 1
    p_ri.RI = True
    p_ri.set_ncwo(2)
    _, _, _, _, _, b_mnl, _ = pynof.compute_integrals(p_ri.wfn, mol, p_ri)
    E_nuc = mol.nuclear_repulsion_energy()
    E_elec = total_energy - E_nuc
    capfd.readouterr()

    pynof.mbpt(n, C, H, I, [], Dipole, E_nuc, E_elec, p_full)
    full_output = capfd.readouterr().out
    pynof.mbpt(n, C, H, [], b_mnl, Dipole, E_nuc, E_elec, p_ri)
    ri_output = capfd.readouterr().out

    def corrections(output):
        return {key: float(value) for key, value in re.findall(r"Ec\(([^)]+)\)\s+=\s+([-+]?\d+\.\d+)", output)}

    full = corrections(full_output)
    ri = corrections(ri_output)
    reference = {"MP2": -0.013318, "RPA": -0.022492, "GW@GM": -0.018352, "CCSD": -0.020962}
    # Comparar la salida de seis decimales añade hasta 0.5e-6 de redondeo.
    for key, expected in reference.items():
        assert full[key] == pytest.approx(expected, abs=2.5e-6)
        assert ri[key] == pytest.approx(full[key], abs=1e-4)


def test_mbpt_multiplet_end_to_end(workdir, capfd):
    import re

    mol = pynof.molecule(
        """
1 2
Li 0.0 0.0 0.0
H 0.0 0.0 1.595
"""
    )
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 7
    p.ista = 1
    p.RI = False
    p.orb_method = "ID"
    p.occ_method = "Trigonometric"
    p.set_ncwo(4)
    total_energy, C, n, _ = pynof.compute_energy(mol, p, printmode=False, dipole=False)
    _, _, _, H, I, _, Dipole = pynof.compute_integrals(p.wfn, mol, p)
    E_nuc = mol.nuclear_repulsion_energy()
    capfd.readouterr()

    pynof.mbpt(n, C, H, I, [], Dipole, E_nuc, total_energy - E_nuc, p)
    output = capfd.readouterr().out
    corrections = {key: float(value) for key, value in re.findall(r"Ec\(([^)]+)\)\s+=\s+([-+]?\d+\.\d+)", output)}

    assert corrections["MP2"] == pytest.approx(-0.000193, abs=2.5e-6)
    assert corrections["CCSD"] == pytest.approx(-0.000109, abs=2.5e-6)
    assert corrections["RPA"] == pytest.approx(-0.000380, abs=2.5e-6)
    assert "RPA-FURCHE" not in corrections
    assert "not applicable for restricted multiplets" in output


def test_ext_koopmans_selects_positive_modes_with_dyson_occupation():
    from types import SimpleNamespace

    p = SimpleNamespace(nbf5=5)
    n = np.array([0.4, 0.8, 0.9, 0.5, 0.0])
    elag = np.diag([-0.28, -0.16, -0.54, 0.20, -9.0])

    mu, _, occd, valid, ip_min = pynof.ext_koopmans(
        p, elag, n, C=np.eye(5), S=np.eye(5)
    )

    np.testing.assert_allclose(mu, [-0.4, 0.0, 0.2, 0.6, 0.7], atol=1e-14)
    np.testing.assert_allclose(occd, [0.5, 0.0, 0.8, 0.9, 0.4], atol=1e-14)
    np.testing.assert_array_equal(valid, [False, False, True, True, False])
    assert ip_min == pytest.approx(0.2)


def test_ext_koopmans_uses_overlap_in_dyson_occupation():
    from types import SimpleNamespace

    p = SimpleNamespace(nbf5=2)
    S = np.array([[1.0, 0.5], [0.5, 1.0]])
    C = np.array(
        [
            [1.0 / np.sqrt(3.0), 1.0],
            [1.0 / np.sqrt(3.0), -1.0],
        ]
    )
    n = np.array([0.64, 0.36])
    elag = np.diag([-0.32, 0.09])

    mu, _, occd, valid, ip_min = pynof.ext_koopmans(p, elag, n, C=C, S=S)

    np.testing.assert_allclose(mu, [-0.25, 0.5], atol=1e-14)
    np.testing.assert_allclose(occd, [0.36, 0.64], atol=1e-14)
    np.testing.assert_array_equal(valid, [False, True])
    assert ip_min == pytest.approx(0.5)


def test_ext_koopmans_handles_occupation_cutoff_without_division_by_zero():
    from types import SimpleNamespace

    p = SimpleNamespace(nbf5=1)
    elag = np.array([[-1e-12]])
    n = np.array([1e-12])

    mu, _, occd, valid, ip_min = pynof.ext_koopmans(
        p, elag, n, C=np.eye(1), S=np.eye(1)
    )
    assert mu[0] == pytest.approx(0.0)
    assert occd[0] == pytest.approx(1e-12)
    assert not valid[0]
    assert ip_min is None

    retained_n = np.nextafter(1e-12, 1.0)
    mu, _, _, _, _ = pynof.ext_koopmans(
        p, elag, np.array([retained_n]), C=np.eye(1), S=np.eye(1)
    )
    assert mu[0] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="provided together"):
        pynof.ext_koopmans(p, elag, n, C=np.eye(1))


def test_ext_koopmans_mirrors_lower_triangle_and_supports_identity_fallback():
    from types import SimpleNamespace

    p = SimpleNamespace(nbf5=2)
    elag = np.array([[-0.32, 99.0], [-0.64, -0.32]])
    n = np.array([0.64, 0.64])

    mu, _, occd, valid, ip_min = pynof.ext_koopmans(p, elag, n)

    np.testing.assert_allclose(mu, [-0.5, 1.5], atol=1e-14)
    np.testing.assert_allclose(occd, [0.64, 0.64], atol=1e-14)
    np.testing.assert_array_equal(valid, [False, True])
    assert ip_min == pytest.approx(1.5)
