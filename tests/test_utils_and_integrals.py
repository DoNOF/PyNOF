"""Pruebas para parametros, integrales, tensores JK, Lagrangiano y rotaciones orbitales."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf

import pynof
from conftest import finite_diff_gradient, make_h2, make_h2o, make_lih


# ---------------------------------------------------------------------------
# Parametros (clase param)
# ---------------------------------------------------------------------------

def test_param_invariants_and_set_ncwo():
    mol = make_h2o()
    p = pynof.param(mol, "cc-pvdz")

    assert p.nbf5 == p.no1 + p.ndoc * (1 + p.ncwo) + p.nsoc
    assert p.no0 == p.nbf - p.nbf5
    assert p.nv == p.ndoc * p.ncwo
    assert p.nvar == p.nbf * (p.nbf - 1) // 2 - p.no0 * (p.no0 - 1) // 2

    p.set_ncwo(1)
    assert p.ncwo == 1
    assert p.nv == p.ndoc
    assert p.nbf5 == p.no1 + 2 * p.ndoc + p.nsoc
    assert p.no0 == p.nbf - p.nbf5


@pytest.mark.parametrize(
    "occ_method, ncwo", [("Trigonometric", 1), ("Softmax", 2)]
)
def test_param_remove_no1(occ_method, ncwo):
    mol = make_h2o()
    p = pynof.param(mol, "cc-pvdz")
    p.occ_method = occ_method
    p.no1 = 1
    p.ndoc = p.nbeta - p.no1
    p.ndns = p.ndoc + p.nsoc
    p.set_ncwo(ncwo)

    compute_gammas = (
        pynof.compute_gammas_trigonometric
        if occ_method == "Trigonometric"
        else pynof.compute_gammas_softmax
    )
    gamma_0 = compute_gammas(p.ndoc, p.ncwo)
    gamma_0 += np.linspace(0.0, 0.05 if occ_method == "Trigonometric" else 0.2, p.nv)
    gamma_0_original = gamma_0.copy()
    no1_old = p.no1
    ndoc_old = p.ndoc
    n_0, _ = pynof.ocupacion(
        gamma_0, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method
    )

    gamma_1 = p.remove_no1(gamma_0)

    assert p.no1 == 0
    assert p.ndoc == p.nbeta
    assert p.nbf5 == p.ndoc * (1 + ncwo) + p.nsoc
    assert p.nv == p.ndoc * ncwo
    assert gamma_1.shape == (p.nv,)
    np.testing.assert_array_equal(gamma_0, gamma_0_original)

    n_1, _ = pynof.ocupacion(
        gamma_1, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method
    )
    assert np.all(np.isfinite(n_1))
    np.testing.assert_allclose(n_1.sum(), n_0.sum(), atol=1e-10)

    ndoc_new = p.ndoc
    np.testing.assert_allclose(
        n_1[no1_old : ndoc_new + p.nsoc],
        n_0[no1_old : ndoc_new + p.nsoc],
        atol=1e-12,
    )
    for j in range(ncwo):
        old_start = ndoc_new + p.nsoc + j * ndoc_old
        new_start = p.ndns + j * ndoc_new
        np.testing.assert_allclose(
            n_1[new_start : new_start + ndoc_old],
            n_0[old_start : old_start + ndoc_old],
            atol=1e-12,
        )

    gamma_guess = compute_gammas(ndoc_new, ncwo)
    n_guess, _ = pynof.ocupacion(
        gamma_guess, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method
    )
    np.testing.assert_allclose(n_1[:no1_old], n_guess[:no1_old], atol=1e-12)
    for j in range(ncwo):
        new_start = p.ndns + j * ndoc_new
        new_slice = slice(new_start + ndoc_old, new_start + ndoc_new)
        np.testing.assert_allclose(n_1[new_slice], n_guess[new_slice], atol=1e-12)


def test_param_remove_no1_rejects_invalid_gamma_without_changing_params():
    mol = make_h2o()
    p = pynof.param(mol, "cc-pvdz")
    p.no1 = 1
    p.ndoc = p.nbeta - p.no1
    p.ndns = p.ndoc + p.nsoc
    p.set_ncwo(2)
    before = (p.no1, p.ndoc, p.ndns, p.nbf5, p.nv, p.nvar)

    with pytest.raises(ValueError, match="gamma"):
        p.remove_no1(np.zeros(p.nv + 1))

    assert before == (p.no1, p.ndoc, p.ndns, p.nbf5, p.nv, p.nvar)


def test_invalid_active_space_is_rejected(workdir):
    mol = make_h2o()
    p = pynof.param(mol, "sto-3g")
    with pytest.raises(ValueError, match="ncwo"):
        pynof.compute_energy(mol, p, printmode=False)

    p = pynof.param(mol, "sto-3g")
    with pytest.raises(ValueError, match="ncwo"):
        p.set_ncwo(-1)

    p = pynof.param(mol, "sto-3g")
    with pytest.raises(ValueError, match="Invalid active space"):
        p.set_ncwo(1)

    with pytest.raises(ValueError, match="ncwo"):
        pynof.compute_gammas_trigonometric(4, 0)
    with pytest.raises(ValueError, match="ncwo"):
        pynof.compute_gammas_softmax(4, 0)
    with pytest.raises(ValueError, match="ncwo"):
        pynof.ocupacion_trigonometric(np.array([]), 0, 4, 4, 0, 4, 4, 0)
    with pytest.raises(ValueError, match="ncwo"):
        pynof.ocupacion_softmax(np.array([]), 0, 4, 4, 0, 4, 4, 0)


def test_active_space_rejects_electron_count_mismatch():
    p = pynof.param(make_lih(), "sto-3g")
    p.ndoc = 1
    p.ndns = 1

    with pytest.raises(ValueError, match="Invalid active space") as error:
        p.set_ncwo(1)
    assert "no1 + ndoc == nbeta" in str(error.value)


def test_active_space_rejects_negative_and_noninteger_counts():
    p = pynof.param(make_h2(), "sto-3g")
    p.no1 = 2
    p.ndoc = -1
    p.ndns = -1
    p.ncwo = -1
    p.nac = 0
    p.nbf5 = 2
    p.nv = 1
    p.no0 = 0
    with pytest.raises(ValueError, match="non-negative integers"):
        p.validate_active_space()

    p = pynof.param(make_h2(), "sto-3g")
    p.ncwo = 1.5
    with pytest.raises(ValueError, match="non-negative integers"):
        p.validate_active_space()


@pytest.mark.parametrize(
    "attribute, value, relation",
    [
        ("nsoc", 1, "nbeta + nsoc == nalpha"),
        ("ndns", 0, "ndns == ndoc + nsoc"),
        ("nac", 1, "nac == ndoc * (1 + ncwo)"),
        ("nbf5", 1, "nbf5 == no1 + nac + nsoc"),
        ("nv", 0, "nv == ndoc * ncwo"),
        ("no0", 1, "no0 == nbf - nbf5"),
    ],
)
def test_active_space_rejects_inconsistent_derived_counts(attribute, value, relation):
    p = pynof.param(make_h2(), "sto-3g")
    setattr(p, attribute, value)

    with pytest.raises(ValueError, match="Invalid active space") as error:
        p.validate_active_space()
    assert relation in str(error.value)


def test_molecule_uses_pyscf_and_preserves_com_no_com_and_zmatrix():
    mol = make_h2o()
    assert isinstance(pynof.as_pyscf_mol(mol), gto.MoleBase)
    coords, masses, _, _, _ = mol.to_arrays()
    np.testing.assert_allclose(np.average(coords, axis=0, weights=masses), 0.0, atol=1e-12)

    mol_no_com = pynof.molecule("0 1\nH 0 0 0\nH 0 0 0.74\nno_com\n")
    coords_no_com = mol_no_com.to_arrays()[0]
    assert coords_no_com[1, 2] == pytest.approx(0.74 / 0.529177210903)

    zmatrix = pynof.molecule("0 1\nO\nH 1 0.96\nH 1 0.96 2 97\n")
    assert zmatrix.natom() == 3
    assert pynof.param(zmatrix, "sto-3g").nbf == 7


def test_molecule_defers_basis_selection_for_heavy_elements(workdir):
    from types import SimpleNamespace

    mol = pynof.molecule("0 2\nAu 0 0 0\n")
    native = pynof.as_pyscf_mol(mol)
    with pytest.raises(ValueError, match="basis"):
        pynof.run_hf(native)
    with pytest.raises(ValueError, match="basis"):
        pynof.compute_integrals(native, mol, SimpleNamespace(RI=False, gpu=False))
    with pytest.raises(ValueError, match="basis"):
        pynof.fchk(str(workdir / "unused"), native, None, None, None, None, None, None, None)

    p = pynof.param(mol, "def2-svp")
    native = pynof.as_pyscf_mol(p.wfn)
    assert native.basis == "def2-svp"
    assert p.nbf == native.nao_nr() > 1


def test_pyscf_backend_rejects_unsupported_nuclear_models():
    native = gto.Mole()
    native.atom = "H 0 0 0; H 0 0 0.74"
    native.basis = "sto-3g"
    native.nucmod = {"H": 1}
    native.verbose = 0
    native.build(dump_input=False, parse_arg=False)
    with pytest.raises(NotImplementedError, match="nuclear models"):
        pynof.param(pynof.molecule(native), "sto-3g")


def test_ecp_integrals_and_hf_guess_match_pyscf():
    from pyscf.data import elements
    from pyscf.scf import hf

    native = gto.M(
        atom="Na 0 0 0; Cl 0 0 2",
        basis="lanl2dz",
        ecp="lanl2dz",
        verbose=0,
    )
    mol = pynof.molecule(native)
    p = pynof.param(mol, "lanl2dz")
    native_p = pynof.as_pyscf_mol(p.wfn)

    assert native_p.has_ecp()
    assert p.ne == native_p.nelectron == 8
    np.testing.assert_array_equal(native_p.atom_charges(), [1, 7])
    _, masses, _, charges, _ = mol.to_arrays()
    np.testing.assert_array_equal(charges, [1, 7])
    np.testing.assert_allclose(
        masses,
        [elements.COMMON_ISOTOPE_MASSES[11], elements.COMMON_ISOTOPE_MASSES[17]],
    )

    S, T, V, H, I, b_mnl, Dipole = pynof.compute_integrals(p.wfn, mol, p)
    np.testing.assert_allclose(H, hf.get_hcore(native_p), atol=1e-12)
    np.testing.assert_allclose(
        V,
        native_p.intor_symmetric("int1e_nuc")
        + native_p.intor_symmetric("ECPscalar"),
        atol=1e-12,
    )
    np.testing.assert_allclose(H, T + V, atol=1e-12)

    E_elec, _ = pynof.run_hf(p.wfn)
    mf = scf.RHF(native_p)
    mf.verbose = 0
    E_pyscf = mf.kernel()
    assert mf.converged
    assert E_elec == pytest.approx(E_pyscf - native_p.energy_nuc(), abs=1e-10)


def test_projection_cross_basis_overlap_uses_pyscf():
    from pynof.projection import project_MO

    with pytest.raises(ValueError, match="basis"):
        project_MO(make_h2(), None, None)

    old_mol = make_h2()
    old_p = pynof.param(old_mol, "sto-3g")
    new_mol = make_h2()
    new_p = pynof.param(new_mol, "6-31G")
    C = np.eye(old_p.nbf)

    projected = project_MO(new_mol, C, old_p.wfn)

    new_native = pynof.as_pyscf_mol(new_p.wfn)
    old_native = pynof.as_pyscf_mol(old_p.wfn)
    overlap = gto.intor_cross("int1e_ovlp", new_native, old_native)
    S = new_native.intor_symmetric("int1e_ovlp")
    eigval, eigvec = np.linalg.eigh(S)
    Sinv = (eigvec * np.where(eigval > 1e-14, eigval**-1.0, 0.0)) @ eigvec.T
    np.testing.assert_allclose(projected, Sinv @ overlap @ C, atol=1e-12)


# ---------------------------------------------------------------------------
# Integrales, JK, ortonormalizacion y rotaciones orbitales
# ---------------------------------------------------------------------------

def test_integral_symmetries(h2o_sto3g):
    d = h2o_sto3g
    np.testing.assert_allclose(d.S, d.S.T, atol=1e-12)
    np.testing.assert_allclose(d.H, d.H.T, atol=1e-12)
    np.testing.assert_allclose(d.H, d.T + d.V, atol=1e-12)
    assert d.Dipole.shape == (3, d.p_full.nbf, d.p_full.nbf)

    # Simetria permutacional de ERIs (mn|sl)
    np.testing.assert_allclose(d.I, np.transpose(d.I, (1, 0, 2, 3)), atol=1e-12)
    np.testing.assert_allclose(d.I, np.transpose(d.I, (2, 3, 0, 1)), atol=1e-12)


def _make_h2o_no_com(charge, mul, shift=(0.0, 0.0, 0.0)):
    coords = np.array(
        [[0.0, 0.0, 0.116], [0.0, 0.749, -0.453], [0.0, -0.749, -0.453]]
    ) + np.asarray(shift)
    lines = [f"{charge} {mul}"]
    lines += [
        f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
        for symbol, xyz in zip(["O", "H", "H"], coords)
    ]
    lines += ["units angstrom", "no_com", ""]
    return pynof.molecule("\n".join(lines))


@pytest.mark.parametrize("charge,mul", [(0, 1), (1, 2)])
def test_compute_dipole_matches_scf_and_origin_translation(workdir, charge, mul):
    def scf_state(mol, p):
        native = pynof.as_pyscf_mol(p.wfn)
        mf = scf.ROHF(native) if mul > 1 else scf.RHF(native)
        mf.verbose = 0
        mf.kernel()
        assert mf.converged
        order = np.argsort(-np.asarray(mf.mo_occ), kind="stable")
        C = np.asarray(mf.mo_coeff)[:, order]

        r_integrals = native.intor_symmetric("int1e_r", comp=3)
        coords = native.atom_coords(unit="Bohr")
        charges = native.atom_charges()
        density = mf.make_rdm1()
        if np.ndim(density) == 3:
            density = np.sum(density, axis=0)
        reference = -np.einsum("qmn,mn->q", r_integrals, density)
        reference += np.einsum("A,Aq->q", charges, coords)
        return C, -r_integrals, reference

    mol = _make_h2o_no_com(charge, mul)
    p = pynof.param(mol, "sto-3g")
    p.RI = False
    C, Dipole, reference = scf_state(mol, p)
    n = np.zeros(p.nbf5)
    n[: p.nbeta] = 1.0
    n[p.nbeta : p.nalpha] = 0.5

    _, _, mu_zero = pynof.compute_dipole(mol, n, C, Dipole, p, origin=np.zeros(3))
    mu_elec, mu_nuc, mu_com = pynof.compute_dipole(mol, n, C, Dipole, p)
    coords, masses, _, _, _ = mol.to_arrays()
    com = np.average(coords, axis=0, weights=masses)

    # PySCF uses the global origin with no_com; PyNOF defaults to DoNOF's COM origin.
    np.testing.assert_allclose(mu_zero, reference, atol=1e-10)
    np.testing.assert_allclose(mu_com, mu_zero - charge * com, atol=1e-10)
    np.testing.assert_allclose(mu_elec + mu_nuc, mu_com, atol=1e-12)

    shift_ang = np.array([0.31, -0.27, 0.44])
    shift_bohr = shift_ang / 0.529177210903
    mol_shift = _make_h2o_no_com(charge, mul, shift_ang)
    p_shift = pynof.param(mol_shift, "sto-3g")
    p_shift.RI = False
    native_shift = pynof.as_pyscf_mol(p_shift.wfn)
    Dipole_shift = -native_shift.intor_symmetric("int1e_r", comp=3)
    _, _, mu_shift_zero = pynof.compute_dipole(
        mol_shift, n, C, Dipole_shift, p_shift, origin=np.zeros(3)
    )
    _, _, mu_shift_com = pynof.compute_dipole(mol_shift, n, C, Dipole_shift, p_shift)

    # At a fixed origin mu' = mu + Q*shift; about the COM it is invariant.
    np.testing.assert_allclose(mu_shift_zero, mu_zero + charge * shift_bohr, atol=1e-9)
    np.testing.assert_allclose(mu_shift_com, mu_com, atol=1e-9)

    with pytest.raises(ValueError, match="origin"):
        pynof.compute_dipole(mol, n, C, Dipole, p, origin=np.zeros(2))


def test_jk_implementations_match_jit(h2o_sto3g):
    d = h2o_sto3g
    pf, pr = d.p_full, d.p_ri

    # Full vs Full_jit
    J_f, K_f = pynof.JKj_Full(d.C, d.I, pf)
    J_fj, K_fj = pynof.JKj_Full_jit(d.C, d.I, pf.nbf, pf.nbf5)
    np.testing.assert_allclose(J_fj, J_f, atol=1e-11)
    np.testing.assert_allclose(K_fj, K_f, atol=1e-11)

    # RI vs RI_jit
    J_r, K_r = pynof.JKj_RI(d.C, d.b_mnl, pr)
    J_rj, K_rj = pynof.JKj_RI_jit(d.C, d.b_mnl, pr.nbf, pr.nbf5, pr.nbfaux)
    np.testing.assert_allclose(J_rj, J_r, atol=1e-11)
    np.testing.assert_allclose(K_rj, K_r, atol=1e-11)

    # JKH en base MO (Full y RI)
    Jmo_f, Kmo_f, Hc_f = pynof.JKH_MO_Full(d.C, d.H, d.I, pf)
    Jmo_fj, Kmo_fj, Hc_fj = pynof.JKH_MO_Full_jit(d.C, d.H, d.I, pf.nbf, pf.nbf5)
    np.testing.assert_allclose(Jmo_fj, Jmo_f, atol=1e-11)
    np.testing.assert_allclose(Kmo_fj, Kmo_f, atol=1e-11)
    np.testing.assert_allclose(Hc_fj, Hc_f, atol=1e-11)

    Jmo_r, Kmo_r, Hc_r = pynof.JKH_MO_RI(d.C, d.H, d.b_mnl, pr)
    Jmo_rj, Kmo_rj, Hc_rj = pynof.JKH_MO_RI_jit(d.C, d.H, d.b_mnl, pr.nbf, pr.nbf5, pr.nbfaux)
    np.testing.assert_allclose(Jmo_rj, Jmo_r, atol=1e-11)
    np.testing.assert_allclose(Kmo_rj, Kmo_r, atol=1e-11)
    np.testing.assert_allclose(Hc_rj, Hc_r, atol=1e-11)


def test_orthonormalize_and_rotate_orbital(h2o_sto3g):
    d = h2o_sto3g
    nbf, nvar = d.p_full.nbf, d.p_full.nvar

    np.testing.assert_allclose(d.C.T @ d.S @ d.C, np.eye(nbf), atol=1e-10)
    np.testing.assert_allclose(pynof.rotate_orbital(np.zeros(nvar), d.C, d.p_full), d.C, atol=1e-12)

    y = np.random.default_rng(77).normal(0.0, 0.2, size=nvar)
    C_rot = pynof.rotate_orbital(y, d.C, d.p_full)
    np.testing.assert_allclose(C_rot.T @ d.S @ C_rot, np.eye(nbf), atol=1e-10)


def test_orthonormalize_accepts_ill_conditioned_full_rank_overlap():
    for scale in (1.0, 1e-20):
        S = np.diag([scale, scale * 1e-12])
        C = pynof.orthonormalize(np.eye(2), S)
        assert np.all(np.isfinite(C))
        np.testing.assert_allclose(C.T @ S @ C, np.eye(2), atol=1e-8)


def test_orthonormalize_rescales_coefficient_columns():
    for C in (
        1e-200 * np.eye(2),
        1e200 * np.eye(2),
        np.diag([1e-200, 1e200]),
    ):
        C_out = pynof.orthonormalize(C, np.eye(2))
        assert np.all(np.isfinite(C_out))
        np.testing.assert_allclose(C_out.T @ C_out, np.eye(2), atol=1e-12)


@pytest.mark.parametrize(
    "S, message",
    [
        (np.diag([1.0, 0.0]), "rank"),
        (np.diag([1.0, -1.0]), "positive"),
    ],
)
def test_orthonormalize_rejects_invalid_overlap(S, message):
    with pytest.raises(ValueError, match=message):
        pynof.orthonormalize(np.eye(2), S)
    with pytest.raises(ValueError, match=message):
        pynof.check_ortho(
            np.eye(2), S, SimpleNamespace(nbf=2), printmode=False
        )


def test_orthonormalize_rejects_dependent_coefficients():
    C = np.array([[1.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="rank deficient"):
        pynof.orthonormalize(C, np.eye(2))


def test_check_ortho_fixes_sign_of_all_orbitals(h2o_sto3g):
    # Regresion corregida en commit d0eb967: el ajuste de signo debe cubrir todos los MOs
    d = h2o_sto3g
    C = d.C.copy()
    for j in range(d.p_full.nbf):
        idx = np.argmax(np.abs(C[:, j]))
        if C[idx, j] > 0:
            C[:, j] *= -1.0

    C_out = pynof.check_ortho(C, d.S, d.p_full)

    for j in range(d.p_full.nbf):
        idx = np.argmax(np.abs(C_out[:, j]))
        assert C_out[idx, j] > 0.0


# ---------------------------------------------------------------------------
# Lagrangiano, gradiente orbital y ordenamiento de subespacios (LiH/sto-3g)
# ---------------------------------------------------------------------------

def _setup_lih_state(use_ri=False):
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.RI = use_ri
    S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
    rng = np.random.default_rng(4)
    C = pynof.orthonormalize(rng.normal(size=(p.nbf, p.nbf)), S)
    gamma = pynof.compute_gammas_trigonometric(p.ndoc, p.ncwo) + rng.uniform(0.0, 0.3, size=p.nv)
    n, _ = pynof.ocupacion_trigonometric(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )
    cj, ck = pynof.PNOFi_selector(n, p)
    return p, S, H, I, b_mnl, C, n, cj, ck


def test_lagrange2_matches_fock_closed_shell():
    p, _, H, I, b_mnl, C, n, cj, ck = _setup_lih_state(use_ri=False)

    elag2, Hmat = pynof.computeLagrange2(n, cj.copy(), ck.copy(), C, H, I, b_mnl, p)
    J, K = pynof.computeJKj(C, I, b_mnl, p)
    F = pynof.computeF_RC_CPU(J, K, n, H, cj.copy(), ck.copy(), p)
    elag1 = pynof.computeLagrange(F, C, p)

    np.testing.assert_allclose(elag2, elag1, atol=1e-11)

    E2 = np.trace(elag2[: p.nbf5, : p.nbf5]) + np.dot(n[: p.nbf5], np.diag(Hmat)[: p.nbf5])
    E1 = pynof.computeE_elec(H, C, n, elag1, p)
    assert E2 == pytest.approx(E1, abs=1e-11)



def test_multiple_no1_energy_fock_and_lagrange_are_consistent(h2o_sto3g):
    d = h2o_sto3g
    mol = make_h2o()
    p = pynof.param(mol, "sto-3g")
    p.RI = False
    p.ipnof = 8
    p.no1 = 3
    p.ndoc = p.nbeta - p.no1
    p.ndns = p.ndoc + p.nsoc
    p.set_ncwo(-1)

    gamma = np.random.default_rng(103).uniform(0.15, 0.55, size=p.nv)
    n, _ = pynof.ocupacion_trigonometric(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo
    )
    cj, ck = pynof.PNOFi_selector(n, p)
    J, K = pynof.computeJKj(d.C, d.I, d.b_mnl, p)
    J_MO, K_MO, H_core = pynof.computeJKH_MO(d.C, d.H, d.I, d.b_mnl, p)

    cj_before, ck_before = cj.copy(), ck.copy()
    E_direct = pynof.calce(n, cj, ck, J_MO, K_MO, H_core, p)
    np.testing.assert_array_equal(cj, cj_before)
    np.testing.assert_array_equal(ck, ck_before)

    F = pynof.computeF_RC_CPU(J, K, n, d.H, cj, ck, p)
    elag_fock = pynof.computeLagrange(F, d.C, p)
    np.testing.assert_array_equal(cj, cj_before)
    np.testing.assert_array_equal(ck, ck_before)

    E_rc, elag_rc, _, _ = pynof.ENERGY1r(d.C, n, d.H, d.I, d.b_mnl, cj, ck, p)
    elag_2, Hmat = pynof.computeLagrange2(n, cj, ck, d.C, d.H, d.I, d.b_mnl, p)
    E_2 = np.trace(elag_2[: p.nbf5, : p.nbf5]) + np.dot(n, np.diag(Hmat))
    np.testing.assert_array_equal(cj, cj_before)
    np.testing.assert_array_equal(ck, ck_before)

    assert E_rc == pytest.approx(E_direct, abs=1e-10)
    assert E_2 == pytest.approx(E_direct, abs=1e-10)
    np.testing.assert_allclose(elag_fock, elag_2, atol=1e-10)
    np.testing.assert_allclose(elag_rc, elag_2, atol=1e-10)


@pytest.mark.parametrize("no1", [1, 2])
def test_no1_energy_is_consistent_when_coefficients_are_reused(no1):
    C = np.eye(2)
    H = np.zeros((2, 2))
    I = np.zeros((2, 2, 2, 2))
    I[0, 0, 0, 0] = 0.7
    I[1, 1, 1, 1] = 1.1
    n = np.ones(2)
    p = SimpleNamespace(
        ipnof=5, ista=0, no1=no1, ndoc=2 - no1, nsoc=0,
        nbeta=2, nalpha=2, ndns=2 - no1, ncwo=0,
        nbf5=2, nbf=2, RI=False, gpu=False, jit=False,
    )
    cj, ck = pynof.PNOFi_selector(n, p)
    cj[np.diag_indices(2)] = 2.0
    ck[np.diag_indices(2)] = 1.0
    cj_before, ck_before = cj.copy(), ck.copy()
    J_MO, K_MO, H_core = pynof.computeJKH_MO(C, H, I, None, p)

    def assert_unchanged():
        np.testing.assert_array_equal(cj, cj_before)
        np.testing.assert_array_equal(ck, ck_before)

    E_direct = pynof.calce(n, cj, ck, J_MO, K_MO, H_core, p)
    assert_unchanged()
    E_rc, elag_rc, _, _ = pynof.ENERGY1r(C, n, H, I, None, cj, ck, p)
    assert_unchanged()
    elag_2, Hmat = pynof.computeLagrange2(n, cj, ck, C, H, I, None, p)
    assert_unchanged()
    E_2 = np.trace(elag_2) + np.dot(n, np.diag(Hmat))
    E_reused, _, _, _ = pynof.ENERGY1r(C, n, H, I, None, cj, ck, p)
    assert_unchanged()

    assert E_direct == pytest.approx(1.8, abs=1e-12)
    assert E_rc == pytest.approx(1.8, abs=1e-12)
    assert E_2 == pytest.approx(1.8, abs=1e-12)
    assert E_reused == pytest.approx(1.8, abs=1e-12)
    np.testing.assert_allclose(np.diag(elag_rc), [0.7, 1.1], atol=1e-12)
    np.testing.assert_allclose(elag_rc, elag_2, atol=1e-12)


def test_no1_offdiagonal_full_and_ri_are_consistent():
    C = np.eye(2)
    H = np.zeros((2, 2))
    n = np.ones(2)
    I = np.zeros((2, 2, 2, 2))
    I[0, 0, 0, 0] = 0.7
    I[1, 1, 1, 1] = 1.1
    a, c = 0.3, 0.2
    I[0, 0, 1, 1] = I[1, 1, 0, 0] = a
    I[0, 1, 0, 1] = I[0, 1, 1, 0] = c
    I[1, 0, 0, 1] = I[1, 0, 1, 0] = c
    p = SimpleNamespace(
        ipnof=5, ista=0, no1=2, ndoc=0, nsoc=0,
        nbeta=2, nalpha=2, ndns=0, ncwo=0,
        nbf5=2, nbf=2, RI=False, gpu=False, jit=False, nbfaux=0,
    )
    cj, ck = pynof.PNOFi_selector(n, p)
    cj[np.diag_indices(2)] = 2.0
    ck[np.diag_indices(2)] = 1.0
    cj_before, ck_before = cj.copy(), ck.copy()

    J, K, H_core = pynof.computeJKH_MO(C, H, I, None, p)
    direct = pynof.calce(n, cj, ck, J, K, H_core, p)
    E_full, elag_full, _, _ = pynof.ENERGY1r(C, n, H, I, None, cj, ck, p)
    elag2, Hmat = pynof.computeLagrange2(n, cj, ck, C, H, I, None, p)
    assert direct == pytest.approx(2.6, abs=1e-12)
    assert E_full == pytest.approx(direct, abs=1e-12)
    assert np.trace(elag2) + np.dot(n, np.diag(Hmat)) == pytest.approx(direct, abs=1e-12)
    np.testing.assert_allclose(elag_full, elag2, atol=1e-12, rtol=0.0)

    pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    supermatrix = np.array([[I[m, n, s, l] for s, l in pairs] for m, n in pairs])
    evals, evecs = np.linalg.eigh(supermatrix)
    assert np.min(evals) >= -1e-14
    B = evecs @ np.diag(np.sqrt(np.maximum(evals, 0.0)))
    b_mnl = np.zeros((2, 2, 4))
    for P in range(4):
        for index, (m, n_) in enumerate(pairs):
            b_mnl[m, n_, P] = B[index, P]
    I_ri = np.einsum("mnP,slP->mnsl", b_mnl, b_mnl)
    np.testing.assert_allclose(I_ri, I, atol=1e-12, rtol=0.0)

    p_ri = copy.copy(p)
    p_ri.RI = True
    p_ri.nbfaux = 4
    J_ri, K_ri, H_core_ri = pynof.computeJKH_MO(C, H, None, b_mnl, p_ri)
    direct_ri = pynof.calce(n, cj, ck, J_ri, K_ri, H_core_ri, p_ri)
    E_ri, elag_ri, _, _ = pynof.ENERGY1r(C, n, H, None, b_mnl, cj, ck, p_ri)
    elag_ri2, Hmat_ri = pynof.computeLagrange2(n, cj, ck, C, H, None, b_mnl, p_ri)
    assert direct_ri == pytest.approx(direct, abs=1e-10)
    assert E_ri == pytest.approx(direct, abs=1e-10)
    assert np.trace(elag_ri2) + np.dot(n, np.diag(Hmat_ri)) == pytest.approx(direct, abs=1e-10)
    np.testing.assert_allclose(elag_ri, elag_full, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(elag_ri2, elag2, atol=1e-10, rtol=0.0)
    np.testing.assert_array_equal(cj, cj_before)
    np.testing.assert_array_equal(ck, ck_before)


def test_gpu_no1_paths_match_cpu(h2o_sto3g):
    cp = pytest.importorskip("cupy")
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except Exception as error:
        pytest.skip(f"CUDA unavailable: {error}")
    if device_count == 0:
        pytest.skip("CUDA unavailable")

    d = h2o_sto3g
    for p_template, auxiliary in ((d.p_full, None), (d.p_ri, d.b_mnl)):
        p_cpu = copy.copy(p_template)
        p_cpu.gpu = False
        p_cpu.no1 = 3
        p_cpu.ndoc = p_cpu.nbeta - p_cpu.no1
        p_cpu.ndns = p_cpu.ndoc + p_cpu.nsoc
        p_cpu.set_ncwo(-1)
        p_gpu = copy.copy(p_cpu)
        p_gpu.gpu = True

        gamma = np.random.default_rng(103).uniform(0.15, 0.55, size=p_cpu.nv)
        n, _ = pynof.ocupacion_trigonometric(
            gamma, p_cpu.no1, p_cpu.ndoc, p_cpu.nalpha,
            p_cpu.nv, p_cpu.nbf5, p_cpu.ndns, p_cpu.ncwo,
        )
        cj, ck = pynof.PNOFi_selector(n, p_cpu)
        cj_before, ck_before = cj.copy(), ck.copy()

        J_cpu, K_cpu, H_cpu = pynof.computeJKH_MO(d.C, d.H, d.I, auxiliary, p_cpu)
        J_gpu, K_gpu, H_gpu = pynof.computeJKH_MO(d.C, d.H, d.I, auxiliary, p_gpu)
        np.testing.assert_allclose(J_gpu, J_cpu, atol=2e-10)
        np.testing.assert_allclose(K_gpu, K_cpu, atol=2e-10)
        np.testing.assert_allclose(H_gpu, H_cpu, atol=2e-10)

        E_cpu = pynof.calce(n, cj, ck, J_cpu, K_cpu, H_cpu, p_cpu)
        E_gpu = pynof.calce(n, cj, ck, J_gpu, K_gpu, H_gpu, p_gpu)
        assert E_gpu == pytest.approx(E_cpu, abs=2e-10)

        Jf_cpu, Kf_cpu = pynof.computeJKj(d.C, d.I, auxiliary, p_cpu)
        Jf_gpu, Kf_gpu = pynof.computeJKj(d.C, d.I, auxiliary, p_gpu)
        F_cpu = pynof.computeF_RC_CPU(Jf_cpu, Kf_cpu, n, d.H, cj, ck, p_cpu)
        F_gpu = pynof.computeF_RC_GPU(Jf_gpu, Kf_gpu, n, d.H, cj, ck, p_gpu)
        np.testing.assert_allclose(F_gpu, F_cpu, atol=2e-10)

        elag_cpu, Hmat_cpu = pynof.computeLagrange2(
            n, cj, ck, d.C, d.H, d.I, auxiliary, p_cpu
        )
        elag_gpu, Hmat_gpu = pynof.computeLagrange2(
            n, cj, ck, d.C, d.H, d.I, auxiliary, p_gpu
        )
        np.testing.assert_allclose(elag_gpu, elag_cpu, atol=2e-10)
        np.testing.assert_allclose(Hmat_gpu, Hmat_cpu, atol=2e-10)
        np.testing.assert_array_equal(cj, cj_before)
        np.testing.assert_array_equal(ck, ck_before)

    cp.cuda.Device(0).synchronize()


@pytest.mark.parametrize("use_ri", [False, True])
def test_orbital_gradient_matches_finite_differences(use_ri):
    p, _, H, I, b_mnl, C, n, cj, ck = _setup_lih_state(use_ri=use_ri)
    y0 = np.zeros(p.nvar)

    g_an = pynof.calcorbg(y0, n, cj.copy(), ck.copy(), C, H, I, b_mnl, p)
    _, g_eg = pynof.calcorbeg(y0, n, cj.copy(), ck.copy(), C, H, I, b_mnl, p)
    np.testing.assert_allclose(g_eg, g_an, atol=1e-11)

    g_fd = finite_diff_gradient(
        lambda y: pynof.calcorbe(y, n, cj.copy(), ck.copy(), C, H, I, b_mnl, p),
        y0,
        eps=1e-6,
    )
    np.testing.assert_allclose(g_an, g_fd, atol=1e-5, rtol=1e-4)


def test_order_subspaces_preserves_energy_and_orthonormality():
    p, S, H, I, b_mnl, C, n, cj, ck = _setup_lih_state(use_ri=False)

    E_before, elag, _, _ = pynof.ENERGY1r(C, n, H, I, b_mnl, cj.copy(), ck.copy(), p)
    C_ord, n_ord, elag_ord = pynof.order_subspaces(C, n, elag, H, I, b_mnl, p)
    cj_o, ck_o = pynof.PNOFi_selector(n_ord, p)
    E_after, _, _, _ = pynof.ENERGY1r(C_ord, n_ord, H, I, b_mnl, cj_o.copy(), ck_o.copy(), p)

    assert E_after == pytest.approx(E_before, abs=1e-11)
    np.testing.assert_allclose(C_ord.T @ S @ C_ord, np.eye(p.nbf), atol=1e-10)
    assert np.all(np.diff(np.diag(elag_ord)[p.no1 : p.nbeta]) >= -1e-12)
