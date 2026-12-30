"""Pruebas de integracion extremo a extremo para PyNOF."""

import numpy as np
import pytest

import pynof
from conftest import make_h2, make_h2o, make_lih


BOHR_PER_ANGSTROM = 1.0 / 0.529177210903


def _read_fchk_array(text, label):
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(label))
    size = int(lines[header].split()[-1])
    values = []
    for line in lines[header + 1 :]:
        values.extend(float(value) for value in line.split())
        if len(values) == size:
            return np.array(values)
        if len(values) > size:
            break
    raise AssertionError(f"Incomplete FCHK array: {label}")


def _run_h2(basis="sto-3g", ipnof=8, occ_method="Trigonometric", orb_method="ID", ri=False, gradients=False, **opts):
    mol = make_h2(opts.pop("r", 0.74))
    p = pynof.param(mol, basis)
    p.ipnof = ipnof
    p.occ_method = occ_method
    p.orb_method = orb_method
    p.RI = ri
    for key, value in opts.items():
        setattr(p, key, value)
    return mol, p, pynof.compute_energy(mol, p, gradients=gradients, printmode=False)


@pytest.mark.parametrize("ipnof", [4, 5, 7, 8])
def test_h2_sto3g_trig_and_softmax_converge_to_same_energy(workdir, ipnof):
    mol_t, p_t, (E_trig, C_trig, n_trig, _) = _run_h2(
        ipnof=ipnof, occ_method="Trigonometric", title=f"h2_p{ipnof}_trig"
    )
    _, _, (E_sm, _, n_sm, _) = _run_h2(
        ipnof=ipnof, occ_method="Softmax", title=f"h2_p{ipnof}_sm"
    )

    # Energia esperada de H2/sto-3g a 0.74 A: entre HF (~ -1.117 Ha) y FCI (~ -1.137 Ha)
    assert -1.15 < E_trig < -1.11
    assert n_trig.sum() == pytest.approx(1.0, abs=1e-10)
    assert np.all((n_trig >= -1e-12) & (n_trig <= 1.0 + 1e-12))

    S, *_ = pynof.compute_integrals(p_t.wfn, mol_t, p_t)
    np.testing.assert_allclose(C_trig.T @ S @ C_trig, np.eye(p_t.nbf), atol=1e-6)

    assert E_sm == pytest.approx(E_trig, abs=1e-5)
    np.testing.assert_allclose(n_sm, n_trig, atol=1e-3)


def test_h2_id_vs_adam_restart_and_fchk(workdir, capsys, monkeypatch):
    _, _, (E_id, C_id, n_id, fmiug0_id) = _run_h2(
        ipnof=8, occ_method="Softmax", orb_method="ID", title="h2_id"
    )
    _, _, (E_adam, _, n_adam, _) = _run_h2(
        ipnof=8, occ_method="Softmax", orb_method="ADAM", title="h2_adam"
    )

    assert E_id == pytest.approx(E_adam, abs=1e-5)
    np.testing.assert_allclose(n_id, n_adam, atol=1e-3)

    # Restart a partir de la solucion ID
    mol = make_h2()
    p_rst = pynof.param(mol, "sto-3g")
    p_rst.ipnof = 8
    p_rst.occ_method = "Softmax"
    p_rst.orb_method = "ID"
    p_rst.title = "h2_rst"
    postprocessing_names = (
        "nofmp2", "mbpt", "ext_koopmans", "mulliken_pop",
        "lowdin_pop", "M_diagnostic", "ERPA", "iterative_ERPA0",
    )
    postprocessing_calls = []

    def make_fake_postprocessor(name):
        def fake(*args, **kwargs):
            postprocessing_calls.append(name)
            print(name)
        return fake

    for name in postprocessing_names:
        monkeypatch.setattr(pynof, name, make_fake_postprocessor(name))
    E_rst, _, _, _ = pynof.compute_energy(
        mol, p_rst, C=C_id, n=n_id, fmiug0=fmiug0_id, printmode=False,
        nofmp2=True, mbpt=True, ekt=True, mulliken_pop=True,
        lowdin_pop=True, m_diagnostic=True, erpa=True, iter_erpa=1,
    )
    assert E_rst == pytest.approx(E_id, abs=1e-6)

    # Contenido y salto de linea final del archivo .fchk (nbf5 = 2, no multiplo de 5)
    fchk = (workdir / "h2_id.fchk").read_text()
    assert "Total Energy" in fchk
    assert "Alpha MO coefficients" in fchk
    assert "Natural orbital occupancies" in fchk
    assert fchk.endswith("\n")
    assert postprocessing_calls == list(postprocessing_names)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("cart", [False, True])
def test_fchk_preserves_pyscf_contractions_and_gaussian_ao_order(workdir, cart):
    from pyscf import gto
    from pyscf.tools.molden import order_ao_index

    mol = make_h2o()
    native = pynof.as_pyscf_mol(mol)
    native.cart = cart
    native.build(dump_input=False, parse_arg=False)
    p = pynof.param(mol, "cc-pvdz")
    native = pynof.as_pyscf_mol(p.wfn)
    S = native.intor_symmetric("int1e_ovlp")
    C = pynof.orthonormalize(np.random.default_rng(4).normal(size=(p.nbf, p.nbf)), S)
    p.nbf5 = min(p.nbf5, p.nbf - 1)
    n = np.zeros(p.nbf5)
    n[: p.nbeta] = 1.0

    filename = workdir / f"h2o_cart_{cart}"
    pynof.fchk(
        str(filename), p.wfn, mol, "Energy", -76.0,
        np.diag(np.linspace(-1.0, 1.0, p.nbf)), n, C, p,
    )
    text = filename.with_suffix(".fchk").read_text()

    def scalar(label):
        line = next(line for line in text.splitlines() if line.startswith(label))
        return int(line.split()[-1])

    contractions = [
        (ishell, ictr)
        for ishell in range(native.nbas)
        for ictr in range(native.bas_nctr(ishell))
    ]
    assert scalar("Number of contracted shells") == len(contractions)
    assert scalar("Number of primitive shells") == sum(
        native.bas_nprim(ishell) for ishell, _ in contractions
    )

    expected_coefficients = []
    for ishell, ictr in contractions:
        center = int(native._bas[ishell, gto.ATOM_OF])
        local_shell = np.count_nonzero(native._bas[:ishell, gto.ATOM_OF] == center)
        raw_shell = native._basis[native.atom_symbol(center)][local_shell]
        offset = 2 if isinstance(raw_shell[1], (int, np.integer)) else 1
        expected_coefficients.extend(
            raw_shell[iprim + offset][1 + ictr]
            for iprim in range(native.bas_nprim(ishell))
        )
    coefficients = _read_fchk_array(text, "Contraction coefficients")
    np.testing.assert_allclose(coefficients, expected_coefficients, rtol=2e-8, atol=2e-9)

    order = np.array(order_ao_index(native))
    normalization = np.sqrt(np.diag(S)) if cart else np.ones(p.nbf)
    expected_mo = (normalization[:, None] * C)[order, : p.nbf5]
    mo = _read_fchk_array(text, "Alpha MO coefficients").reshape(
        (p.nbf, p.nbf5), order="F"
    )
    np.testing.assert_allclose(mo, expected_mo, rtol=2e-8, atol=2e-9)

    transformed_S = S[np.ix_(order, order)]
    transformed_S /= normalization[order, None]
    transformed_S /= normalization[order][None, :]
    np.testing.assert_allclose(mo.T @ transformed_S @ mo, np.eye(p.nbf5), atol=2e-7)
    assert scalar("Number of independent functions") == p.nbf5
    assert p.nbf5 < p.nbf
    np.testing.assert_allclose(
        _read_fchk_array(text, "Alpha Orbital Energies"),
        np.linspace(-1.0, 1.0, p.nbf)[: p.nbf5],
        rtol=2e-8,
        atol=2e-9,
    )
    np.testing.assert_allclose(
        _read_fchk_array(text, "Natural orbital occupancies"), n,
        rtol=2e-8, atol=2e-9,
    )
    density_matrix = 2 * np.einsum("i,mi,ni->mn", n, expected_mo, expected_mo)
    expected_density = np.array([
        density_matrix[mu, nu]
        for mu in range(p.nbf)
        for nu in range(mu + 1)
    ])
    np.testing.assert_allclose(
        _read_fchk_array(text, "Total SCF Density"), expected_density,
        rtol=2e-8, atol=2e-9,
    )


@pytest.mark.parametrize("cart", [False, True])
@pytest.mark.parametrize("angular_momentum", [4, 5])
def test_fchk_high_angular_momentum_uses_gaussian_order(workdir, cart, angular_momentum):
    mol = make_h2()
    native = pynof.as_pyscf_mol(mol)
    native.cart = cart
    native.build(dump_input=False, parse_arg=False)
    basis = {"H": [[angular_momentum, [1.2, 0.7], [0.4, 0.3]]]}
    p = pynof.param(mol, basis)
    native = pynof.as_pyscf_mol(p.wfn)
    S = native.intor_symmetric("int1e_ovlp")
    C = pynof.orthonormalize(np.random.default_rng(5).normal(size=(p.nbf, p.nbf)), S)
    n = np.zeros(p.nbf5)
    n[: p.nbeta] = 1.0

    filename = workdir / f"h2_l{angular_momentum}_cart_{cart}"
    pynof.fchk(
        str(filename), p.wfn, mol, "Energy", -1.0,
        np.diag(np.linspace(-1.0, 1.0, p.nbf)), n, C, p,
    )
    text = filename.with_suffix(".fchk").read_text()

    functions_per_atom = (
        (angular_momentum + 1) * (angular_momentum + 2) // 2
        if cart
        else 2 * angular_momentum + 1
    )
    spherical_orders = {
        4: [4, 5, 3, 6, 2, 7, 1, 8, 0],
        5: [5, 6, 4, 7, 3, 8, 2, 9, 1, 10, 0],
    }
    if cart:
        # Gaussian l >= 4 starts at z^l and increases lx, then ly (Psi4 PR 3686).
        pyscf_order = [
            (lx, ly, angular_momentum - lx - ly)
            for lx in range(angular_momentum, -1, -1)
            for ly in range(angular_momentum - lx, -1, -1)
        ]
        gaussian_order = [
            (lx, ly, angular_momentum - lx - ly)
            for lx in range(angular_momentum + 1)
            for ly in range(angular_momentum + 1 - lx)
        ]
        shell_order = np.array([pyscf_order.index(c) for c in gaussian_order])
    else:
        shell_order = np.array(spherical_orders[angular_momentum])
    order = np.concatenate((shell_order, shell_order + functions_per_atom))
    normalization = np.sqrt(np.diag(S)) if cart else np.ones(p.nbf)
    expected_mo = (normalization[:, None] * C)[order, :]
    mo = _read_fchk_array(text, "Alpha MO coefficients").reshape(
        (p.nbf, p.nbf), order="F"
    )
    np.testing.assert_allclose(mo, expected_mo, rtol=2e-8, atol=2e-9)

    transformed_S = S[np.ix_(order, order)]
    transformed_S /= normalization[order, None]
    transformed_S /= normalization[order][None, :]
    np.testing.assert_allclose(mo.T @ transformed_S @ mo, np.eye(p.nbf), atol=2e-7)


def test_fchk_custom_basis_sorts_primitives_and_resolves_atom_labels(workdir):
    mol = pynof.molecule("0 2\nH1 0 0 0\n")
    basis = {"H": [[0, [0.1, 0.2], [2.0, 0.8], [1.0, 0.5]]]}
    p = pynof.param(mol, basis)
    filename = workdir / "custom_basis"
    pynof.fchk(
        str(filename), p.wfn, mol, "Energy", 0.0, np.zeros((1, 1)),
        np.zeros(p.nbf5), np.eye(p.nbf), p,
    )
    text = filename.with_suffix(".fchk").read_text()

    def scalar(label):
        line = next(line for line in text.splitlines() if line.startswith(label))
        return int(line.split()[-1])

    assert scalar("Multiplicity") == 2
    assert scalar("Number of alpha electrons") == 1
    assert scalar("Number of beta electrons") == 0
    assert "Beta Orbital Energies" not in text
    assert "Beta MO coefficients" not in text
    assert "Spin SCF Density" not in text
    exponents = _read_fchk_array(text, "Primitive exponents")
    coefficients = _read_fchk_array(text, "Contraction coefficients")
    np.testing.assert_allclose(exponents, [2.0, 1.0, 0.1])
    np.testing.assert_allclose(coefficients, [0.8, 0.5, 0.2])


def test_h2_ccpvdz_ri_matches_full(workdir):
    _, _, (E_full, _, _, _) = _run_h2(basis="cc-pvdz", ri=False, title="h2_full")
    _, _, (E_ri, _, _, _) = _run_h2(basis="cc-pvdz", ri=True, title="h2_ri")
    assert E_ri == pytest.approx(E_full, abs=5e-4)


@pytest.mark.parametrize(
    "name, ipnof, reference",
    [
        ("PNOF5", 5, -7.8817144521),
        ("PNOF7", 7, -7.8818466392),
        ("GNOF", 8, -7.8851147750),
    ],
)
def test_lih_sto3g_nof_matches_donof_reference(
    workdir, name, ipnof, reference, capsys
):
    # Energias totales de DoNOFsw serial/Full a 1.595 A, con NO1=0, NDOC=2 y NCWO=2.
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = ipnof
    p.occ_method = "Trigonometric"
    p.orb_method = "ID"
    p.title = f"lih_{name.lower()}_donof"

    assert (p.no1, p.ndoc, p.ncwo, p.nbf5) == (0, 2, 2, 6)
    E, C, n, _ = pynof.compute_energy(mol, p, printmode=True)

    assert E == pytest.approx(reference, abs=1e-5)
    assert n.sum() == pytest.approx(p.ne / 2.0, abs=1e-10)
    output = capsys.readouterr().out
    assert "Dipole Moment" in output
    assert "Debye" in output

    # Comprueba la contraccion AO con una contraccion diagonal independiente en base NO.
    Dipole = pynof.compute_integrals(p.wfn, mol, p)[-1]
    mu_elec, mu_nuc, mu_total = pynof.compute_dipole(mol, n, C, Dipole, p)
    coords, masses, _, charges, _ = mol.to_arrays()
    origin = np.average(coords, axis=0, weights=masses)
    C_active = C[:, : p.nbf5]
    dipole_no = np.einsum(
        "mp,qmn,np->qp", C_active, Dipole, C_active, optimize=True
    )
    expected_elec = (
        2 * np.einsum("p,qp->q", n[: p.nbf5], dipole_no) + p.ne * origin
    )
    expected_nuc = np.einsum("A,Aq->q", charges, coords - origin)

    np.testing.assert_allclose(mu_elec, expected_elec, atol=1e-11)
    np.testing.assert_allclose(mu_nuc, expected_nuc, atol=1e-11)
    np.testing.assert_allclose(mu_total, expected_elec + expected_nuc, atol=1e-11)
    norm = np.linalg.norm(mu_total)
    assert norm > 1e-8
    assert f"{norm * 2.54174:15.10f} Debye" in output


@pytest.mark.parametrize(
    "name, ipnof, reference",
    [
        ("PNOF5", 5, -7.9977676949),
        ("PNOF7", 7, -7.9978676276),
        ("GNOF", 8, -8.0002505107),
    ],
)
def test_lih_631g_nof_matches_reference(workdir, name, ipnof, reference):
    # Referencias precalculadas con DoNOFsw serial/Full; DoNOF no es necesario para ejecutar el test.
    mol = make_lih()
    p = pynof.param(mol, "6-31G")
    p.ipnof = ipnof
    p.occ_method = "Trigonometric"
    # ADAM evita el estancamiento de ID observado en este espacio activo.
    p.orb_method = "ADAM"
    p.title = f"lih_631g_{name.lower()}"

    assert (p.no1, p.ndoc, p.ncwo, p.nbf5, p.nbf) == (0, 2, 4, 10, 11)
    E, _, n, _ = pynof.compute_energy(mol, p, printmode=False)

    assert E == pytest.approx(reference, abs=1e-4)
    assert n.sum() == pytest.approx(p.ne / 2.0, abs=1e-10)


@pytest.mark.parametrize("ipnof", [4, 5, 7, 8])
@pytest.mark.parametrize("occ_method", ["Trigonometric", "Softmax"])
def test_lih_frozen_core(workdir, ipnof, occ_method):
    mol = make_lih()
    p = pynof.param(mol, "sto-3g")
    p.no1 = 1
    p.ndoc = p.nbeta - p.no1
    p.ndns = p.ndoc + p.nsoc
    p.set_ncwo(-1)
    p.ipnof = ipnof
    p.occ_method = occ_method
    p.orb_method = "ID"
    p.title = f"lih_p{ipnof}_{occ_method}"

    E, _, n, _ = pynof.compute_energy(mol, p, printmode=False)

    assert np.isfinite(E)
    assert n[0] == pytest.approx(1.0, abs=1e-12)
    assert n.sum() == pytest.approx(p.ne / 2.0, abs=1e-10)
    assert E < -7.8


@pytest.mark.parametrize("use_ri", [False, True])
def test_h2_analytical_nuclear_gradient_matches_fd(workdir, use_ri):
    r0, dr = 0.74, 1e-4  # Angstrom
    opts = dict(ri=use_ri, threshl=1e-6)

    _, _, (_, _, _, _, grad) = _run_h2(r=r0, gradients=True, title="h2_g0", **opts)
    _, _, (E_plus, _, _, _) = _run_h2(r=r0 + dr, title="h2_gp", **opts)
    _, _, (E_minus, _, _, _) = _run_h2(r=r0 - dr, title="h2_gm", **opts)

    grad_z2_analytic = grad[5]  # componente z del segundo H
    grad_z2_fd = (E_plus - E_minus) / (2.0 * dr * BOHR_PER_ANGSTROM)
    assert grad_z2_analytic == pytest.approx(grad_z2_fd, abs=5e-4)


def test_hf_guess_uses_requested_molecule(workdir):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.orb_method = "ID"
    p.occ_method = "Softmax"
    p.title = "hf_requested_molecule"
    make_lih()  # Cambia la molécula activa global antes del guess.

    E, C, _, _ = pynof.compute_energy(mol, p, guess="HF", printmode=False)

    assert np.isfinite(E)
    assert C.shape == (p.nbf, p.nbf)


def test_h2o_ccpvdz_ebi_ri_adam_converges(workdir):
    mol = make_h2o()
    p = pynof.param(mol, "cc-pvdz")
    p.ipnof = 4
    p.RI = True
    p.occ_method = "EBI"
    p.title = "h2o_ebi"

    E, C, n, _ = pynof.compute_energy(mol, p, printmode=False)

    assert E == pytest.approx(-76.0802, abs=5e-4)
    assert n.sum() == pytest.approx(5.0, abs=1e-9)
    assert C.shape == (p.nbf, p.nbf)
    assert (p.nbf5, p.no0, p.nv, p.ncwo) == (p.nbf, 0, p.nbf, 0)
    assert p.nvar == p.nbf * (p.nbf - 1) // 2


@pytest.mark.parametrize("ipnof", [5, 6, 7, 8])
def test_ebi_rejects_pair_based_functionals_before_integrals(workdir, monkeypatch, ipnof):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = ipnof
    p.occ_method = "EBI"
    monkeypatch.setattr(
        pynof, "compute_integrals", lambda *args: pytest.fail("integrals should not be computed")
    )

    with pytest.raises(ValueError, match="EBI is only implemented"):
        pynof.compute_energy(mol, p, printmode=False)


@pytest.mark.parametrize("occ_method", ["EBI", "Softmax", "Trigonometric"])
def test_pnof4_rejects_open_shell_before_integrals(workdir, monkeypatch, occ_method):
    mol = pynof.molecule(
        """
0 2
  H  0.0  0.0  0.0
"""
    )
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 4
    p.occ_method = occ_method
    monkeypatch.setattr(
        pynof, "compute_integrals", lambda *args: pytest.fail("integrals should not be computed")
    )

    with pytest.raises(ValueError, match="closed-shell"):
        pynof.compute_energy(mol, p, printmode=False)


def test_ebi_rejects_noninteger_counts_before_integrals(workdir, monkeypatch):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 4
    p.occ_method = "EBI"
    p.no1 = 0.5
    p.ndoc = 0.5
    monkeypatch.setattr(
        pynof, "compute_integrals", lambda *args: pytest.fail("integrals should not be computed")
    )

    with pytest.raises(ValueError, match="non-negative integers"):
        pynof.compute_energy(mol, p, printmode=False)


@pytest.mark.parametrize(
    "kwargs",
    [{"guess": "HFIDr"}, {"nofmp2": True}, {"mbpt": True}, {"erpa": True}, {"iter_erpa": 1}],
)
def test_ebi_rejects_pair_based_guess_and_postprocessing(workdir, monkeypatch, kwargs):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 4
    p.occ_method = "EBI"
    monkeypatch.setattr(
        pynof, "compute_integrals", lambda *args: pytest.fail("integrals should not be computed")
    )

    with pytest.raises(ValueError, match="pair-based"):
        pynof.compute_energy(mol, p, printmode=False, **kwargs)


def test_ebi_rotations_use_full_space_gradient(workdir, monkeypatch):
    from pynof.energy import _configure_ebi

    mol = make_h2o()
    p = pynof.param(mol, "6-31G")
    p.ipnof = 4
    p.occ_method = "EBI"
    assert p.no0 > 0
    _configure_ebi(p)

    assert (p.nbf5, p.no0, p.nv, p.ncwo) == (p.nbf, 0, p.nbf, 0)
    assert p.nvar == p.nbf * (p.nbf - 1) // 2
    C = np.eye(p.nbf)
    n = np.zeros(p.nbf)
    cj12 = np.zeros((p.nbf, p.nbf))
    ck12 = np.zeros((p.nbf, p.nbf))
    elag = np.zeros((p.nbf, p.nbf))
    Hmat = np.zeros((p.nbf, p.nbf))
    monkeypatch.setattr(pynof, "rotate_orbital", lambda y, C, p: C)
    monkeypatch.setattr(pynof, "computeLagrange2", lambda *args: (elag, Hmat))

    _, grad = pynof.calcorbeg(
        np.zeros(p.nvar), n, cj12, ck12, C, None, None, None, p
    )
    assert grad.shape == (p.nvar,)


def test_adam_uses_post_occupation_energy_and_fresh_gradient(workdir, monkeypatch, capsys):
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 4
    p.orb_method = "ADAM"
    p.occ_method = "Trigonometric"
    p.maxit = 2
    p.title = "adam_post_occ"
    C = np.eye(p.nbf)
    n = np.array([0.8, 0.2])
    occupation_energies = iter([-1.5, -2.0, -3.0])
    energy_evaluations = iter([-1.5, -3.0])
    gradients = iter([np.array([1.0]), np.array([0.0])])
    orbital_calls = []

    monkeypatch.setattr(
        pynof,
        "compute_integrals",
        lambda *args: (np.eye(2), None, None, np.zeros((2, 2)), None, None, None),
    )
    monkeypatch.setattr(pynof, "check_ortho", lambda C, S, params, printmode=True: C)
    monkeypatch.setattr(pynof, "n_to_gammas_trigonometric", lambda *args: np.zeros(p.nv))
    monkeypatch.setattr(pynof, "computeJKH_MO", lambda *args: (None, None, None))
    monkeypatch.setattr(pynof, "calcoccg", lambda *args: np.zeros(p.nv))
    monkeypatch.setattr(pynof, "calcorbg", lambda *args: next(gradients))
    monkeypatch.setattr(pynof, "fchk", lambda *args: None)
    monkeypatch.setattr(pynof.np, "save", lambda *args: None)

    def fake_occoptr(gamma, C, H, I, b_mnl, params):
        energy = next(occupation_energies)
        cj12, ck12 = pynof.PNOFi_selector(n, params)
        return energy, 0, True, gamma, n, cj12, ck12

    def fake_adam(gamma, C, H, I, b_mnl, params):
        orbital_calls.append(True)
        return -1.0, C, 1, True

    def fake_energy(C, n, H, I, b_mnl, cj12, ck12, params):
        return next(energy_evaluations), np.zeros((params.nbf, params.nbf)), 0.0, 0.0

    monkeypatch.setattr(pynof, "occoptr", fake_occoptr)
    monkeypatch.setattr(pynof, "orbopt_adam", fake_adam)
    monkeypatch.setattr(pynof, "ENERGY1r", fake_energy)

    E, _, _, _ = pynof.compute_energy(mol, p, C=C, n=n, printmode=True, dipole=False)

    assert len(orbital_calls) == 2
    assert E == pytest.approx(mol.nuclear_repulsion_energy() - 3.0)
    output = capsys.readouterr().out
    assert output.count("Solution does not improve anymore") == 1
    rows = [
        line.split()
        for line in output.splitlines()
        if len(line.split()) == 10 and line.lstrip().startswith(("0 ", "1 "))
    ]
    assert len(rows) == 2
    assert [float(row[3]) for row in rows] == [-2.0, -3.0]


def _mock_optgeo_environment(monkeypatch, optimization, mol, p, compute_energy):
    monkeypatch.setattr(pynof, "build_wavefunction", lambda mol, basis: p.wfn)
    monkeypatch.setattr(pynof, "read_all", lambda *args: pytest.fail("disk restart should not be read"))
    monkeypatch.setattr(p, "autozeros", lambda restart: None)
    monkeypatch.setattr(pynof, "compute_energy", compute_energy)


def test_energy_optgeo_uses_and_updates_supplied_state(workdir, monkeypatch):
    import importlib

    optimization = importlib.import_module("pynof.optimization")
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    C0 = np.eye(p.nbf)
    n0 = np.array([0.8, 0.2])
    f0 = np.array([1.0, 2.0])
    state = {"C": C0, "n": n0, "fmiug0": f0}
    captured = {}

    def fake_compute(mol_arg, params, C, n, fmiug0, **kwargs):
        captured.update(C=C, n=n, fmiug0=fmiug0, kwargs=kwargs)
        return -1.0, C + 1.0, n + 0.1, fmiug0 + 1.0, np.zeros(3 * p.natoms)

    _mock_optgeo_environment(monkeypatch, optimization, mol, p, fake_compute)
    E, grad = optimization.energy_optgeo(
        np.zeros(3 * p.natoms), ["H", "H"], p, printmode=False, state=state
    )

    assert E == -1.0
    assert grad.shape == (3 * p.natoms,)
    np.testing.assert_allclose(captured["C"], C0)
    np.testing.assert_allclose(captured["n"], n0)
    np.testing.assert_allclose(captured["fmiug0"], f0)
    assert captured["kwargs"]["printmode"] is False
    assert captured["kwargs"]["dipole"] is False
    np.testing.assert_allclose(state["C"], C0 + 1.0)
    np.testing.assert_allclose(state["n"], n0 + 0.1)
    np.testing.assert_allclose(state["fmiug0"], f0 + 1.0)


def test_energy_optgeo_preserves_native_molecule_metadata(workdir, monkeypatch):
    import importlib
    from pyscf import gto
    from pyscf.data import elements

    optimization = importlib.import_module("pynof.optimization")
    native = gto.Mole()
    native.atom = "H 0 0 0; H 0 0 0.74"
    native.basis = "sto-3g"
    native.cart = True
    native.nucprop = {2: {"mass": 3.0}}
    native.verbose = 0
    native.build(dump_input=False, parse_arg=False)
    mol = pynof.molecule(native)
    p = pynof.param(mol, "sto-3g")
    state = {
        "C": np.eye(p.nbf),
        "n": np.array([0.8, 0.2]),
        "fmiug0": np.array([1.0, 2.0]),
    }
    captured = {}

    def fake_compute(mol_arg, params, C, n, fmiug0, **kwargs):
        captured["native"] = pynof.as_pyscf_mol(mol_arg)
        captured["masses"] = mol_arg.to_arrays()[1]
        return -1.0, C, n, fmiug0, np.zeros(3 * params.natoms)

    monkeypatch.setattr(pynof, "compute_energy", fake_compute)
    monkeypatch.setattr(p, "autozeros", lambda restart: None)
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    optimization.energy_optgeo(coords, ["H", "H"], p, state=state)

    assert captured["native"].cart is True
    assert captured["native"].nucprop == native.nucprop
    np.testing.assert_allclose(captured["native"].atom_coords(unit="Bohr"), coords)
    np.testing.assert_allclose(
        captured["masses"], [elements.COMMON_ISOTOPE_MASSES[1], 3.0]
    )


def test_optgeo_passes_latest_restart_and_printmode(workdir, monkeypatch):
    import importlib
    from types import SimpleNamespace

    optimization = importlib.import_module("pynof.optimization")
    mol = make_h2()
    p = pynof.param(mol, "sto-3g")
    C0 = np.eye(p.nbf)
    n0 = np.array([0.8, 0.2])
    f0 = np.array([1.0, 2.0])
    inputs = []
    outputs = []
    minimize_kwargs = {}

    def fake_compute(mol_arg, params, C, n, fmiug0, **kwargs):
        inputs.append((C.copy(), n.copy(), fmiug0.copy(), kwargs.copy()))
        new_state = (C + 1.0, n + 0.1, fmiug0 + 1.0)
        outputs.append(new_state)
        return -1.0, *new_state, np.zeros(3 * p.natoms)

    def fake_minimize(func, coords, **kwargs):
        minimize_kwargs.update(kwargs)
        func(coords)
        func(coords)
        return SimpleNamespace(
            x=coords, success=True, message="", status=0,
            jac=np.zeros_like(coords), nfev=2, njev=2, nit=2,
        )

    _mock_optgeo_environment(monkeypatch, optimization, mol, p, fake_compute)
    monkeypatch.setattr(optimization, "minimize", fake_minimize)
    optimization.optgeo(mol, p, C=C0, n=n0, fmiug0=f0)

    assert minimize_kwargs["jac"] is True
    assert "args" not in minimize_kwargs
    assert len(inputs) == 3
    assert all(call[3]["printmode"] is True for call in inputs)
    for previous, current in ((outputs[0], inputs[1]), (outputs[1], inputs[2])):
        for old_array, new_array in zip(previous, current[:3]):
            np.testing.assert_allclose(new_array, old_array)
