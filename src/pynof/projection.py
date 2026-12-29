import numpy as np
from pyscf import gto
from scipy.linalg import eigh

from . import integrals, minimization, utils
from .pyscf_interface import _validate_calculation_mol, as_pyscf_mol, build_wavefunction


def find_orth(O, vec):
    A = np.hstack((O, vec.reshape((O.shape[0], 1))))
    b = np.zeros(O.shape[1] + 1)
    b[-1] = 1
    return np.linalg.lstsq(A.T, b, rcond=None)[0]


def _matrix_power(matrix, power):
    eigval, eigvec = np.linalg.eigh(matrix)
    safe_eigval = np.maximum(eigval, 1e-14)
    factors = np.where(eigval > 1e-14, safe_eigval**power, 0.0)
    return (eigvec * factors) @ eigvec.T


def project_MO(mol, C, old_basis):
    _validate_calculation_mol(as_pyscf_mol(mol))
    basis = getattr(mol, "basis_name", None) or getattr(mol, "basis", "sto-3g")
    wfn = build_wavefunction(mol, basis)
    new_mol = as_pyscf_mol(wfn)
    old_mol = as_pyscf_mol(old_basis)
    _validate_calculation_mol(old_mol)

    M = gto.intor_cross("int1e_ovlp", new_mol, old_mol)
    S = new_mol.intor_symmetric("int1e_ovlp")
    Sinv = _matrix_power(S, -1.0)
    Sm12 = _matrix_power(S, -0.5)
    Sp12 = _matrix_power(S, 0.5)

    Cnew = Sinv @ M @ C

    # Orthonormalize in C' = S^1/2 * C
    Cp = Sp12 @ Cnew
    Cpnew = Cp[:, 0].reshape((Cp.shape[0], 1))

    for i in range(1, Cp.shape[1]):
        res = find_orth(Cpnew, Cp[:, i])
        res = res / np.linalg.norm(res)
        Cpnew = np.hstack((Cpnew, res.reshape((Cpnew.shape[0], 1))))

    C = Sm12 @ Cpnew

    return Cnew


def complete_projection(wfn, mol, p, C, fmiug0, printmode=False):
    S, T, V, H, I, b_mnl, Dipole = integrals.compute_integrals(wfn, mol, p)
    Sm12 = _matrix_power(S, -0.5)
    Sp12 = _matrix_power(S, 0.5)

    E_nuc = mol.nuclear_repulsion_energy()

    E_i, Cguess = eigh(H, S)
    Cguess = utils.check_ortho(Cguess, S, p, printmode)

    fmiug0guess = fmiug0.copy()
    if p.hfidr:
        EHF, Cguess, fmiug0guess = minimization.hfidr(
            Cguess, H, I, b_mnl, E_nuc, p, printmode=printmode
        )

    Cguess[:, : C.shape[1]] = C[:, : C.shape[1]]

    Cp = Sp12 @ Cguess
    Cpnew = Cp[:, 0].reshape((Cp.shape[0], 1))

    for i in range(1, Cp.shape[1]):
        res = find_orth(Cpnew, Cp[:, i])
        res = res / np.linalg.norm(res)
        Cpnew = np.hstack((Cpnew, res.reshape((Cpnew.shape[0], 1))))

    C = Sm12 @ Cpnew
    C = utils.check_ortho(C, S, p, printmode)

    fmiug0guess[: fmiug0.shape[0]] = fmiug0
    fmiug0 = fmiug0guess

    return C, fmiug0
