from time import time
from scipy.linalg import eig, eigh
from pyscf import df, scf
from pyscf.grad.rhf import grad_nuc
import numpy as np
from numba import prange, njit
import pynof

from .pyscf_interface import _validate_calculation_mol, as_pyscf_mol

try:
    import cupy as cp
except:
    pass


def compute_integrals(wfn, mol, p):
    """Compute S, T, V, H and 2c,3c,4c-ERIs with PySCF."""
    mol = as_pyscf_mol(wfn)
    _validate_calculation_mol(mol)

    S = mol.intor_symmetric("int1e_ovlp")
    T = mol.intor_symmetric("int1e_kin")
    V = mol.intor_symmetric("int1e_nuc")
    if mol.has_ecp():
        # PySCF obtains ECP integrals from libcint through this operator.
        V += mol.intor_symmetric("ECPscalar")
    H = T + V

    # Keep PyNOF's historical <-r> tensor convention.
    Dipole = -mol.intor_symmetric("int1e_r", comp=3)

    I = []
    b_mnl = []
    if not p.RI:
        I = mol.intor("int2e", aosym="s1")
    else:
        _, mnP, metric = _ri_data(mol, getattr(p, "auxbasis", None))
        p.nbfaux = metric.shape[0]
        metric_inv_sqrt = _metric_inverse_sqrt(metric)
        b_mnl = np.einsum("mnP,PQ->mnQ", mnP, metric_inv_sqrt, optimize=True)

    if p.gpu:
        I = cp.array(I)
        b_mnl = cp.array(b_mnl)

    return S, T, V, H, I, b_mnl, Dipole


def _ri_data(mol, auxbasis=None):
    """Return the auxiliary molecule, three-center ERIs and metric."""
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    mnP = df.incore.aux_e2(mol, auxmol, intor="int3c2e", aosym="s1")
    metric = auxmol.intor("int2c2e", aosym="s1")
    return auxmol, mnP, metric


def _metric_inverse_sqrt(metric):
    eigval, eigvec = np.linalg.eigh(metric)
    safe_eigval = np.maximum(eigval, 1e-14)
    factors = np.where(eigval > 1e-14, safe_eigval**-0.5, 0.0)
    return (eigvec * factors) @ eigvec.T


def _metric_inverse_sqrt_derivative(metric, derivative):
    """Derivative of V^-1/2 using divided differences in its eigenbasis."""
    eigval, eigvec = np.linalg.eigh(metric)
    retained = eigval > 1e-14
    safe_eigval = np.maximum(eigval, 1e-14)
    factors = np.where(retained, safe_eigval**-0.5, 0.0)
    derivatives = np.where(retained, -0.5 * safe_eigval**-1.5, 0.0)

    delta = eigval[:, None] - eigval[None, :]
    scale = np.maximum(1.0, np.maximum(abs(eigval[:, None]), abs(eigval[None, :])))
    degenerate = abs(delta) <= 1e-12 * scale
    coefficients = np.empty_like(delta)
    np.divide(
        factors[:, None] - factors[None, :],
        delta,
        out=coefficients,
        where=~degenerate,
    )
    average_derivative = 0.5 * (derivatives[:, None] + derivatives[None, :])
    coefficients[degenerate] = average_derivative[degenerate]

    derivative_eig = np.einsum("pi,xpq,qj->xij", eigvec, derivative, eigvec, optimize=True)
    derivative_eig *= coefficients[None, :, :]
    return np.einsum("pi,xij,qj->xpq", eigvec, derivative_eig, eigvec, optimize=True)


def compute_dipole(mol, n, C, Dipole, p, origin=None):
    """Return electronic, nuclear and total dipole vectors in atomic units.

    The integral tensor contains -r about (0, 0, 0). Shifting the electronic
    term to origin therefore adds Ne*origin. Coordinates are in bohr.
    """
    coords, masses, _, charges, _ = mol.to_arrays()
    if origin is None:
        origin = np.average(coords, axis=0, weights=masses)
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("Dipole origin must contain three coordinates in bohr")

    C_active = C[:, : p.nbf5]
    density = 2 * np.einsum(
        "p,mp,np->mn", n[: p.nbf5], C_active, C_active, optimize=True
    )

    # The backend stores <-r>, so the electronic contraction has a positive sign.
    electronic = np.einsum("qmn,mn->q", Dipole, density, optimize=True)
    electronic += p.ne * origin
    nuclear = np.einsum("A,Aq->q", charges, coords - origin, optimize=True)

    return electronic, nuclear, electronic + nuclear


def _add_center_block(total, values, axis, start, stop):
    """Add the AO block associated with one atomic center."""
    index = [slice(None)] * values.ndim
    index[axis] = slice(start, stop)
    total[tuple(index)] += values[tuple(index)]


def _full_eri_derivative(mol, iatom):
    """Nuclear derivative of the full ERI tensor for one atom."""
    raw = -mol.intor("int2e_ip1", comp=3, aosym="s1")
    start, stop = mol.aoslice_by_atom()[iatom, 2:]
    derivative = np.zeros_like(raw)
    permutations = (
        (0, 1, 2, 3),
        (1, 0, 2, 3),
        (2, 3, 0, 1),
        (3, 2, 1, 0),
    )
    for permutation in permutations:
        axes = (0,) + tuple(i + 1 for i in permutation)
        values = raw.transpose(axes)
        axis = 1 + permutation.index(0)
        _add_center_block(derivative, values, axis, start, stop)
    return derivative


def _ri_center_derivatives(mol, auxmol, iatom):
    """Nuclear derivatives of the RI three-center integrals and metric."""
    raw_m = -df.incore.aux_e2(
        mol, auxmol, intor="int3c2e_ip1", comp=3, aosym="s1"
    )
    raw_p = -df.incore.aux_e2(
        mol, auxmol, intor="int3c2e_ip2", comp=3, aosym="s1"
    )
    raw_v = -auxmol.intor("int2c2e_ip1", comp=3, aosym="s1")

    start, stop = mol.aoslice_by_atom()[iatom, 2:]
    aux_start, aux_stop = auxmol.aoslice_by_atom()[iatom, 2:]

    d_m = np.zeros_like(raw_m)
    for permutation in ((0, 1, 2), (1, 0, 2)):
        axes = (0,) + tuple(i + 1 for i in permutation)
        values = raw_m.transpose(axes)
        axis = 1 + permutation.index(0)
        _add_center_block(d_m, values, axis, start, stop)
    _add_center_block(d_m, raw_p, 3, aux_start, aux_stop)

    d_v = np.zeros_like(raw_v)
    for permutation in ((0, 1), (1, 0)):
        axes = (0,) + tuple(i + 1 for i in permutation)
        values = raw_v.transpose(axes)
        axis = 1 + permutation.index(0)
        _add_center_block(d_v, values, axis, aux_start, aux_stop)

    return d_m, d_v


def _geometry_rdm2(n, C, cj12, ck12, n_diagonal, p):
    active = C[:, : p.nbf5]
    RDM2 = np.einsum(
        "pq,mp,np,sq,lq->mnsl", cj12, active, active, active, active, optimize=True
    )
    RDM2 += np.einsum(
        "p,mp,np,sp,lp->mnsl",
        n_diagonal[: p.nbeta],
        C[:, : p.nbeta],
        C[:, : p.nbeta],
        C[:, : p.nbeta],
        C[:, : p.nbeta],
        optimize=True,
    )
    RDM2 += np.einsum(
        "p,mp,np,sp,lp->mnsl",
        n_diagonal[p.nalpha : p.nbf5],
        C[:, p.nalpha : p.nbf5],
        C[:, p.nalpha : p.nbf5],
        C[:, p.nalpha : p.nbf5],
        C[:, p.nalpha : p.nbf5],
        optimize=True,
    )
    RDM2 -= np.einsum(
        "pq,mp,lp,sq,nq->mnsl", ck12, active, active, active, active, optimize=True
    )
    return RDM2


def compute_geom_gradients(wfn, mol, n, C, cj12, ck12, elag, p):
    mol = as_pyscf_mol(wfn)
    _validate_calculation_mol(mol)
    active = C[:, : p.nbf5]
    RDM1 = 2 * np.einsum("p,mp,np->mn", n, active, active, optimize=True)
    n_diagonal = pynof.diagonal_coulomb_weights(n, p)
    lag = 2 * np.einsum("mq,qp,np->mn", C, elag, C, optimize=True)
    grad = grad_nuc(mol)

    mf = scf.ROHF(mol) if mol.spin else scf.RHF(mol)
    mf_grad = mf.nuc_grad_method()
    hcore_derivative = mf_grad.hcore_generator(mol)
    overlap_derivative = mf_grad.get_ovlp(mol)

    for i in range(p.natoms):
        start, stop = mol.aoslice_by_atom()[i, 2:]
        d_s = np.zeros_like(overlap_derivative)
        _add_center_block(d_s, overlap_derivative, 1, start, stop)
        _add_center_block(d_s, overlap_derivative.transpose(0, 2, 1), 2, start, stop)
        grad[i] += np.einsum("xmn,mn->x", hcore_derivative(i), RDM1, optimize=True)
        grad[i] -= np.einsum("xmn,mn->x", d_s, lag, optimize=True)

    cj12 = cj12.copy()
    ck12 = ck12.copy()
    np.fill_diagonal(cj12, 0)
    np.fill_diagonal(ck12, 0)
    RDM2 = _geometry_rdm2(n, C, cj12, ck12, n_diagonal, p)

    if not p.RI:
        for i in range(p.natoms):
            derivative = _full_eri_derivative(mol, i)
            grad[i] += np.einsum("mnsl,xmnsl->x", RDM2, derivative, optimize=True)
    else:
        auxmol, mnP, metric = _ri_data(mol, getattr(p, "auxbasis", None))
        metric_inv_sqrt = _metric_inverse_sqrt(metric)
        B = np.einsum("mnP,PQ->mnQ", mnP, metric_inv_sqrt, optimize=True)
        for i in range(p.natoms):
            d_m, d_v = _ri_center_derivatives(mol, auxmol, i)
            d_metric = _metric_inverse_sqrt_derivative(metric, d_v)
            d_b = np.einsum("xmnP,PQ->xmnQ", d_m, metric_inv_sqrt, optimize=True)
            d_b += np.einsum("mnP,xPQ->xmnQ", mnP, d_metric, optimize=True)
            grad[i] += np.einsum(
                "mnsl,xmnR,slR->x", RDM2, d_b, B, optimize=True
            )
            grad[i] += np.einsum(
                "mnsl,mnR,xslR->x", RDM2, B, d_b, optimize=True
            )

    return grad


######################################### J_mn^(j) K_mn^(j) #########################################


def computeJKj(C, I, b_mnl, p):

    if p.gpu:
        if p.RI:
            J, K = JKj_RI_GPU(C, b_mnl, p)
        else:
            J, K = JKj_Full_GPU(C, I, p)
    else:
        if p.jit:
            if p.RI:
                J, K = JKj_RI_jit(C, b_mnl, p.nbf, p.nbf5, p.nbfaux)
            else:
                J, K = JKj_Full_jit(C, I, p.nbf, p.nbf5)
        else:
            if p.RI:
                J, K = JKj_RI(C, b_mnl, p)
            else:
                J, K = JKj_Full(C, I, p)

    return J, K


#########################################


def JKj_Full(C, I, p):
    # denmatj
    D = np.einsum("mi,ni->imn", C[:, 0 : p.nbf5], C[:, 0 : p.nbf5], optimize=True)
    # hstarj
    J = np.tensordot(D, I, axes=([1, 2], [2, 3]))
    # hstark
    K = np.tensordot(D, I, axes=([1, 2], [1, 3]))

    return J, K


def JKj_RI(C, b_mnl, p):

    # b_transform
    b_qnl = np.tensordot(C[:, 0 : p.nbf5], b_mnl, axes=([0], [0]))
    b_qql = np.einsum("nq,qnl->ql", C[:, 0 : p.nbf5], b_qnl, optimize=True)
    # hstarj
    J = np.tensordot(b_qql, b_mnl, axes=([1], [2]))
    # hstark
    K = np.einsum("qml,qnl->qmn", b_qnl, b_qnl, optimize=True)

    return J, K


def JKj_Full_GPU(C, I, p):

    C = cp.array(C)
    I = cp.array(I)
    # denmatj
    D = cp.einsum("mi,ni->imn", C[:, 0 : p.nbf5], C[:, 0 : p.nbf5], optimize=True)
    # hstarj
    J = cp.tensordot(D, I, axes=([1, 2], [2, 3]))
    # hstark
    K = cp.einsum("inl,mnsl->ims", D, I, optimize=True)
    # K = cp.tensordot(D, I, axes=([1,2],[1,3]))

    return J.get(), K.get()


def JKj_RI_GPU(C, b_mnl, p):

    C = cp.array(C)
    b_mnl = cp.array(b_mnl)
    # b_transform
    b_qnl = cp.tensordot(C[:, 0 : p.nbf5], b_mnl, axes=([0], [0]))
    b_qql = cp.einsum("nq,qnl->ql", C[:, 0 : p.nbf5], b_qnl, optimize=True)
    # hstarj
    J = cp.tensordot(b_qql, b_mnl, axes=([1], [2]))
    # hstark
    K = cp.einsum("qml,qnl->qmn", b_qnl, b_qnl, optimize=True)

    return J.get(), K.get()


@njit(parallel=True, cache=True)
def JKj_Full_jit(C, I, nbf, nbf5):

    # denmatj
    D = np.zeros((nbf5, nbf, nbf))
    for mu in prange(nbf):
        for nu in prange(mu + 1):
            for i in prange(nbf5):
                D[i][mu][nu] = C[mu][i] * C[nu][i]
                D[i][nu][mu] = D[i][mu][nu]

    # hstarj
    J = np.zeros((nbf5, nbf, nbf))
    for i in prange(nbf5):
        for m in prange(nbf):
            for n in prange(m + 1):
                for s in range(nbf):
                    for l in range(nbf):
                        J[i][m][n] += D[i][s][l] * I[m][n][s][l]
                J[i][n][m] = J[i][m][n]

    # hstark
    K = np.zeros((nbf5, nbf, nbf))
    for i in prange(nbf5):
        for m in prange(nbf):
            for s in prange(m + 1):
                for n in range(nbf):
                    for l in range(nbf):
                        K[i][m][s] += D[i][n][l] * I[m][n][s][l]
                K[i][s][m] = K[i][m][s]

    return J, K


@njit(parallel=True, cache=True)
def JKj_RI_jit(C, b_mnl, nbf, nbf5, nbfaux):

    # denmatj
    J = np.zeros((nbf5, nbf, nbf))
    K = np.zeros((nbf5, nbf, nbf))
    for q in prange(nbf5):
        b_qnl = np.zeros((nbf, nbfaux))
        b_qql = np.zeros((nbfaux))
        for l in range(nbfaux):
            for n in range(nbf):
                for m in range(nbf):
                    b_qnl[n][l] += C[m][q] * b_mnl[m][n][l]
                b_qql[l] += C[n][q] * b_qnl[n][l]
            for n in range(nbf):
                for m in range(nbf):
                    K[q][m][n] += b_qnl[m][l] * b_qnl[n][l]
                    J[q][m][n] += b_qql[l] * b_mnl[m][n][l]

    return J, K


######################################### J_pq K_pq #########################################


def computeJKH_MO(C, H, I, b_mnl, p):

    if p.gpu:
        if p.RI:
            J_MO, K_MO, H_core = JKH_MO_RI_GPU(C, H, b_mnl, p)
        else:
            J_MO, K_MO, H_core = JKH_MO_Full_GPU(C, H, I, p)
    else:
        if p.jit:
            if p.RI:
                J_MO, K_MO, H_core = JKH_MO_RI_jit(C, H, b_mnl, p.nbf, p.nbf5, p.nbfaux)
            else:
                J_MO, K_MO, H_core = JKH_MO_Full_jit(C, H, I, p.nbf, p.nbf5)
        else:
            if p.RI:
                J_MO, K_MO, H_core = JKH_MO_RI(C, H, b_mnl, p)
            else:
                J_MO, K_MO, H_core = JKH_MO_Full(C, H, I, p)

    return J_MO, K_MO, H_core


#########################################


def JKH_MO_Full(C, H, I, p):

    # denmatj
    D = np.einsum("mi,ni->imn", C[:, 0 : p.nbf5], C[:, 0 : p.nbf5], optimize=True)
    # QJMATm
    J = np.tensordot(D, I, axes=([1, 2], [2, 3]))
    J_MO = np.tensordot(J, D, axes=((1, 2), (1, 2)))
    # QKMATm
    K = np.tensordot(D, I, axes=([1, 2], [1, 3]))
    K_MO = np.tensordot(K, D, axes=([1, 2], [1, 2]))
    # QHMATm
    H_core = np.tensordot(D, H, axes=([1, 2], [0, 1]))

    return J_MO, K_MO, H_core


def JKH_MO_RI(C, H, b_mnl, p):

    # denmatj
    D = np.einsum("mi,ni->imn", C[:, 0 : p.nbf5], C[:, 0 : p.nbf5], optimize=True)
    # b transform
    b_pnl = np.tensordot(C[:, 0 : p.nbf5], b_mnl, axes=([0], [0]))
    b_pql = np.einsum("nq,pnl->pql", C[:, 0 : p.nbf5], b_pnl, optimize=True)
    # QJMATm
    J_MO = np.einsum("ppl,qql->pq", b_pql, b_pql, optimize=True)
    # QKMATm
    K_MO = np.einsum("pql,pql->pq", b_pql, b_pql, optimize=True)
    # QHMATm
    H_core = np.tensordot(D, H, axes=([1, 2], [0, 1]))

    return J_MO, K_MO, H_core


def JKH_MO_Full_GPU(C, H, I, p):

    C = cp.array(C)
    H = cp.array(H)
    I = cp.array(I)
    # denmatj
    D = cp.einsum("mi,ni->imn", C[:, 0 : p.nbf5], C[:, 0 : p.nbf5], optimize=True)
    # QJMATm
    J = cp.tensordot(D, I, axes=([1, 2], [2, 3]))
    J_MO = cp.tensordot(J, D, axes=((1, 2), (1, 2)))
    # QKMATm
    K = cp.tensordot(D, I, axes=([1, 2], [1, 3]))
    K_MO = cp.tensordot(K, D, axes=([1, 2], [1, 2]))
    # QHMATm
    H_core = cp.tensordot(D, H, axes=([1, 2], [0, 1]))

    return J_MO.get(), K_MO.get(), H_core.get()


def JKH_MO_RI_GPU(C, H, b_mnl, p):

    C = cp.array(C)
    H = cp.array(H)
    b_mnl = cp.array(b_mnl)
    # denmatj
    D = cp.einsum("mi,ni->imn", C[:, 0 : p.nbf5], C[:, 0 : p.nbf5], optimize=True)
    # b transform
    b_pnl = cp.tensordot(C[:, 0 : p.nbf5], b_mnl, axes=([0], [0]))
    b_pql = cp.einsum("nq,pnl->pql", C[:, 0 : p.nbf5], b_pnl, optimize=True)
    # QJMATm
    J_MO = cp.einsum("ppl,qql->pq", b_pql, b_pql, optimize=True)
    # QKMATm
    K_MO = cp.einsum("pql,pql->pq", b_pql, b_pql, optimize=True)
    # QHMATm
    H_core = cp.tensordot(D, H, axes=([1, 2], [0, 1]))

    return J_MO.get(), K_MO.get(), H_core.get()


@njit(parallel=True, cache=True)
def JKH_MO_Full_jit(C, H, I, nbf, nbf5):

    # denmatj
    D = np.zeros((nbf5, nbf, nbf))
    for mu in prange(nbf):
        for nu in prange(mu + 1):
            for i in prange(nbf5):
                D[i][mu][nu] = C[mu][i] * C[nu][i]
                D[i][nu][mu] = D[i][mu][nu]
    # QJMATm
    J = np.zeros((nbf5, nbf, nbf))
    for i in prange(nbf5):
        for m in prange(nbf):
            for n in prange(m + 1):
                for s in range(nbf):
                    for l in range(nbf):
                        J[i][m][n] += D[i][s][l] * I[m][n][s][l]
                J[i][n][m] = J[i][m][n]
    J_MO = np.zeros((nbf5, nbf5))
    for i in prange(nbf5):
        for j in prange(i + 1):
            for m in range(nbf):
                for n in range(nbf):
                    J_MO[i][j] += D[j][m][n] * J[i][m][n]
            J_MO[j][i] = J_MO[i][j]

    # QKMATm
    K = np.zeros((nbf5, nbf, nbf))
    for i in prange(nbf5):
        for m in prange(nbf):
            for s in prange(m + 1):
                for n in range(nbf):
                    for l in range(nbf):
                        K[i][m][s] += D[i][n][l] * I[m][n][s][l]
                K[i][s][m] = K[i][m][s]
    K_MO = np.zeros((nbf5, nbf5))
    for i in prange(nbf5):
        for j in prange(i + 1):
            for m in range(nbf):
                for s in range(nbf):
                    K_MO[i][j] += D[j][m][s] * K[i][m][s]
            K_MO[j][i] = K_MO[i][j]

    # QHMATm
    H_core = np.zeros((nbf5))
    for i in prange(nbf5):
        for m in range(nbf):
            for n in range(m):
                H_core[i] += 2 * D[i][m][n] * H[m][n]
            H_core[i] += D[i][m][m] * H[m][m]

    return J_MO, K_MO, H_core


@njit(parallel=True, cache=True)
def JKH_MO_RI_jit(C, H, b_mnl, nbf, nbf5, nbfaux):

    b_pql = np.zeros((nbf5, nbf5, nbfaux))
    for p in prange(nbf5):
        for n in range(nbf):
            for l in range(nbfaux):
                b_pnl = 0
                for m in range(nbf):
                    b_pnl += C[m][p] * b_mnl[m][n][l]
                for q in range(p + 1):
                    b_pql[p][q][l] += C[n][q] * b_pnl

    H_core = np.zeros((nbf5))
    J_MO = np.zeros((nbf5, nbf5))
    K_MO = np.zeros((nbf5, nbf5))
    for p in prange(nbf5):
        for m in range(nbf):
            for n in range(nbf):
                H_core[p] += C[m][p] * H[m][n] * C[n][p]
        for q in range(p + 1):
            for l in range(nbfaux):
                J_MO[p][q] += b_pql[p][p][l] * b_pql[q][q][l]
                K_MO[p][q] += b_pql[p][q][l] * b_pql[p][q][l]
            J_MO[q][p] = J_MO[p][q]
            K_MO[q][p] = K_MO[p][q]

    return J_MO, K_MO, H_core


######################################### J_mn^(j) K_mn^(j) #########################################


def computeD_HF(C, p):

    if p.gpu:
        D = cp.einsum("mj,nj->mn", C[:, : p.nbeta], C[:, : p.nbeta], optimize=True)
        return D.get()
    else:
        D = np.einsum("mj,nj->mn", C[:, : p.nbeta], C[:, : p.nbeta], optimize=True)
        return D


def computeDalpha_HF(C, p):

    if p.gpu:
        D = cp.einsum("mj,nj->mn", C[:, p.nbeta : p.nalpha], C[:, p.nbeta : p.nalpha], optimize=True)
        return D.get()
    else:
        D = np.einsum("mj,nj->mn", C[:, p.nbeta : p.nalpha], C[:, p.nbeta : p.nalpha], optimize=True)
        return D


def computeJK_HF(D, I, b_mnl, p):

    if p.gpu:
        #        if(p.RI):
        #            J,K = JKj_RI_GPU(C,b_mnl,p)
        #        else:
        J, K = JK_HF_Full_GPU(D, I, p)
    else:
        #        if(p.RI):
        #            J,K = JKj_RI_jit(C,b_mnl,p.nbf,p.nbf5,p.nbfaux)
        #        else:
        J, K = JK_HF_Full_jit(D, I, p.nbeta, p.nbf, p.nbf5)

    return J, K


def JK_HF_Full_jit(D, I, nbeta, nbf, nbf5):

    J = np.einsum("ls,mnsl->mn", D, I, optimize=True)
    K = np.einsum("nl,mnsl->ms", D, I, optimize=True)

    return J, K


def JK_HF_Full_GPU(D, I, p):

    # denmatj
    J = cp.einsum("ls,mnsl->mn", D, I, optimize=True)
    K = cp.einsum("nl,mnsl->ms", D, I, optimize=True)

    return J.get(), K.get()


def compute_iajb(C, I, b_mnl, p):

    if p.gpu:
        iajb = iajb_Full_GPU(C, I, p)
    else:
        iajb = iajb_Full_jit(C, I, p.no1, p.nalpha, p.nbf, p.nbf5)

    return iajb


def iajb_Full_jit(C, I, no1, nalpha, nbf, nbf5):

    iajb = np.einsum(
        "mi,na,mnsl,sj,lb->iajb",
        C[:, no1:nalpha],
        C[:, nalpha:nbf],
        I,
        C[:, no1:nalpha],
        C[:, nalpha:nbf],
        optimize=True,
    )

    return iajb


def iajb_Full_GPU(C, I, p):

    iajb = cp.einsum(
        "mi,na,mnsl,sj,lb->iajb",
        C[:, p.no1 : p.nalpha],
        C[:, p.nalpha : p.nbf],
        I,
        C[:, p.no1 : p.nalpha],
        C[:, p.nalpha : p.nbf],
        optimize=True,
    )

    return iajb.get()


def compute_pqrt(C, I, b_mnl, p):

    if p.gpu:
        pqrt = pqrt_Full_GPU(C, I, p)
    else:
        pqrt = pqrt_Full_jit(C, I, p.no1, p.nalpha, p.nbf, p.nbf5)

    return pqrt


def pqrt_Full_jit(C, I, no1, nalpha, nbf, nbf5):

    pqrt = np.einsum("mp,nq,mnsl,sr,lt->pqrt", C, C, I, C, C, optimize=True)

    return pqrt


def pqrt_Full_GPU(C, I, p):

    pqrt = cp.einsum("mp,nq,mnsl,sr,lt->pqrt", C, C, I, C, C, optimize=True)

    return pqrt.get()


def JKH_MO_tmp(C, H, I, b_mnl, p):

    if p.gpu:
        if p.RI:
            H_MO, b_MO = Integrals_MO_RI_GPU(C, H, b_mnl, p)
            pass
        else:
            H_MO, I_MO = Integrals_MO_Full_GPU(C, H, I, p)
    else:
        if p.RI:
            H_MO, b_MO = Integrals_MO_RI_CPU(C, H, b_mnl, p)
        else:
            H_MO, I_MO = Integrals_MO_Full_CPU(C, H, I, p)

    if p.RI:
        return H_MO, b_MO
    else:
        return H_MO, I_MO


def Integrals_MO_Full_CPU(C, H, I, p):

    H_mat = np.einsum("mi,mn,nj->ij", C, H, C[:, : p.nbf5], optimize=True)
    I_MO = np.einsum("mp,nq,mnsl,sr,lt->pqrt", C, C[:, : p.nbf5], I, C[:, : p.nbf5], C[:, : p.nbf5], optimize=True)

    return H_mat, I_MO


def Integrals_MO_Full_GPU(C, H, I, p):

    C = cp.array(C)
    H = cp.array(H)
    I = cp.array(I)
    H_mat = cp.einsum("mi,mn,nj->ij", C, H, C[:, : p.nbf5], optimize=True)
    I_MO = cp.einsum("mp,nq,mnsl,sr,lt->pqrt", C, C[:, : p.nbf5], I, C[:, : p.nbf5], C[:, : p.nbf5], optimize=True)

    return H_mat, I_MO


def Integrals_MO_RI_CPU(C, H, b_mnl, p):

    H_mat = np.einsum("mi,mn,nj->ij", C, H, C[:, : p.nbf5], optimize=True)
    b_MO = np.einsum("mp,nq,mnl->pql", C, C[:, : p.nbf5], b_mnl, optimize=True)

    return H_mat, b_MO


def Integrals_MO_RI_GPU(C, H, b_mnl, p):

    C = cp.array(C)
    H = cp.array(H)
    b_mnl = cp.array(b_mnl)
    H_mat = cp.einsum("mi,mn,nj->ij", C, H, C[:, : p.nbf5], optimize=True)
    b_MO = cp.einsum("mp,nq,mnl->pql", C, C[:, : p.nbf5], b_mnl, optimize=True)

    return H_mat, b_MO
