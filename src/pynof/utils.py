import numpy as np
import pynof
from numba import prange, njit, jit
from time import time
import scipy as sp
from scipy.linalg import eigh, expm, solve
from scipy.optimize import root

try:
    import cupy as cp
except:
    pass


def computeF_RC_driver(J, K, n, H, cj12, ck12, p):

    if p.gpu:
        F = computeF_RC_GPU(J, K, n, H, cj12, ck12, p)
    else:
        F = computeF_RC_CPU(J, K, n, H, cj12, ck12, p)

    return F


def computeF_RC_CPU(J, K, n, H, cj12, ck12, p):

    # Matriz de Fock Generalizada
    F = np.zeros((p.nbf5, p.nbf, p.nbf))
    n_diagonal = pynof.diagonal_coulomb_weights(n, p)

    # nH
    F += np.einsum("i,mn->imn", n, H, optimize=True)  # i = [1,nbf5]

    # nJ
    F[: p.nbeta, :, :] += np.einsum(
        "i,imn->imn",
        n_diagonal[: p.nbeta],
        J[: p.nbeta, :, :],
        optimize=True,
    )  # i = [1,nbeta]
    F[p.nalpha : p.nbf5, :, :] += np.einsum(
        "i,imn->imn",
        n_diagonal[p.nalpha : p.nbf5],
        J[p.nalpha : p.nbf5, :, :],
        optimize=True,
    )  # i = [nalpha,nbf5]

    # C^J J
    cj12 = cj12.copy()
    np.fill_diagonal(cj12, 0)  # Remove diag.
    F += np.einsum("ij,jmn->imn", cj12, J, optimize=True)  # i = [1,nbf5]

    # -C^K K
    ck12 = ck12.copy()
    np.fill_diagonal(ck12, 0)  # Remove diag.
    F -= np.einsum("ij,jmn->imn", ck12, K, optimize=True)  # i = [1,nbf5]

    return F


def computeF_RC_GPU(J, K, n, H, cj12, ck12, p):

    # Matriz de Fock Generalizada
    F = cp.zeros((p.nbf5, p.nbf, p.nbf))
    n_diagonal = cp.array(pynof.diagonal_coulomb_weights(n, p))
    J = cp.array(J)
    K = cp.array(K)
    n = cp.array(n)
    H = cp.array(H)
    cj12 = cp.array(cj12)
    ck12 = cp.array(ck12)

    # nH
    F += cp.einsum("i,mn->imn", n, H, optimize=True)  # i = [1,nbf5]

    # nJ
    F[: p.nbeta, :, :] += cp.einsum(
        "i,imn->imn", n_diagonal[: p.nbeta], J[: p.nbeta, :, :], optimize=True
    )
    F[p.nalpha : p.nbf5, :, :] += cp.einsum(
        "i,imn->imn",
        n_diagonal[p.nalpha : p.nbf5],
        J[p.nalpha : p.nbf5, :, :],
        optimize=True,
    )

    # C^J J
    cj12 = cj12.copy()
    cp.fill_diagonal(cj12, 0)  # Remove diag.
    F += cp.einsum("ij,jmn->imn", cj12, J, optimize=True)

    # -C^K K
    ck12 = ck12.copy()
    cp.fill_diagonal(ck12, 0)  # Remove diag.
    F -= cp.einsum("ij,jmn->imn", ck12, K, optimize=True)

    return F.get()


def computeLagrange(F, C, p):

    G = np.einsum("imn,ni->mi", F, C[:, 0 : p.nbf5], optimize=True)

    # Compute Lagrange multipliers
    elag = np.zeros((p.nbf, p.nbf))
    elag[:, : p.nbf5] = np.einsum("mi,mj->ij", C, G, optimize=True)

    return elag


def computeLagrange2(n, cj12, ck12, C, H, I, b_mnl, p):

    if p.RI:
        Hmat, b_MO = pynof.JKH_MO_tmp(C, H, I, b_mnl, p)
    else:
        Hmat, I_MO = pynof.JKH_MO_tmp(C, H, I, b_mnl, p)

    cj12 = cj12.copy()
    ck12 = ck12.copy()
    np.fill_diagonal(cj12, 0)  # Remove diag.
    np.fill_diagonal(ck12, 0)  # Remove diag.
    n_diagonal = pynof.diagonal_coulomb_weights(n, p)

    if p.gpu:
        elag = cp.zeros((p.nbf, p.nbf))
        n = cp.array(n)
        n_diagonal = cp.array(n_diagonal)
        cj12 = cp.array(cj12)
        ck12 = cp.array(ck12)
        if p.RI:
            # 2ndH/dy_ab
            elag[:, : p.nbf5] += cp.einsum("b,ab->ab", n, Hmat[:, : p.nbf5], optimize=True)

            # dJ_pp/dy_ab
            elag[:, : p.nbeta] += cp.einsum(
                "b,abk,bbk->ab",
                n_diagonal[: p.nbeta],
                b_MO[:, : p.nbeta, :],
                b_MO[: p.nbeta, : p.nbeta, :],
                optimize=True,
            )
            elag[:, p.nalpha : p.nbf5] += cp.einsum(
                "b,abk,bbk->ab",
                n_diagonal[p.nalpha : p.nbf5],
                b_MO[:, p.nalpha : p.nbf5, :],
                b_MO[p.nalpha : p.nbf5, p.nalpha : p.nbf5, :],
                optimize=True,
            )

            # C^J_pq dJ_pq/dy_ab
            tmp = cp.einsum("bq,qqk->bk", cj12, b_MO[: p.nbf5, : p.nbf5, :], optimize=True)
            elag[:, : p.nbf5] += cp.einsum("abk,bk->ab", b_MO[:, : p.nbf5, :], tmp, optimize=True)

            # -C^K_pq dK_pq/dy_ab
            elag[:, : p.nbf5] += -cp.einsum(
                "bq,aqk,bqk->ab", ck12, b_MO[:, : p.nbf5, :], b_MO[: p.nbf5, : p.nbf5, :], optimize=True
            )
        else:
            # 2ndH/dy_ab
            elag[:, : p.nbf5] += cp.einsum("b,ab->ab", n, Hmat[:, : p.nbf5], optimize=True)

            # dJ_pp/dy_ab
            elag[:, : p.nbeta] += cp.einsum(
                "b,abbb->ab",
                n_diagonal[: p.nbeta],
                I_MO[:, : p.nbeta, : p.nbeta, : p.nbeta],
                optimize=True,
            )
            elag[:, p.nalpha : p.nbf5] += cp.einsum(
                "b,abbb->ab",
                n_diagonal[p.nalpha : p.nbf5],
                I_MO[:, p.nalpha : p.nbf5, p.nalpha : p.nbf5, p.nalpha : p.nbf5],
                optimize=True,
            )

            # C^J_pq dJ_pq/dy_ab
            elag[:, : p.nbf5] += cp.einsum(
                "bq,abqq->ab", cj12, I_MO[:, : p.nbf5, : p.nbf5, : p.nbf5], optimize=True
            )

            # -C^K_pq dK_pq/dy_ab
            elag[:, : p.nbf5] += -cp.einsum(
                "bq,aqbq->ab", ck12, I_MO[:, : p.nbf5, : p.nbf5, : p.nbf5], optimize=True
            )
        return elag.get(), Hmat.get()
    else:
        elag = np.zeros((p.nbf, p.nbf))
        grad = np.zeros((p.nbf, p.nbf))
        if p.RI:
            # 2ndH/dy_ab
            elag[:, : p.nbf5] += np.einsum("b,ab->ab", n, Hmat[:, : p.nbf5], optimize=True)

            # dJ_pp/dy_ab
            elag[:, : p.nbeta] += np.einsum(
                "b,abk,bbk->ab",
                n_diagonal[: p.nbeta],
                b_MO[:, : p.nbeta, :],
                b_MO[: p.nbeta, : p.nbeta, :],
                optimize=True,
            )
            elag[:, p.nalpha : p.nbf5] += np.einsum(
                "b,abk,bbk->ab",
                n_diagonal[p.nalpha : p.nbf5],
                b_MO[:, p.nalpha : p.nbf5, :],
                b_MO[p.nalpha : p.nbf5, p.nalpha : p.nbf5, :],
                optimize=True,
            )

            # C^J_pq dJ_pq/dy_ab
            tmp = np.einsum("bq,qqk->bk", cj12, b_MO[: p.nbf5, : p.nbf5, :], optimize=True)
            elag[:, : p.nbf5] += np.einsum("abk,bk->ab", b_MO[:, : p.nbf5, :], tmp, optimize=True)

            # -C^K_pq dK_pq/dy_ab
            elag[:, : p.nbf5] += -np.einsum(
                "bq,aqk,bqk->ab", ck12, b_MO[:, : p.nbf5, :], b_MO[: p.nbf5, : p.nbf5, :], optimize=True
            )
        else:
            # 2ndH/dy_ab
            elag[:, : p.nbf5] += np.einsum("b,ab->ab", n, Hmat[:, : p.nbf5], optimize=True)

            # dJ_pp/dy_ab
            elag[:, : p.nbeta] += np.einsum(
                "b,abbb->ab",
                n_diagonal[: p.nbeta],
                I_MO[:, : p.nbeta, : p.nbeta, : p.nbeta],
                optimize=True,
            )
            elag[:, p.nalpha : p.nbf5] += np.einsum(
                "b,abbb->ab",
                n_diagonal[p.nalpha : p.nbf5],
                I_MO[:, p.nalpha : p.nbf5, p.nalpha : p.nbf5, p.nalpha : p.nbf5],
                optimize=True,
            )

            # C^J_pq dJ_pq/dy_ab
            elag[:, : p.nbf5] += np.einsum(
                "bq,abqq->ab", cj12, I_MO[:, : p.nbf5, : p.nbf5, : p.nbf5], optimize=True
            )

            # -C^K_pq dK_pq/dy_ab
            elag[:, : p.nbf5] += -np.einsum(
                "bq,aqbq->ab", ck12, I_MO[:, : p.nbf5, : p.nbf5, : p.nbf5], optimize=True
            )

    return elag, Hmat

def computeE_elec(H, C, n, elag, p):
    # EELECTRr
    E = 0

    E = E + np.einsum("ii", elag[: p.nbf5, : p.nbf5], optimize=True)
    E = E + np.einsum("i,mi,mn,ni", n[: p.nbeta], C[:, : p.nbeta], H, C[:, : p.nbeta], optimize=True)
    E = E + np.einsum(
        "i,mi,mn,ni", n[p.nbeta : p.nalpha], C[:, p.nbeta : p.nalpha], H, C[:, p.nbeta : p.nalpha], optimize=True
    )
    E = E + np.einsum(
        "i,mi,mn,ni", n[p.nalpha : p.nbf5], C[:, p.nalpha : p.nbf5], H, C[:, p.nalpha : p.nbf5], optimize=True
    )

    return E

def computeLagrangeConvergency(elag):
    # Convergency

    sumdiff = np.sum(np.abs(elag - elag.T))
    maxdiff = np.max(np.abs(elag - elag.T))

    return sumdiff, maxdiff


def ENERGY1r(C, n, H, I, b_mnl, cj12, ck12, p):

    if p.no1 == 0:
        elag, Hmat = pynof.computeLagrange2(n, cj12, ck12, C, H, I, b_mnl, p)
        E = np.einsum("ii", elag[: p.nbf5, : p.nbf5], optimize=True)
        E = E + np.einsum("i,ii", n[: p.nbf5], Hmat[: p.nbf5, : p.nbf5], optimize=True)
    else:
        J, K = pynof.computeJKj(C, I, b_mnl, p)
        F = computeF_RC_driver(J, K, n, H, cj12, ck12, p)
        elag = computeLagrange(F, C, p)
        E = computeE_elec(H, C, n, elag, p)

    sumdiff, maxdiff = computeLagrangeConvergency(elag)

    return E, elag, sumdiff, maxdiff

def fmiug_scaling(fmiug0, elag, i_ext, nzeros, nbf, scaling=True):

    # scaling
    fmiug0 = pynof.validate_fmiug0(fmiug0, nbf)
    if fmiug0 is None:
        fmiug = (elag + elag.T) / 2

    else:
        fmiug = elag - elag.T
        fmiug = np.tril(fmiug, -1) + np.tril(fmiug, -1).T
        if scaling:
            for k in range(nzeros + 9 + 1):
                fmiug[(abs(fmiug) > 10 ** (9 - k)) & (abs(fmiug) < 10 ** (10 - k))] *= 0.1
        np.fill_diagonal(fmiug, fmiug0)

    return fmiug


def diagonalize_fmiug(fmiug):

    return np.linalg.eigh(fmiug)


@njit(boundscheck=True)
def fmiug_diis(fk, fmiug, idiis, bdiis, cdiis, maxdiff, ndiis, perdiis):

    nbf = fmiug.shape[0]
    fk[idiis, 0:nbf, 0:nbf] = fmiug[0:nbf, 0:nbf]
    for m in range(idiis + 1):
        bdiis[m][idiis] = 0
        for i in range(nbf):
            for j in range(i):
                bdiis[m][idiis] = bdiis[m][idiis] + fk[m][i][j] * fk[idiis][j][i]
        bdiis[idiis][m] = bdiis[m][idiis]
        bdiis[m][idiis + 1] = -1.0
        bdiis[idiis + 1][m] = -1.0
    bdiis[idiis + 1][idiis + 1] = 0.0

    if idiis >= ndiis:
        cdiis = np.zeros((idiis + 2))
        cdiis[0 : idiis + 1] = 0.0
        cdiis[idiis + 1] = -1.0
        x = np.linalg.solve(bdiis[0 : idiis + 2, 0 : idiis + 2], cdiis[0 : idiis + 2])

        for i in range(nbf):
            for j in range(i):
                fmiug[i][j] = 0.0
                for k in range(idiis + 1):
                    fmiug[i][j] = fmiug[i][j] + x[k] * fk[k][i][j]
                fmiug[j][i] = fmiug[i][j]
    #        print("idiis", idiis)
    if idiis >= ndiis and perdiis:
        idiis = 0
    else:
        idiis = idiis + 1

    return fk, fmiug, idiis, bdiis


def check_ortho(C, S, p, printmode=True):

    expected_shape = (p.nbf, p.nbf)
    if C.shape != expected_shape or S.shape != expected_shape:
        raise ValueError(f"C and S must both have shape {expected_shape}")

    # Revisa ortonormalidad
    CTSC = np.matmul(np.matmul(np.transpose(C), S), C)
    ortho_deviation = np.abs(CTSC - np.identity(p.nbf))
    max_deviation = (
        float(ortho_deviation.max())
        if np.all(np.isfinite(ortho_deviation))
        else np.inf
    )
    if max_deviation > 10**-6:
        if printmode:
            print(
                "Orthonormality violations {:d}, Maximum Violation {:f}".format(
                    (ortho_deviation > 10**-6).sum(), max_deviation
                )
            )
            print("Trying to orthonormalize")
        C = orthonormalize(C, S)
        CTSC = np.matmul(np.matmul(np.transpose(C), S), C)
        ortho_deviation = np.abs(CTSC - np.identity(p.nbf))
        if not np.all(np.isfinite(ortho_deviation)) or ortho_deviation.max() > 10**-6:
            raise ValueError("Orthonormalization did not produce orthonormal orbitals")
    elif printmode:
        print("No violations of the orthonormality")
    for j in range(p.nbf):
        # Obtiene el índice del coeficiente con mayor valor absoluto del MO
        idxmaxabsval = 0
        for i in range(p.nbf):
            if abs(C[i][j]) > abs(C[idxmaxabsval][j]):
                idxmaxabsval = i
        # Ajusta el signo del MO
        sign = np.sign(C[idxmaxabsval][j])
        C[0 : p.nbf, j] = sign * C[0 : p.nbf, j]

    return C


def orthonormalize(C, S):
    C = np.asarray(C)
    S = np.asarray(S)
    if (
        C.ndim != 2
        or S.ndim != 2
        or C.shape != S.shape
        or C.shape[0] != C.shape[1]
        or C.shape[0] == 0
    ):
        raise ValueError("C and S must be nonempty square matrices with the same shape")
    if not np.all(np.isfinite(C)) or not np.all(np.isfinite(S)):
        raise ValueError("C and S must contain only finite values")

    nbf = C.shape[0]
    eigval, eigvec = eigh(S)
    lambda_max = float(eigval[-1])
    if not np.isfinite(lambda_max) or lambda_max <= 0.0:
        raise ValueError("Overlap matrix must be positive definite")
    cutoff = nbf * np.finfo(float).eps * lambda_max
    if eigval[0] < -cutoff:
        raise ValueError(
            f"Overlap matrix is not positive semidefinite: lambda_min={eigval[0]:.3e}"
        )
    rank = int(np.count_nonzero(eigval > cutoff))
    if rank != nbf:
        raise ValueError(
            f"Overlap matrix has numerical rank {rank}; {nbf} independent orbitals "
            f"are required (lambda_min={eigval[0]:.3e}, "
            f"lambda_max={lambda_max:.3e}, cutoff={cutoff:.3e})"
        )

    S_12 = np.einsum("ij,j->ij", eigvec, eigval ** (-1 / 2), optimize=True)
    max_deviation = np.inf
    for _ in range(2):
        Cnew = np.einsum("ik,kj->ij", S, C, optimize=True)
        Cnew2 = np.einsum("ki,kj->ij", S_12, Cnew)
        if not np.all(np.isfinite(Cnew2)):
            raise ValueError("Coefficient transformation produced nonfinite values")
        column_scales = np.max(np.abs(Cnew2), axis=0)
        if np.any(column_scales == 0.0):
            raise ValueError("Coefficient matrix is numerically rank deficient")
        # Positive column scaling preserves MGS directions and avoids norm underflow/overflow.
        Cnew2 = Cnew2 / column_scales
        column_norms = np.linalg.norm(Cnew2, axis=0)

        for i in range(nbf):
            norm = np.linalg.norm(Cnew2[:, i])
            tolerance = nbf * np.finfo(float).eps * column_norms[i]
            if not np.isfinite(norm) or norm <= tolerance:
                raise ValueError(
                    f"Coefficient matrix is numerically rank deficient at orbital {i}"
                )
            Cnew2[:, i] = Cnew2[:, i] / norm
            for j in range(i + 1, nbf):
                val = -np.einsum("k,k->", Cnew2[:, i], Cnew2[:, j], optimize=True)
                Cnew2[:, j] = Cnew2[:, j] + val * Cnew2[:, i]

        C = np.einsum("ik,kj->ij", S_12, Cnew2, optimize=True)
        ortho_deviation = np.abs(C.T @ S @ C - np.identity(nbf))
        if np.all(np.isfinite(ortho_deviation)):
            max_deviation = float(ortho_deviation.max())
            if max_deviation <= 10**-6:
                return C

    raise ValueError(
        "Orthonormalization failed after two attempts; "
        f"maximum deviation is {max_deviation:.3e}"
    )


def rotate_orbital(y, C, p):

    ynew = np.zeros((p.nbf, p.nbf))

    n = 0
    for i in range(p.nbf5):
        for j in range(i + 1, p.nbf):
            ynew[i, j] = y[n]
            ynew[j, i] = -y[n]
            n += 1

    U = expm(ynew)

    Cnew = np.einsum("mr,rp->mp", C, U, optimize=True)

    return Cnew


def perturb_solution(C, gamma, grad_orb, grad_occ, p):
    grad_orb = pynof.perturb_gradient(grad_orb, p.tol_gorb)
    y = -grad_orb
    C = pynof.rotate_orbital(y, C, p)
    grad_occ = pynof.perturb_gradient(grad_occ, p.tol_gocc)
    gamma += -grad_occ

    return C, gamma


@njit
def perturb_gradient(grad, tol):
    dim = grad.shape[0]
    for i in range(dim):
        if np.abs(grad[i]) < tol:
            grad[i] = np.sign(grad[i]) * tol

    return grad


@njit(cache=True)
def n_to_gammas_trigonometric(n, no1, ndoc, ndns, ncwo):
    """Transform n to gammas in the trigonometric encoding"""

    if ndoc > 0 and ncwo < 1:
        raise ValueError("ncwo must be >= 1 when ndoc > 0")
    nv = ncwo * ndoc
    gamma = np.zeros(nv)
    for i in range(ndoc):
        idx = no1 + i
        gamma[i] = np.arccos(np.sqrt(2.0 * n[idx] - 1.0))
        prefactor = max(1 - n[idx], 1e-14)
        for j in range(ncwo - 1):
            jg = ndoc + (ndoc - i - 1) +  j * ndoc
            ig = no1 + ndns + (ndoc - i - 1) + j * ndoc
            gamma[jg] = np.arcsin(np.sqrt(n[ig] / prefactor))
            prefactor = prefactor * (np.cos(gamma[jg])) ** 2
    return gamma

@njit(cache=True)
def n_to_gammas_softmax(n, no1, ndoc, ndns, ncwo):
    """Transform n to gammas in the softmax encoding"""

    if ndoc > 0 and ncwo < 1:
        raise ValueError("ncwo must be >= 1 when ndoc > 0")
    nv = ncwo * ndoc
    gamma = np.zeros(nv)
    for i in range(ndoc):
        ll = no1 + ndns + (ndoc - i - 1)
        ul = ll + ndoc * ncwo

        llg = ll - ndns - no1
        ulg = ul - ndns - no1

        n_pi = n[ll:ul:ndoc]
        gamma_pi = gamma[llg:ulg:ndoc]

        for j in range(ncwo):
            gamma_pi[j] = np.log(max(n_pi[j], 1e-16)) - np.log(n[no1 + i])

    return gamma

def ebi_variable_indices(no1, ndoc, ndns, nbf5):
    """Indices optimized by EBI; frozen and singly occupied orbitals are fixed."""
    if no1 < 0 or ndoc < 0 or ndns < ndoc or no1 + ndns > nbf5:
        raise ValueError("Invalid EBI occupation subspaces")
    strong = np.arange(no1, no1 + ndoc)
    virtual = np.arange(no1 + ndns, nbf5)
    return np.concatenate((strong, virtual))


def n_to_gammas_ebi(n, no1=0, ndoc=None, ndns=None, enforce_strong_virtual=False):
    """Transform active occupations, keeping restart variables finite at endpoints."""
    n = np.asarray(n, dtype=float)
    if (
        n.ndim != 1
        or not np.all(np.isfinite(n))
        or np.any(n < 0.0)
        or np.any(n > 1.0)
    ):
        raise ValueError("EBI occupations must be a finite one-dimensional array in [0, 1]")
    if ndoc is not None:
        if ndns is None:
            raise ValueError("ndns is required when selecting EBI variable occupations")
        indices = ebi_variable_indices(no1, ndoc, ndns, n.size)
        n = n[indices]
    if enforce_strong_virtual:
        if ndoc is None:
            raise ValueError("ndoc is required to invert bounded EBI occupations")
        if np.any(n[:ndoc] < 0.5) or np.any(n[ndoc:] > 0.5):
            raise ValueError(
                "Bounded EBI requires strong occupations >= 0.5 and virtual occupations <= 0.5"
            )
        n = n.copy()
        n[:ndoc] = 2.0 * n[:ndoc] - 1.0
        n[ndoc:] *= 2.0
    eps = np.finfo(float).eps
    return sp.special.erfinv(2 * np.clip(n, eps, 1.0 - eps) - 1)


@njit(cache=True)
def compute_gammas_trigonometric(ndoc, ncwo):
    """Compute guess for occupation numbers according to
    the trigonometric encoding"""

    if ndoc > 0 and ncwo < 1:
        raise ValueError("ncwo must be >= 1 when ndoc > 0")
    nv = ncwo * ndoc

    gamma = np.zeros((nv))
    for i in range(ndoc):
        gamma[i] = np.arccos(np.sqrt(2.0 * 0.999 - 1.0))
        for j in range(ncwo - 1):
            ig = ndoc + (ndoc - i - 1) + j * ndoc
            gamma[ig] = np.arcsin(np.sqrt(1.0 / (ncwo - j)))

    return gamma

@njit(cache=True)
def compute_gammas_softmax(ndoc, ncwo):
    """Compute a guess for gammas in the softmax parameterization
    of the occupation numbers"""

    # TODO: Add equations

    if ndoc > 0 and ncwo < 1:
        raise ValueError("ncwo must be >= 1 when ndoc > 0")
    nv = ncwo * ndoc

    gamma = np.zeros((nv))
    for i in range(ndoc):
        for j in range(ncwo):
            ig = (ndoc - i - 1) + j * ndoc
            gamma[ig] = np.log(max(0.001 / ncwo, 1e-16)) - np.log(0.999)
    
    return gamma

def compute_gammas_ebi(ndoc, nbf, no1=0, nsoc=0):
    """Return a finite guess; interior targets satisfy the sum rule directly."""
    nv = nbf - no1 - nsoc
    if no1 < 0 or nsoc < 0 or ndoc < 0 or nv <= 0 or ndoc > nv:
        raise ValueError("Invalid EBI occupation subspaces")
    if ndoc == 0 or ndoc == nv:
        return np.zeros(nv)

    gamma = np.empty(nv)
    gamma[:ndoc] = sp.special.erfinv(2 * 0.999 - 1)
    weak_occupation = ndoc * (1.0 - 0.999) / (nv - ndoc)
    gamma[ndoc:] = sp.special.erfinv(2 * weak_occupation - 1)
    return gamma
