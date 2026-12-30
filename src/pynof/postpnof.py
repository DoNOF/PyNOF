import numpy as np
import scipy as sp
from scipy.optimize import minimize
from scipy.optimize import root
from time import time
import pynof
from numba import prange, njit, jit
from scipy.linalg import fractional_matrix_power
from scipy.linalg import eigh
from scipy.linalg import eig
from scipy.linalg import cholesky
from scipy.integrate import quad
from scipy.special import roots_legendre


@njit(inline="always", cache=True)
def _tijab_index(i, j, ia, ib, ndns, nvir):
    """Índice plano de T[i, j, ia, ib], con los virtuales al final."""
    ndns2 = ndns * ndns
    return i + j * ndns + ia * ndns2 + ib * ndns2 * nvir


@njit(cache=True)
def _pair_labels(ndoc, nvir, ncwo):
    """Etiqueta cada virtual débil con su par fuerte; -1 indica NO0."""
    labels = np.zeros(nvir) - 1
    for i in range(ndoc):
        lower = ndoc - i - 1
        upper = lower + ncwo * ndoc
        labels[lower:upper:ndoc] = i + 1
    return labels


@njit(cache=True)
def _subspace_labels(no1, ndoc, nsoc, ndns, ncwo, nbf5, nbf):
    """Etiquetas de subespacio con el ordenamiento inverso y zancada actuales de PyNOF."""
    labels = np.zeros(nbf)
    for i in range(no1):
        labels[i] = i
    for i in range(ndoc):
        labels[no1 + i] = no1 + i
        lower = no1 + ndns + (ndoc - i - 1)
        upper = lower + ncwo * ndoc
        labels[lower:upper:ndoc] = no1 + i
    for i in range(nsoc):
        labels[no1 + ndoc + i] = no1 + ndoc + i
    labels[nbf5:] = -1
    return labels


@njit(inline="always", cache=True)
def _occupation_weight(i, j, nbeta):
    """Peso de espín restringido: DD=1, DS/SD=1/2 y SS=1/4; SS diagonal=0."""
    if i >= nbeta and j >= nbeta:
        return 0.25 if i != j else 0.0
    if i >= nbeta or j >= nbeta:
        return 0.5
    return 1.0


@njit(inline="always", cache=True)
def _tau(td, ts, i, j, a, b):
    """Amplitud antisimetrizada tau_ij^ab usada en los intermedios CCSD."""
    return td[i, j, a, b] + ts[i, a] * ts[j, b] - ts[i, b] * ts[j, a]


@njit(inline="always", cache=True)
def _taus(td, ts, i, j, a, b):
    """Amplitud taus_ij^ab con el factor 1/2 de los intermedios CCSD."""
    return td[i, j, a, b] + 0.5 * (ts[i, a] * ts[j, b] - ts[i, b] * ts[j, a])


def build_XmY_XpY(L, tempm, bigomega, nab):
    """Construye X-Y y X+Y a partir de la factorización de Cholesky de A+B."""
    XmY = np.dot(L, tempm)

    XpY = np.linalg.solve(np.transpose(L), tempm)

    XmY = np.einsum("mi,i->mi", XmY, 1 / np.sqrt(bigomega), optimize=True)
    XpY = np.einsum("mi,i->mi", XpY, np.sqrt(bigomega), optimize=True)

    return XmY, XpY


@njit(parallel=True, cache=True)
def get_AmB(eig, nalpha, nbf):
    nvir = nbf - nalpha
    AmB = np.zeros((nalpha, nvir, nalpha, nvir))
    for i in prange(nalpha):
        for aidx, a in enumerate(range(nalpha, nbf)):
            AmB[i, aidx, i, aidx] = eig[a] - eig[i]

    return AmB


def build_AmB_ApB(eig, pqrt_at, nalpha, nbf, nab):
    """Construye A-B y A+B en la base de transiciones ia."""
    nvir = nbf - nalpha

    ApB = 4 * pqrt_at[0:nalpha, nalpha:nbf, 0:nalpha, nalpha:nbf]
    AmB = get_AmB(eig, nalpha, nbf)

    ApB = ApB + AmB

    EcRPA = -0.25 * (np.einsum("iaia->", ApB, optimize=True) + np.einsum("iaia->", AmB, optimize=True))

    ApB = ApB.reshape(nab, nab)
    AmB = AmB.reshape(nab, nab)

    return EcRPA, AmB, ApB


@njit(cache=True)
def ccsd_initial_guess(eig, pqrt_at, nalpha, nbf):
    """Inicializa T1=0, T2 con denominadores de Fock y FockM diagonal de espín."""
    nocc2 = 2 * nalpha
    nbf2 = 2 * nbf
    nvir2 = nbf2 - nocc2
    ts = np.zeros((nocc2, nvir2))
    td = np.zeros((nocc2, nocc2, nvir2, nvir2))
    FockM = np.zeros((nbf2, nbf2))
    for p in range(nbf2):
        FockM[p, p] = eig[slbasis(p)]

    for i in range(nocc2):
        for j in range(nocc2):
            for aidx, a in enumerate(range(nocc2, nbf2)):
                for bidx, b in enumerate(range(nocc2, nbf2)):
                    denominator = FockM[i, i] + FockM[j, j] - FockM[a, a] - FockM[b, b]
                    if abs(denominator) < 1e-12:
                        raise ValueError("Zero denominator in the CCSD initial guess")
                    td[i, j, aidx, bidx] = spin_int(i, j, a, b, pqrt_at) / denominator

    return ts, td, FockM


def ccsd_eq(eig, pqrt, pqrt_at, nbeta, nalpha, nbf, maxiter=200, tol=1e-8, energy_tol=1e-10):
    """Itera T1/T2 hasta converger simultáneamente amplitudes y energía."""
    ts, td, FockM = ccsd_initial_guess(eig, pqrt_at, nalpha, nbf)
    nocc2 = 2 * nalpha
    nbf2 = 2 * nbf
    nvir2 = nbf2 - nocc2
    if ts.size == 0 or td.size == 0:
        return 0.0

    energy = ccsd_energy(ts, td, pqrt, nbeta, nalpha, nbf)
    deltaE = np.inf
    update_norm = np.inf
    print("")
    for iteration in range(1, maxiter + 1):
        intermediates = ccsd_update_interm(ts, td, FockM, pqrt_at, nocc2, nvir2, nbf2)
        tsnew, tdnew = ccsd_update_t1_t2(
            ts, td, *intermediates, FockM, pqrt_at, nocc2, nvir2, nbf2
        )
        # Standard CCSD amplitude-update criterion; energy convergence is checked independently.
        update_norm = float(np.hypot(np.linalg.norm(tsnew - ts), np.linalg.norm(tdnew - td)))
        ts, td = tsnew, tdnew
        new_energy = ccsd_energy(ts, td, pqrt, nbeta, nalpha, nbf)
        deltaE = new_energy - energy
        energy = new_energy

        if not np.isfinite(update_norm) or not np.isfinite(energy):
            raise RuntimeError("Non-finite CCSD amplitudes or energy")
        if iteration % 2 == 0:
            print(" ....CCSD corr. energy", energy, " iter", iteration, "deltaE", deltaE, "update_norm", update_norm)
        if update_norm < tol and abs(deltaE) < energy_tol:
            print(
                " ....CCSD procedure finished after",
                iteration,
                "iter. with deltaE",
                deltaE,
                "and update_norm",
                update_norm,
            )
            print("")
            return energy

    raise RuntimeError(
        "CCSD did not converge after {} iterations (update_norm {}, deltaE {})".format(maxiter, update_norm, deltaE)
    )


@njit(parallel=True, cache=True)
def ccsd_update_interm(ts, td, FockM, pqrt_at, nocc2, nvir2, nbf2):
    """Construye Fmi, Wmnij, Fae, Wabef, Fme y Wmbej para la actualización CCSD."""
    # Bloque ocupado-ocupado.
    Fmi = np.zeros((nocc2, nocc2))
    Wmnij = np.zeros((nocc2, nocc2, nocc2, nocc2))
    for m in prange(nocc2):
        for i in range(nocc2):
            if i != m:
                Fmi[m, i] = FockM[m, i]
            for n in range(nocc2):
                for j in range(nocc2):
                    Wmnij[m, n, i, j] = spin_int(m, n, i, j, pqrt_at)
                    for eidx, e in enumerate(range(nocc2, nbf2)):
                        if j == 0:
                            Fmi[m, i] += ts[n, eidx] * spin_int(m, n, i, e, pqrt_at)
                            if n == 0:
                                Fmi[m, i] += 0.5 * ts[i, eidx] * FockM[m, e]
                        Wmnij[m, n, i, j] += ts[j, eidx] * spin_int(m, n, i, e, pqrt_at) - ts[i, eidx] * spin_int(
                            m, n, j, e, pqrt_at
                        )
                        for fidx, f in enumerate(range(nocc2, nbf2)):
                            tau = _tau(td, ts, i, j, eidx, fidx)
                            Wmnij[m, n, i, j] += 0.25 * tau * spin_int(m, n, e, f, pqrt_at)
                            if j == 0:
                                taus = _taus(td, ts, i, n, eidx, fidx)
                                Fmi[m, i] += 0.5 * taus * spin_int(m, n, e, f, pqrt_at)

    # Bloque virtual-virtual.
    Fae = np.zeros((nvir2, nvir2))
    Wabef = np.zeros((nvir2, nvir2, nvir2, nvir2))
    for aidx in prange(nvir2):
        a = nocc2 + aidx
        for eidx, e in enumerate(range(nocc2, nbf2)):
            if a != e:
                Fae[aidx, eidx] = FockM[a, e]
            for bidx, b in enumerate(range(nocc2, nbf2)):
                for fidx, f in enumerate(range(nocc2, nbf2)):
                    Wabef[aidx, bidx, eidx, fidx] = spin_int(a, b, e, f, pqrt_at)
                    for m in range(nocc2):
                        if b == nocc2:
                            if f == nocc2:
                                Fae[aidx, eidx] += -0.5 * ts[m, aidx] * FockM[m, e]
                            Fae[aidx, eidx] += ts[m, fidx] * spin_int(m, a, f, e, pqrt_at)
                        Wabef[aidx, bidx, eidx, fidx] += -ts[m, bidx] * spin_int(a, m, e, f, pqrt_at) + ts[
                            m, aidx
                        ] * spin_int(b, m, e, f, pqrt_at)
                        for n in range(nocc2):
                            tau = _tau(td, ts, m, n, aidx, bidx)
                            Wabef[aidx, bidx, eidx, fidx] += 0.25 * tau * spin_int(m, n, e, f, pqrt_at)
                            if b == nocc2:
                                taus = _taus(td, ts, m, n, aidx, fidx)
                                Fae[aidx, eidx] += -0.5 * taus * spin_int(m, n, e, f, pqrt_at)

    # Bloque ocupado-virtual.
    Fme = np.zeros((nocc2, nvir2))
    Wmbej = np.zeros((nocc2, nvir2, nvir2, nocc2))
    for m in prange(nocc2):
        for eidx, e in enumerate(range(nocc2, nbf2)):
            Fme[m, eidx] = FockM[m, e]
            for bidx, b in enumerate(range(nocc2, nbf2)):
                for j in range(nocc2):
                    Fme[m, eidx] += ts[j, bidx] * spin_int(m, j, e, b, pqrt_at)
                    Wmbej[m, bidx, eidx, j] = spin_int(m, b, e, j, pqrt_at)
                    for fidx, f in enumerate(range(nocc2, nbf2)):
                        Wmbej[m, bidx, eidx, j] += ts[j, fidx] * spin_int(m, b, e, f, pqrt_at)
                    for n in range(nocc2):
                        Wmbej[m, bidx, eidx, j] += -ts[n, bidx] * spin_int(m, n, e, j, pqrt_at)
                        for fidx, f in enumerate(range(nocc2, nbf2)):
                            Wmbej[m, bidx, eidx, j] += -(
                                0.5 * td[j, n, fidx, bidx] + ts[j, fidx] * ts[n, bidx]
                            ) * spin_int(m, n, e, f, pqrt_at)

    return Fmi, Wmnij, Fae, Wabef, Fme, Wmbej


@njit(parallel=True, cache=True)
def ccsd_update_t1_t2(ts, td, Fmi, Wmnij, Fae, Wabef, Fme, Wmbej, FockM, pqrt_at, nocc2, nvir2, nbf2):
    """Actualiza las amplitudes T1 y T2 a partir de los intermedios CCSD."""
    # Las salidas excepcionales quedan fuera de prange para permitir la paralelización.
    for i in range(nocc2):
        for a in range(nocc2, nbf2):
            if abs(FockM[i, i] - FockM[a, a]) < 1e-12:
                raise ValueError("Zero CCSD T1 denominator")
        for j in range(nocc2):
            for a in range(nocc2, nbf2):
                for b in range(nocc2, nbf2):
                    denominator = FockM[i, i] + FockM[j, j] - FockM[a, a] - FockM[b, b]
                    if abs(denominator) < 1e-12:
                        raise ValueError("Zero CCSD T2 denominator")

    tsnew = np.zeros((nocc2, nvir2))
    tdnew = np.zeros((nocc2, nocc2, nvir2, nvir2))

    for aidx in prange(nvir2):
        a = nocc2 + aidx
        for bidx, b in enumerate(range(nocc2, nbf2)):
            for i in range(nocc2):
                # T1
                if b == nocc2:
                    tsnew[i, aidx] = FockM[i, a]
                    for m in range(nocc2):
                        tsnew[i, aidx] -= ts[m, aidx] * Fmi[m, i]
                        for eidx, e in enumerate(range(nocc2, nbf2)):
                            tsnew[i, aidx] += td[i, m, aidx, eidx] * Fme[m, eidx]
                            tsnew[i, aidx] += -ts[m, eidx] * spin_int(m, a, i, e, pqrt_at)
                            if m == 0:
                                tsnew[i, aidx] += ts[i, eidx] * Fae[aidx, eidx]
                            for fidx, f in enumerate(range(nocc2, nbf2)):
                                tsnew[i, aidx] += -0.5 * td[i, m, eidx, fidx] * spin_int(m, a, e, f, pqrt_at)
                            for n in range(nocc2):
                                tsnew[i, aidx] += -0.5 * td[m, n, aidx, eidx] * spin_int(n, m, e, i, pqrt_at)
                    denominator_t1 = FockM[i, i] - FockM[a, a]
                    tsnew[i, aidx] = tsnew[i, aidx] / denominator_t1

                # T2
                for j in range(nocc2):
                    tdnew[i, j, aidx, bidx] = spin_int(i, j, a, b, pqrt_at)
                    for eidx, e in enumerate(range(nocc2, nbf2)):
                        tdnew[i, j, aidx, bidx] += (
                            td[i, j, aidx, eidx] * Fae[bidx, eidx] - td[i, j, bidx, eidx] * Fae[aidx, eidx]
                        )
                        for m in range(nocc2):
                            tdnew[i, j, aidx, bidx] += (
                                -0.5 * td[i, j, aidx, eidx] * ts[m, bidx] * Fme[m, eidx]
                                + 0.5 * td[i, j, bidx, eidx] * ts[m, aidx] * Fme[m, eidx]
                            )
                            if e == nocc2:
                                tdnew[i, j, aidx, bidx] += (
                                    -td[i, m, aidx, bidx] * Fmi[m, j] + td[j, m, aidx, bidx] * Fmi[m, i]
                                )
                                tdnew[i, j, aidx, bidx] += -ts[m, aidx] * spin_int(m, b, i, j, pqrt_at) + ts[
                                    m, bidx
                                ] * spin_int(m, a, i, j, pqrt_at)
                                for n in range(nocc2):
                                    tau = _tau(td, ts, m, n, aidx, bidx)
                                    tdnew[i, j, aidx, bidx] += 0.5 * tau * Wmnij[m, n, i, j]
                            tdnew[i, j, aidx, bidx] += (
                                -0.5 * td[i, m, aidx, bidx] * ts[j, eidx] * Fme[m, eidx]
                                + 0.5 * td[j, m, aidx, bidx] * ts[i, eidx] * Fme[m, eidx]
                            )
                            tdnew[i, j, aidx, bidx] += td[i, m, aidx, eidx] * Wmbej[m, bidx, eidx, j] - ts[
                                i, eidx
                            ] * ts[m, aidx] * spin_int(m, b, e, j, pqrt_at)
                            tdnew[i, j, aidx, bidx] += -td[j, m, aidx, eidx] * Wmbej[m, bidx, eidx, i] + ts[
                                j, eidx
                            ] * ts[m, aidx] * spin_int(m, b, e, i, pqrt_at)
                            tdnew[i, j, aidx, bidx] += -td[i, m, bidx, eidx] * Wmbej[m, aidx, eidx, j] + ts[
                                i, eidx
                            ] * ts[m, bidx] * spin_int(m, a, e, j, pqrt_at)
                            tdnew[i, j, aidx, bidx] += td[j, m, bidx, eidx] * Wmbej[m, aidx, eidx, i] - ts[
                                j, eidx
                            ] * ts[m, bidx] * spin_int(m, a, e, i, pqrt_at)
                        tdnew[i, j, aidx, bidx] += ts[i, eidx] * spin_int(a, b, e, j, pqrt_at) - ts[j, eidx] * spin_int(
                            a, b, e, i, pqrt_at
                        )
                        for fidx, f in enumerate(range(nocc2, nbf2)):
                            tau = _tau(td, ts, i, j, eidx, fidx)
                            tdnew[i, j, aidx, bidx] += 0.5 * tau * Wabef[aidx, bidx, eidx, fidx]
                    denominator_t2 = FockM[i, i] + FockM[j, j] - FockM[a, a] - FockM[b, b]
                    tdnew[i, j, aidx, bidx] = tdnew[i, j, aidx, bidx] / denominator_t2

    return tsnew, tdnew


@njit(cache=True)
def slbasis(i):
    """Mapea un spin-orbital alterno alpha/beta a su orbital espacial."""
    if i % 2 == 0:
        return int(i / 2)
    else:
        return int((i + 1) / 2) - 1


@njit(cache=True)
def spin_int(p, q, r, s, ERImol):
    """Evalúa la integral antisimetrizada de espín utilizada por CCSD."""
    value1, value2 = 0, 0
    if p % 2 == r % 2 and q % 2 == s % 2:
        value1 = ERImol[slbasis(s), slbasis(p), slbasis(r), slbasis(q)]
    if p % 2 == s % 2 and q % 2 == r % 2:
        value2 = ERImol[slbasis(r), slbasis(p), slbasis(s), slbasis(q)]
    return value1 - value2


@njit(parallel=True, cache=True)
def ccsd_energy(ts, td, pqrt, nbeta, nalpha, nbf):
    """Evalúa la ec. (26) con T2 de espines opuestos y T1 restringida."""
    nocc2 = 2 * nalpha
    nvir = nbf - nalpha
    energy = 0.0

    for i in prange(nalpha):
        for j in range(nalpha):
            weight = _occupation_weight(i, j, nbeta)
            if weight > 0.0:
                for a in range(nvir):
                    for b in range(nvir):
                        aalpha = nocc2 + 2 * a
                        bbeta = nocc2 + 2 * b + 1
                        direct = spin_int(2 * i, 2 * j + 1, aalpha, bbeta, pqrt)
                        t2 = td[2 * i, 2 * j + 1, 2 * a, 2 * b + 1]
                        t2_exchange = td[2 * j, 2 * i + 1, 2 * a, 2 * b + 1]
                        t1 = ts[2 * i, 2 * a] * ts[2 * j, 2 * b]
                        t1_exchange = ts[2 * j, 2 * a] * ts[2 * i, 2 * b]
                        energy += weight * direct * (2 * (t2 + t1) - (t2_exchange + t1_exchange))

    return energy


def ccsd_eq_pyscf(eig, pqrt, pqrt_at, nbeta, nalpha, nbf, mol=None, maxiter=200, tol=1e-8, energy_tol=1e-10):
    """Resuelve amplitudes CCSD con PySCF y evalúa la energía NOF-c.

    ``pqrt`` y ``pqrt_at`` deben estar en la convención chemists' original.
    PySCF resuelve las amplitudes con las ERIs atenuadas; la energía final se
    evalúa con las ERIs completas para evitar doble conteo. La transformación
    identidad permite empaquetar directamente el tensor canonical y las
    ocupaciones binarias son formales para el kernel de amplitudes. Para
    multipletes se usan ``nalpha`` orbitales espaciales doblemente ocupados
    solo como convención del kernel restringido; los pesos de ocupación se
    aplican al evaluarla.
    """
    if nalpha == 0 or nalpha == nbf:
        return 0.0
    if mol is None:
        raise ValueError("A PySCF molecule is required by the CCSD backend")

    from pyscf import cc
    from pyscf.scf import rhf
    from pyscf.cc import addons
    from pyscf.cc import ccsd as ccsd_module

    native_mol = pynof.as_pyscf_mol(mol)
    C_ao = np.eye(nbf)
    mo_occ = np.r_[np.full(nalpha, 2.0), np.zeros(nbf - nalpha)]
    mf = rhf.RHF(native_mol)
    mf.mo_coeff = C_ao
    mf.mo_occ = mo_occ
    mf.mo_energy = eig
    mf.converged = True
    mf._eri = pqrt_at
    mycc = cc.RCCSD(mf, mo_coeff=C_ao, mo_occ=mo_occ)
    mycc.incore_complete = True
    mycc.verbose = 0
    mycc.e_hf = 0.0
    pqrt_cc = np.einsum("pqsr->sqpr", pqrt, optimize=True)
    if nbeta != nalpha:
        # El kernel manual no usa DIIS y converge la energía ponderada NOF-c.
        mycc.diis = False

        def nof_energy(t1, t2, _):
            return ccsd_energy(
                addons.spatial2spin(t1),
                addons.spatial2spin(t2),
                pqrt_cc,
                nbeta,
                nalpha,
                nbf,
            )

        mycc.energy = nof_energy

    eris = mycc.ao2mo(C_ao)
    eris.fock = np.diag(eig)
    eris.mo_energy = eig
    t1, t2 = mycc.get_init_guess(eris)
    converged, _, t1, t2 = ccsd_module.kernel(
        mycc,
        eris=eris,
        t1=t1,
        t2=t2,
        max_cycle=maxiter,
        tol=energy_tol,
        tolnormt=tol,
        verbose=0,
    )
    if not converged:
        raise RuntimeError("CCSD did not converge after {} iterations".format(maxiter))

    ts = addons.spatial2spin(t1)
    td = addons.spatial2spin(t2)
    return ccsd_energy(ts, td, pqrt_cc, nbeta, nalpha, nbf)


def ccsd_eq_nof(eig, pqrt, pqrt_at, nbeta, nalpha, nbf, mol=None, maxiter=200, tol=1e-8, energy_tol=1e-10):
    """Resuelve CCSD con el formalismo restringido de singletes y multipletes.

    Con una molécula se delegan las amplitudes a PySCF y se evalúa la energía
    NOF-c con los pesos de ocupación. Sin ``mol``, los multipletes conservan el
    kernel manual como fallback para compatibilidad de la API.
    ``pqrt`` y ``pqrt_at`` usan la convención chemists' original.
    """
    if nbeta == nalpha or mol is not None:
        return ccsd_eq_pyscf(
            eig, pqrt, pqrt_at, nbeta, nalpha, nbf, mol=mol, maxiter=maxiter, tol=tol, energy_tol=energy_tol
        )

    pqrt_cc = np.einsum("pqsr->sqpr", pqrt, optimize=True)
    pqrt_at_cc = np.einsum("pqsr->sqpr", pqrt_at, optimize=True)
    return ccsd_eq(eig, pqrt_cc, pqrt_at_cc, nbeta, nalpha, nbf, maxiter=maxiter, tol=tol, energy_tol=energy_tol)


@njit(cache=True)
def W(i, a, j, b, eri_at, wmn_at, eig, nab, bigomega, cfreq):
    """Interacción atenuada y promediada en el acoplamiento para iajb."""
    w_iajb = eri_at
    for s in range(nab):
        w_iajb += wmn_at[i, a, s] * wmn_at[j, b, s] * (1 / (cfreq - bigomega[s]) - 1 / (cfreq + bigomega[s]))

    # Eqs. (24) and (28) use the coupling-averaged W_bar ~= W(lambda=1) / 2.
    return 0.5 * w_iajb


@njit(parallel=True, cache=True)
def integrated_omega(i, a, j, b, eri_at, wmn_at, eig, nab, bigomega, weights, freqs, cfreqs, order):
    """Evalúa la integral de frecuencia de un cuádruple iajb."""
    integral = 0
    for ii in prange(order):
        integral += (
            W(i, a, j, b, eri_at, wmn_at, eig, nab, bigomega, cfreqs[ii])
            * weights[ii]
            * 2
            * (eig[i] - eig[a])
            / ((eig[i] - eig[a]) ** 2 + freqs[ii] ** 2)
            * 2
            * (eig[j] - eig[b])
            / ((eig[j] - eig[b]) ** 2 + freqs[ii] ** 2)
        )

    if np.abs(integral.imag) > 1e-4:
        print("Warning, large imaginary component", integral)

    integral = integral.real

    return integral


@njit(parallel=True, cache=True)
def rpa_sosex(freqs, weights, sumw, order, wmn_at, eig, pqrt, pqrt_at, bigomega, nab, nbeta, nalpha, nbf):
    """Integra RPA y AC-SOSEX en frecuencia con los pesos de espín restringido compartidos."""
    direct_energy = 0.0
    sosex_energy = 0.0

    # Transformación de Legendre en [-1, 1] a una cuadratura en [0, infinito).
    weights = weights / sumw
    freqs = (freqs + 1) / 2
    weights = weights / (1 - freqs) ** 2
    freqs = freqs / (1 - freqs)
    cfreqs = freqs * 1j

    for a in prange(nalpha, nbf):
        for b in prange(nalpha, nbf):
            for i in prange(nalpha):
                for j in prange(nalpha):
                    weight = _occupation_weight(i, j, nbeta)
                    if weight == 0.0:
                        continue
                    integral = integrated_omega(
                        i, a, j, b, pqrt_at[i, a, j, b], wmn_at, eig, nab, bigomega, weights, freqs, cfreqs, order
                    )
                    direct_energy -= weight * pqrt[i, a, j, b] * integral
                    sosex_energy += weight * pqrt[i, b, j, a] * integral

    direct_energy = 2.0 * direct_energy / np.pi
    sosex_energy = sosex_energy / np.pi
    return direct_energy, sosex_energy


def integrate_rpa_sosex(
    wmn_at, eig, pqrt, pqrt_at, bigomega, nab, nbeta, nalpha, nbf, max_order=320, atol=1e-10, rtol=1e-8
):
    """Adapta el orden de cuadratura 40->80->160->320 hasta converger RPA y SOSEX."""
    previous = None
    order = 40
    while order <= max_order:
        freqs, weights, sumw = roots_legendre(order, mu=True)
        current = rpa_sosex(
            freqs, weights, sumw, order, wmn_at, eig, pqrt, pqrt_at, bigomega, nab, nbeta, nalpha, nbf
        )
        if previous is not None:
            converged = all(
                abs(value - old_value) <= atol + rtol * max(abs(value), abs(old_value))
                for value, old_value in zip(current, previous)
            )
            if converged:
                return current
        previous = current
        order *= 2

    raise RuntimeError("RPA frequency integration did not converge after order {}".format(max_order))


@njit(parallel=True, cache=True)
def gw_gm_eq(wmn_at, pqrt, eig, bigomega, XpY, nab, nbeta, nalpha, nbf):
    """Contribuciones GW@GM y SOSEX@GM con pesos de espín restringido compartidos."""
    direct_energy = 0.0
    sosex_energy = 0.0
    nvir = nbf - nalpha

    for a in prange(nalpha, nbf):
        for b in range(nalpha, nbf):
            for i in range(nalpha):
                for j in range(nalpha):
                    weight = _occupation_weight(i, j, nbeta)
                    if weight == 0.0:
                        continue
                    ell = j * nvir + (b - nalpha)
                    for s in range(nab):
                        denominator = eig[i] - eig[a] - bigomega[s] + 1e-10
                        direct_energy += (
                            weight * wmn_at[i, a, s] * pqrt[i, a, j, b] * XpY[ell, s] / denominator
                        )
                        sosex_energy -= (
                            weight * wmn_at[i, a, s] * pqrt[i, b, j, a] * XpY[ell, s] / denominator
                        )

    return direct_energy, sosex_energy


def build_wmn(pqrt, pqrt_at, XpY, nab, nalpha, nbf):
    """Proyecta las ERIs completa y atenuada sobre los vectores X+Y de RPA."""
    nvir = nbf - nalpha
    XpY = XpY.reshape(nalpha, nvir, nab)
    wmn = np.einsum("pqia,iak->pqk", pqrt[:, :, :nalpha, nalpha:], XpY, optimize=True)
    wmn_at = np.einsum("pqia,iak->pqk", pqrt_at[:, :, :nalpha, nalpha:], XpY, optimize=True)

    return wmn, wmn_at


def td_polarizability(EcRPA, C, Dipole, bigomega, XpY, nab, nalpha, nbf):
    """Imprime excitaciones y polarizabilidad, y añade el término RPA-FURCHE."""
    Dipole_MO = np.einsum("mi,qmn,nj->qij", C, Dipole, C, optimize=True)

    nvir = nbf - nalpha
    XpY = XpY.reshape(nalpha, nvir, nab)

    tempm = np.sqrt(2) * np.einsum("qia,iak->qk", Dipole_MO[:, :nalpha, nalpha:nbf], XpY, optimize=True)
    oscstr = 2 / 3 * np.einsum("qk,qk,k->k", tempm, tempm, bigomega, optimize=True)
    EcRPA += 0.5 * np.sum(np.abs(bigomega))

    print("TD-H (RPA) CASIDA eq. solved")
    print("N. excitation   a.u.         eV            nm      osc. strenght")
    for i in range(nab):
        if oscstr[i] > 10**-6:
            print(
                "{:^ 10d} {: 11.5f} {: 11.5f} {: 11.4f} {: 11.6f} ".format(
                    i, bigomega[i], bigomega[i] * 27.211399, 1239.84193 / (bigomega[i] * 27.211399), oscstr[i]
                )
            )
    print("")

    print("Static Polarizability:")
    print("")
    staticpol = 2 * np.einsum("ji,ki,i->jk", tempm, tempm, 1 / (bigomega + 1e-10), optimize=True)
    for xyz in range(3):
        print("{:15.5f} {:15.5f} {:15.5f}".format(staticpol[xyz, 0], staticpol[xyz, 1], staticpol[xyz, 2]))
    print("")
    print(
        "Trace of the static polarizability {:9.5f}".format((staticpol[0, 0] + staticpol[1, 1] + staticpol[2, 2]) / 3)
    )
    print("")

    return EcRPA


def _hf_fock_ao(C, H, I, b_mnl, p):
    """Construye el Fock HF en AO; la transformación a MO depende del postprocesador."""
    D = pynof.computeD_HF(C, p)
    if p.nsoc > 0:
        Dalpha = pynof.computeDalpha_HF(C, p)
        D = D + 0.5 * Dalpha
    J, K = pynof.computeJK_HF(D, I, b_mnl, p)
    F = H + 2 * J - K
    EHFL = np.trace(np.matmul(D, H) + np.matmul(D, F))
    return EHFL, F


def build_F_MO(C, H, I, b_mnl, p):
    EHFL, F = _hf_fock_ao(C, H, I, b_mnl, p)
    F_MO = np.matmul(np.matmul(np.transpose(C), F), C)
    return EHFL, F_MO


def _resolve_eri(I, b_mnl, p):
    """Devuelve ERIs completas; RI las reconstruye explícitamente, con coste N^4."""
    if p.RI:
        return np.einsum("mnR,slR->mnsl", b_mnl, b_mnl, optimize=True)
    return I


@njit(parallel=True, cache=True)
def ERIS_attenuated(pqrt, Cintra, Cinter, no1, ndoc, nsoc, ndns, ncwo, nbf5, nbf):
    """Aplica factores intra/inter-subespacio a las ERIs en la base de NO."""
    subspaces = _subspace_labels(no1, ndoc, nsoc, ndns, ncwo, nbf5, nbf)

    pqrt_at = np.zeros((nbf, nbf, nbf, nbf))
    for p in prange(nbf):
        for q in prange(nbf):
            for r in prange(nbf):
                for t in prange(nbf):
                    if (
                        subspaces[p] == subspaces[q]
                        and subspaces[p] == subspaces[r]
                        and subspaces[p] == subspaces[t]
                        and subspaces[p] != -1
                    ):
                        pqrt_at[p, q, r, t] = pqrt[p, q, r, t] * Cintra[p] * Cintra[q] * Cintra[r] * Cintra[t]
                    else:
                        pqrt_at[p, q, r, t] = pqrt[p, q, r, t] * Cinter[p] * Cinter[q] * Cinter[r] * Cinter[t]

    return pqrt_at


@njit(parallel=True, cache=True)
def F_MO_attenuated(F_MO, Cintra, Cinter, no1, nalpha, ndoc, nsoc, ndns, ncwo, nbf5, nbf):
    """Atenúa Fock fuera de diagonal y elimina el acoplamiento ocupado-virtual."""
    F_MO_at = np.zeros((nbf, nbf))

    subspaces = _subspace_labels(no1, ndoc, nsoc, ndns, ncwo, nbf5, nbf)

    for p in prange(nbf):
        for q in prange(nbf):
            if p != q:
                if subspaces[p] >= 0 and subspaces[p] == subspaces[q]:
                    F_MO_at[p, q] = F_MO[p, q] * Cintra[p] * Cintra[q]
                else:
                    F_MO_at[p, q] = F_MO[p, q] * Cinter[p] * Cinter[q]
            else:
                F_MO_at[p, q] = F_MO[p, q]
    F_MO_at[:nalpha, nalpha:nbf] = 0.0
    F_MO_at[nalpha:nbf, :nalpha] = 0.0

    return F_MO_at


def _canonicalize_fock(F_MO, nalpha):
    """Diagonaliza los bloques ocupado y virtual sin mezclarlos."""
    nbf = F_MO.shape[0]
    eig = np.zeros(nbf)
    U = np.zeros((nbf, nbf))
    eig[:nalpha], U[:nalpha, :nalpha] = eigh(F_MO[:nalpha, :nalpha])
    eig[nalpha:], U[nalpha:, nalpha:] = eigh(F_MO[nalpha:, nalpha:])
    return eig, U


def _canonicalize_eri(eri, U_can):
    return np.einsum("pqrt,pm,qn,rs,tl->mnsl", eri, U_can, U_can, U_can, U_can, optimize=True)


@njit(parallel=True, cache=True)
def mp2_eq(eig, pqrt, pqrt_at, nbeta, nalpha, nbf):
    """Energía MP2 atenuada con los pesos de espín restringido compartidos."""
    energy = 0.0
    # A shared flag preserves parallelism; Numba privatizes scalar assignments in prange.
    invalid_denominator = np.zeros(1, dtype=np.bool_)
    for a in prange(nalpha, nbf):
        for b in prange(nalpha, nbf):
            for i in prange(nalpha):
                for j in prange(nalpha):
                    weight = _occupation_weight(i, j, nbeta)
                    if weight == 0.0:
                        continue
                    denominator = eig[i] + eig[j] - eig[a] - eig[b]
                    if abs(denominator) < 1e-12:
                        invalid_denominator[0] = True
                        continue
                    energy += (
                        weight
                        * pqrt[i, a, j, b]
                        * (2 * pqrt_at[i, a, j, b] - pqrt_at[i, b, j, a])
                        / denominator
                    )
    if invalid_denominator[0]:
        raise ValueError("Zero denominator in the MP2 energy expression")
    return energy


def ECorrNonDyn(n, C, H, I, b_mnl, p):
    """Devuelve las contribuciones HF y de pares a la correlación no dinámica."""
    fi = 2 * n * (1 - n)

    CK12nd = np.outer(fi, fi)

    if p.ipnof == 8:
        CK12nd[p.no1 : p.nbeta, p.no1 : p.nbeta] = 0.0
        if p.nsoc > 0:
            CK12nd[p.no1 : p.nbeta, p.nbeta : p.nalpha] *= 0.5
            CK12nd[p.nbeta : p.nalpha, p.no1 : p.nbeta] *= 0.5

    beta = np.sqrt((1 - abs(1 - 2 * n)) * n)

    for l in range(p.ndoc):
        ll = p.no1 + p.ndns + (p.ndoc - l - 1)
        ul = ll + p.ncwo * p.ndoc
        CK12nd[p.no1 + l, ll:ul:p.ndoc] = beta[p.no1 + l] * beta[ll:ul:p.ndoc]
        CK12nd[ll:ul:p.ndoc, p.no1 + l] = beta[ll:ul:p.ndoc] * beta[p.no1 + l]
        CK12nd[ll:ul:p.ndoc, ll:ul:p.ndoc] = -np.outer(beta[ll:ul:p.ndoc], beta[ll:ul:p.ndoc])

    K_MO = pynof.computeJKH_MO(C, H, I, b_mnl, p)[1]

    ECndHF = -np.einsum(
        "ii,ii->", CK12nd[p.nbeta : p.nalpha, p.nbeta : p.nalpha], K_MO[p.nbeta : p.nalpha, p.nbeta : p.nalpha]
    )
    ECndl = -np.einsum("ij,ji->", CK12nd, K_MO)
    ECndl += np.einsum("ii,ii->", CK12nd, K_MO)  # Excluye i=j

    return ECndHF, ECndl


def mbpt(n, C, H, I, b_mnl, Dipole, E_nuc, E_elec, p):
    """Aplica NOF-MBPT e imprime las correcciones sobre la energía NOF.

    Referencia: Coupling Natural Orbital Functional Theory and Many-Body
    Perturbation Theory by Using Nondynamically Correlated Canonical Orbitals,
    https://doi.org/10.1021/acs.jctc.1c00858.

    Con ``nsoc > 0`` se usa el ensemble spin-restringido de multipletes del
    artículo; no se implementa el estado high-spin ROHF/UCCSD.
    """
    I = _resolve_eri(I, b_mnl, p)
    if p.nalpha == 0 or p.nvir == 0:
        raise ValueError("MBPT requires at least one occupied and one virtual orbital")

    t1 = time()

    print(" MBPT")
    print("=========")

    nab = p.nvir * p.nalpha

    print("Number of orbitals        (NBASIS) = {}".format(p.nbf))
    print("Number of frozen pairs       (NFR) = {}".format(p.no1))
    print("Number of occupied orbs.     (NOC) = {}".format(p.nalpha))
    print("Number of virtual orbs.     (NVIR) = {}".format(p.nvir))
    print("Size of A+B and A-B (NAB=NOCxNVIR) = {}".format(nab))
    print("")

    occ = np.zeros((p.nbf))
    occ[: p.nbf5] = n

    print(" ....Building F_MO")
    EHFL, F_MO = build_F_MO(C, H, I, b_mnl, p)

    print(" ....Transforming ERIs mnsl->pqrt")
    pqrt = pynof.compute_pqrt(C, I, b_mnl, p)

    # Eq. (17) and (18)
    Cintra = 1 - (1 - abs(1 - 2 * occ)) ** 2
    Cinter = abs(1 - 2 * occ) ** 2
    Cinter[: p.nalpha] = 1.0

    # Eq. (19) Canonicalization of NOs Step 1
    print(" ....Attenuating F_MO")
    F_MO_at = F_MO_attenuated(F_MO, Cintra, Cinter, p.no1, p.nalpha, p.ndoc, p.nsoc, p.ndns, p.ncwo, p.nbf5, p.nbf)

    # Eq. (20)
    print(" ....Attenuating pqrt")
    pqrt_at = ERIS_attenuated(pqrt, Cintra, Cinter, p.no1, p.ndoc, p.nsoc, p.ndns, p.ncwo, p.nbf5, p.nbf)

    # Canonicalization of NOs Step 2 and 3
    eig, U_can = _canonicalize_fock(F_MO_at, p.nalpha)
    C_can = np.matmul(C, U_can)
    occ_can = np.einsum("pi,p,pi->i", U_can, occ, U_can, optimize=True)

    # Canonicalization of NOs step 4
    print(" ....Canonicalizing pqrt")
    pqrt = _canonicalize_eri(pqrt, U_can)
    print(" ....Canonicalizing pqrt_at")
    pqrt_at = _canonicalize_eri(pqrt_at, U_can)
    print("")

    print("List of qp-orbital energies (a.u.) and occ numbers used")
    print()
    mu = (eig[p.nalpha] + eig[p.nalpha - 1]) / 2
    eig = eig - mu
    for i in range(p.nbf):
        print(" {: 8.6f} {:5.3f}".format(eig[i], occ_can[i]))
    print("Chemical potential used for qp-orbital energies: {}".format(mu))
    print("")

    # Supp. Info. Eq. (4) and (5)
    EcRPA, AmB, ApB = build_AmB_ApB(eig, pqrt_at, p.nalpha, p.nbf, nab)

    try:
        L = sp.linalg.cholesky(ApB, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("RPA A+B matrix is not positive definite") from error

    bigomega2, tempm = np.linalg.eigh(np.matmul(np.matmul(np.transpose(L), AmB), L))
    if not np.all(np.isfinite(bigomega2)) or np.any(bigomega2 <= 0.0):
        raise ValueError("RPA produced non-positive or non-finite excitation energies")
    bigomega = np.sqrt(bigomega2)

    XpY = build_XmY_XpY(L, tempm, bigomega, nab)[1]

    # Eq (8) second term
    print(" ....Computing Polarizabilities")
    EcRPA = td_polarizability(EcRPA, C_can, Dipole, bigomega, XpY, nab, p.nalpha, p.nbf)

    # Supp. Info. Eq. (6)
    print(" ....Computing wmn")
    wmn_at = build_wmn(pqrt, pqrt_at, XpY, nab, p.nalpha, p.nbf)[1]

    # Eq. (27) and (29)
    print(" ....Computing gw_gm")
    EcGoWo, EcGMSOS = gw_gm_eq(wmn_at, pqrt, eig, bigomega, XpY, nab, p.nbeta, p.nalpha, p.nbf)

    EcGoWo *= 2
    EcGoWoSOS = EcGoWo + EcGMSOS

    # Eq. (22)
    print(" ....Computing mp2")
    EcMP2 = mp2_eq(eig, pqrt, pqrt_at, p.nbeta, p.nalpha, p.nbf)

    # Eq. (24) and (28)
    print(" ....Computing rpa_sosex")
    iEcRPA, iEcSOSEX = integrate_rpa_sosex(
        wmn_at, eig, pqrt, pqrt_at, bigomega, nab, p.nbeta, p.nalpha, p.nbf
    )

    # La traza FURCHE es la expresión cerrada del caso singlete. Para
    # multipletes se usa la integral de frecuencia ponderada de Eq. (24),
    # como en el artículo; no se etiquete esa integral como FURCHE.
    EcRPA_furche = EcRPA if p.nalpha == p.nbeta else None

    iEcRPASOS = iEcRPA + iEcSOSEX

    # Eq. (26)
    print(" ....Computing ccsd")
    EcCCSD = ccsd_eq_nof(eig, pqrt, pqrt_at, p.nbeta, p.nalpha, p.nbf, mol=p.wfn)

    ECndHF, ECndl = ECorrNonDyn(n, C, H, I, b_mnl, p)

    ESD = EHFL + E_nuc + ECndHF
    ESDc = ESD + ECndl
    EPNOF = E_elec + E_nuc

    print(" E(SD)                = {: f}".format(ESD))
    print(" E(SD+ND)             = {: f}".format(ESDc))
    print(" E(PNOFi)             = {: f}".format(EPNOF))
    print("")
    print(" Ec(ND)               = {: f}".format(ECndl))
    if EcRPA_furche is not None:
        print(" Ec(RPA-FURCHE)       = {: f}".format(EcRPA_furche))
    else:
        print(" Ec(RPA-FURCHE)       = not applicable for restricted multiplets")
    print(" Ec(RPA)              = {: f}".format(iEcRPA))
    print(" Ec(AC-SOSEX)         = {: f}".format(iEcSOSEX))
    print(" Ec(RPA+AC-SOSEX)     = {: f}".format(iEcRPASOS))
    print(" Ec(GW@GM)            = {: f}".format(EcGoWo))
    print(" Ec(SOSEX@GM)         = {: f}".format(EcGMSOS))
    print(" Ec(GW@GM+SOSEX@GM)   = {: f}".format(EcGoWoSOS))
    print(" Ec(MP2)              = {: f}".format(EcMP2))
    print(" Ec(CCSD)             = {: f}".format(EcCCSD))
    print("")
    if EcRPA_furche is not None:
        print(" E(RPA-FURCHE)       = {: f}".format(ESD + EcRPA_furche))
    print(" E(RPA)              = {: f}".format(ESD + iEcRPA))
    print(" E(RPA+AC-SOSEX)     = {: f}".format(ESD + iEcRPASOS))
    print(" E(GW@GM)            = {: f}".format(ESD + EcGoWo))
    print(" E(SOSEX@GM)         = {: f}".format(ESD + EcGMSOS))
    print(" E(GW@GM+SOSEX@GM)   = {: f}".format(ESD + EcGoWoSOS))
    print(" E(MP2)              = {: f}".format(ESD + EcMP2))
    print(" E(CCSD)             = {: f}".format(ESD + EcCCSD))
    print("")
    if EcRPA_furche is not None:
        print(" E(NOF-c-RPA-FURCHE)       = {: f}".format(ESDc + EcRPA_furche))
    print(" E(NOF-c-RPA)              = {: f}".format(ESDc + iEcRPA))
    print(" E(NOF-c-RPA+AC+SOSEX)     = {: f}".format(ESDc + iEcRPASOS))
    print(" E(NOF-c-GW@GM)            = {: f}".format(ESDc + EcGoWo))
    print(" E(NOF-c-SOSEX@GM)         = {: f}".format(ESDc + EcGMSOS))
    print(" E(NOF-c-GW@GM+SOSEX@GM)   = {: f}".format(ESDc + EcGoWoSOS))
    print(" E(NOF-c-MP2)              = {: f}".format(ESDc + EcMP2))
    print(" E(NOF-c-CCSD)             = {: f}".format(ESDc + EcCCSD))

    print("")

    t2 = time()
    print("Elapsed Time: {:10.2f} (Seconds)".format(t2 - t1))


@njit(cache=True)
def _nofmp2_dynamic_energy(iajb, amplitudes, ndoc, ndns, nvir):
    """Energía dinámica OIMP2 con los pesos de espín restringido compartidos."""
    energy = 0.0
    for a in range(nvir):
        for b in range(nvir):
            for i in range(ndns):
                for j in range(ndns):
                    weight = _occupation_weight(i, j, ndoc)
                    if weight == 0.0:
                        continue
                    integral = iajb[j, a, i, b]
                    direct = _tijab_index(i, j, a, b, ndns, nvir)
                    exchange = _tijab_index(i, j, b, a, ndns, nvir)
                    energy += weight * integral * (2 * amplitudes[direct] - amplitudes[exchange])
    return energy


def nofmp2(n, C, H, I, b_mnl, E_nuc, p):
    """Calcula e imprime la corrección OIMP2/NOF-MP2 y sus energías totales."""
    I = _resolve_eri(I, b_mnl, p)
    start = time()

    print(" NOF-MP2")
    print("=========")

    active_occupations = n[p.no1 : p.nbf5]
    active_orbitals = C[:, p.no1 : p.nbf]
    active_size = p.nbf5 - p.no1

    EHFL, F = _hf_fock_ao(C, H, I, b_mnl, p)
    F_MO = active_orbitals.T @ F @ active_orbitals
    orbital_energies = np.einsum("ii->i", F_MO)

    iajb = pynof.compute_iajb(C, I, b_mnl, p)
    intra_pair = np.ones(p.nbf - p.no1)
    inter_pair = np.ones(p.nbf - p.no1)
    intra_pair[:active_size] = 1 - (1 - abs(1 - 2 * active_occupations)) ** 2
    inter_pair[p.nalpha - p.no1 : active_size] = abs(
        1 - 2 * active_occupations[p.nalpha - p.no1 : active_size]
    ) ** 2

    amplitudes = CalTijab(iajb, F_MO, orbital_energies, intra_pair, inter_pair, p)
    dynamic_energy = _nofmp2_dynamic_energy(iajb, amplitudes, p.ndoc, p.ndns, p.nvir)
    ECndHF, ECndl = ECorrNonDyn(n, C, H, I, b_mnl, p)

    print("      Ehfc      = {:f}".format(EHFL + E_nuc + ECndHF))
    print("")
    print("      ECd       = {:f}".format(dynamic_energy))
    print("      ECnd      = {:f}".format(ECndl))
    print("      Ecorre    = {:f}".format(dynamic_energy + ECndl))
    print("      E(NOFMP2) = {:f}".format(EHFL + dynamic_energy + ECndl + E_nuc + ECndHF))
    print("")
    print("Elapsed Time: {:10.2f} (Seconds)".format(time() - start))


def CalTijab(iajb, F_MO, eig, FI1, FI2, p):
    """Resuelve las ecuaciones lineales OIMP2 R(T) = B - A*T."""
    print("Starting CalTijab")
    if p.ndns == 0 or p.nvir == 0:
        return np.zeros(p.ndns**2 * p.nvir**2)

    b_vector = build_B(iajb, FI1, FI2, p.ndoc, p.ndns, p.nvir, p.ncwo)
    print("....B vector Computed")

    initial_guess = Tijab_guess(iajb, eig, p.ndoc, p.ndns, p.nvir, strict=False)
    print("....Tijab Guess Computed")

    residual_args = (b_vector, F_MO, FI1, FI2, p.no1, p.ndoc, p.ndns, p.nvir, p.ncwo, p.nbf)
    result = root(
        build_R,
        initial_guess,
        args=residual_args,
        method="krylov",
        options={"fatol": 1e-10, "xatol": 1e-12, "maxiter": 1000},
    )
    if not np.all(np.isfinite(result.x)):
        raise RuntimeError("NOF-MP2 amplitude equations returned non-finite amplitudes")
    residual = float(np.linalg.norm(build_R(result.x, *residual_args)))
    if not result.success or residual > 1e-8:
        raise RuntimeError(
            "NOF-MP2 amplitude equations did not converge (success={}, residual={}, message={})".format(
                result.success, residual, getattr(result, "message", "")
            )
        )

    print("....Tijab found as a Root of R = B - A*Tijab in {} iterations".format(result.nit))
    print("....Final residual {}".format(residual))
    print("")

    return result.x


@njit(parallel=True, cache=True)
def build_R(T, B, F_MO, FI1, FI2, no1, ndoc, ndns, nvir, ncwo, nbf):
    """Evalúa R = B - A*T; no1 y nbf se conservan por compatibilidad de firma."""
    npair = _pair_labels(ndoc, nvir, ncwo)
    A_times_T = np.zeros(ndns**2 * nvir**2)

    for ib in prange(nvir):
        for ia in prange(nvir):
            for j in prange(ndns):
                for i in prange(ndns):
                    row = _tijab_index(i, j, ia, ib, ndns, nvir)
                    diagonal = (
                        F_MO[ia + ndns, ia + ndns]
                        + F_MO[ib + ndns, ib + ndns]
                        - F_MO[i, i]
                        - F_MO[j, j]
                    )
                    A_times_T[row] += diagonal * T[row]

                    for k in range(ndns):
                        if k != i and abs(F_MO[i, k]) > 1e-10:
                            factor = FI2[k] * FI2[i]
                            column = _tijab_index(k, j, ia, ib, ndns, nvir)
                            A_times_T[row] += (-factor * F_MO[i, k]) * T[column]

                    for k in range(ndns):
                        if k != j and abs(F_MO[j, k]) > 1e-10:
                            factor = FI2[k] * FI2[j]
                            column = _tijab_index(i, k, ia, ib, ndns, nvir)
                            A_times_T[row] += (-factor * F_MO[j, k]) * T[column]

                    for k in range(nvir):
                        if k != ia and abs(F_MO[ia + ndns, k + ndns]) > 1e-10:
                            if npair[k] >= 0 and npair[k] == npair[ia]:
                                factor = FI1[k + ndns] * FI1[ia + ndns]
                            else:
                                factor = FI2[k + ndns] * FI2[ia + ndns]
                            column = _tijab_index(i, j, k, ib, ndns, nvir)
                            A_times_T[row] += (factor * F_MO[ia + ndns, k + ndns]) * T[column]

                    for k in range(nvir):
                        if k != ib and abs(F_MO[ib + ndns, k + ndns]) > 1e-10:
                            if npair[k] >= 0 and npair[k] == npair[ib]:
                                factor = FI1[k + ndns] * FI1[ib + ndns]
                            else:
                                factor = FI2[k + ndns] * FI2[ib + ndns]
                            column = _tijab_index(i, j, ia, k, ndns, nvir)
                            A_times_T[row] += (factor * F_MO[ib + ndns, k + ndns]) * T[column]

    return B - A_times_T


@njit(parallel=True, cache=True)
def build_B(iajb, FI1, FI2, ndoc, ndns, nvir, ncwo):
    """Construye el término independiente B de las ecuaciones OIMP2."""
    B = np.zeros(ndns**2 * nvir**2)
    npair = _pair_labels(ndoc, nvir, ncwo)

    for i in prange(ndns):
        for j in range(ndns):
            if i == j:
                for k in range(nvir):
                    kn = k + ndns
                    for l in range(nvir):
                        ln = l + ndns
                        if npair[k] == i + 1 and npair[l] == i + 1:
                            coefficient = FI1[kn] * FI1[ln] * FI1[i] * FI1[i]
                        else:
                            coefficient = FI2[kn] * FI2[ln] * FI2[i] * FI2[i]
                        index = _tijab_index(i, i, k, l, ndns, nvir)
                        B[index] = -coefficient * iajb[i, k, i, l]
            else:
                for k in range(nvir):
                    kn = k + ndns
                    for l in range(nvir):
                        ln = l + ndns
                        index = _tijab_index(i, j, k, l, ndns, nvir)
                        coefficient = FI2[kn] * FI2[ln] * FI2[i] * FI2[j]
                        B[index] = -coefficient * iajb[j, k, i, l]
    return B


@njit(cache=True)
def Tijab_guess(iajb, eig, ndoc, ndns, nvir, strict=True):
    """Aproximación diagonal de T; ndoc se conserva por compatibilidad de firma."""
    amplitudes = np.zeros(nvir**2 * ndns**2)
    for ia in range(nvir):
        for i in range(ndns):
            for ib in range(nvir):
                for j in range(ndns):
                    index = _tijab_index(i, j, ia, ib, ndns, nvir)
                    denominator = eig[ib + ndns] + eig[ia + ndns] - eig[j] - eig[i]
                    if abs(denominator) < 1e-12:
                        if strict:
                            raise ValueError("Zero denominator in the NOF-MP2 initial guess")
                        continue
                    amplitudes[index] = -iajb[j, ia, i, ib] / denominator
    return amplitudes


def ext_koopmans(p, elag, n, C=None, S=None):
    """Calcula IP por EKT y devuelve los modos y su selección.

    Si se omiten C y S, se asume una base canónica ortonormal en la que los
    orbitales activos son los primeros vectores de la base.
    """
    if (C is None) != (S is None):
        raise ValueError("C and S must be provided together for EKT")

    elag = np.asarray(elag)
    n = np.asarray(n)
    m = p.nbf5
    if C is None:
        C = np.eye(elag.shape[0])
        S = np.eye(elag.shape[0])

    beta = np.sqrt(np.maximum(n[:m], 0.0))
    retained = beta > 1e-6
    A = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1):
            if retained[i] and retained[j]:
                A[i, j] = elag[i, j] / (beta[i] * beta[j])
                A[j, i] = A[i, j]

    mu, W = np.linalg.eigh(-A)
    dyson = C[:, :m] @ (beta[:, None] * W)
    occd = np.einsum("ia,ij,ja->a", dyson, S, dyson, optimize=True)
    valid = (mu > 0.0) & (occd > 0.45)
    ip_min = float(np.min(mu[valid])) if np.any(valid) else None

    print("")
    print("---------------------------")
    print(" Extended Koopmans Theorem ")
    print("   Ionization Potentials   ")
    print("---------------------------")
    print(" IP        (eV)")
    print("---------------------------")
    for i in np.flatnonzero(valid):
        print("{: 3d}      {: 7.3f}".format(i + 1, mu[i] * 27.2114))

    print("")
    if ip_min is None:
        print("EKT IP: no valid ionization mode")
    else:
        print("EKT IP: {: 7.3f} eV".format(ip_min * 27.2114))
    print("")

    return mu, W, occd, valid, ip_min


def mulliken_pop(p, wfn, n, C, S):

    nPS = 2 * np.einsum("i,mi,ni,nm->m", n, C[:, : p.nbf5], C[:, : p.nbf5], S, optimize=True)

    pop = np.zeros((p.natoms))

    for mu in range(C.shape[0]):
        iatom = wfn.basisset().function_to_center(mu)
        pop[iatom] += nPS[mu]

    print("")
    print("---------------------------------")
    print("  Mulliken Population Analysis   ")
    print("---------------------------------")
    print(" Idx  Atom   Population   Charge ")
    print("---------------------------------")
    for iatom in range(p.natoms):
        symbol = wfn.molecule().flabel(iatom)
        print(
            "{: 3d}    {:2s}    {: 5.2f}      {: 5.2f}".format(
                iatom, symbol, pop[iatom], wfn.molecule().Z(iatom) - pop[iatom]
            )
        )
    print("")


def lowdin_pop(p, wfn, n, C, S):

    S_12 = fractional_matrix_power(S, 0.5)

    S_12nPS_12 = 2 * np.einsum("sm,i,mi,ni,ns->s", S_12, n, C[:, : p.nbf5], C[:, : p.nbf5], S_12, optimize=True)

    pop = np.zeros((p.natoms))

    for mu in range(C.shape[0]):
        iatom = wfn.basisset().function_to_center(mu)
        pop[iatom] += S_12nPS_12[mu]

    print("")
    print("---------------------------------")
    print("   Lowdin Population Analysis    ")
    print("---------------------------------")
    print(" Idx  Atom   Population   Charge ")
    print("---------------------------------")
    for iatom in range(p.natoms):
        symbol = wfn.molecule().flabel(iatom)
        print(
            "{: 3d}    {:2s}    {: 5.2f}      {: 5.2f}".format(
                iatom, symbol, pop[iatom], wfn.molecule().Z(iatom) - pop[iatom]
            )
        )
    print("")


def M_diagnostic(p, n):

    m_vals = 2 * n

    m_diagnostic = 0

    m_vals[p.no1 : p.nbeta] = 2.0 - m_vals[p.no1 : p.nbeta]

    if p.ndoc > 0:
        m_diagnostic += max(m_vals[p.no1 : p.nbeta])

    m_vals[p.nalpha : p.nbf5] = m_vals[p.nalpha : p.nbf5] - 0.0
    if p.ndoc > 0:
        m_diagnostic += max(m_vals[p.nalpha : p.nbf5])

    m_diagnostic = 0.5 * m_diagnostic

    print("")
    print("---------------------------------")
    print("   M Diagnostic: {:4.2f} ".format(m_diagnostic))
    print("---------------------------------")
    print("")


def ERPA(wfn, mol, n, C, H, I, b_mnl, cj12, ck12, elag, pp):

    time1 = time()

    print("\n---------------")
    print(" ERPA Analysis")
    print("---------------\n")

    tol_dn = 10**-3

    h = np.einsum("mi,mn,nj->ij", C[:, 0 : pp.nbf5], H, C[:, 0 : pp.nbf5], optimize=True)

    if pp.RI:
        b_pql = np.einsum("mnl,mp,nq->pql", b_mnl, C[:, 0 : pp.nbf5], C[:, 0 : pp.nbf5], optimize=True)
        I = np.einsum("pqR,slR->pqsl", b_pql, b_pql, optimize=True)
    else:
        I = np.einsum(
            "mp,nq,mnab,as,bl->pqsl",
            C[:, 0 : pp.nbf5],
            C[:, 0 : pp.nbf5],
            I,
            C[:, 0 : pp.nbf5],
            C[:, 0 : pp.nbf5],
            optimize=True,
        )
    if pp.gpu:
        I = I.get()

    c = np.sqrt(n)
    c[pp.no1 + pp.ndns :] *= -1

    I = np.einsum("rpsq->rspq", I, optimize=True)

    A = np.zeros((pp.nbf5, pp.nbf5, pp.nbf5, pp.nbf5))
    Id = np.identity(pp.nbf5)

    A += np.einsum("sq,pr,p->rspq", h, Id, n, optimize=True)
    A -= np.einsum("sq,pr,s->rspq", h, Id, n, optimize=True)
    A += np.einsum("pr,sq,q->rspq", h, Id, n, optimize=True)
    A -= np.einsum("pr,sq,r->rspq", h, Id, n, optimize=True)

    Daa, Dab = pynof.compute_2RDM(pp, n)

    time2 = time()

    ######################################
    A += np.einsum("stqu,purt->rspq", I, Daa, optimize=True)
    A -= np.einsum("stuq,purt->rspq", I, Daa, optimize=True)
    A += np.einsum("stqu,purt->rspq", I, Dab, optimize=True)
    A += np.einsum("stuq,putr->rspq", I, Dab, optimize=True)
    A += np.einsum("uptr,stqu->rspq", I, Daa, optimize=True)
    A -= np.einsum("uprt,stqu->rspq", I, Daa, optimize=True)
    A += np.einsum("uptr,stqu->rspq", I, Dab, optimize=True)
    A += np.einsum("uprt,stuq->rspq", I, Dab, optimize=True)

    time3 = time()

    ####
    A += np.einsum("pstu,turq->rspq", I, Daa, optimize=True)
    A -= np.einsum("pstu,utrq->rspq", I, Dab, optimize=True)
    A += np.einsum("tuqr,sptu->rspq", I, Daa, optimize=True)
    A -= np.einsum("tuqr,pstu->rspq", I, Dab, optimize=True)
    ####
    time4 = time()

    A += np.einsum("sq,tpwu,wurt->rspq", Id, I, Daa, optimize=True)
    A -= np.einsum("sq,tpwu,uwrt->rspq", Id, I, Dab, optimize=True)
    A += np.einsum("pr,tuwq,swtu->rspq", Id, I, Daa, optimize=True)
    A -= np.einsum("pr,tuwq,wstu->rspq", Id, I, Dab, optimize=True)

    M = np.zeros((pp.nbf5**2, pp.nbf5**2))

    # i is rows
    # j is columns

    time5 = time()

    i = -1
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            j = -1
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, p, q]
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, q, p]
            for p in range(pp.nbf5):
                j += 1
                M[i, j] = A[r, s, p, p]

    time6 = time()

    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            j = -1
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, q, p]
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, p, q]
            for p in range(pp.nbf5):
                j += 1
                M[i, j] = A[r, s, p, p]

    time7 = time()

    for r in range(pp.nbf5):
        i += 1
        j = -1
        for q in range(pp.nbf5):
            for p in range(q + 1, pp.nbf5):
                j += 1
                M[i, j] = A[r, r, p, q]
        for q in range(pp.nbf5):
            for p in range(q + 1, pp.nbf5):
                j += 1
                M[i, j] = A[r, r, q, p]
        for p in range(pp.nbf5):
            j += 1
            M[i, j] = A[r, r, p, p]

    v = np.zeros((pp.nbf5 * (pp.nbf5 - 1)))
    i = -1
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            v[i] = +(n[s] - n[r])
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            v[i] = -(n[s] - n[r])

    idx = []
    for i, vi in enumerate(v):
        if np.abs(vi) < tol_dn:
            idx.append(i)

    dim = (pp.nbf5) * (pp.nbf5 - 1) - len(idx)

    for i, j in enumerate(idx):
        tmp = v[j - i]
        v[j - i : -1] = v[j - i + 1 :]
        v[-1] = tmp

        tmp = M[j - i, :].copy()
        M[j - i : -1, :] = M[j - i + 1 :, :]
        M[-1, :] = tmp
        tmp = M[:, j - i].copy()
        M[:, j - i : -1] = M[:, j - i + 1 :]
        M[:, -1] = tmp

    print("M_ERPA Orig dim: {} New dim: {} Elements below tol_dN: {}".format((pp.nbf5) * (pp.nbf5 - 1), dim, len(idx)))

    ######## ERPA0 ########

    dd = int(dim / 2)
    AA = M[:dd, :dd]
    BB = M[:dd, dd : int(2 * dd)]

    ApB = AA + BB
    AmB = AA - BB

    dN = np.zeros((dd, dd))
    np.fill_diagonal(dN, v[:dd])
    dNm1 = np.linalg.pinv(dN)

    maxApBsym = np.max(np.abs(ApB - ApB.T))
    maxAmBsym = np.max(np.abs(AmB - AmB.T))
    print("Max diff ApB {:3.1e} and Max AmB {:3.1e}".format(maxApBsym, maxAmBsym))

    MM = np.einsum("ij,jk,kl,lm->im", dNm1, ApB, dNm1, AmB, optimize=True)
    vals = np.linalg.eigvals(MM)
    vals = np.sqrt(vals)

    vals = vals * 27.2114
    vals_complex = np.array([val for val in vals if (np.abs(np.imag(val)) > 0.00000001)])

    print("  Excitation energies ERPA0/PNOF{}(eV)".format(pp.ipnof))
    print("  ===================================")
    vals_real = np.array([np.real(val) for val in vals if (np.abs(np.imag(val)) < 0.00000001 and np.real(val) > 1.0)])

    sort_idx = np.argsort(vals_real)
    vals_real = vals_real[sort_idx]
    for i in range(min(10, len(vals_real))):
        print("    Exc. en. {}: {:6.3f}".format(i, vals_real[i]))
    print("    Vals Complex: {}\n".format(np.size(vals_complex)))

    time8 = time()

    ######## ERPA  ########

    dd = int(dim / 2)
    AA = M[:dd, :dd]
    BB = M[:dd, dd : int(2 * dd)]

    ApB = AA + BB
    AmB = AA - BB

    dN = np.zeros((dd, dd))
    np.fill_diagonal(dN, v[:dd])
    dNm1 = np.linalg.pinv(dN)

    CC = M[:dd, int(2 * dd) : int(2 * dd) + pp.nbf5]
    EE = M[int(2 * dd) : int(2 * dd) + pp.nbf5, :dd]
    FF = M[int(2 * dd) : int(2 * dd) + pp.nbf5, int(2 * dd) : int(2 * dd) + pp.nbf5]

    FFm1 = np.linalg.inv(FF)

    tmpMat = 2 * np.einsum("ij,jk,kl->il", CC, FFm1, EE, optimize=True)

    MM = np.einsum("ij,jk,kl,lm->im", dNm1, ApB - tmpMat, dNm1, AmB, optimize=True)
    vals = np.linalg.eigvals(MM)
    vals = np.sqrt(vals)

    vals = vals * 27.2114
    vals_complex = np.array([val for val in vals if (np.abs(np.imag(val)) > 0.00000001)])

    print("  Excitation energies ERPA/PNOF{}(eV)".format(pp.ipnof))
    print("  ===================================")
    vals_real = np.sort(
        np.array([np.real(val) for val in vals if (np.abs(np.imag(val)) < 0.00000001 and np.real(val) > 1.0)])
    )
    for i in range(min(10, len(vals_real))):
        print("    Exc. en. {}: {:6.3f}".format(i, vals_real[i]))
    print("    Vals Complex: {}\n".format(np.size(vals_complex)))

    time9 = time()

    ######## ERPA2 ########

    i = -1
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            j = -1
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, p, q]
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, q, p]
            for p in range(pp.nbf5):
                j += 1
                M[i, j] = A[r, s, p, p] * 1 / 2 * (c[s] / (c[p] * (c[r] + c[s])))

    time10 = time()

    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            j = -1
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, q, p]
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, p, q]
            for p in range(pp.nbf5):
                j += 1
                M[i, j] = A[r, s, p, p] * 1 / 2 * (c[r] / (c[p] * (c[r] + c[s])))

    time11 = time()

    for r in range(pp.nbf5):
        i += 1
        j = -1
        for q in range(pp.nbf5):
            for p in range(q + 1, pp.nbf5):
                j += 1
                M[i, j] = A[r, r, p, q] * (1 / c[r])
        for q in range(pp.nbf5):
            for p in range(q + 1, pp.nbf5):
                j += 1
                M[i, j] = A[r, r, q, p] * (1 / c[r])
        for p in range(pp.nbf5):
            j += 1
            M[i, j] = A[r, r, p, p] * (1 / (4 * c[p] * c[r]))

    v = np.zeros((pp.nbf5**2))
    i = -1
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            v[i] = -(n[r] - n[s])
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            v[i] = n[r] - n[s]
    for r in range(pp.nbf5):
        i += 1
        v[i] = 1

    V = np.zeros((pp.nbf5**2, pp.nbf5**2))
    np.fill_diagonal(V, v)

    lidx = []
    for i, vi in enumerate(v):
        if np.abs(vi) < tol_dn:
            lidx.append(i)

    dim = pp.nbf5**2 - len(lidx)

    for i, j in enumerate(lidx):
        tmp = v[j - i]
        v[j - i : -1] = v[j - i + 1 :]
        v[-1] = tmp

        tmp = M[j - i, :].copy()
        M[j - i : -1, :] = M[j - i + 1 :, :]
        M[-1, :] = tmp
        tmp = M[:, j - i].copy()
        M[:, j - i : -1] = M[:, j - i + 1 :]
        M[:, -1] = tmp

    M_ERPA2 = M[:dim, :dim]

    time12 = time()

    M_ERPA2 = np.real(M_ERPA2)
    for i in range(dim):
        M_ERPA2[i, :] = M_ERPA2[i, :] / v[i]

    time13 = time()

    vals = np.linalg.eigvals(M_ERPA2)

    vals = vals * 27.2114
    vals_complex = np.array([val for val in vals if (np.abs(np.imag(val)) > 0.00000001)])

    time14 = time()

    print("  Excitation energies ERPA2/PNOF{}(eV)".format(pp.ipnof))
    print("  ==================================")
    vals_real = np.sort(
        np.array([np.real(val) for val in vals if (np.abs(np.imag(val)) < 0.00000001 and np.real(val) > 1.0)])
    )
    for i in range(min(11, len(vals_real))):
        print("    Exc. en. {}: {:6.3f}".format(i, vals_real[i]))
    print("\n    Number of small diagonal elements of V moved to the end:", len(lidx))
    print("    Vals Complex: {}\n".format(np.size(vals_complex)))

    time15 = time()

    # Opt

    times = [
        time1,
        time2,
        time3,
        time4,
        time5,
        time6,
        time7,
        time8,
        time9,
        time10,
        time11,
        time12,
        time13,
        time14,
        time15,
    ]

    time_total = times[-1] - times[0]

    print("Δt            s              %")
    print("=================================")

    for i in range(len(times) - 1):
        d = times[i + 1] - times[i]
        print("t{j:>} - t{i:>}:   {d:3.1e}   ...   {p:4.1f}".format(i=i + 1, j=i + 2, d=d, p=d * 100 / time_total))


def iterative_ERPA0(wfn, mol, n, C, H, I, b_mnl, cj12, ck12, elag, number_of_excitations, pp):

    time1 = time()

    print("\n---------------")
    print(" ERPA Analysis")
    print("---------------\n")

    tol_dn = 10**-3

    h = np.einsum("mi,mn,nj->ij", C[:, 0 : pp.nbf5], H, C[:, 0 : pp.nbf5], optimize=True)

    if pp.RI:
        b_pql = np.einsum("mnl,mp,nq->pql", b_mnl, C[:, 0 : pp.nbf5], C[:, 0 : pp.nbf5], optimize=True)
        I = np.einsum("pqR,slR->pqsl", b_pql, b_pql, optimize=True)
    else:
        I = np.einsum(
            "mp,nq,mnab,as,bl->pqsl",
            C[:, 0 : pp.nbf5],
            C[:, 0 : pp.nbf5],
            I,
            C[:, 0 : pp.nbf5],
            C[:, 0 : pp.nbf5],
            optimize=True,
        )
    if pp.gpu:
        I = I.get()

    c = np.sqrt(n)
    c[pp.no1 + pp.ndns :] *= -1

    I = np.einsum("rpsq->rspq", I, optimize=True)

    A = np.zeros((pp.nbf5, pp.nbf5, pp.nbf5, pp.nbf5))
    Id = np.identity(pp.nbf5)

    A += np.einsum("sq,pr,p->rspq", h, Id, n, optimize=True)
    A -= np.einsum("sq,pr,s->rspq", h, Id, n, optimize=True)
    A += np.einsum("pr,sq,q->rspq", h, Id, n, optimize=True)
    A -= np.einsum("pr,sq,r->rspq", h, Id, n, optimize=True)

    Daa, Dab = pynof.compute_2RDM(pp, n)

    time2 = time()

    ######################################
    A += np.einsum("stqu,purt->rspq", I, Daa, optimize=True)
    A -= np.einsum("stuq,purt->rspq", I, Daa, optimize=True)
    A += np.einsum("stqu,purt->rspq", I, Dab, optimize=True)
    A += np.einsum("stuq,putr->rspq", I, Dab, optimize=True)
    A += np.einsum("uptr,stqu->rspq", I, Daa, optimize=True)
    A -= np.einsum("uprt,stqu->rspq", I, Daa, optimize=True)
    A += np.einsum("uptr,stqu->rspq", I, Dab, optimize=True)
    A += np.einsum("uprt,stuq->rspq", I, Dab, optimize=True)

    time3 = time()

    ####
    A += np.einsum("pstu,turq->rspq", I, Daa, optimize=True)
    A -= np.einsum("pstu,utrq->rspq", I, Dab, optimize=True)
    A += np.einsum("tuqr,sptu->rspq", I, Daa, optimize=True)
    A -= np.einsum("tuqr,pstu->rspq", I, Dab, optimize=True)
    ####
    time4 = time()

    A += np.einsum("sq,tpwu,wurt->rspq", Id, I, Daa, optimize=True)
    A -= np.einsum("sq,tpwu,uwrt->rspq", Id, I, Dab, optimize=True)
    A += np.einsum("pr,tuwq,swtu->rspq", Id, I, Daa, optimize=True)
    A -= np.einsum("pr,tuwq,wstu->rspq", Id, I, Dab, optimize=True)

    M = np.zeros((pp.nbf5**2, pp.nbf5**2))

    # i is rows
    # j is columns

    time5 = time()

    i = -1
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            j = -1
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, p, q]
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, q, p]
            for p in range(pp.nbf5):
                j += 1
                M[i, j] = A[r, s, p, p]

    time6 = time()

    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            j = -1
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, q, p]
            for q in range(pp.nbf5):
                for p in range(q + 1, pp.nbf5):
                    j += 1
                    M[i, j] = A[r, s, p, q]
            for p in range(pp.nbf5):
                j += 1
                M[i, j] = A[r, s, p, p]

    time7 = time()

    for r in range(pp.nbf5):
        i += 1
        j = -1
        for q in range(pp.nbf5):
            for p in range(q + 1, pp.nbf5):
                j += 1
                M[i, j] = A[r, r, p, q]
        for q in range(pp.nbf5):
            for p in range(q + 1, pp.nbf5):
                j += 1
                M[i, j] = A[r, r, q, p]
        for p in range(pp.nbf5):
            j += 1
            M[i, j] = A[r, r, p, p]

    v = np.zeros((pp.nbf5 * (pp.nbf5 - 1)))
    i = -1
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            v[i] = +(n[s] - n[r])
    for s in range(pp.nbf5):
        for r in range(s + 1, pp.nbf5):
            i += 1
            v[i] = -(n[s] - n[r])

    idx = []
    for i, vi in enumerate(v):
        if np.abs(vi) < tol_dn:
            idx.append(i)

    i_start = 0  # start of hono/virtual coupling after tol_dn
    for s in range(pp.ndoc - 1):
        for r in range(s + 1, pp.nbf5):
            if np.abs(v[i]) < tol_dn:
                i_start += 1

    dim = (pp.nbf5) * (pp.nbf5 - 1) - len(idx)

    for i, j in enumerate(idx):
        tmp = v[j - i]
        v[j - i : -1] = v[j - i + 1 :]
        v[-1] = tmp

        tmp = M[j - i, :].copy()
        M[j - i : -1, :] = M[j - i + 1 :, :]
        M[-1, :] = tmp
        tmp = M[:, j - i].copy()
        M[:, j - i : -1] = M[:, j - i + 1 :]
        M[:, -1] = tmp

    print("M_ERPA Orig dim: {} New dim: {} Elements below tol_dN: {}".format((pp.nbf5) * (pp.nbf5 - 1), dim, len(idx)))

    ######## ERPA0 ########

    dd = int(dim / 2)
    AA = M[:dd, :dd]
    BB = M[:dd, dd : int(2 * dd)]

    ApB = AA + BB
    AmB = AA - BB

    dA = np.zeros((dd, dd))
    np.fill_diagonal(dA, A.diagonal())

    dN = np.zeros((dd, dd))
    np.fill_diagonal(dN, v[:dd])
    dNm1 = np.linalg.pinv(dN)

    maxApBsym = np.max(np.abs(ApB - ApB.T))
    maxAmBsym = np.max(np.abs(AmB - AmB.T))
    print("Max diff ApB {:3.1e} and Max AmB {:3.1e}".format(maxApBsym, maxAmBsym))
    print()

    l = pp.nbf5 - pp.ndoc
    bp = np.zeros((dd, l))
    bm = np.zeros((dd, l))

    for j in range(l):
        bp[i_start + j, j] = 1
        bm[i_start + j, j] = 1

    bp = pynof.orthonormalize(bp, ApB)
    bm = pynof.orthonormalize(bm, AmB)

    w_old = np.zeros((number_of_excitations))
    for k in range(100):
        converged = True
        print("==== Iter {} ====".format(k))
        print("Number of guess vectors: ", np.shape(bp)[1])
        l = np.shape(bp)[1]

        S = np.einsum("ji,jk,kl->il", bm, dN, bp, optimize=True)

        lambda2, up = eigh(np.matmul(S.T, S))
        sort_idx = np.argsort(lambda2)[::-1]
        lambda2, up = lambda2[sort_idx], up[:, sort_idx]
        omega = 1 / np.sqrt(lambda2)
        um = np.einsum("i,ij,jk->ik", 1 / omega, S, up)
        for i, val in enumerate(omega[:number_of_excitations]):
            print(" Exc. en {}: {:6.3f}".format(i, val * 27.2114))

        if np.max(np.abs(w_old - omega[:number_of_excitations])) > 0.001:
            converged = False
            w_old = omega[:number_of_excitations]
        if converged:
            break

        for i in range(number_of_excitations):
            Rp = np.einsum("ij,jk,k->i", dN, bm[:, :l], um[:, i]) - 1 / omega[i] * np.einsum(
                "ij,jk,k->i", ApB, bp[:, :l], up[:, i]
            )
            Rm = np.einsum("ij,jk,k->i", dN, bp[:, :l], up[:, i]) - 1 / omega[i] * np.einsum(
                "ij,jk,k->i", AmB, bm[:, :l], um[:, i]
            )

            b_p1 = -np.matmul(
                np.linalg.pinv(1 / omega[i] ** 2 * np.matmul(dA, dA) - np.matmul(dN, dN)),
                1 / omega[i] * np.matmul(dA, Rp) + np.matmul(dN, Rm),
            )
            b_m1 = -np.matmul(
                np.linalg.pinv(1 / omega[i] ** 2 * np.matmul(dA, dA) - np.matmul(dN, dN)),
                1 / omega[i] * np.matmul(dA, Rm) + np.matmul(dN, Rp),
            )

            bp = np.hstack((bp, b_p1.reshape(np.shape(bp)[0], -1)))
            bm = np.hstack((bm, b_m1.reshape(np.shape(bm)[0], -1)))
        bp = pynof.orthonormalize(bp, ApB)
        bm = pynof.orthonormalize(bm, AmB)

        # relevancep = np.zeros((number_of_excitations))
        # relevancem = np.zeros((number_of_excitations))
        # for i in range(n_guess_vectors):
        #    relevancep[i] = np.max(np.abs(up[i,:number_of_excitations]))
        #    relevancem[i] = np.max(np.abs(um[i,:number_of_excitations]))
        # relevancep_idx = np.argsort(relevancep)[::-1]
        # relevancem_idx = np.argsort(relevancem)[::-1]
        # bp = bp[:,relevancep_idx]
        # bm = bm[:,relevancem_idx]
        # bp = bp[:,:10]
        # bm = bm[:,:10]

    vals = w_old * 27.2114

    print()
    print("  Excitation energies ERPA0/PNOF{}(eV)".format(pp.ipnof))
    print("  ===================================")

    for i in range(min(10, len(vals))):
        print("    Exc. en. {}: {:6.3f}".format(i, vals[i]))
