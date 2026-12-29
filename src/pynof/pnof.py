import pynof
import numpy as np
from numba import prange, njit, jit
from scipy.optimize import brentq
from scipy.special import erf

try:
    import cupy as cp
except:
    pass


def _CJCKD4_sf_greater_than_one(n, no1, nbeta):
    """Construye Delta y Pi para PNOF4 cuando S_F > 1, como en DoNOFsw."""
    h = 1 - n
    occ = slice(no1, nbeta)
    vir = slice(nbeta, len(n))
    RHc = 0.5

    G = np.zeros_like(n)
    G[occ] = h[occ] * np.exp(-h[occ] / RHc)
    G[vir] = n[vir] * np.exp(-n[vir] / RHc)
    SUMG = np.sum(G[vir])

    FI = n * h + G * (G - SUMG)
    SUMF = np.sum(FI[vir])
    if SUMF == 0.0:
        SUMF = 1e-6

    Delta = np.zeros((len(n), len(n)))
    Delta[occ, occ] = np.outer(G[occ], G[occ])
    Delta[occ, vir] = np.outer(FI[occ], FI[vir]) / SUMF
    Delta[vir, occ] = Delta[occ, vir].T
    Delta[vir, vir] = np.outer(G[vir], G[vir])

    F1 = np.outer(n, h) + Delta
    F2 = np.outer(h, n) + Delta
    Pi = -np.sqrt(F1 * F2)
    Pi[vir, vir] *= -1.0

    return Delta, Pi, F1, F2, G, FI, SUMF


# CJCKD4
# @njit(parallel=True, cache=True)
def CJCKD4(n, no1, ndoc, nsoc, nbeta, nalpha, ndns, ncwo):
    """PNOF4 coefficients C^J and C^K that multiply J and K integrals

    E = 2\sum_p n_pH_p + \sum_{pq}' C^J_{pq}J_{qp} - \sum_{pq}' C^K_{pq}K_{qp}

    T = (1-S_F)/S_F
    R_pq = h_p n_q/S_F; p \in occ, q \in vir

    \Delta_{pq} = \begin{cases}
                 h_p h_q   & if p \in occ, q \in occ\\
                 T h_p n_q & if p \in occ, q \in vir\\
                 T n_p h_q & if p \in vir, q \in occ\\
                 n_p n_q   & if p \in vir, q \in vir\\
               \end{cases}

    \Pi_{pq} = \begin{cases}
                -\sqrt{h_p h_q}                      & if p \in occ, q \in occ\\
                -\sqrt{R_pq} \sqrt{n_p - n_q + R_pq} & if p \in occ, q \in vir\\
                -\sqrt{R_qp} \sqrt{n_q - n_p + R_qp} & if p \in vir, q \in occ\\
                 \sqrt{n_p n_q}                    & if p \in vir, q \in vir\\
               \end{cases}

    C^J = 2(n_pn_q - Delta_pq)
    C^K = n_pn_q - Delta_pq - Pi_pq
    """

    nbf5 = np.shape(n)[0]

    h = 1 - n
    h_occ = h[no1:nbeta]
    n_vir = n[nbeta:]
    S_F = np.sum(h_occ)

    Delta = np.zeros((nbf5, nbf5))
    Pi = np.zeros((nbf5, nbf5))
    if S_F > 1.0:
        Delta, Pi, _, _, _, _, _ = _CJCKD4_sf_greater_than_one(n, no1, nbeta)
    else:
        S_F = max(S_F, 1e-7)
        T = (1 - S_F) / S_F
        R = np.outer(h_occ, n_vir) / S_F

        Delta[no1:nbeta, no1:nbeta] = np.outer(h_occ, h_occ)
        Delta[no1:nbeta, nbeta:] = T * np.outer(h_occ, n_vir)
        Delta[nbeta:, no1:nbeta] = T * np.outer(n_vir, h_occ)
        Delta[nbeta:, nbeta:] = np.outer(n_vir, n_vir)

        Pi[no1:nbeta, no1:nbeta] = -np.sqrt(np.outer(h_occ, h_occ))
        Pi[no1:nbeta, nbeta:] = -np.sqrt(np.outer(h_occ, n_vir) / S_F) * np.sqrt(
            np.subtract.outer(n[no1:nbeta], n_vir) + R
        )
        Pi[nbeta:, no1:nbeta] = -np.sqrt(np.outer(n_vir, h_occ) / S_F) * np.sqrt(
            -np.subtract.outer(n_vir, n[no1:nbeta]) + R.T
        )
        Pi[nbeta:, nbeta:] = np.sqrt(np.outer(n_vir, n_vir))

    cj12 = 2 * (np.outer(n, n) - Delta)
    ck12 = np.outer(n, n) - Delta - Pi

    return cj12, ck12


# @njit(parallel=True, cache=True)
def der_CJCKD4(n, ista, dn_dgamma, no1, ndoc, nalpha, nbeta, nv, nbf5, ndns, ncwo):
    """PNOF4 coefficients DC^J and DC^K that multiply J and K integrals

    dE/dgamma_g = 2\sum_p dn_p/dgamma_g H_p 
                  +\sum_{pq} dC^J_{pq}/dgamma_g J_{qp}
                  -\sum_{pq} dC^K_{pq}/dgamma_g K_{qp}

    T = (1-S_F)/S_F
    R_pq = h_p n_q/S_F; p \in occ, q \in vir

    dS_F/dx_g = - sum_p^F dn_p/dx_g
    dT/dx_g = -(dS_F/dx_g)/S_F^2
    dR_pq/dx_g = [(dh_p/dx_g n_q + h_p dn_q/dx_g) S_F - (h_p n_q) dS_F/dx_g ] / S_F^2

    dDelta_{pq}/dx_g = \begin{cases}
                 dh_p/dx_g h_q + h_p dh_q/dx_g                       & if p \in occ, q \in occ\\
                 dT/dx_g h_p n_q + T dh_p/dx_g n_q + T h_p dn_q/dx_g & if p \in occ, q \in vir\\
                 dT/dx_g n_p h_q + T dn_p/dx_g h_q + T n_p dh_q/dx_g & if p \in vir, q \in occ\\
                 dn_p/dx_g n_q + n_p dn_q/dx_g                       & if p \in vir, q \in vir\\
               \end{cases}

    dPi_{pq}/dx_g = \begin{cases}
      -1/2*(1/\sqrt{h_p} dh_p/dx_g \sqrt{h_q} + \sqrt{h_p} 1/\sqrt{h_q} dh_q/dx_g )  & if p \in occ, q \in occ\\
      -((1/2\sqrt{R_pq}) dR_pq/dx_g \sqrt{n_p - n_q + R_pq} + \sqrt{R_pq}(dn_p/dx_g - dn_q/dx_g + dR_pq/dx_g)/(2\sqrt{n_q-n_p+R_pq})) & if p \in occ, q \in vir\\
      -((1/2\sqrt{R_qp}) dR_qp/dx_g \sqrt{n_q - n_p + R_pq} + \sqrt{R_qp}(dn_q/dx_g - dn_p/dx_g + dR_qp/dx_g)/(2\sqrt{n_p-n_q+R_qp})) & if p \in vir, q \in occ\\
      1/2*(1/\sqrt{n_p} dn_p/dx_g \sqrt{n_q} + \sqrt{n_p} 1/\sqrt{n_q} dn_q/dx_g )  & if p \in vir, q \in vir\\
      \end{cases}

    """

    nbf5 = np.shape(n)[0]

    h = 1 - n
    dh_dgamma = -dn_dgamma
    occ = slice(no1, nbeta)
    vir = slice(nbeta, nbf5)

    S_F_raw = np.sum(h[occ])
    if S_F_raw > 1.0:
        _, _, F1, F2, G, FI, SUMF = _CJCKD4_sf_greater_than_one(n, no1, nbeta)
        RHc = 0.5
        D_G = np.zeros((nbf5, nv))
        D_G[occ] = (
            (1.0 - h[occ][:, None] / RHc)
            * np.exp(-h[occ][:, None] / RHc)
            * dh_dgamma[occ]
        )
        D_G[vir] = (
            (1.0 - n[vir][:, None] / RHc)
            * np.exp(-n[vir][:, None] / RHc)
            * dn_dgamma[vir]
        )

        SUMG = np.sum(G[vir])
        D_SUMG = np.sum(D_G[vir], axis=0)
        D_FI = (
            (1.0 - 2.0 * n)[:, None] * dn_dgamma
            + D_G * (G - SUMG)[:, None]
            + G[:, None] * (D_G - D_SUMG[None, :])
        )
        D_SUMF = np.sum(D_FI[vir], axis=0)
        if np.sum(FI[vir]) == 0.0:
            D_SUMF.fill(0.0)

        D_Delta = np.zeros((nbf5, nbf5, nv))
        D_Pi = np.zeros((nbf5, nbf5, nv))
        D_nn = np.zeros((nbf5, nbf5, nv))
        for k in range(nv):
            D_Delta[occ, occ, k] = np.outer(D_G[occ, k], G[occ]) + np.outer(
                G[occ], D_G[occ, k]
            )
            cross = (
                np.outer(D_FI[occ, k], FI[vir]) + np.outer(FI[occ], D_FI[vir, k])
            ) / SUMF
            cross -= np.outer(FI[occ], FI[vir]) * D_SUMF[k] / SUMF**2
            D_Delta[occ, vir, k] = cross
            D_Delta[vir, occ, k] = cross.T
            D_Delta[vir, vir, k] = np.outer(D_G[vir, k], G[vir]) + np.outer(
                G[vir], D_G[vir, k]
            )

            D_F1 = (
                np.outer(dn_dgamma[:, k], h)
                + np.outer(n, dh_dgamma[:, k])
                + D_Delta[:, :, k]
            )
            D_F2 = (
                np.outer(dh_dgamma[:, k], n)
                + np.outer(h, dn_dgamma[:, k])
                + D_Delta[:, :, k]
            )
            D_CK = 0.5 * np.sqrt(F1 * F2) * (
                np.divide(D_F1, F1, out=np.zeros_like(F1), where=np.abs(F1) > 0.0)
                + np.divide(D_F2, F2, out=np.zeros_like(F2), where=np.abs(F2) > 0.0)
            )
            D_CK[vir, vir] *= -1.0
            D_Pi[:, :, k] = -D_CK
            D_nn[:, :, k] = np.outer(dn_dgamma[:, k], n) + np.outer(n, dn_dgamma[:, k])

        # calcoccg multiplica por dos: aqui se almacena la mitad de la derivada completa.
        Dcj12r = D_nn - D_Delta
        Dck12r = 0.5 * (D_nn - D_Delta - D_Pi)
        return Dcj12r, Dck12r

    S_F = max(S_F_raw, 1e-7)
    D_S_F = np.zeros(nv)
    for k in prange(nv):
        D_S_F[k] = np.sum(dh_dgamma[occ, k])
    if S_F_raw <= 1e-7:
        D_S_F.fill(0.0)

    T = (1 - S_F) / S_F
    D_T = np.zeros(nv)
    for k in prange(nv):
        D_T[k] = -D_S_F[k] / S_F**2

    R = np.outer(h[occ], n[vir]) / S_F
    D_R = np.zeros((nbeta - no1, nbf5 - nbeta, nv))
    for k in prange(nv):
        D_R[:, :, k] = (
            (np.outer(dh_dgamma[occ, k], n[vir]) + np.outer(h[occ], dn_dgamma[vir, k])) * S_F
            - np.outer(h[occ], n[vir]) * D_S_F[k]
        ) / S_F**2

    D_Delta = np.zeros((nbf5, nbf5, nv))
    for k in prange(nv):
        D_Delta[occ, occ, k] = np.outer(dh_dgamma[occ, k], h[occ])
        D_Delta[occ, vir, k] = D_T[k] * np.outer(h[occ], n[vir]) + T * np.outer(
            dh_dgamma[occ, k], n[vir]
        )
        D_Delta[vir, occ, k] = T * np.outer(dn_dgamma[vir, k], h[occ])
        D_Delta[vir, vir, k] = np.outer(dn_dgamma[vir, k], n[vir])

    D_Pi = np.zeros((nbf5, nbf5, nv))
    for k in prange(nv):
        D_Pi[occ, occ, k] = -np.outer(
            1 / np.maximum(2 * np.sqrt(h[occ]), 1e-7) * dh_dgamma[occ, k], np.sqrt(h[occ])
        )
        D_Pi[occ, vir, k] = -(
            1 / np.maximum(2 * np.sqrt(R), 1e-7) * D_R[:, :, k] * np.sqrt(np.subtract.outer(n[occ], n[vir]) + R)
            + np.sqrt(R)
            * (np.subtract.outer(dn_dgamma[occ, k], dn_dgamma[vir, k]) + D_R[:, :, k])
            / np.maximum(2 * np.sqrt(np.subtract.outer(n[occ], n[vir]) + R), 1e-7)
        )
        D_Pi[vir, vir, k] = np.outer(
            1 / np.maximum(2 * np.sqrt(n[vir]), 1e-7) * dn_dgamma[vir, k], np.sqrt(n[vir])
        )

    Dcj12r = np.zeros((nbf5, nbf5, nv))
    Dck12r = np.zeros((nbf5, nbf5, nv))
    for k in prange(nv):
        Dcj12r[:, :, k] = 2 * (np.outer(dn_dgamma[:, k], n) - D_Delta[:, :, k])
        Dck12r[:, :, k] = np.outer(dn_dgamma[:, k], n) - D_Delta[:, :, k] - D_Pi[:, :, k]

    return Dcj12r, Dck12r


# CJCKD5
@njit(parallel=True, cache=True)
def CJCKD5(n, no1, ndoc, nsoc, nbeta, nalpha, ndns, ncwo):
    """PNOF5 coefficients C^J and C^K that multiply J and K integrals

    E = 2\sum_p n_pH_p + \sum_{pq} C^J_{pq}J_{qp} - \sum_{pq} C^K_{pq}K_{qp}

    C^J_{pq} = \begin{cases}
                 2 n_p n_q & if p \in \Omega_g, q \in \Omega_f,  g \neq g\\
                 0         & otherwise
               \end{cases}

    C^K_{pq} = \begin{cases}
                 n_p n_q        & if p \in \Omega_g, q \in \Omega_f,  g \neq g\\
                 \sqrt{n_p n_q} & if p,q \in \Omega_g ( (p \leq F, q > F) or (p > F, q \leq F) )\\
                -\sqrt{n_p n_q} & if p \neq q \in \Omega_g p,q > F \\
                 0              & otherwise
               \end{cases}
    """

    # Interpair Electron correlation #
    cj12 = 2 * np.outer(n, n)
    ck12 = np.outer(n, n)

    # Intrapair Electron Correlation

    if nsoc > 1:
        ck12[nbeta:nalpha, nbeta:nalpha] = 2 * np.outer(n[nbeta:nalpha], n[nbeta:nalpha])

    for l in prange(ndoc):
        ldx = no1 + l
        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - l - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:ndoc]

        cj12[ldx, ll:ul:ndoc] = 0
        cj12[ll:ul:ndoc, ldx] = 0

        cj12[ll:ul:ndoc, ll:ul:ndoc] = 0

        ck12[ldx, ll:ul:ndoc] = np.sqrt(n_strong * n_weak)
        ck12[ll:ul:ndoc, ldx] = np.sqrt(n_strong * n_weak)

        ck12[ll:ul:ndoc, ll:ul:ndoc] = -np.sqrt(np.outer(n_weak, n_weak))

    return cj12, ck12


@njit(parallel=True, cache=True)
def der_CJCKD5(n, ista, dn_dgamma, no1, ndoc, nalpha, nbeta, nv, nbf5, ndns, ncwo):

    # Interpair Electron correlation #

    Dcj12r = np.zeros((nbf5, nbf5, nv))
    Dck12r = np.zeros((nbf5, nbf5, nv))
    for k in prange(nv):
        Dcj12r[:, :, k] = 2 * np.outer(dn_dgamma[:, k], n)
        Dck12r[:, :, k] = np.outer(dn_dgamma[:, k], n)

    # Intrapair Electron Correlation

    for l in prange(ndoc):
        ldx = no1 + l

        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - l - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:ndoc]

        Dcj12r[ldx, ll:ul:ndoc, :nv] = 0
        Dcj12r[ll:ul:ndoc, ldx, :nv] = 0

        Dcj12r[ll:ul:ndoc, ll:ul:ndoc, :nv] = 0

        a = max(n_strong, 10**-15)
        b = n_weak.copy()
        b[b < 10**-15] = 10**-15

        for k in range(nv):
            dn_strong = dn_dgamma[ldx, k]
            dn_weak = dn_dgamma[ll:ul:ndoc, k]
            Dck12r[ldx, ll:ul:ndoc, k] = 1 / 2 * 1 / np.sqrt(a) * dn_strong * np.sqrt(n_weak)
            Dck12r[ll:ul:ndoc, ldx, k] = 1 / 2 * 1 / np.sqrt(b) * dn_weak * np.sqrt(n_strong)
            Dck12r[ll:ul:ndoc, ll:ul:ndoc, k] = -1 / 2 * np.outer(1 / np.sqrt(b) * dn_weak, np.sqrt(n_weak))

    return Dcj12r, Dck12r


# CJCKD7
@njit(parallel=True, cache=True)
def CJCKD7(n, ista, no1, ndoc, nsoc, nbeta, nalpha, ndns, ncwo):
    """PNOF7 coefficients C^J and C^K that multiply J and K integrals"""

    if ista == 0:
        fi = n * (1 - n)
        fi[fi <= 0] = 0
        fi = np.sqrt(fi)
    else:
        fi = 2 * n * (1 - n)

    # Interpair Electron correlation #

    cj12 = 2 * np.outer(n, n)
    ck12 = np.outer(n, n) + np.outer(fi, fi)

    # Intrapair Electron Correlation

    if nsoc > 1:
        ck12[nbeta:nalpha, nbeta:nalpha] = 2 * np.outer(n[nbeta:nalpha], n[nbeta:nalpha])

    for l in prange(ndoc):
        ldx = no1 + l
        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - l - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:ndoc]

        cj12[ldx, ll:ul:ndoc] = 0
        cj12[ll:ul:ndoc, ldx] = 0

        cj12[ll:ul:ndoc, ll:ul:ndoc] = 0

        ck12[ldx, ll:ul:ndoc] = np.sqrt(n_strong * n_weak)
        ck12[ll:ul:ndoc, ldx] = np.sqrt(n_strong * n_weak)

        ck12[ll:ul:ndoc, ll:ul:ndoc] = -np.sqrt(np.outer(n_weak, n_weak))

    return cj12, ck12


@njit(parallel=True, cache=True)
def der_CJCKD7(n, ista, dn_dgamma, no1, ndoc, nalpha, nbeta, nv, nbf5, ndns, ncwo):

    if ista == 0:
        fi = n * (1 - n)
        fi[fi <= 0] = 0
        fi = np.sqrt(fi)
    else:
        fi = 2 * n * (1 - n)

    dfi_dgamma = np.zeros((nbf5, nv))
    for i in prange(no1, nbf5):
        a = max(fi[i], 10**-15)
        for k in range(nv):
            if ista == 0:
                dfi_dgamma[i, k] = 1 / (2 * a) * (1 - 2 * n[i]) * dn_dgamma[i][k]
            else:
                dfi_dgamma[i, k] = 2 * (1 - 2 * n[i]) * dn_dgamma[i][k]

    # Interpair Electron correlation #

    Dcj12r = np.zeros((nbf5, nbf5, nv))
    Dck12r = np.zeros((nbf5, nbf5, nv))
    for k in prange(nv):
        Dcj12r[:, :, k] = 2 * np.outer(dn_dgamma[:, k], n)
        Dck12r[:, :, k] = np.outer(dn_dgamma[:, k], n) + np.outer(dfi_dgamma[:, k], fi)

    # Intrapair Electron Correlation

    for l in prange(ndoc):
        ldx = no1 + l

        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - l - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:ndoc]

        Dcj12r[ldx, ll:ul:ndoc, :nv] = 0
        Dcj12r[ll:ul:ndoc, ldx, :nv] = 0

        Dcj12r[ll:ul:ndoc, ll:ul:ndoc, :nv] = 0

        a = max(n_strong, 10**-15)
        b = n_weak.copy()
        b[b < 10**-15] = 10**-15

        for k in range(nv):
            dn_strong = dn_dgamma[ldx, k]
            dn_weak = dn_dgamma[ll:ul:ndoc, k]
            Dck12r[ldx, ll:ul:ndoc, k] = 1 / 2 * 1 / np.sqrt(a) * dn_strong * np.sqrt(n_weak)
            Dck12r[ll:ul:ndoc, ldx, k] = 1 / 2 * 1 / np.sqrt(b) * dn_weak * np.sqrt(n_strong)
            Dck12r[ll:ul:ndoc, ll:ul:ndoc, k] = -1 / 2 * np.outer(1 / np.sqrt(b) * dn_weak, np.sqrt(n_weak))

    return Dcj12r, Dck12r


# CJCKD8
@njit(parallel=True, cache=True)
def CJCKD8(n, no1, ndoc, nsoc, nbeta, nalpha, ndns, ncwo):
    """GNOF coefficients C^J and C^K that multiply J and K integrals"""

    h_cut = 0.02 * np.sqrt(2.0)
    n_d = np.zeros((len(n)))

    for i in prange(ndoc):
        idx = no1 + i
        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - i - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[idx]
        n_weak = n[ll:ul:ndoc]

        h = 1.0 - n_strong
        coc = h / h_cut
        arg = -(coc**2)
        F = np.exp(arg)  # ! Hd/Hole
        n_d[idx] = n_strong * F
        n_d[ll:ul:ndoc] = n_weak * F  # ROd = RO*Hd/Hole

    n_d12 = np.sqrt(n_d)
    fi = n * (1 - n)
    fi[fi <= 0] = 0
    fi = np.sqrt(fi)

    # Interpair Electron correlation #

    cj12 = 2 * np.outer(n, n)
    ck12 = np.outer(n, n)

    ck12[no1:nbeta, nalpha:] += np.outer(fi[no1:nbeta], fi[nalpha:])
    ck12[nalpha:, no1:nbeta] += np.outer(fi[nalpha:], fi[no1:nbeta])
    ck12[nalpha:, nalpha:] += np.outer(fi[nalpha:], fi[nalpha:])

    # Intrapair Electron Correlation

    if nsoc > 0:
        half = np.zeros((nsoc)) + 0.5
        ck12[no1:nbeta, nbeta:nalpha] += 0.5 * np.outer(fi[no1:nbeta], half)
        ck12[nbeta:nalpha, no1:nbeta] += 0.5 * np.outer(half, fi[no1:nbeta])
        ck12[nbeta:nalpha, nalpha:] += np.outer(half, fi[nalpha:])
        ck12[nalpha:, nbeta:nalpha] += np.outer(fi[nalpha:], half)

    if nsoc > 1:  # then
        ck12[nbeta:nalpha, nbeta:nalpha] = 0.5

    ck12[no1:nbeta, nalpha:] += np.outer(n_d12[no1:nbeta], n_d12[nalpha:]) - np.outer(n_d[no1:nbeta], n_d[nalpha:])
    ck12[nalpha:, no1:nbeta] += np.outer(n_d12[nalpha:], n_d12[no1:nbeta]) - np.outer(n_d[nalpha:], n_d[no1:nbeta])
    ck12[nalpha:, nalpha:] += -np.outer(n_d12[nalpha:], n_d12[nalpha:]) - np.outer(n_d[nalpha:], n_d[nalpha:])

    for l in prange(ndoc):
        ldx = no1 + l
        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - l - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:ndoc]

        cj12[ldx, ll:ul:ndoc] = 0
        cj12[ll:ul:ndoc, ldx] = 0

        cj12[ll:ul:ndoc, ll:ul:ndoc] = 0

        ck12[ldx, ll:ul:ndoc] = np.sqrt(n_strong * n_weak)
        ck12[ll:ul:ndoc, ldx] = np.sqrt(n_strong * n_weak)

        ck12[ll:ul:ndoc, ll:ul:ndoc] = -np.sqrt(np.outer(n_weak, n_weak))

    return cj12, ck12


@njit(parallel=True, cache=True)
def der_CJCKD8(n, dn_dgamma, no1, ndoc, nalpha, nbeta, nv, nbf5, ndns, ncwo, nsoc):

    h_cut = 0.02 * np.sqrt(2.0)
    n_d = np.zeros((len(n)))
    dn_d_dgamma = np.zeros((len(n), nv))
    dn_d12_dgamma = np.zeros((len(n), nv))

    for i in prange(ndoc):
        idx = no1 + i
        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - i - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[idx]
        n_weak = n[ll:ul:ndoc]
        dn_strong = dn_dgamma[idx, :]
        dn_weak = dn_dgamma[ll:ul:ndoc, :]

        h_idx = 1.0 - n[idx]
        coc = h_idx / h_cut
        arg = -(coc**2)
        F_idx = np.exp(arg)  # Hd/Hole
        n_d[idx] = n_strong * F_idx
        n_d[ll:ul:ndoc] = n_weak * F_idx  # n_d = RO*Hd/Hole
        dn_d_dgamma[idx, :] = F_idx * dn_strong * (1 - n_strong * (-2 * coc / h_cut))
        dn_d_dgamma[ll:ul:ndoc, :] = F_idx * (dn_weak - (-2 * coc / h_cut) * np.outer(n_weak, dn_strong))

    n_d12 = np.sqrt(n_d)
    for i in prange(nbf5):
        dn_d12_dgamma[i, :] = 0.5 * dn_d_dgamma[i, :] / max(n_d12[i], 1e-15)

    fi = n * (1 - n)
    fi[fi <= 0] = 0
    fi = np.sqrt(fi)

    dfi_dgamma = np.zeros((nbf5, nv))
    for i in prange(no1, nbf5):
        a = max(fi[i], 10**-15)
        for k in range(nv):
            dfi_dgamma[i, k] = 1 / (2 * a) * (1 - 2 * n[i]) * dn_dgamma[i][k]

    # Interpair Electron correlation #

    Dcj12r = np.zeros((nbf5, nbf5, nv))
    Dck12r = np.zeros((nbf5, nbf5, nv))
    for k in prange(nv):
        Dcj12r[:, :, k] = 2 * np.outer(dn_dgamma[:, k], n)
        Dck12r[:, :, k] = np.outer(dn_dgamma[:, k], n)

    for i in prange(nalpha, nbf5):
        Dck12r[no1:nbeta, i, :] += dfi_dgamma[no1:nbeta, :] * fi[i]
        Dck12r[i, no1:nbeta, :] += np.outer(fi[no1:nbeta], dfi_dgamma[i, :])
        Dck12r[i, nalpha:nbf5, :] += np.outer(fi[nalpha:nbf5], dfi_dgamma[i, :])

    if nsoc > 0:
        for i in prange(nbeta, nalpha):
            Dck12r[no1:nbeta, i, :] += 0.5 * dfi_dgamma[no1:nbeta, :] * 0.5
            Dck12r[nalpha:nbf5, i, :] += dfi_dgamma[nalpha:nbf5, :] * 0.5

    if nsoc > 1:
        Dck12r[nbeta:nalpha, nbeta:nalpha, :] = 0.0

    for i in prange(nalpha, nbf5):
        Dck12r[no1:nbeta, i, :] += dn_d12_dgamma[no1:nbeta, :] * n_d12[i] - dn_d_dgamma[no1:nbeta, :] * n_d[i]
        Dck12r[i, no1:nbeta, :] += np.outer(n_d12[no1:nbeta], dn_d12_dgamma[i, :]) - np.outer(
            n_d[no1:nbeta], dn_d_dgamma[i, :]
        )
        Dck12r[i, nalpha:nbf5, :] += -np.outer(n_d12[nalpha:nbf5], dn_d12_dgamma[i, :]) - np.outer(
            n_d[nalpha:nbf5], dn_d_dgamma[i, :]
        )

    # Intrapair Electron Correlation

    for l in prange(ndoc):
        ldx = no1 + l

        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = no1 + ndns + (ndoc - l - 1)
        ul = ll + ndoc * ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:ndoc]

        Dcj12r[ldx, ll:ul:ndoc, :nv] = 0
        Dcj12r[ll:ul:ndoc, ldx, :nv] = 0

        Dcj12r[ll:ul:ndoc, ll:ul:ndoc, :nv] = 0

        a = max(n_strong, 10**-15)
        b = n_weak.copy()
        b[b < 10**-15] = 10**-15

        for k in range(nv):
            dn_strong = dn_dgamma[ldx, k]
            dn_weak = dn_dgamma[ll:ul:ndoc, k]
            Dck12r[ldx, ll:ul:ndoc, k] = 1 / 2 * 1 / np.sqrt(a) * dn_strong * np.sqrt(n_weak)
            Dck12r[ll:ul:ndoc, ldx, k] = 1 / 2 * 1 / np.sqrt(b) * dn_weak * np.sqrt(n_strong)
            Dck12r[ll:ul:ndoc, ll:ul:ndoc, k] = -1 / 2 * np.outer(1 / np.sqrt(b) * dn_weak, np.sqrt(n_weak))

    return Dcj12r, Dck12r


def compute_2RDM(pp, n):

    norb = len(n)
    # PNOF5
    # Interpair Electron correlation #
    Id = np.identity(norb)

    inter = np.outer(n, n)
    intra = 0 * np.outer(n, n)

    # Intrapair Electron Correlation
    for l in prange(pp.ndoc):
        ldx = pp.no1 + l
        # inicio y fin de los orbitales acoplados a los fuertemente ocupados
        ll = pp.no1 + pp.ndns + (pp.ndoc - l - 1)
        ul = ll + pp.ndoc * pp.ncwo

        n_strong = n[ldx]
        n_weak = n[ll:ul:pp.ndoc]

        inter[ldx, ldx] = 0
        inter[ldx, ll:ul:pp.ndoc] = 0
        inter[ll:ul:pp.ndoc, ldx] = 0
        inter[ll:ul:pp.ndoc, ll:ul:pp.ndoc] = 0

        intra[ldx, ldx] = np.sqrt(n_strong * n_strong)
        intra[ldx, ll:ul:pp.ndoc] = -np.sqrt(n_strong * n_weak)
        intra[ll:ul:pp.ndoc, ldx] = -np.sqrt(n_strong * n_weak)
        intra[ll:ul:pp.ndoc, ll:ul:pp.ndoc] = np.sqrt(np.outer(n_weak, n_weak))

    for i in range(pp.nbeta, pp.nalpha):
        inter[i, i] = 0

    Daa = np.einsum("pq,pr,qt->pqrt", inter, Id, Id, optimize=True) - np.einsum(
        "pq,pt,qr->pqrt", inter, Id, Id, optimize=True
    )
    Dab = np.einsum("pq,pr,qt->pqrt", inter, Id, Id, optimize=True) + np.einsum(
        "pr,pq,rt->pqrt", intra, Id, Id, optimize=True
    )

    # PNOF7
    if pp.ipnof == 7 or pp.ipnof == 8:
        fi = n * (1 - n)
        fi[fi <= 0] = 0
        fi = np.sqrt(fi)
        Pi_s = np.outer(fi, fi)
        # Intrapair Electron Correlation
        for l in prange(pp.ndoc):
            ldx = pp.no1 + l
            # inicio y fin de los orbitales acoplados a los fuertemente ocupados
            ll = pp.no1 + pp.ndns + (pp.ndoc - l - 1)
            ul = ll + pp.ndoc * pp.ncwo

            Pi_s[ldx, ldx] = 0
            Pi_s[ldx, ll:ul:pp.ndoc] = 0
            Pi_s[ll:ul:pp.ndoc, ldx] = 0
            Pi_s[ll:ul:pp.ndoc, ll:ul:pp.ndoc] = 0
        for i in range(pp.nbeta, pp.nalpha):
            Pi_s[i, i] = 0

        inter2 = 0 * Pi_s.copy()
        inter2[pp.nbeta : pp.nalpha, pp.nbeta : pp.nalpha] = Pi_s[pp.nbeta : pp.nalpha, pp.nbeta : pp.nalpha]
        Pi_s[pp.nbeta : pp.nalpha, pp.nbeta : pp.nalpha] = 0

        Dab -= np.einsum("pq,pt,qr->pqrt", inter2, Id, Id, optimize=True)

        if pp.ipnof == 8:
            Pi_s[: pp.nbeta, : pp.nbeta] = 0
            Pi_s[: pp.nbeta, pp.nbeta : pp.nalpha] *= 0.5
            Pi_s[pp.nbeta : pp.nalpha, : pp.nbeta] *= 0.5

        Dab -= np.einsum("pr,pq,rt->pqrt", Pi_s, Id, Id, optimize=True)

        if pp.ipnof == 8:

            h_cut = 0.02 * np.sqrt(2.0)
            n_d = np.zeros((len(n)))

            for i in prange(pp.ndoc):
                idx = pp.no1 + i
                # inicio y fin de los orbitales acoplados a los fuertemente ocupados
                ll = pp.no1 + pp.ndns + (pp.ndoc - i - 1)
                ul = ll + pp.ndoc * pp.ncwo

                n_strong = n[idx]
                n_weak = n[ll:ul:pp.ndoc]

                h = 1.0 - n_strong
                coc = h / h_cut
                arg = -(coc**2)
                F = np.exp(arg)  # ! Hd/Hole
                n_d[idx] = n_strong * F
                n_d[ll:ul:pp.ndoc] = n_weak * F  # ROd = RO*Hd/Hole

            n_d12 = np.sqrt(n_d)

            inter = np.outer(n_d12, n_d12) - np.outer(n_d, n_d)
            inter2 = np.outer(n_d12, n_d12) + np.outer(n_d, n_d)
            # Intrapair Electron Correlation
            for l in prange(pp.ndoc):
                ldx = pp.no1 + l
                # inicio y fin de los orbitales acoplados a los fuertemente ocupados
                ll = pp.no1 + pp.ndns + (pp.ndoc - l - 1)
                ul = ll + pp.ndoc * pp.ncwo

                inter[ldx, ldx] = 0
                inter[ldx, ll:ul:pp.ndoc] = 0
                inter[ll:ul:pp.ndoc, ldx] = 0
                inter[ll:ul:pp.ndoc, ll:ul:pp.ndoc] = 0
                inter2[ldx, ldx] = 0
                inter2[ldx, ll:ul:pp.ndoc] = 0
                inter2[ll:ul:pp.ndoc, ldx] = 0
                inter2[ll:ul:pp.ndoc, ll:ul:pp.ndoc] = 0

            inter[pp.nbeta :, pp.nbeta :] = 0
            inter[: pp.nalpha, : pp.nalpha] = 0
            inter2[: pp.nalpha, :] = 0
            inter2[:, : pp.nalpha] = 0

            Pi_d = inter - inter2

            Dab -= np.einsum("pr,pq,rt->pqrt", Pi_d, Id, Id, optimize=True)

    return Daa, Dab


# Creamos un seleccionador de PNOF


def PNOFi_selector(n, p):
    if p.ipnof == 4:
        cj12, ck12 = CJCKD4(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo)
    if p.ipnof == 5:
        cj12, ck12 = CJCKD5(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo)
    if p.ipnof == 7:
        cj12, ck12 = CJCKD7(n, p.ista, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo)
    if p.ipnof == 8:
        cj12, ck12 = CJCKD8(n, p.no1, p.ndoc, p.nsoc, p.nbeta, p.nalpha, p.ndns, p.ncwo)

    return cj12, ck12


def der_PNOFi_selector(n, dn_dgamma, p):
    if p.ipnof == 4:
        Dcj12r, Dck12r = der_CJCKD4(
            n, p.ista, dn_dgamma, p.no1, p.ndoc, p.nalpha, p.nbeta, p.nv, p.nbf5, p.ndns, p.ncwo
        )
    if p.ipnof == 5:
        Dcj12r, Dck12r = der_CJCKD5(
            n, p.ista, dn_dgamma, p.no1, p.ndoc, p.nalpha, p.nbeta, p.nv, p.nbf5, p.ndns, p.ncwo
        )
    if p.ipnof == 7:
        Dcj12r, Dck12r = der_CJCKD7(
            n, p.ista, dn_dgamma, p.no1, p.ndoc, p.nalpha, p.nbeta, p.nv, p.nbf5, p.ndns, p.ncwo
        )
    if p.ipnof == 8:
        Dcj12r, Dck12r = der_CJCKD8(
            n, dn_dgamma, p.no1, p.ndoc, p.nalpha, p.nbeta, p.nv, p.nbf5, p.ndns, p.ncwo, p.nsoc
        )

    return Dcj12r, Dck12r


# @njit(cache=True)
def ocupacion(gamma, no1, ndoc, nalpha, nv, nbf5, ndns, ncwo, occ_method):
    """Code to get occupation numbers from parameters according to the choosen encoding"""

    if occ_method == "Trigonometric":
        n, dn_dgamma = ocupacion_trigonometric(gamma, no1, ndoc, nalpha, nv, nbf5, ndns, ncwo)
    elif occ_method == "Softmax":
        n, dn_dgamma = ocupacion_softmax(gamma, no1, ndoc, nalpha, nv, nbf5, ndns, ncwo)
    elif occ_method == "EBI":
        gamma = np.asarray(gamma, dtype=float)
        indices = pynof.ebi_variable_indices(no1, ndoc, ndns, nbf5)
        if gamma.size != indices.size or nv != indices.size:
            raise ValueError("EBI gamma and variable subspace sizes are inconsistent")
        n_variable, dn_variable = ocupacion_ebi(gamma, ndoc)
        n = np.zeros(nbf5)
        dn_dgamma = np.zeros((nbf5, nv))
        n[:no1] = 1.0
        n[no1 + ndoc : no1 + ndns] = 0.5
        n[indices] = n_variable
        dn_dgamma[indices, :] = dn_variable
    return n, dn_dgamma


@njit(cache=True)
def ocupacion_trigonometric(gamma, no1, ndoc, nalpha, nv, nbf5, ndns, ncwo):
    """Transform gammas to n according to the trigonometric
    parameterization of the occupation numbers"""

    if ndoc > 0 and ncwo < 1:
        raise ValueError("ncwo must be >= 1 when ndoc > 0")
    n = np.zeros((nbf5))
    dn_dgamma = np.zeros((nbf5, nv))
    dni_dgammai = np.zeros((nbf5))

    n[0:no1] = 1  # [1,no1]

    n[no1 : no1 + ndoc] = 1 / 2 * (1 + np.cos(gamma[:ndoc]) ** 2)  # (no1,no1+ndoc]
    dni_dgammai[no1 : no1 + ndoc] = -1 / 2 * np.sin(2 * gamma[:ndoc])
    for i in range(ndoc):
        # dn_g/dgamma_g
        dn_dgamma[no1 + i, i] = dni_dgammai[no1 + i]

    n[no1 + ndoc : no1 + ndns] = 0.5  # (no1+ndoc,no1+ndns]
    h = 1 - n
    for i in range(ndoc):
        ll_n = no1 + ndns + (ndoc - i - 1)
        ul_n = ll_n + ndoc * ncwo
        n_pi = n[ll_n:ul_n:ndoc]
        ll_gamma = ndoc + (ndoc - i - 1)
        ul_gamma = ll_gamma + ndoc * (ncwo - 1)
        gamma_pi = gamma[ll_gamma:ul_gamma:ndoc]

        # n_pi
        n_pi[:] = h[no1 + i]
        for kw in range(ncwo - 1):
            n_pi[kw] *= np.sin(gamma_pi[kw]) ** 2
            n_pi[kw + 1 :] *= np.cos(gamma_pi[kw]) ** 2

        # dn_pi/dgamma_g
        dn_pi_dgamma_g = dn_dgamma[ll_n:ul_n:ndoc, i]
        dn_pi_dgamma_g[:] = -dni_dgammai[no1 + i]
        for kw in range(ncwo - 1):
            dn_pi_dgamma_g[kw] *= np.sin(gamma_pi[kw]) ** 2
            dn_pi_dgamma_g[kw + 1 :] *= np.cos(gamma_pi[kw]) ** 2

        # dn_pi/dgamma_pj (j<i)
        dn_pi_dgamma_pj = dn_dgamma[ll_n:ul_n:ndoc, ll_gamma:ul_gamma:ndoc]
        for jw in range(ncwo - 1):
            dn_pi_dgamma_pj[jw + 1 :, jw] = n[no1 + i] - 1
            for kw in range(jw):
                dn_pi_dgamma_pj[jw + 1 :, jw] *= np.cos(gamma_pi[kw]) ** 2
            dn_pi_dgamma_pj[jw + 1 :, jw] *= np.sin(2 * gamma_pi[jw])
            for kw in range(jw + 1, ncwo - 1):
                dn_pi_dgamma_pj[kw, jw] *= np.sin(gamma_pi[kw]) ** 2
                dn_pi_dgamma_pj[kw + 1 :, jw] *= np.cos(gamma_pi[kw]) ** 2

        # dn_pi/dgamma_i
        for jw in range(ncwo - 1):
            dn_pi_dgamma_pj[jw, jw] = 1 - n[no1 + i]
        for kw in range(ncwo - 1):
            dn_pi_dgamma_pj[kw, kw] *= np.sin(2 * gamma_pi[kw])
            for lw in range(kw + 1, ncwo - 1):
                dn_pi_dgamma_pj[lw, lw] *= np.cos(gamma_pi[kw]) ** 2

    return n, dn_dgamma


@njit(cache=True)
def ocupacion_softmax(x, no1, ndoc, nalpha, nv, nbf5, ndns, ncwo):
    """Transform gammas to n according to the softmax
    parameterization of the occupation numbers"""

    if ndoc > 0 and ncwo < 1:
        raise ValueError("ncwo must be >= 1 when ndoc > 0")
    n = np.zeros((nbf5))
    dn_dx = np.zeros((nbf5, nv))

    n[:no1] = 1.0
    n[no1 + ndoc : no1 + ndns] = 0.5  # (no1+ndoc,no1+ndns]
    exp_x = np.exp(x)

    for i in range(ndoc):
        g = no1 + i
        ll = no1 + ndns + (ndoc - i - 1)
        ul = ll + ndoc * ncwo
        n_pi = n[ll:ul:ndoc]

        ll_x = (ndoc -i - 1)
        ul_x = ll_x + ndoc * ncwo
        dn_g_dx_pi = dn_dx[g, ll_x:ul_x:ndoc]
        dn_pi_dx_pi = dn_dx[ll:ul:ndoc, ll_x:ul_x:ndoc]

        exp_x_pi = exp_x[ll_x:ul_x:ndoc]

        den = 1 + np.sum(exp_x_pi)

        n[g] = 1 / den
        n_pi[:] = exp_x_pi / den

        dn_g_dx_pi[:] = -n[g] * n_pi
        dn_pi_dx_pi[:, :] = -np.outer(n_pi, n_pi)

        for j in range(ncwo):
            dn_pi_dx_pi[j, j] += n_pi[j]

    return n, dn_dx


def _ebi_occupations(x, mu):
    return 0.5 * (1.0 + erf(x + mu))


def _ebi_chemical_potential(x, N):
    """Solve sum_p n_p(mu) = N with a checked, bracketed root."""
    if not 0.0 <= N <= x.size:
        raise ValueError("EBI electron target must be between zero and the variable count")
    if N == 0.0 or N == x.size:
        return None

    def deviation(mu):
        return np.sum(_ebi_occupations(x, mu)) - N

    lower = -1.0 - np.max(np.abs(x))
    upper = 1.0 + np.max(np.abs(x))
    while deviation(lower) > 0.0 or deviation(upper) < 0.0:
        lower *= 2.0
        upper *= 2.0
        if max(abs(lower), abs(upper)) > 1e6:
            raise RuntimeError("Could not bracket the EBI chemical potential")
    mu = brentq(deviation, lower, upper, xtol=1e-13, rtol=1e-14)
    if not np.isfinite(mu) or abs(deviation(mu)) > 1e-11 * max(1.0, N):
        raise RuntimeError("EBI chemical potential solve did not satisfy the sum rule")
    return mu


def ocupacion_ebi(x, N):
    """Map EBI variables to occupations and their exact constrained Jacobian."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("EBI variables must be a finite, nonempty one-dimensional array")

    mu = _ebi_chemical_potential(x, N)
    if mu is None:
        n = np.full(x.size, N / x.size)
        return n, np.zeros((x.size, x.size))

    shifted = x + mu
    n = _ebi_occupations(x, mu)
    weights = np.exp(-(shifted**2)) / np.sqrt(np.pi)
    denominator = np.sum(weights)
    if not np.isfinite(denominator) or denominator == 0.0:
        raise RuntimeError("EBI chemical potential produced a singular Jacobian")

    dmu_dx = -weights / denominator
    D_n_x = weights[:, None] * dmu_dx[None, :]
    D_n_x[np.diag_indices(x.size)] += weights
    return n, D_n_x


def calce(n, cj12, ck12, J_MO, K_MO, H_core, p):

    E = 0

    # 2H + J
    E = E + 2 * np.einsum("i,i", n, H_core, optimize=True)
    E = E + np.einsum("i,i", n[: p.nbeta], np.diagonal(J_MO)[: p.nbeta], optimize=True)
    E = E + np.einsum("i,i", n[p.nalpha : p.nbf5], np.diagonal(J_MO)[p.nalpha : p.nbf5], optimize=True)

    # C^J JMO
    np.fill_diagonal(cj12, 0)  # Remove diag.
    E = E + np.einsum("ij,ji->", cj12, J_MO, optimize=True)  # sum_ij

    # C^K KMO
    np.fill_diagonal(ck12, 0)  # Remove diag.
    E = E - np.einsum("ij,ji->", ck12, K_MO, optimize=True)  # sum_ij

    return E


def calcocce(gamma, J_MO, K_MO, H_core, p):

    n, dn_dgamma = ocupacion(gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method)
    cj12, ck12 = PNOFi_selector(n, p)

    E = calce(n, cj12, ck12, J_MO, K_MO, H_core, p)

    return E


def calcoccg(gamma, J_MO, K_MO, H_core, p):

    grad = np.zeros((p.nv))

    n, dn_dgamma = ocupacion(gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method)
    Dcj12r, Dck12r = der_PNOFi_selector(n, dn_dgamma, p)

    # dn_dgamma (2H+J)
    grad += np.einsum("ik,i->k", dn_dgamma, 2 * H_core + np.diagonal(J_MO), optimize=True)

    # 2 dCJ_dgamma J_MO
    diag = np.diag_indices(p.nbf5)
    Dcj12r[diag] = 0
    grad += 2 * np.einsum("ijk,ji->k", Dcj12r, J_MO, optimize=True)

    # -2 dCK_dgamma K_MO
    diag = np.diag_indices(p.nbf5)
    Dck12r[diag] = 0
    grad -= 2 * np.einsum("ijk,ji->k", Dck12r, K_MO, optimize=True)

    return grad


def calcorbe(y, n, cj12, ck12, C, H, I, b_mnl, p):

    Cnew = pynof.rotate_orbital(y, C, p)

    J_MO, K_MO, H_core = pynof.computeJKH_MO(Cnew, H, I, b_mnl, p)

    E = calce(n, cj12, ck12, J_MO, K_MO, H_core, p)

    return E


def calcorbg(y, n, cj12, ck12, C, H, I, b_mnl, p):

    Cnew = pynof.rotate_orbital(y, C, p)

    elag, Hmat = pynof.computeLagrange2(n, cj12, ck12, Cnew, H, I, b_mnl, p)

    grad = 4 * (elag - elag.T)

    grads = np.zeros((p.nvar))

    k = 0
    for i in range(p.nbf5):
        for j in range(i + 1, p.nbf):
            grads[k] = grad[i, j]
            k += 1
    grad = grads

    return grad


def calcorbeg(y, n, cj12, ck12, C, H, I, b_mnl, p):

    Cnew = pynof.rotate_orbital(y, C, p)

    elag, Hmat = pynof.computeLagrange2(n, cj12, ck12, Cnew, H, I, b_mnl, p)

    grad = 4 * (elag - elag.T)

    grads = np.zeros((int(p.nbf * (p.nbf - 1) / 2) - int(p.no0 * (p.no0 - 1) / 2)))

    k = 0
    for i in range(p.nbf5):
        for j in range(i + 1, p.nbf):
            grads[k] = grad[i, j]
            k += 1
    grad = grads

    E = np.einsum("ii", elag[: p.nbf5, : p.nbf5], optimize=True)
    E = E + np.einsum("i,ii", n[: p.nbf5], Hmat[: p.nbf5, : p.nbf5], optimize=True)

    return E, grad
