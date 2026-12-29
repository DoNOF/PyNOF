from contextlib import nullcontext, redirect_stdout
from io import StringIO

import numpy as np
from scipy.linalg import eigh
from time import time
import pynof


def _configure_ebi(p):
    """Configure full-space EBI for closed-shell PNOF0, PNOF1, PNOF2, PNOF3 and PNOF4."""
    if p.ipnof not in (0, 1, 2, 3, 4):
        raise ValueError("EBI is only implemented for PNOF0, PNOF1, PNOF2, PNOF3 and PNOF4")
    if p.nsoc != 0:
        raise ValueError("EBI currently supports only closed-shell calculations")

    nv = p.nbf - p.no1
    if p.no1 < 0 or p.no1 + p.ndoc != p.nbeta or p.nbeta != p.nalpha:
        raise ValueError("EBI requires consistent NO1, NDOC and NSOC subspaces")
    if not 0 < p.ndoc < nv:
        raise ValueError("EBI requires active strong and virtual orbitals")

    p.validate_orbital_counts()
    p.ndns = p.ndoc
    p.nbf5 = p.nbf
    p.no0 = 0
    p.nv = nv
    p.nac = nv
    p.ncwo = 0
    p.nvar = p.nbf * (p.nbf - 1) // 2


def compute_energy(
    mol,
    p=None,
    C=None,
    n=None,
    fmiug0=None,
    guess="HF",
    nofmp2=False,
    mbpt=False,
    gradients=False,
    printmode=True,
    ekt=False,
    mulliken_pop=False,
    lowdin_pop=False,
    m_diagnostic=False,
    perturb=False,
    erpa=False,
    iter_erpa=0,
    dipole=True,
):
    """Compute Natural Orbital Functional single point energy"""

    if p.ipnof not in (0, 1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError(f"Unsupported PNOF{p.ipnof}")
    if p.ipnof in (0, 1, 2, 3, 4, 6) and p.nsoc != 0:
        raise ValueError(f"PNOF{p.ipnof} currently supports only closed-shell calculations")

    if p.occ_method == "EBI":
        _configure_ebi(p)
        if guess == "HFIDr":
            raise ValueError("EBI does not support the pair-based HFIDr guess")
        if nofmp2 or mbpt or erpa or iter_erpa > 0:
            raise ValueError("EBI does not support pair-based post-processing")
    else:
        if p.ipnof in (0, 1, 2, 3):
            raise ValueError("PNOF0, PNOF1, PNOF2 and PNOF3 require occ_method='EBI'")
        if p.occ_method not in ("Softmax", "Trigonometric"):
            raise ValueError(f"Unknown occupation method: {p.occ_method}")
        if p.ipnof == 6 and (nofmp2 or mbpt or erpa or iter_erpa > 0):
            raise ValueError("PNOF6 does not support pair-based post-processing")
        p.validate_active_space()
    if p.orb_method == "ID" or guess == "HFIDr":
        fmiug0 = pynof.validate_fmiug0(fmiug0, p.nbf)
    t1 = time()

    wfn = p.wfn
    S, T, V, H, I, b_mnl, Dipole = pynof.compute_integrals(wfn, mol, p)

    if printmode:
        print("Number of basis functions                   (NBF)    =", p.nbf)
        if p.RI:
            print("Number of auxiliary basis functions         (NBFAUX) =", p.nbfaux)
        print("Inactive Doubly occupied orbitals up to     (NO1)    =", p.no1)
        print("No. considered Strongly Doubly occupied MOs (NDOC)   =", p.ndoc)
        print("No. considered Strongly Singly occupied MOs (NSOC)   =", p.nsoc)
        if p.occ_method != "EBI":
            print("No. of Weakly occ. per St. Doubly occ.  MOs (NCWO)   =", p.ncwo)
        print("Dimension of the Nat. Orb. subspace         (NBF5)   =", p.nbf5)
        print("No. of electrons                                     =", p.ne)
        print("Multiplicity                                         =", p.mul)
        print("")

    # Nuclear Energy
    E_nuc = mol.nuclear_repulsion_energy()

    # Guess de MO (C)
    if C is None:
        if guess == "Core" or guess == None:
            Eguess, C = eigh(H, S)  # (HC = SCe)
        elif guess == "HFIDr":
            Eguess, Cguess = eigh(H, S)
            EHF, C, fmiug0guess = pynof.hfidr(Cguess, H, I, b_mnl, E_nuc, p, printmode)
            if fmiug0 is None:
                fmiug0 = fmiug0guess
        else:
            EHF, C = pynof.run_hf(wfn, guess, printmode)
    else:
        guess = None
    C = pynof.check_ortho(C, S, p, printmode)

    # Guess Occupation Numbers (n)
    if n is None:
        if p.occ_method == "Trigonometric":
            gamma = pynof.compute_gammas_trigonometric(p.ndoc, p.ncwo)
        if p.occ_method == "Softmax":
             #p.nv = p.nbf5 - p.no1 - p.nsoc
            gamma = pynof.compute_gammas_softmax(p.ndoc, p.ncwo)
        if p.occ_method == "EBI":
            gamma = pynof.compute_gammas_ebi(p.ndoc, p.nbf, p.no1, p.nsoc)
    else:
        if p.occ_method == "Trigonometric":
            gamma = pynof.n_to_gammas_trigonometric(n, p.no1, p.ndoc, p.ndns, p.ncwo)
        if p.occ_method == "Softmax":
            gamma = pynof.n_to_gammas_softmax(n, p.no1, p.ndoc, p.ndns, p.ncwo)
        if p.occ_method == "EBI":
            gamma = pynof.n_to_gammas_ebi(
                n,
                p.no1,
                p.ndoc,
                p.ndns,
                enforce_strong_virtual=p.ipnof in (0, 1, 2, 3),
            )

    elag = np.zeros((p.nbf, p.nbf))

    E_occ, nit_occ, success_occ, gamma, n, cj12, ck12 = pynof.occoptr(gamma, C, H, I, b_mnl, p)

    iloop = 0
    itlim = 0
    E, E_old, E_diff = 9999, 9999, 9999
    E_diff_id = None
    converged = False
    E_old = pynof.ENERGY1r(C, n, H, I, b_mnl, cj12.copy(), ck12.copy(), p)[0]
    Estored, Cstored, gammastored = 0, 0, 0
    last_iter = 0

    if printmode:
        print("")
        print("PNOF{} Calculation ({}/{} Optimization)".format(p.ipnof, p.orb_method, p.occ_method))
        print("==================")
        print("")
        print(
            "{:^7} {:^7}  {:^7}  {:^14} {:^14} {:^14}   {:^6}   {:^6} {:^6} {:^6}".format(
                "Nitext", "Nit_orb", "Nit_occ", "Eelec", "Etot", "Ediff", "Grad_orb", "Grad_occ", "Conv Orb", "Conv Occ"
            )
        )
    for i_ext in range(p.maxit):
        # orboptr
        # t1 = time()
        if p.orb_method == "ID":
            E_orb, C, nit_orb, success_orb, itlim, fmiug0 = pynof.orboptr(
                C, n, H, I, b_mnl, cj12, ck12, i_ext, itlim, fmiug0, p, printmode, E_diff_id
            )
        if p.orb_method == "Rotations":
            E_orb, C, nit_orb, success_orb = pynof.orbopt_rotations(gamma, C, H, I, b_mnl, p)
        if p.orb_method == "ADAM":
            E_orb, C, nit_orb, success_orb = pynof.orbopt_adam(gamma, C, H, I, b_mnl, p)
        # t2 = time()

        # occopt
        E_occ, nit_occ, success_occ, gamma, n, cj12, ck12 = pynof.occoptr(gamma, C, H, I, b_mnl, p)
        # t3 = time()
        # print("t_orb: {:3.1e} t_occ: {:3.1e}".format(t2-t1,t3-t2))
        if p.occ_method == "Softmax":
            C, gamma, perm = pynof.order_occupations_softmax(
                C, gamma, H, I, b_mnl, p, return_permutation=True
            )
            n = n[perm[: n.size]]
            if fmiug0 is not None:
                fmiug0 = fmiug0[perm[: fmiug0.size]]
            cj12, ck12 = pynof.PNOFi_selector(n, p)

        E = E_occ if p.ndoc > 0 and not p.freeze_occ else E_orb
        E_diff = E - E_old
        E_old = E
        # Variacion externa medida; None solo antes de la primera iteracion.
        if p.orb_method == "ID":
            E_diff_id = E_diff

        y = np.zeros((p.nvar))
        grad_orb = pynof.calcorbg(y, n, cj12, ck12, C, H, I, b_mnl, p)
        J_MO, K_MO, H_core = pynof.computeJKH_MO(C, H, I, b_mnl, p)
        grad_occ = pynof.calcoccg(gamma, J_MO, K_MO, H_core, p)
        if printmode:
            print(
                "{:6d} {:6d} {:6d}   {:14.8f} {:14.8f} {:15.8f}      {:3.1e}    {:3.1e}   {}   {}".format(
                    i_ext,
                    nit_orb,
                    nit_occ,
                    E,
                    E + E_nuc,
                    E_diff,
                    np.linalg.norm(grad_orb),
                    np.linalg.norm(grad_occ),
                    success_orb,
                    success_occ,
                )
            )

        if p.orb_method == "ID":
            converged_orb = (
                i_ext > 0
                and success_orb
                and E_diff_id is not None
                and abs(E_diff_id) < p.threshe
            )
            if converged_orb:
                # El residual debe corresponder a las ocupaciones actualizadas.
                _, _, _, maxdiff = pynof.ENERGY1r(
                    C, n, H, I, b_mnl, cj12.copy(), ck12.copy(), p
                )
                converged_orb = maxdiff < p.threshl
        else:
            # success_orb corresponds to the occupations before occoptr.
            converged_orb = np.linalg.norm(grad_orb) < 1e-3
        if converged_orb and (success_occ or np.linalg.norm(grad_occ) < 1e-3):

            if perturb and E - Estored < -1e-4:
                y = np.zeros((p.nvar))
                grad_orb = pynof.calcorbg(y, n, cj12, ck12, C, H, I, b_mnl, p)
                J_MO, K_MO, H_core = pynof.computeJKH_MO(C, H, I, b_mnl, p)
                grad_occ = pynof.calcoccg(gamma, J_MO, K_MO, H_core, p)
                if printmode:
                    print("Increasing Gradient")
                last_iter = i_ext
                Estored, Cstored, gammastored = E, C.copy(), gamma.copy()
                C, gamma = pynof.perturb_solution(C, gamma, grad_orb, grad_occ, p)
            else:
                if printmode:
                    print("Solution does not improve anymore")
                if Estored < E:
                    E, C, gamma = Estored, Cstored, gammastored
                converged = True
                break

    if not converged:
        raise RuntimeError(
            f"La optimización {p.orb_method} no convergió en {p.maxit} iteraciones externas"
        )

    n, dR = pynof.ocupacion(
        gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.occ_method, p.ipnof
    )
    cj12, ck12 = pynof.PNOFi_selector(n, p)
    E, elag, sumdiff, maxdiff = pynof.ENERGY1r(C, n, H, I, b_mnl, cj12, ck12, p)
    if printmode:
        print("\nLagrage sumdiff {:3.1e} maxfdiff {:3.1e}".format(sumdiff, maxdiff))

    if p.ipnof > 4:
        C, n, elag, perm = pynof.order_subspaces(
            C, n, elag, H, I, b_mnl, p, return_permutation=True
        )
        if fmiug0 is not None:
            fmiug0 = fmiug0[perm[: fmiug0.size]]
        cj12, ck12 = pynof.PNOFi_selector(n, p)

    if dipole:
        _, _, mu_total = pynof.compute_dipole(mol, n, C, Dipole, p)

    if p.orb_method == "ID" or p.orb_method == "ADAM":
        np.save(p.title + "_fmiug0.npy", np.array([]) if fmiug0 is None else fmiug0)

    np.save(p.title + "_C.npy", C)
    np.save(p.title + "_n.npy", n)

    if printmode:
        print("")
        print("RESULTS OF THE OCCUPATION OPTIMIZATION")
        print("========================================")

        e_val = elag[np.diag_indices(p.nbf5)]
        print(" {:^3}    {:^9}   {:>12}".format("Idx", "n", "E (Hartree)"))
        for i in range(p.nbeta):
            print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, 2 * n[i], e_val[i]))
        for i in range(p.nbeta, p.nalpha):
            print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, 2 * n[i], e_val[i]))
        for i in range(p.nalpha, p.nbf5):
            print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, 2 * n[i], e_val[i]))

        print("")

        if dipole:
            pynof.print_dipole(mu_total)

        print("----------------")
        print(" Final Energies ")
        print("----------------")

        if guess == "HF" or guess == "HFIDr":
            print("       HF Total Energy = {:15.7f}".format(E_nuc + EHF))
        print("Final NOF Total Energy = {:15.7f}".format(E_nuc + E))
        if guess == "HF" or guess == "HFIDr":
            print("    Correlation Energy = {:15.7f}".format(E - EHF))
        print("")
        print("")

    E_t = E_nuc + E

    pynof.fchk(p.title, wfn, mol, "Energy", E_t, elag, n, C, p)

    t2 = time()
    if printmode:
        print("Elapsed Time: {:10.2f} (Seconds)".format(t2 - t1))

    postprocessing_context = (
        nullcontext() if printmode else redirect_stdout(StringIO())
    )
    with postprocessing_context:
        if nofmp2:
            pynof.nofmp2(n, C, H, I, b_mnl, E_nuc, p)

        if mbpt:
            pynof.mbpt(n, C, H, I, b_mnl, Dipole, E_nuc, E, p)

        if ekt:
            pynof.ext_koopmans(p, elag, n, C=C, S=S)

        if mulliken_pop:
            pynof.mulliken_pop(p, wfn, n, C, S)

        if lowdin_pop:
            pynof.lowdin_pop(p, wfn, n, C, S)

        if m_diagnostic:
            pynof.M_diagnostic(p, n)

        if erpa:
            pynof.ERPA(wfn, mol, n, C, H, I, b_mnl, cj12, ck12, elag, p)

        if iter_erpa > 0:
            pynof.iterative_ERPA0(wfn, mol, n, C, H, I, b_mnl, cj12, ck12, elag, iter_erpa, p)

    if gradients:
        grad = pynof.compute_geom_gradients(wfn, mol, n, C, cj12, ck12, elag, p)
        return E_t, C, n, fmiug0, grad.flatten()
    else:
        return E_t, C, n, fmiug0
