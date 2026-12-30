import numpy as np

from .pyscf_interface import _validate_calculation_mol, as_pyscf_mol


_DEBYE_PER_AU = 2.54174


def _fchk_shell_order(angular_momentum, cart):
    """Return PySCF-to-Gaussian indices for one contracted shell."""
    if cart:
        if angular_momentum <= 1:
            return np.arange((angular_momentum + 1) * (angular_momentum + 2) // 2)
        if angular_momentum == 2:
            return np.array([0, 3, 5, 1, 2, 4])
        if angular_momentum == 3:
            return np.array([0, 6, 9, 3, 1, 2, 5, 8, 7, 4])
        # Gaussian orders l >= 4 by increasing lx and ly, the reverse of PySCF.
        count = (angular_momentum + 1) * (angular_momentum + 2) // 2
        return np.arange(count - 1, -1, -1)

    count = 2 * angular_momentum + 1
    if angular_momentum <= 1:
        return np.arange(count)

    # Gaussian spherical order is m = 0, +1, -1, +2, -2, ...;
    # PySCF uses m = -l, ..., +l.
    order = [angular_momentum]
    for m in range(1, angular_momentum + 1):
        order.extend((angular_momentum + m, angular_momentum - m))
    return np.asarray(order)


def _fchk_ao_order(mol):
    """Return PySCF AO indices in the Gaussian FCHK order for every shell."""
    order = []
    offset = 0
    for shell in range(mol.nbas):
        shell_order = _fchk_shell_order(mol.bas_angular(shell), mol.cart)
        for _ in range(mol.bas_nctr(shell)):
            order.extend(offset + shell_order)
            offset += len(shell_order)
    return np.asarray(order, dtype=int)


def _fchk_coefficients(C, wfn):
    """Convert PySCF coefficients to Gaussian FCHK AO order and normalization."""
    mol = as_pyscf_mol(wfn)
    if mol.cart:
        normalization = np.sqrt(np.diag(mol.intor_symmetric("int1e_ovlp")))
        C = normalization[:, None] * C
    return C[_fchk_ao_order(mol), :]


def print_dipole(mu_total):
    """Print the dipole norm in Debye and its components in atomic units."""
    norm = np.linalg.norm(mu_total)
    print("----------------")
    print(" Dipole Moment ")
    print("----------------")
    print(
        "{:15.10f} Debye [{:15.10f} ({:15.10f}, {:15.10f}, {:15.10f})]".format(
            norm * _DEBYE_PER_AU, norm, *mu_total
        )
    )
    print("")


def fchk(filename, wfn, mol, jobtype, E_t, elag, n, C, p):

    _validate_calculation_mol(as_pyscf_mol(wfn))
    C_new = _fchk_coefficients(C, wfn)

    f = open(filename + ".fchk", "w")

    print("{}".format(filename), file=f)
    if p.ista == 0:
        print("{} PNOF{} {}".format(jobtype, p.ipnof, wfn.basisset().blend()), file=f)
    else:
        print("{} PNOF{}s {}".format(jobtype, p.ipnof, wfn.basisset().blend()), file=f)
    print("Number of atoms                            I           {:6d}".format(p.natoms), file=f)
    print("Charge                                     I           {:6d}".format(p.charge), file=f)
    print("Multiplicity                               I           {:6d}".format(p.mul), file=f)
    print("Number of electrons                        I           {:6d}".format(p.ne), file=f)
    print("Number of alpha electrons                  I           {:6d}".format(p.nalpha), file=f)
    print("Number of beta electrons                   I           {:6d}".format(p.nbeta), file=f)
    print("Number of basis functions                  I           {:6d}".format(p.nbf), file=f)
    print("Number of independent functions            I           {:6d}".format(p.nbf5), file=f)
    print("Number of contracted shells                I           {:6d}".format(wfn.basisset().nshell()), file=f)
    print("Highest angular momentum                   I           {:6d}".format(wfn.basisset().max_am()), file=f)
    print(
        "Largest degree of contraction              I           {:6d}".format(wfn.basisset().max_nprimitive()), file=f
    )
    print("Number of primitive shells                 I           {:6d}".format(wfn.basisset().nprimitive()), file=f)
    #    print("Virial Ratio                               R                {}".format(p.natoms),file=f)
    #    print("SCF Energy                                 R                {}".format(p.natoms),file=f)
    print("Atomic numbers                             I   N=      {:6d}".format(p.natoms), file=f)
    for i in range(p.natoms):
        Z = mol.Z(i)
        print(" {:11d}".format(int(Z)), end="", file=f)
        if (i + 1) % 6 == 0 or i + 1 == p.natoms:
            print("", file=f)
    print("Nuclear Charges                            R   N=      {:6d}".format(p.natoms), file=f)
    for i in range(p.natoms):
        Z = mol.Z(i)
        print(" {: .8e}".format(Z), end="", file=f)
        if (i + 1) % 6 == 0 or i + 1 == p.natoms:
            print("", file=f)
    print("Current cartesian coordinates              R   N=      {:6d}".format(p.natoms * 3), file=f)
    coord, mass, symbols, Z, key = wfn.molecule().to_arrays()
    idata = 0
    for xyz in coord:
        for ixyz in range(3):
            idata += 1
            print(" {: .8e}".format(xyz[ixyz]), end="", file=f)
            if idata % 5 == 0 or idata == p.natoms * 3:
                print("", file=f)
    print("Shell types                                I   N=      {:6d}".format(wfn.basisset().nshell()), file=f)
    for ishell in range(wfn.basisset().nshell()):
        if wfn.basisset().has_puream() and wfn.basisset().shell(ishell).am > 1:
            print(" {:11d}".format(-1 * wfn.basisset().shell(ishell).am), end="", file=f)
        else:
            print(" {:11d}".format(wfn.basisset().shell(ishell).am), end="", file=f)
        if (ishell + 1) % 6 == 0 or ishell + 1 == wfn.basisset().nshell():
            print("", file=f)
    print("Number of primitives per shell             I   N=      {:6d}".format(wfn.basisset().nshell()), file=f)
    for ishell in range(wfn.basisset().nshell()):
        print(" {:11d}".format(wfn.basisset().shell(ishell).nprimitive), end="", file=f)
        if (ishell + 1) % 6 == 0 or ishell + 1 == wfn.basisset().nshell():
            print("", file=f)
    print("Shell to atom map                          I   N=      {:6d}".format(wfn.basisset().nshell()), file=f)
    for ishell in range(wfn.basisset().nshell()):
        print(" {:11d}".format(wfn.basisset().shell(ishell).ncenter + 1), end="", file=f)
        if (ishell + 1) % 6 == 0 or ishell + 1 == wfn.basisset().nshell():
            print("", file=f)
    print("Coordinates of each shell                  R   N=      {:6d}".format(wfn.basisset().nshell() * 3), file=f)
    idata = 0
    for ishell in range(wfn.basisset().nshell()):
        xyz = coord[wfn.basisset().shell(ishell).ncenter]
        for ixyz in range(3):
            idata += 1
            print(" {: .8e}".format(xyz[ixyz]), end="", file=f)
            if idata % 5 == 0 or idata == wfn.basisset().nshell() * 3:
                print("", file=f)
    print("Total Energy                               R     {: .15e}".format(E_t), file=f)
    print("Primitive exponents                        R   N=      {:6d}".format(wfn.basisset().nprimitive()), file=f)
    idata = 0
    for ishell in range(wfn.basisset().nshell()):
        for iprim in range(wfn.basisset().shell(ishell).nprimitive):
            idata += 1
            print(" {: .8e}".format(wfn.basisset().shell(ishell).exp(iprim)), end="", file=f)
            if idata % 5 == 0 or idata == wfn.basisset().nprimitive():
                print("", file=f)
    print("Contraction coefficients                   R   N=      {:6d}".format(wfn.basisset().nprimitive()), file=f)
    idata = 0
    for ishell in range(wfn.basisset().nshell()):
        for iprim in range(wfn.basisset().shell(ishell).nprimitive):
            idata += 1
            print(" {: .8e}".format(wfn.basisset().shell(ishell).original_coef(iprim)), end="", file=f)
            if idata % 5 == 0 or idata == wfn.basisset().nprimitive():
                print("", file=f)

    e_val = elag[np.diag_indices(p.nbf)][: p.nbf5]
    C_active = C_new[:, : p.nbf5]

    print("Alpha Orbital Energies                     R   N=      {:6d}".format(p.nbf5), file=f)
    for i in range(p.nbf5):
        print(" {: .8e}".format(e_val[i]), end="", file=f)
        if (i + 1) % 5 == 0 or i + 1 == p.nbf5:
            print("", file=f)
    #    print("Beta Orbital Energies                      R   N=      {:6d}".format(p.nbf),file=f)
    #    for i in range(p.nbf):
    #        print(" {: .8e}".format(e_val[i]),end ="", file=f)
    #        if((i+1)%5==0 or i+1==p.nbf):
    #            print("",file=f)
    print("Alpha MO coefficients                      R   N=      {:6d}".format(p.nbf * p.nbf5), file=f)
    idata = 0
    for j in range(p.nbf5):
        for i in range(p.nbf):
            idata += 1
            print(" {: .8e}".format(C_active[i, j]), end="", file=f)
            if idata % 5 == 0 or idata == int(p.nbf * p.nbf5):
                print("", file=f)
    #    print("Beta MO coefficients                       R   N=       {:6d}".format(p.nbf*p.nbf),file=f)
    #    idata = 0
    #    for j in range(p.nbf):
    #        for i in range(p.nbf):
    #            idata += 1
    #            print(" {: .8e}".format(C_new[i,j]),end ="", file=f)
    #            if(idata%5==0 or idata==int(p.nbf*p.nbf)):
    #                print("",file=f)
    print("Total SCF Density                          R   N=       {:6d}".format(int(p.nbf * (p.nbf + 1) / 2)), file=f)
    DM = 2 * np.einsum("i,mi,ni->mn", n, C_active, C_active)
    idata = 0
    for mu in range(p.nbf):
        for nu in range(mu + 1):
            idata += 1
            print(" {: .8e}".format(DM[mu, nu]), end="", file=f)
            if idata % 5 == 0 or idata == int(p.nbf * (p.nbf + 1) / 2):
                print("", file=f)
    print("Natural orbital occupancies                R   N=       {:6d}".format(p.nbf5), file=f)
    for i in range(p.nbf5):
        print(" {: .8e}".format(n[i]), end="", file=f)
        if (i + 1) % 5 == 0 or (i + 1) == p.nbf5:
            print("", file=f)

    f.close()
