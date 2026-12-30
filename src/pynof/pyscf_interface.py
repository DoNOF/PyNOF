"""Thin compatibility layer between PyNOF's public API and PySCF."""

import numpy as np
from pyscf import gto, scf
from pyscf.data import elements
from pyscf.grad.rhf import grad_nuc


BOHR_PER_ANGSTROM = 0.529177210903

__all__ = [
    "BOHR_PER_ANGSTROM",
    "BasisSet",
    "Molecule",
    "Shell",
    "Wavefunction",
    "as_pyscf_mol",
    "build_wavefunction",
    "molecule",
    "run_hf",
]


def _basis_name(basis):
    if isinstance(basis, str):
        return basis
    if isinstance(basis, dict) and isinstance(basis.get("default"), str):
        return basis["default"]
    return "custom"


def _masses(mol):
    masses = np.zeros(mol.natm)
    for ia in range(mol.natm):
        symbol = mol.atom_symbol(ia)
        try:
            # ECP builds replace atom charges by the remaining valence charges.
            # Use the element label to obtain the physical isotope mass instead.
            z = elements.charge(symbol)
        except (KeyError, RuntimeError):
            z = mol.atom_charge(ia)
        if z > 0:
            masses[ia] = elements.COMMON_ISOTOPE_MASSES[z]
    nucprop = mol.nucprop or {}
    for ia in range(mol.natm):
        symbol = mol.atom_symbol(ia)
        if ia + 1 in nucprop:
            prop = nucprop[ia + 1]
        elif symbol in nucprop:
            prop = nucprop[symbol]
        else:
            prop = nucprop.get(elements._std_symbol(symbol), {})
        if "mass" in prop:
            masses[ia] = prop["mass"]
    return masses


def _atom_basis(mol, iatom):
    symbol = mol.atom_symbol(iatom)
    pure_symbol = elements._rm_digit(symbol)
    if symbol in mol._basis:
        return mol._basis[symbol]
    if pure_symbol in mol._basis:
        return mol._basis[pure_symbol]

    stripped = symbol
    if stripped[:2].upper() == "X-":
        stripped = stripped[2:]
    elif stripped[:6].upper() == "GHOST-":
        stripped = stripped[6:]
    pure_symbol = elements._rm_digit(stripped)
    if stripped in mol._basis:
        return mol._basis[stripped]
    if pure_symbol in mol._basis:
        return mol._basis[pure_symbol]
    raise KeyError(f"No basis metadata found for atom {symbol}")


def _validate_calculation_mol(mol):
    if not getattr(mol, "_pynof_basis_ready", True) or mol.nao_nr() == 0:
        raise ValueError("Orbital basis is not initialized; call pynof.param() first")
    if mol.pseudo:
        raise NotImplementedError(
            "PyNOF does not support GTH pseudopotentials; use an ECP with libcint"
        )
    if mol.nucmod:
        raise NotImplementedError("PyNOF does not support custom nuclear models")


class Molecule:
    """Preserve the small molecule API used by PyNOF around a PySCF mole."""

    def __init__(self, mol, basis_name=None):
        self._mol = mol
        self.basis_name = basis_name or _basis_name(mol.basis)

    def __getattr__(self, name):
        return getattr(self._mol, name)

    def natom(self):
        return self._mol.natm

    def multiplicity(self):
        return self._mol.spin + 1

    def molecular_charge(self):
        return self._mol.charge

    def nuclear_repulsion_energy(self):
        return self._mol.energy_nuc()

    def nuclear_repulsion_energy_deriv1(self):
        return grad_nuc(self._mol)

    def Z(self, iatom):
        return self._mol.atom_charge(iatom)

    def flabel(self, iatom):
        return self._mol.atom_symbol(iatom)

    def to_arrays(self):
        coords = self._mol.atom_coords(unit="Bohr")
        masses = _masses(self._mol)
        symbols = [self._mol.atom_pure_symbol(i) for i in range(self._mol.natm)]
        charges = self._mol.atom_charges()
        return coords, masses, symbols, charges, None


class Shell:
    """Shell metadata required by the formatted-checkpoint writer."""

    def __init__(self, mol, ishell, ictr=0):
        self._mol = mol
        self._ishell = ishell
        self._ictr = ictr
        self.am = mol.bas_angular(ishell)
        self.nprimitive = mol.bas_nprim(ishell)
        self.ncenter = int(mol._bas[ishell, gto.ATOM_OF])
        local_shell = np.count_nonzero(mol._bas[:ishell, gto.ATOM_OF] == self.ncenter)
        self._raw_shell = _atom_basis(mol, self.ncenter)[local_shell]
        offset = 2 if isinstance(self._raw_shell[1], (int, np.integer)) else 1
        self._raw_primitives = sorted(self._raw_shell[offset:], reverse=True)

    def exp(self, iprim):
        return self._mol.bas_exp(self._ishell)[iprim]

    def original_coef(self, iprim):
        primitive = self._raw_primitives[iprim]
        return primitive[1 + self._ictr]


class BasisSet:
    """Basis metadata required by FCHK and population analyses."""

    def __init__(self, mol, basis_name=None):
        self._mol = mol
        self._name = basis_name or _basis_name(mol.basis)
        self._ao_loc = mol.ao_loc_nr()
        self._shells = [
            (ishell, ictr)
            for ishell in range(mol.nbas)
            for ictr in range(mol.bas_nctr(ishell))
        ]

    def nbf(self):
        return self._mol.nao_nr()

    def name(self):
        return self._name

    def blend(self):
        return self._name

    def nshell(self):
        return len(self._shells)

    def shell(self, ishell):
        return Shell(self._mol, *self._shells[ishell])

    def has_puream(self):
        return not self._mol.cart

    def max_am(self):
        return max((self._mol.bas_angular(i) for i in range(self._mol.nbas)), default=0)

    def max_nprimitive(self):
        return max((self._mol.bas_nprim(i) for i, _ in self._shells), default=0)

    def nprimitive(self):
        return sum(self._mol.bas_nprim(i) for i, _ in self._shells)

    def shell_to_basis_function(self, ishell):
        ishell, ictr = self._shells[ishell]
        am = self._mol.bas_angular(ishell)
        nfunc = (am + 1) * (am + 2) // 2 if self._mol.cart else 2 * am + 1
        return int(self._ao_loc[ishell] + ictr * nfunc)

    def function_to_center(self, iao):
        if not 0 <= iao < self.nbf():
            raise IndexError("AO index out of range")
        ishell = int(np.searchsorted(self._ao_loc, iao, side="right") - 1)
        return int(self._mol._bas[ishell, gto.ATOM_OF])


class Wavefunction:
    """Wavefunction metadata; orbital optimization remains native to PyNOF."""

    def __init__(self, mol, basis_name=None):
        self._mol = mol
        self._molecule = Molecule(mol, basis_name)
        self._basisset = BasisSet(mol, basis_name)

    def molecule(self):
        return self._molecule

    def basisset(self):
        return self._basisset

    def nalpha(self):
        return self._mol.nelec[0]

    def nbeta(self):
        return self._mol.nelec[1]


def as_pyscf_mol(obj):
    """Return the native PySCF mole behind a compatibility object."""
    if isinstance(obj, (Molecule, Wavefunction, BasisSet)):
        return obj._mol
    if isinstance(obj, gto.MoleBase):
        return obj
    raise TypeError("Expected a PyNOF molecule/wavefunction or a PySCF Mole")


def _parse_geometry(text):
    charge = 0
    multiplicity = 1
    unit = "Angstrom"
    no_com = False
    atom_lines = []

    for raw_line in text.strip().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if not atom_lines and len(fields) == 2:
            try:
                charge, multiplicity = map(int, fields)
                continue
            except ValueError:
                pass

        keyword = fields[0].lower()
        if keyword in ("unit", "units"):
            if len(fields) != 2:
                raise ValueError(f"Invalid units directive: {line}")
            unit = fields[1]
        elif keyword == "no_com":
            no_com = True
        elif keyword in ("noreorient", "no_reorient"):
            continue
        elif keyword == "symmetry":
            if len(fields) != 2 or fields[1].lower() != "c1":
                raise ValueError("PyNOF currently supports only symmetry c1")
        else:
            atom_lines.append(line)

    if not atom_lines:
        raise ValueError("The molecule input contains no atoms")
    return charge, multiplicity, unit, no_com, "\n".join(atom_lines)


def molecule(mol):
    """Build a PySCF molecule from PyNOF-style geometry text."""
    if isinstance(mol, Molecule):
        return mol
    if isinstance(mol, gto.MoleBase):
        return Molecule(mol)
    if not isinstance(mol, str):
        raise TypeError("molecule expects geometry text or a PySCF Mole")

    charge, multiplicity, unit, no_com, atoms = _parse_geometry(mol)
    native = gto.Mole()
    native.atom = atoms
    native.unit = unit
    native.charge = charge
    native.spin = multiplicity - 1
    native.symmetry = False
    native.cart = False
    native.verbose = 0
    # Geometry-only placeholder; build_wavefunction replaces it before any calculation.
    native.basis = {"default": [[0, (1.0, 1.0)]]}
    native.build(dump_input=False, parse_arg=False)
    native._pynof_basis_ready = False

    if not no_com:
        coords = native.atom_coords(unit="Bohr")
        center = np.average(coords, axis=0, weights=_masses(native))
        native.set_geom_(coords - center, unit="Bohr", inplace=True)

    return Molecule(native)


def build_wavefunction(mol, basname):
    """Build fresh basis metadata for one molecule, without global options."""
    native = as_pyscf_mol(mol).copy()
    native.basis = basname
    native.verbose = 0
    native.build(dump_input=False, parse_arg=False)
    native._pynof_basis_ready = True
    _validate_calculation_mol(native)
    name = _basis_name(basname)
    if isinstance(mol, Molecule):
        mol._mol = native
        mol.basis_name = name
    return Wavefunction(native, name)


def run_hf(mol, guess="HF", printmode=False):
    """Run a full RHF/ROHF guess and return electronic energy and MO coefficients."""
    method = guess.upper()
    if method not in ("HF", "SCF", "RHF", "ROHF"):
        raise ValueError(f"Unsupported guess method: {guess}")

    native = as_pyscf_mol(mol)
    _validate_calculation_mol(native)
    mf = scf.ROHF(native) if method == "ROHF" or native.spin != 0 else scf.RHF(native)
    mf.verbose = 4 if printmode else 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"PySCF {method} guess did not converge")

    order = np.argsort(-np.asarray(mf.mo_occ), kind="stable")
    C = np.asarray(mf.mo_coeff)[:, order]
    return float(mf.e_tot - native.energy_nuc()), C
