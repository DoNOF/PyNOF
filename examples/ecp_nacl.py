from pyscf import gto
import pynof

native = gto.M(
    atom="Na 0 0 0; Cl 0 0 2",
    unit="Bohr",
    basis="lanl2dz",
    ecp="lanl2dz",
)

mol = pynof.molecule(native)
p = pynof.param(mol, "lanl2dz")

E, C, n, fmiug0 = pynof.compute_energy(mol, p)
