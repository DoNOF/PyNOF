import pynof

mol = pynof.molecule(
    """
0 1
  O  0.0000   0.000   0.116
  H  0.0000   0.749  -0.453
  H  0.0000  -0.749  -0.453
"""
)

p = pynof.param(mol, "cc-pvdz")

p.ipnof = 3

p.RI = True
#p.gpu = True

#p.occ_method="Trigonometric"
#p.orb_method="ID"
p.occ_method="EBI"
E, C, n, fmiug0 = pynof.compute_energy(mol, p)
