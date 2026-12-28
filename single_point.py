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

p.ipnof = 8

p.RI = True
#p.gpu = True


#p.orb_method="ID"
p.orb_method="ADAM"
#p.occ_method="Trigonometric"
p.occ_method="Softmax"

E, C, n, fmiug0 = pynof.compute_energy(mol, p)
