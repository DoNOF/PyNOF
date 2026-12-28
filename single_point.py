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

#p.occ_method="Trigonometric"
p.occ_method="Softmax"

#n = pynof.read_n(title=p.title)
#
#print("=== Sep 1==")
#for i,ni in enumerate(n):
#    print(i, ni)
#
#gamma = pynof.n_to_gammas_softmax(n, p.no1, p.ndoc, p.ndns, p.ncwo)
#print("=== Sep 2==")
#for i,gi in enumerate(gamma):
#    print(i, gi)
#
#n2,dn = pynof.ocupacion_softmax(gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo)
#
#print("=== Sep 3==")
#for i,ni in enumerate(n2):
#    print(i, ni)

E, C, n, fmiug0 = pynof.compute_energy(mol, p)
