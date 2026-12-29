import pynof
from libdlfind.callback import make_dlf_get_params

mol = pynof.molecule(
    """
0 1
C
N  1 1.164
H  1 4.636 2 179.998
"""
)

p = pynof.param(mol, "def2-tzvpd")

p.ipnof = 8

p.RI = True
# p.gpu = True
p.title = "hcn"

ncons = 1
spec = [1, 1, 1, 1, 1, 3, 0, 0, 1, 1, 1]
coords = p.wfn.molecule().to_arrays()[0]
dlf_get_params = make_dlf_get_params(coords=coords, ncons=ncons, spec=spec)

pynof.optgeo_dlfind(mol, p, ncons=ncons, dlf_get_params=dlf_get_params)
