import numpy as np

from .pyscf_interface import build_wavefunction


class param:

    def __init__(self, mol, basname):

        self.basis = basname
        self.auxbasis = None
        self.wfn = wfn = build_wavefunction(mol, basname)
        mol = wfn.molecule()

        # Parámetros
        self.natoms = mol.natom()
        self.nbf = wfn.basisset().nbf()
        self.nbfaux = 0
        self.nalpha = wfn.nalpha()
        self.nbeta = wfn.nbeta()
        self.ne = self.nalpha + self.nbeta
        self.mul = mol.multiplicity()
        self.charge = mol.molecular_charge()
        no1 = 0  # Number of inactive doubly occupied orbitals | Se puede variar
        # for i in range(self.natoms):
        #    Z = mol.Z(i)
        #    if ( 1<=Z and Z<=  2):
        #        no1 += 0           # H-He
        #    elif ( 3<=Z and Z<= 10):
        #        no1 +=  1          # Li-Ne
        #    elif (11<=Z and Z<= 18):
        #        no1 +=  5          # Na-Ar
        #    elif(19<=Z and Z<= 36):
        #        no1 +=  9          # K-Kr
        #    elif(37<=Z and Z<= 49):
        #        no1 += 18          # Rb-In
        #    elif(50<=Z and Z<= 54):
        #        no1 += 23          # Sn-Xe
        #    elif(55<=Z and Z<= 71):
        #        no1 += 27          # Cs-Lu
        #    elif(72<=Z and Z<= 81):
        #        no1 += 30          # Hf-Tl
        #    elif(82<=Z and Z<= 86):
        #        no1 += 39          # Pb-Rn
        #    elif(87<=Z and Z<=109):
        #        no1 += 43          # Fr-Mt
        self.ndoc = self.nbeta - no1
        self.nsoc = self.nalpha - self.nbeta
        self.ndns = self.ndoc + self.nsoc
        self.nvir = self.nbf - self.nalpha

        ncwo = -1
        if self.ne == 2:
            ncwo = -1
        if self.ndns != 0:
            if self.ndoc > 0:
                if ncwo != 1:
                    if ncwo == -1 or ncwo > self.nvir / self.ndoc:
                        ncwo = int(self.nvir / self.ndoc)
            else:
                ncwo = 0

        self.closed = self.nbeta == (self.ne + self.mul - 1) / 2 and self.nalpha == (self.ne - self.mul + 1) / 2

        self.nac = self.ndoc * (1 + ncwo)
        self.nbf5 = no1 + self.nac + self.nsoc  # JFHLY warning: nbf must be >nbf5
        self.no0 = self.nbf - self.nbf5

        self.title = "pynof"
        self.maxit = 1000  # Número máximo de iteraciones de Occ-SCF
        self.no1 = no1  # Número de orbitales inactivos con ocupación 1
        self.thresheid = 10**-6  # 8 # Convergencia de la energía total
        self.maxitid = 30  # Número máximo de iteraciones externas en HF
        self.maxloop = 30  # Iteraciones internas en optimización orbital
        self.ipnof = 8  # PNOFi a calcular
        self.ista = 0  # PNOFi a calcular
        self.threshl = 10**-4  # Convergencia de los multiplicadores de Lagrange
        self.threshe = 10**-8  # Convergencia de la energía
        self.threshec = 10**-8  # Convergencia  de la energía en optimización orbital
        self.threshen = 10**-10  # Convergencia  de la energía en optimización de ocupaciones
        self.scaling = True  # Scaling for f
        self.nzeros = 0
        self.nzerosm = 5
        self.nzerosr = 2
        self.itziter = 10  # Iteraciones para scaling constante
        self.diis = True  # DIIS en optimización orbital
        self.thdiis = 10**-3  # Para iniciar DIIS
        self.ndiis = 5  # Número de ciclos para interpolar matriz de Fock generalizada en DIIS
        self.perdiis = True  # Aplica DIIS cada NDIIS (True) o después de NDIIS (False)
        self.ncwo = ncwo  # Número de orbitales débilmente ocupados acoplados a cada orbital fueremtente ocupado
        self.scaling = True
        self.nv = self.ncwo * self.ndoc
        self.nvar = int(self.nbf * (self.nbf - 1) / 2) - int(self.no0 * (self.no0 - 1) / 2)
        self.occupation_optimizer = "CG"
        self.orbital_optimizer = "CG"
        self.combined_optimizer = "CG"
        self.freeze_occ = False
        self.tol_gorb = 1e-3
        self.tol_gocc = 1e-2
        self.gpu = False
        self.RI = False
        self.jit = False

        self.lamb = 0.0
        self.occ_method = "Softmax"
        self.orb_method = "ADAM"
        self.alpha = 0.02

    def autozeros(self, restart=False):
        if restart:
            if abs(np.log10(self.threshl)) <= 3:
                self.nzeros = 2
                self.nzerosr = 2
                self.nzerosm = 5
            else:
                self.nzeros = abs(int(np.log10(self.threshl))) - 1
                self.nzerosr = self.nzeros
                self.nzerosm = abs(int(np.log10(self.threshl))) + 2
        else:
            # if(abs(np.log10(self.threshl))>3):
            self.nzeros = 1
            self.nzerosr = 2
            self.nzerosm = abs(int(np.log10(self.threshl))) + 2

    def validate_orbital_counts(self):
        counts = (
            self.no1, self.ndoc, self.nsoc, self.ndns,
            self.ncwo, self.nac, self.nbf5, self.nv, self.no0,
        )
        if any(
            not isinstance(count, (int, np.integer)) or count < 0
            for count in counts
        ):
            raise ValueError(
                "Invalid active space: orbital counts must be non-negative integers"
            )

    def validate_active_space(self):
        if self.ndoc > 0 and self.ncwo < 1:
            raise ValueError("ncwo must be >= 1 when ndoc > 0")
        if self.nbf5 > self.nbf:
            raise ValueError(
                f"Invalid active space: expected nbf5 <= nbf, got nbf5={self.nbf5}, nbf={self.nbf}"
            )

        self.validate_orbital_counts()
        checks = (
            ("no1 + ndoc == nbeta", self.no1 + self.ndoc, self.nbeta),
            ("nbeta + nsoc == nalpha", self.nbeta + self.nsoc, self.nalpha),
            ("ndns == ndoc + nsoc", self.ndns, self.ndoc + self.nsoc),
            ("nac == ndoc * (1 + ncwo)", self.nac, self.ndoc * (1 + self.ncwo)),
            ("nbf5 == no1 + nac + nsoc", self.nbf5, self.no1 + self.nac + self.nsoc),
            ("nv == ndoc * ncwo", self.nv, self.ndoc * self.ncwo),
            ("no0 == nbf - nbf5", self.no0, self.nbf - self.nbf5),
        )
        for relation, actual, expected in checks:
            if actual != expected:
                raise ValueError(
                    f"Invalid active space: {relation} failed ({actual} != {expected})"
                )

    def set_ncwo(self, ncwo):
        # if(self.ne==2):
        #    ncwo= -1
        if self.ndns != 0:
            if self.ndoc > 0:
                if ncwo != 1:
                    if ncwo == -1 or ncwo > self.nvir / self.ndoc:
                        ncwo = int(self.nvir / self.ndoc)
            else:
                ncwo = 0

        self.ncwo = ncwo

        self.nac = self.ndoc * (1 + ncwo)
        self.nbf5 = self.no1 + self.nac + self.nsoc  # JFHLY warning: nbf must be >nbf5
        self.no0 = self.nbf - self.nbf5
        self.nvar = int(self.nbf * (self.nbf - 1) / 2) - int(self.no0 * (self.no0 - 1) / 2)
        self.nv = self.ncwo * self.ndoc
        self.validate_active_space()

    def remove_no1(self, gamma=None):

        no1_old = self.no1
        ndoc_old = self.ndoc

        if gamma is not None:
            gamma = np.asarray(gamma)
            if gamma.ndim != 1 or gamma.size != self.nv:
                raise ValueError(
                    f"Expected a one-dimensional gamma with size {self.nv}, got shape {gamma.shape}"
                )
            if self.occ_method not in ("Trigonometric", "Softmax"):
                raise ValueError("remove_no1 only supports Trigonometric or Softmax")

        no1 = 0  # Number of inactive doubly occupied orbitals | Se puede variar
        self.ndoc = self.nbeta - no1
        self.ndns = self.ndoc + self.nsoc

        self.nac = self.ndoc * (1 + self.ncwo)
        self.nbf5 = no1 + self.nac + self.nsoc  # JFHLY warning: nbf must be >nbf5
        self.no0 = self.nbf - self.nbf5

        self.no1 = no1  # Número de orbitales inactivos con ocupación 1
        self.nv = self.ncwo * self.ndoc
        self.nvar = int(self.nbf * (self.nbf - 1) / 2) - int(self.no0 * (self.no0 - 1) / 2)

        if gamma is None:
            return None

        from . import utils

        ndoc_new = self.ndoc
        if self.occ_method == "Trigonometric":
            gamma_new = utils.compute_gammas_trigonometric(ndoc_new, self.ncwo)
            gamma_new[no1_old:ndoc_new] = gamma[:ndoc_old]
            for j in range(self.ncwo - 1):
                old_start = (j + 1) * ndoc_old
                new_start = (j + 1) * ndoc_new
                gamma_new[new_start : new_start + ndoc_old] = gamma[old_start : old_start + ndoc_old]
        else:
            gamma_new = utils.compute_gammas_softmax(ndoc_new, self.ncwo)
            for j in range(self.ncwo):
                old_start = j * ndoc_old
                new_start = j * ndoc_new
                gamma_new[new_start : new_start + ndoc_old] = gamma[old_start : old_start + ndoc_old]

        return gamma_new
