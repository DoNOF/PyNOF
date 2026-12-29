"""Fixtures y utilidades compartidas para las pruebas de PyNOF."""

from types import SimpleNamespace
import numpy as np
import pytest

import pynof


def make_params(
    ipnof=8,
    ista=0,
    no1=0,
    ndoc=3,
    nsoc=0,
    ncwo=2,
    occ_method="Trigonometric",
):
    """Construye un objeto ligero con los parametros de espacio activo que usan las funciones puras."""
    nbeta = no1 + ndoc
    nalpha = nbeta + nsoc
    ndns = ndoc + nsoc
    nbf5 = no1 + ndns + ndoc * ncwo
    nv = ndoc * ncwo
    return SimpleNamespace(
        ipnof=ipnof,
        ista=ista,
        no1=no1,
        ndoc=ndoc,
        nsoc=nsoc,
        nbeta=nbeta,
        nalpha=nalpha,
        ndns=ndns,
        ncwo=ncwo,
        nbf5=nbf5,
        nv=nv,
        occ_method=occ_method,
    )


def make_ebi_params(ipnof, no1=0, ndoc=2, nvirtual=3):
    """Construye un espacio completo EBI con orbitales fuertes y virtuales diferenciados."""
    nbeta = no1 + ndoc
    nalpha = nbeta
    nbf5 = no1 + ndoc + nvirtual
    nv = ndoc + nvirtual
    return SimpleNamespace(
        ipnof=ipnof,
        ista=0,
        no1=no1,
        ndoc=ndoc,
        nsoc=0,
        nbeta=nbeta,
        nalpha=nalpha,
        ndns=ndoc,
        ncwo=0,
        nbf=nbf5,
        nbf5=nbf5,
        no0=0,
        nv=nv,
        nvar=nbf5 * (nbf5 - 1) // 2,
        ne=2 * nbeta,
        occ_method="EBI",
    )


def random_mo_integrals(nbf5, seed=7):
    """Genera integrales J_MO, K_MO simetricas y H_core aleatorias para pruebas unitarias."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(nbf5, nbf5))
    B = rng.normal(size=(nbf5, nbf5))
    J_MO = 0.5 * (A + A.T)
    K_MO = 0.5 * (B + B.T)
    H_core = rng.normal(size=(nbf5,))
    return J_MO, K_MO, H_core


def finite_diff_jacobian(func, x, eps=1e-7):
    """Jacobiano por diferencias finitas centradas de una funcion vector -> vector."""
    y0 = func(x)
    jac = np.zeros((y0.size, x.size))
    for k in range(x.size):
        step = np.zeros_like(x)
        step[k] = eps
        jac[:, k] = (func(x + step) - func(x - step)) / (2.0 * eps)
    return jac


def finite_diff_gradient(func, x, eps=1e-7):
    """Gradiente por diferencias finitas centradas de una funcion vector -> escalar."""
    grad = np.zeros_like(x)
    for k in range(x.size):
        step = np.zeros_like(x)
        step[k] = eps
        grad[k] = (func(x + step) - func(x - step)) / (2.0 * eps)
    return grad


def make_h2(r=0.74):
    return pynof.molecule(
        f"""
0 1
  H  0.0  0.0  0.0
  H  0.0  0.0  {r}
"""
    )


def make_h2o():
    return pynof.molecule(
        """
0 1
  O  0.0000   0.000   0.116
  H  0.0000   0.749  -0.453
  H  0.0000  -0.749  -0.453
"""
    )


def make_lih():
    return pynof.molecule(
        """
0 1
  Li  0.0  0.0  0.0
  H   0.0  0.0  1.595
"""
    )


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Ejecuta la prueba en un directorio temporal para no dejar archivos (.npy, .fchk, timer.dat)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def h2o_sto3g():
    """Integrales Full y RI de H2O/sto-3g junto con orbitales ortonormalizados aleatorios."""
    mol_full = make_h2o()
    p_full = pynof.param(mol_full, "sto-3g")
    p_full.RI = False
    S, T, V, H, I, _, Dipole = pynof.compute_integrals(p_full.wfn, mol_full, p_full)

    mol_ri = make_h2o()
    p_ri = pynof.param(mol_ri, "sto-3g")
    p_ri.RI = True
    _, _, _, _, _, b_mnl, _ = pynof.compute_integrals(p_ri.wfn, mol_ri, p_ri)

    rng = np.random.default_rng(1)
    C = pynof.orthonormalize(rng.normal(size=(p_full.nbf, p_full.nbf)), S)

    return SimpleNamespace(
        p_full=p_full,
        p_ri=p_ri,
        S=S,
        T=T,
        V=V,
        H=H,
        I=I,
        b_mnl=b_mnl,
        Dipole=Dipole,
        C=C,
    )
