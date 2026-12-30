"""Critical single-point contracts shared with DoNOF.jl via critical_cases.csv."""

import csv
from pathlib import Path

import numpy as np
import pytest

import pynof


BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
with Path(__file__).with_name("critical_cases.csv").open(newline="") as stream:
    CASES = list(csv.DictReader(stream))
REFERENCE_CASES = [case for case in CASES if case["kind"] == "reference"]
FULL_RI_CASE = next(case for case in CASES if case["kind"] == "full_ri")
GRADIENT_CASES = [case for case in CASES if case["kind"] == "gradient"]
CASE_BY_NAME = {case["name"]: case for case in REFERENCE_CASES}
REFERENCE_STATES = {}


def _molecule(case, r=None):
    if case["geometry"] == "LiH":
        distance = 1.595 if r is None else r
        atoms = f" Li 0.0 0.0 0.0\n H 0.0 0.0 {distance}"
    else:
        distance = 0.74 if r is None else r
        atoms = f" H 0.0 0.0 0.0\n H 0.0 0.0 {distance}"
    return pynof.molecule(f"0 1\n{atoms}\n")


def _run_case(case, r=None, state=None, ri=None):
    mol = _molecule(case, r=r)
    p = pynof.param(mol, case["basis"])
    p.ipnof = int(case["ipnof"])
    p.occ_method = case["occ_method"]
    p.orb_method = case["orb_method"]
    p.RI = (case["ri"] == "true") if ri is None else ri
    p.maxit = int(case["maxit"])
    p.maxloop = int(case["maxloop"])
    p.tol_gorb = float(case["gradient_orb"])
    p.tol_gocc = float(case["gradient_occ"])
    p.threshen = float(case["energy_occ"])
    p.title = case["name"]
    restart = {}
    if state is not None:
        restart = {"C": state[1], "n": state[2]}
        if state[3] is not None:
            restart["fmiug0"] = state[3]
    E, C, n, fmiug0 = pynof.compute_energy(
        mol, p, printmode=False, dipole=False, **restart
    )
    return E, C, n, fmiug0, mol, p


def _reference_state(case):
    name = case["name"]
    if name not in REFERENCE_STATES:
        parent = case["restart_from"]
        state = _reference_state(CASE_BY_NAME[parent]) if parent else None
        REFERENCE_STATES[name] = _run_case(case, state=state)
    return REFERENCE_STATES[name]


@pytest.mark.parametrize("case", REFERENCE_CASES, ids=lambda case: case["name"])
def test_shared_energy_reference(workdir, case):
    E, _, n, _, _, p = _reference_state(case)
    assert E == pytest.approx(float(case["reference"]), abs=float(case["tolerance"]))
    assert n.sum() == pytest.approx(float(case["electron_pairs"]), abs=1e-9)
    assert np.all(np.isfinite(n))


def test_shared_full_ri_comparison(workdir):
    full = _run_case(FULL_RI_CASE, ri=False)
    ri = _run_case(FULL_RI_CASE, ri=True)
    assert ri[0] == pytest.approx(full[0], abs=float(FULL_RI_CASE["tolerance"]))
    assert full[2].sum() == pytest.approx(1.0, abs=1e-9)
    assert ri[2].sum() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("case", GRADIENT_CASES, ids=lambda case: case["name"])
def test_shared_fixed_state_nuclear_lagrangian_gradient(workdir, case):
    r0 = float(case["r0"])
    dr = float(case["dr"])
    use_ri = case["ri"] == "true"
    _, C, n, _, mol, p = _run_case(case, r=r0, ri=use_ri)
    S, _, _, H, I, b_mnl, _ = pynof.compute_integrals(p.wfn, mol, p)
    cj, ck = pynof.PNOFi_selector(n, p)
    _, elag, _, _ = pynof.ENERGY1r(C, n, H, I, b_mnl, cj, ck, p)
    lag = 2.0 * C @ elag @ C.T
    analytic = pynof.compute_geom_gradients(p.wfn, mol, n, C, cj, ck, elag, p)[1, 2]

    def lagrangian(r):
        mol_r = _molecule(case, r=r)
        p_r = pynof.param(mol_r, case["basis"])
        p_r.ipnof = int(case["ipnof"])
        p_r.RI = use_ri
        S_r, _, _, H_r, I_r, b_r, _ = pynof.compute_integrals(p_r.wfn, mol_r, p_r)
        cj_r, ck_r = pynof.PNOFi_selector(n, p_r)
        J, K, H_core = pynof.computeJKH_MO(C, H_r, I_r, b_r, p_r)
        electronic = pynof.calce(n, cj_r, ck_r, J, K, H_core, p_r)
        return electronic + mol_r.nuclear_repulsion_energy() - np.sum(lag * S_r)

    numeric = (lagrangian(r0 + dr) - lagrangian(r0 - dr)) / (
        2.0 * dr * BOHR_PER_ANGSTROM
    )
    assert analytic == pytest.approx(numeric, abs=float(case["tolerance"]))
