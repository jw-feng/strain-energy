"""Regression tests for AIMNet2ALPBSinglePointBackend (Arm A: AIMNet2 gas geometry +
GFN2-xTB/ALPB solvation single-point).

Productionized from the n=51 solvent A/B experiment (docs/AIMNet2_Backend.md, "aimnet2-alpb-sp").
Needs torch/aimnet (heavy, downloads weights on first use), ase, AND tblite -- skipped
automatically if any is missing. Run: pytest -q (in the strain_energy conda env, GPU node).

The design this file exists to pin: the backend adds dGsolv to EVERY energy -- including the
batched glb-Min path, which the parent computes straight off the GPU LBFGS tensor and would
otherwise report as pure gas, selecting glb-Min on the wrong (gas) score.
"""
import math
import os

import numpy as np
import pytest
from rdkit import Chem

pytest.importorskip("aimnet")
pytest.importorskip("ase")
pytest.importorskip("tblite")

from strain_energy.analysis import Options, analyze_record
from strain_energy.backends import (AIMNet2Backend, AIMNet2ALPBSinglePointBackend,
                                     _EV_TO_KCAL)
from strain_energy.generators import ETKDGv3Generator
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")
# Same 15-rung ladder as plain aimnet2 (analysis._FLAT_LABELS + loc/glb + near-local-Min):
# the solvation correction rides on top of an unchanged geometry ladder, so the shape is identical.
EXPECTED_TYPES = ["input", "H opt", "cstr 0.2A", "cstr 0.3A", "cstr 0.4A",
                  "cstr 0.5A", "cstr 0.6A", "cstr 0.7A", "cstr 0.8A",
                  "cstr 0.9A", "cstr 1.0A", "loc Min", "glb Min",
                  "near local Min (0.5A)", "near local Min (1A)"]

# Sanity-check ligand (memory sanity-check-ligand): 4wpf_3SN, not 8rsa_ADT.
SANITY = "4wpf_3SN.sdf"


def _first_record(name):
    return next(io.read_records(os.path.join(MOLS, name)))


@pytest.fixture(scope="module")
def backend():
    # device=None auto-selects CUDA if available, else CPU. Model loads once and is reused.
    return AIMNet2ALPBSinglePointBackend(device=None)


def test_batch_matches_serial_is_true():
    """Inherited from AIMNet2Backend: the same solvation correction is applied uniformly to both
    the ladder and the batched glb-Min path, so deltaE still subtracts two energies on identical
    footing."""
    assert AIMNet2ALPBSinglePointBackend.batch_matches_serial is True


def test_single_point_is_gas_plus_delta_solv(backend):
    """The reported energy of a fixed geometry is E_AIMNet2^gas + dGsolv, with dGsolv computed
    independently in the test."""
    mol = io.add_hydrogens(_first_record(SANITY))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 3, num_threads=1)
    prepared = backend.prepare(confs)
    charge = prepared.payload.charge
    for c in confs.GetConformers():
        cid = c.GetId()
        e_solv = backend.single_point(prepared, cid)
        e_gas = AIMNet2Backend.single_point(backend, prepared, cid)   # parent, pure gas
        delta = backend._delta_solv(prepared.mol, cid, charge)
        assert e_solv == pytest.approx(e_gas + delta, abs=1e-6)


def test_delta_solv_matches_hand_computed(backend):
    """_delta_solv = (E_ALPB - E_gas) tblite single points, in kcal/mol -- computed here from raw
    tblite calls to rule out a units / sign slip."""
    from ase import Atoms
    from tblite.ase import TBLite
    mol = io.add_hydrogens(_first_record(SANITY))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 1, num_threads=1)
    prepared = backend.prepare(confs)
    cid = confs.GetConformer(0).GetId()
    charge = prepared.payload.charge

    numbers = [a.GetAtomicNum() for a in confs.GetAtoms()]
    pos = confs.GetConformer(cid).GetPositions()
    atoms = Atoms(numbers=numbers, positions=pos)
    atoms.calc = TBLite(method="GFN2-xTB", charge=int(charge),
                        solvation=("alpb", "water"), verbosity=0)
    e_alpb = float(atoms.get_potential_energy())
    atoms.calc = TBLite(method="GFN2-xTB", charge=int(charge), verbosity=0)
    e_gas = float(atoms.get_potential_energy())
    expected = (e_alpb - e_gas) * _EV_TO_KCAL

    assert backend._delta_solv(prepared.mol, cid, charge) == pytest.approx(expected, abs=1e-6)


def test_minimize_batch_scores_glb_min_on_solvated_energy(backend):
    """THE regression this backend exists for: the batched glb-Min path must add dGsolv to EVERY
    conformer, not report pure gas.

    A naive "inherit AIMNet2Backend.minimize_batch unchanged" would return gas energies (read
    straight off the GPU LBFGS tensor), and glb-Min would be selected on the gas score while every
    ladder rung reports gas+solvSP -- the internal inconsistency the design forbids. Here we assert
    each returned energy equals (gas single-point of its OWN relaxed geometry) + (independently
    computed dGsolv), which pins gas==0-delta out.
    """
    mol = io.add_hydrogens(_first_record(SANITY))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 8, num_threads=1)
    cids = [c.GetId() for c in confs.GetConformers()]
    prepared = backend.prepare(confs)
    charge = prepared.payload.charge

    e_solv = backend.minimize_batch(prepared, cids, max_iters=2000)   # mutates to relaxed geom

    # For each returned conformer, reconstruct gas + dGsolv from its OWN (now relaxed) geometry.
    deltas, recomputed = [], []
    for cid in cids:
        e_gas_sp = AIMNet2Backend.single_point(backend, prepared, cid)  # gas SP of relaxed geom
        delta = backend._delta_solv(prepared.mol, cid, charge)
        deltas.append(delta)
        recomputed.append(e_gas_sp + delta)

    # Precondition with teeth: solvation must actually move the energies, else this test can't tell
    # a correct impl from the naive gas-only one.
    assert max(abs(d) for d in deltas) > 0.1, (
        f"dGsolv is ~0 for every conformer ({[round(d, 3) for d in deltas]}); this ligand can't "
        f"distinguish the solvated score from the naive gas-only inheritance -- pick another.")

    # minimize_batch's returned gas term comes from the batched tensor, which matches single_point
    # of the returned geometry to ~1e-2 (test_minimize_batch_energy_matches_returned_geometry).
    for cid, got, want in zip(cids, e_solv, recomputed):
        assert got == pytest.approx(want, abs=0.05), (
            f"conformer {cid}: minimize_batch returned {got:.4f} but gas+dGsolv of its geometry is "
            f"{want:.4f} -- solvation correction missing or wrong on the batched path")

    # glb-Min = argmin of the returned (solvated) scores, which must equal argmin of gas+dGsolv.
    assert int(np.argmin(e_solv)) == int(np.argmin(recomputed))


def test_minimize_batch_excludes_scf_failed_conformer(backend, capsys, monkeypatch):
    """A tblite SCF failure on ONE conformer excludes it (scores +inf), rather than silently
    scoring it as gas-only (+0.0) -- the experiment's flagged latent bug that production must not
    inherit. Whole-batch is NOT aborted: the other conformers score normally.
    """
    mol = io.add_hydrogens(_first_record(SANITY))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 5, num_threads=1)
    cids = [c.GetId() for c in confs.GetConformers()]
    prepared = backend.prepare(confs)

    orig = backend._delta_solv_from_arrays
    state = {"n": 0}

    def flaky(numbers, positions, charge):
        state["n"] += 1
        if state["n"] == 1:            # num_threads=1 => serial, in input order => first conformer
            raise RuntimeError("simulated SCF failure")
        return orig(numbers, positions, charge)

    monkeypatch.setattr(backend, "_delta_solv_from_arrays", flaky)
    energies = backend.minimize_batch(prepared, cids, max_iters=2000, num_threads=1)

    assert energies[0] == float("inf"), (
        f"the SCF-failed conformer was scored {energies[0]} (gas-only?) instead of excluded (+inf)")
    assert all(math.isfinite(e) for e in energies[1:]), "an unrelated conformer was wrongly excluded"
    err = capsys.readouterr().err
    assert "SCF failed" in err and "excluded" in err


def test_minimize_batch_threaded_matches_serial(backend):
    """Thread-safety regression: num_threads>1 must give the same energies as the serial path.

    The parent gas relaxation ignores num_threads (single GPU batch), so re-running minimize_batch
    on the already-relaxed mol takes ~0 LBFGS steps and returns the same gas term; the only moving
    part is the threaded dGsolv scoring. If a future edit let a worker touch the shared RDKit Mol
    (the discipline the override is built around), the parallel result would diverge here.
    """
    mol = io.add_hydrogens(_first_record(SANITY))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 6, num_threads=1)
    cids = [c.GetId() for c in confs.GetConformers()]
    prepared = backend.prepare(confs)

    serial = backend.minimize_batch(prepared, cids, max_iters=2000, num_threads=1)
    # second call starts from the (now relaxed) geometry -> gas term stable; re-score in parallel
    threaded = backend.minimize_batch(prepared, cids, max_iters=2000, num_threads=4)

    for cid, s, t in zip(cids, serial, threaded):
        assert s == pytest.approx(t, abs=1e-3), (
            f"conformer {cid}: serial {s:.5f} vs threaded {t:.5f} -- threading changed the result")


def test_ladder_shape_and_sanity(backend):
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=10, num_threads=1)
    poses, is_ok = analyze_record(_first_record(SANITY), backend, gen, opts)

    assert [p.type_label for p in poses] == EXPECTED_TYPES
    by_type = {p.type_label: p for p in poses}
    assert abs(by_type["glb Min"].delta_e) < 1e-6
    assert by_type["input"].delta_e >= -1e-6
