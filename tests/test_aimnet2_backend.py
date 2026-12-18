"""Regression tests for AIMNet2Backend, including the batched-LBFGS glb-Min path (design B).

Separate from test_analysis.py because this backend needs torch/aimnet (heavy,
downloads model weights on first use) and is much slower per-conformer than MMFF —
skipped automatically if those deps aren't importable. Run: pytest -q (in the
strain_energy conda env).
"""
import os

import numpy as np
import pytest
from rdkit import Chem

pytest.importorskip("aimnet")
pytest.importorskip("ase")

from strain_energy.analysis import (Options, analyze_record, _min_pairwise_distance,
                                    _MIN_INTERATOMIC_DIST)
from strain_energy.backends import AIMNet2Backend, _AIMNET2_FMAX, _EV_TO_KCAL
from strain_energy.generators import ETKDGv3Generator
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")
# 9 constrained rungs, matching analysis._FLAT_LABELS (this list was stale: it still
# described the old 5-rung ladder, so the shape assertion had been failing).
EXPECTED_TYPES = ["input", "H opt", "cstr 0.2A", "cstr 0.3A", "cstr 0.4A",
                  "cstr 0.5A", "cstr 0.6A", "cstr 0.7A", "cstr 0.8A",
                  "cstr 0.9A", "cstr 1.0A", "loc Min", "glb Min",
                  "near local Min (0.5A)", "near local Min (1A)"]


def _first_record(name):
    return next(io.read_records(os.path.join(MOLS, name)))


@pytest.fixture(scope="module")
def backend():
    # device=None auto-selects CUDA if available, else CPU. Model loads once
    # (~10s) and is reused by every test in this module via the calculator's
    # per-instance cache.
    return AIMNet2Backend(device=None)


def test_batch_matches_serial_is_true():
    """The design-B promise as a flag: glb-Min comes straight from minimize_batch."""
    assert AIMNet2Backend.batch_matches_serial is True


def test_minimize_batch_is_the_batched_form_of_minimize(backend):
    """THE design-B correctness test: minimize_batch runs the SAME optimizer as the serial
    `minimize` (ASE-equivalent LBFGS, same _AIMNET2_FMAX), so for the BULK of conformers the two
    agree tightly.

    The serial reference is built from an INDEPENDENTLY embedded mol: minimize_batch mutates its
    input in place, so a reference taken from the post-batch mol would find the geometry already
    converged, take zero steps, and hand the batch's own answer back (the trap
    docs/AIMNet2_Backend.md, "Collapsed geometries" warns about). Same SEED => identical starting geometries.

    NOT a bit-identical, per-conformer claim -- that is physically false and would be dishonest to
    assert. AIMNet2's forward pass is float32 (only the batched-LBFGS optimizer STATE is float64), and
    the batched vs serial calculator paths build the neighbour list slightly differently on GPU. For a
    BOUNDARY conformer -- two basins closer than the float32 noise floor -- the two paths can land in
    different (both-converged, both-valid) basins, and which one is deeper is GPU-DEPENDENT: measured
    on 8rsa_ADT conformer 2, serial is 0.59 kcal/mol deeper on an RTX-3080 but SHALLOWER on an
    RTX-5090. That is symmetric noise, not a batch bias -- so we assert the median/bulk agreement
    (which proves it is the same optimizer) and tolerate a few divergent boundary conformers. End-to-
    end glb-Min accuracy vs a full serial-LBFGS ground truth on real ligands is mean 0.010 / max 0.105
    kcal/mol -- pinned by test_glb_min_is_not_above_full_lbfgs_reference, not here.
    """
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    n = 8
    batch = ETKDGv3Generator(random_seed=42).generate(mol, n, num_threads=1)
    serial = ETKDGv3Generator(random_seed=42).generate(mol, n, num_threads=1)   # independent copy
    cids = [c.GetId() for c in batch.GetConformers()]

    e_batch = backend.minimize_batch(backend.prepare(batch), cids, max_iters=2000)

    prep_serial = backend.prepare(serial)
    scids = [c.GetId() for c in serial.GetConformers()]
    e_serial = [backend.minimize(prep_serial, c, max_iters=2000) for c in scids]

    d = np.abs(np.array(e_batch) - np.array(e_serial))
    # the BULK agrees tightly -> it is the same optimizer (a *different* algorithm, e.g. the old FIRE
    # search, disagreed by ~1 kcal/mol on the median, not <0.05).
    assert np.median(d) < 0.05, (
        f"median batch/serial disagreement {np.median(d):.4f} kcal/mol "
        f"(per-conformer: {d.round(4).tolist()}) -- not the same optimizer")
    # most conformers agree closely; only rare boundary conformers may diverge (see docstring).
    assert (d < 0.15).mean() >= 0.6, (
        f"only {100*(d<0.15).mean():.0f}% of conformers agree within 0.15 kcal/mol "
        f"(per-conformer: {d.round(4).tolist()}) -- too many diverge")


def test_minimize_batch_actually_converges_to_fmax(backend):
    """Every conformer minimize_batch returns must genuinely be at max-force < _AIMNET2_FMAX --
    not merely claimed. A non-converged glb-Min is an upper bound and UNDER-reports strain."""
    import torch
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 6, num_threads=1)
    cids = [c.GetId() for c in confs.GetConformers()]
    prepared = backend.prepare(confs)
    backend.minimize_batch(prepared, cids, max_iters=2000)     # mutates confs to minimized geom

    # score the returned geometry and check the actual max atomic force per conformer
    calc = backend._calculator()
    na = confs.GetNumAtoms()
    coords = np.stack([confs.GetConformer(c).GetPositions() for c in cids]).astype(np.float32)
    numbers = torch.tensor([a.GetAtomicNum() for a in confs.GetAtoms()],
                           dtype=torch.int64).repeat(len(cids))
    out = calc.eval({"coord": torch.from_numpy(coords.reshape(-1, 3)),
                     "numbers": numbers,
                     "mol_idx": torch.repeat_interleave(torch.arange(len(cids)), na),
                     "charge": torch.full((len(cids),), float(prepared.payload.charge))},
                    forces=True)
    fmax = out["forces"].detach().view(len(cids), na, 3).norm(dim=2).max(dim=1).values
    assert float(fmax.max()) < _AIMNET2_FMAX + 1e-4, (
        f"a conformer left minimize_batch at max force {float(fmax.max()):.5f} eV/Å "
        f">= _AIMNET2_FMAX ({_AIMNET2_FMAX}) -- not converged")


def test_minimize_batch_energy_matches_returned_geometry(backend):
    """The returned energy must be the energy OF the returned coordinates (the off-by-one that
    would otherwise emit a glb-Min pose whose energy is one LBFGS step stale)."""
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 5, num_threads=1)
    cids = [c.GetId() for c in confs.GetConformers()]
    prepared = backend.prepare(confs)
    energies = backend.minimize_batch(prepared, cids, max_iters=2000)
    # single_point reads the (now minimized) conformer coords back through the SERIAL path
    for cid, e in zip(cids, energies):
        assert abs(backend.single_point(prepared, cid) - e) < 1e-2, (
            f"conformer {cid}: reported {e:.4f} but single_point of its geometry is "
            f"{backend.single_point(prepared, cid):.4f}")


def test_glb_min_is_not_above_full_lbfgs_reference(backend):
    """glb-Min must be on the ladder's LBFGS footing, checked against an INDEPENDENT reference.

    Under design B, glb-Min IS the min over a batched LBFGS of all conformers, so it should MATCH
    the serial full-LBFGS reference (min over per-conformer minimize) closely -- not merely stay
    below it. max_confs=30 (not the old 10) exercises many conformers; the reference is an
    independently embedded set (avoids the in-place-mutation trap)."""
    gen = ETKDGv3Generator(random_seed=42)
    rec = _first_record("8rsa_ADT.sdf")
    poses, _ = analyze_record(rec, backend, gen, Options(max_confs=30, num_threads=1))
    glb = next(p for p in poses if p.type_label == "glb Min")

    ref_mol = io.add_hydrogens(rec)
    ref_confs = ETKDGv3Generator(random_seed=42).generate(ref_mol, 30, num_threads=1)
    prepared = backend.prepare(ref_confs)
    truth = min(backend.minimize(prepared, c.GetId(), max_iters=2000)
                for c in ref_confs.GetConformers())

    # glb-Min matches the reference both ways: not above (would under-report strain) and not
    # meaningfully below (both minimize all conformers to the same tolerance).
    assert glb.energy - truth < 0.5, (
        f"reported glb-Min ({glb.energy:.3f}) is {glb.energy - truth:.3f} kcal/mol ABOVE "
        f"the full-LBFGS reference ({truth:.3f}) -- strain is being under-reported.")
    assert glb.energy - truth > -1.0, (
        f"glb-Min ({glb.energy:.3f}) is {truth - glb.energy:.3f} kcal/mol BELOW the reference "
        f"({truth:.3f}) -- unexpectedly deep; investigate before trusting.")


def test_minimize_batch_matches_unbatched_energy_for_one_conformer(backend):
    """The batched mol_idx-segmented evaluation must reproduce the unbatched
    single-point energy exactly (rules out cross-conformer neighbor-list
    leakage in the batched AIMNet2Calculator call)."""
    gen = ETKDGv3Generator(random_seed=42)
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    confs = gen.generate(mol, 4, num_threads=1)
    conf_ids = [c.GetId() for c in confs.GetConformers()]

    prepared = backend.prepare(confs)
    e_unbatched = backend.single_point(prepared, conf_ids[0])

    import torch
    calc = backend._calculator()
    n_atoms = confs.GetNumAtoms()
    numbers_single = torch.tensor([a.GetAtomicNum() for a in confs.GetAtoms()],
                                  dtype=torch.int64)
    numbers = numbers_single.repeat(len(conf_ids))
    mol_idx = torch.repeat_interleave(torch.arange(len(conf_ids)), n_atoms)
    charge = torch.full((len(conf_ids),), float(prepared.payload.charge),
                        dtype=torch.float32)
    import numpy as np
    coords = np.empty((len(conf_ids), n_atoms, 3), dtype=np.float32)
    for i, cid in enumerate(conf_ids):
        coords[i] = confs.GetConformer(cid).GetPositions()
    x = torch.from_numpy(coords.reshape(-1, 3))
    data = {"coord": x, "numbers": numbers, "mol_idx": mol_idx, "charge": charge}
    out = calc.eval(data, forces=True)
    from strain_energy.backends import _EV_TO_KCAL
    e_batched = out["energy"][0].item() * _EV_TO_KCAL

    assert abs(e_unbatched - e_batched) < 1e-3


def test_neighbor_buffer_never_shrinks_across_molecules(backend):
    """A sparse molecule must NOT shrink the shared neighbour buffer -- the next denser one would
    have its neighbour list SILENTLY TRUNCATED.

    aimnet's AdaptiveNeighborList grows `max_neighbors` on overflow but ALSO shrinks it to fit
    whatever molecule it just saw (aimnet/calculators/calculator.py:198-200). We cache ONE
    calculator per worker process and push every molecule through it, so a run of sparse ligands
    drives the buffer down (measured in production sizes: 112 -> 64 -> 32) and every denser ligand
    afterwards is scored with a truncated neighbour list. It never recovers, because truncation caps
    the observed neighbour count AT the buffer size, so grow-on-overflow never fires again.

    Measured, identical coordinates, fresh calculator vs. one warmed on 9 other
    ligands: |dF| up to 9.10 eV/A -- against the _AIMNET2_FMAX = 0.02 eV/A convergence target -- and
    glb-Min wrong by 124 kcal/mol. Only the BATCHED path is affected (the serial path stays dense
    below nb_threshold=120 atoms and never builds a neighbour matrix), so this corrupted glb-Min
    while leaving the 13 ladder rungs clean: deltaE subtracted a poisoned subtrahend.

    Guarded by backends._pin_neighbor_buffer. This test FAILS against the unpinned calculator.
    """
    calc = backend._calculator()
    nb = getattr(calc, "_nblist", None)
    if nb is None:                      # CPU/dense-only build: nothing to guard
        pytest.skip("calculator exposes no _nblist")

    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 4, num_threads=1)
    prepared = backend.prepare(confs)
    conf_ids = [c.GetId() for c in confs.GetConformers()]

    # Stand in for "a denser molecule already grew the buffer". 8rsa_ADT is sparse enough that the
    # stock shrink fires on it, so an unpinned calculator drops the buffer right back down here.
    saved = nb.max_neighbors
    try:
        nb.max_neighbors = 256
        backend.minimize_batch(prepared, conf_ids, max_iters=3)
        assert nb.max_neighbors >= 256, (
            f"neighbour buffer SHRANK {256} -> {nb.max_neighbors} on a sparse molecule. The next "
            f"denser molecule will have its neighbour list silently truncated and its forces will "
            f"be wrong (measured: up to 9.10 eV/A, vs a {_AIMNET2_FMAX} eV/A convergence target).")
    finally:
        nb.max_neighbors = saved


def test_ladder_shape_and_sanity(backend):
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=10, num_threads=1)
    poses, _ = analyze_record(_first_record("8rsa_ADT.sdf"), backend, gen, opts)

    assert [p.type_label for p in poses] == EXPECTED_TYPES
    by_type = {p.type_label: p for p in poses}
    assert abs(by_type["glb Min"].delta_e) < 1e-6
    assert by_type["input"].delta_e >= -1e-6
