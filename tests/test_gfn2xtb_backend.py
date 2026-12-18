"""Regression tests for GFN2XTBALPBBackend (GFN2-xTB + ALPB implicit water,
hybrid: in-process tblite for restrained/fixed-atom rungs, native ANCopt via
the `xtb` CLI for free minimization). Needs both `tblite` (Python) and the
`xtb` binary on PATH -- skipped automatically if either is missing. Kept to a
small -maxConfs. Run: pytest -q (in the strain_energy conda env). See
docs/GFN2_xTB_ALPB_Backend.md.
"""
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("tblite")
if shutil.which("xtb") is None:
    pytest.skip("xtb CLI binary not on PATH", allow_module_level=True)

from strain_energy.analysis import Options, analyze_record
from strain_energy.backends import GFN2XTBALPBBackend
from strain_energy.generators import ETKDGv3Generator
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")
EXPECTED_TYPES = ["input", "H opt", "cstr 0.2A", "cstr 0.3A", "cstr 0.4A",
                  "cstr 0.5A", "cstr 0.6A", "cstr 0.7A", "cstr 0.8A",
                  "cstr 0.9A", "cstr 1.0A", "loc Min", "glb Min",
                  "near local Min (0.5A)", "near local Min (1A)"]


def _first_record(name):
    return next(io.read_records(os.path.join(MOLS, name)))


@pytest.fixture(scope="module")
def backend():
    return GFN2XTBALPBBackend()


def test_fixed_atoms_are_exact(backend):
    """The constrained (tblite + ASE FixAtoms) path must hold fixed atoms
    exactly -- the reason it is used instead of xtb's native $fix, which was
    found to drift ~0.011 A in practice."""
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    heavy = io.heavy_atom_indices(mol)
    ref_pos = np.array(mol.GetConformer(0).GetPositions())

    prepared = backend.prepare(mol)
    backend.minimize(prepared, 0, fixed_atoms=heavy, max_iters=100)

    new_pos = np.array(mol.GetConformer(0).GetPositions())
    moved = np.linalg.norm(new_pos[heavy] - ref_pos[heavy], axis=1)
    assert np.all(moved < 1e-8)


def test_restraint_stays_within_flat_bottom_width(backend):
    """A tight restraint should keep every atom close to its reference
    position (within noise of the flat-bottom width)."""
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    all_atoms = list(range(mol.GetNumAtoms()))
    ref_pos = np.array(mol.GetConformer(0).GetPositions())
    width = 0.2

    prepared = backend.prepare(mol)
    restraints = [(idx, width, 5.0) for idx in all_atoms]
    backend.minimize(prepared, 0, restraints=restraints, max_iters=500)

    new_pos = np.array(mol.GetConformer(0).GetPositions())
    d = np.linalg.norm(new_pos - ref_pos, axis=1)
    # flat-bottom allows drift beyond width if xtb's own gradient pulls hard
    # enough to outweigh the restraint, but should stay in a tight band, not
    # wander freely (a free/unconstrained relaxation would move much further)
    assert np.median(d) < width * 3


def test_ladder_shape_and_sanity(backend):
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=5, num_threads=1)
    poses, _ = analyze_record(_first_record("8rsa_ADT.sdf"), backend, gen, opts)

    assert [p.type_label for p in poses] == EXPECTED_TYPES
    by_type = {p.type_label: p for p in poses}
    assert abs(by_type["glb Min"].delta_e) < 1e-6
    assert by_type["input"].delta_e >= -1e-6


def test_minimize_batch_threaded_matches_serial(backend):
    """The threaded `minimize_batch` must return the SAME energies (and write
    back the SAME geometries) as looping the serial free-minimization path.

    Each conformer runs the identical native-ANCopt `_run_opt`, and xtb is
    deterministic per input geometry, so parallelizing across threads must not
    change any result -- this guards `batch_matches_serial = True`. Two mols are
    embedded independently with the SAME seed + single thread (deterministic, so
    bit-identical starting coordinates) to give the two paths the same input."""
    import numpy as np

    mol = io.add_hydrogens(_first_record("4wpf_3SN.sdf"))
    gen = ETKDGv3Generator(random_seed=7)

    serial_mol = gen.generate(mol, 6, num_threads=1)
    thread_mol = gen.generate(mol, 6, num_threads=1)
    conf_ids = [c.GetId() for c in serial_mol.GetConformers()]
    assert len(conf_ids) >= 2  # need a real batch for the threaded path to engage

    prep_serial = backend.prepare(serial_mol)
    serial_e = [backend.minimize(prep_serial, cid) for cid in conf_ids]

    prep_thread = backend.prepare(thread_mol)
    thread_e = backend.minimize_batch(prep_thread, conf_ids, num_threads=4)

    assert np.allclose(thread_e, serial_e, atol=1e-4)
    # geometries must be written back identically (same optimized coords)
    for cid in conf_ids:
        sp = serial_mol.GetConformer(cid).GetPositions()
        tp = thread_mol.GetConformer(cid).GetPositions()
        assert np.allclose(tp, sp, atol=1e-4)
