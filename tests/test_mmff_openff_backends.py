"""Regression tests for the classical backends: MMFF94s, openff-2.2.0, openff-2.2.0-gbsa.

The two invariants here both exist because they were violated (or nearly so) elsewhere:

* `minimize_batch` must index by conformer **ID**, not position. MMFFBackend used to do
  `res[conf_id]` against a POSITION-indexed list. That is correct only for a freshly
  embedded mol (ids 0..N-1) -- which is all `analyze_record` passes -- but returns the
  WRONG conformer's energy (silently) and then IndexErrors once a conformer is removed.
* `minimize_batch` energies must sit on the SAME footing as `minimize`. These backends set
  `batch_matches_serial = True`, so `analyze_record` reports glb-Min straight from the
  batch; if the batch converged differently from the ladder's `minimize`, every
  `deltaE = E(pose) - E(glb_min)` would be biased. That is exactly the bug that shipped in
  the AIMNet2 backend (see docs/AIMNet2_Backend.md), so it is pinned down here.
"""
import os

import pytest
from rdkit import Chem

from strain_energy.backends import MMFFBackend
from strain_energy.generators import ETKDGv3Generator
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")


def _mol():
    return io.add_hydrogens(next(io.read_records(os.path.join(MOLS, "8rsa_ADT.sdf"))))


def _backends():
    """MMFF always; OpenFF/GBSA only if the (heavy, optional) OpenFF stack is present."""
    out = [("MMFF94s", MMFFBackend())]
    try:
        from strain_energy.backends import OpenFFBackend, OpenFFGBSABackend
        out += [("openff-2.2.0", OpenFFBackend()),
                ("openff-2.2.0-gbsa", OpenFFGBSABackend())]
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    return out


def test_mmff_minimize_batch_indexes_by_conformer_id_not_position():
    """MMFFOptimizeMoleculeConfs returns a POSITION-indexed list; conf_ids are IDs.

    With ids [0,1,3,4] the old `res[conf_id]` returned position 3's energy for id 3
    (silently wrong) and IndexErrored on id 4.
    """
    mol = _mol()
    confs = ETKDGv3Generator(random_seed=42).generate(mol, 5, num_threads=1)
    confs.RemoveConformer(2)                       # ids 0,1,3,4 -- no longer positions
    ids = [c.GetId() for c in confs.GetConformers()]
    assert ids == [0, 1, 3, 4]                     # the condition under test

    be = MMFFBackend()
    prepared = be.prepare(confs)
    batch = be.minimize_batch(prepared, ids, max_iters=2000)   # must not raise

    # minimize_batch relaxes in place, so a single point at the final geometry is the truth
    truth = [be.single_point(prepared, cid) for cid in ids]
    for cid, got, exp in zip(ids, batch, truth):
        assert abs(got - exp) < 0.01, (
            f"conf id {cid}: minimize_batch reported {got:.3f} but the conformer's actual "
            f"energy is {exp:.3f} -- ids are being used as positions")


@pytest.mark.parametrize("name,backend", _backends(), ids=[n for n, _ in _backends()])
def test_minimize_batch_is_on_the_same_footing_as_minimize(name, backend):
    """batch_matches_serial=True is a PROMISE: minimize_batch must land where minimize does.

    analyze_record reports glb-Min straight from minimize_batch for these backends, while
    every ladder rung uses minimize. If the two converge differently, deltaE is biased.
    """
    assert backend.batch_matches_serial is True

    mol = _mol()
    # identical starting conformers for both paths
    g_ser = ETKDGv3Generator(random_seed=42).generate(mol, 4, num_threads=1)
    g_bat = ETKDGv3Generator(random_seed=42).generate(mol, 4, num_threads=1)
    ids = [c.GetId() for c in g_ser.GetConformers()]

    p_ser, p_bat = backend.prepare(g_ser), backend.prepare(g_bat)
    e_serial = [backend.minimize(p_ser, c, max_iters=2000) for c in ids]
    e_batch = backend.minimize_batch(p_bat, ids, max_iters=2000)

    for c, s, b in zip(ids, e_serial, e_batch):
        assert abs(b - s) < 0.05, (
            f"{name} conf {c}: minimize_batch={b:.4f} vs minimize={s:.4f} -- glb-Min would "
            f"sit on a different footing than the ladder rungs and bias every deltaE")

    # and the batch energy must equal a single point at the geometry the batch produced
    for c, b in zip(ids, e_batch):
        assert abs(b - backend.single_point(p_bat, c)) < 1e-3
