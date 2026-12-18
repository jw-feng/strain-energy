"""Smoke/regression tests for the MMFF ladder. Run: pytest -q (in the strain_energy
conda env -- this is where the strain_energy package and its OpenFF/AIMNet2 deps are
installed; the sdf_tools env does not have the strain_energy package itself)."""
import os

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from strain_energy.analysis import (Options, analyze_record, poses_to_mols,
                                    _FLAT_LABELS, _FLAT_WIDTHS, _FLAT_K,
                                    _HARM_LABELS, _HARM_WIDTHS, _HARM_K,
                                    _select_physical_glb, _collapsed_poses, Pose,
                                    _constraint_params,
                                    _min_pairwise_distance, _MIN_INTERATOMIC_DIST)
from strain_energy.backends import MMFFBackend, Prepared
from strain_energy.generators import ETKDGv3Generator
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")
# Derived from analysis._FLAT_LABELS, not hardcoded: the previous literal list still
# described the old 5-rung ladder (0.2/0.6/1.0/1.4/1.8) and silently went stale when the
# constrained series was widened to 9 rungs, leaving these assertions failing.
EXPECTED_TYPES = (["input", "H opt"]
                  + [f"cstr {w}A" for w in _FLAT_LABELS]
                  + ["loc Min", "glb Min", "near local Min (0.5A)", "near local Min (1A)"])


def _first_record(name):
    return next(io.read_records(os.path.join(MOLS, name)))


def _ref_query(name="4jpe_1M7_scaffold.sdf"):
    return Chem.SDMolSupplier(os.path.join(MOLS, name), removeHs=True, sanitize=True)[0]


def _by_type(poses):
    return {p.type_label: p for p in poses}


def test_mmff_ladder_shape_and_sanity():
    backend = MMFFBackend()
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=20, num_threads=1)
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), backend, gen, opts)

    assert [p.type_label for p in poses] == EXPECTED_TYPES
    assert is_ok
    by_type = {p.type_label: p for p in poses}
    # global minimum is the reference; input is strained (>= 0)
    assert abs(by_type["glb Min"].delta_e) < 1e-6
    assert by_type["input"].delta_e >= -1e-6
    # input aligns to itself
    assert by_type["input"].in_rmsd < 1e-3
    # constrained series: energy is non-increasing as the flat bottom widens
    cstr = [by_type[f"cstr {w}A"].delta_e for w in _FLAT_LABELS]
    assert all(cstr[i] + 1e-3 >= cstr[i + 1] for i in range(len(cstr) - 1))


def test_output_best_collapses_to_one():
    backend = MMFFBackend()
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=20, num_threads=1, max_rmsd=1.0)
    poses, _ = analyze_record(_first_record("4jpe_1M7.sdf"), backend, gen, opts)
    out = poses_to_mols(poses, "4jpe_1M7", opts)
    assert len(out) == 1
    assert float(out[0].GetProp("inRMSD")) <= 1.0
    assert out[0].GetProp("_orig_name_") == "4jpe_1M7"


def test_determinism_two_runs_match():
    backend = MMFFBackend()
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=20, num_threads=1)
    a, _ = analyze_record(_first_record("8rsa_ADT.sdf"), backend, gen, opts)
    b, _ = analyze_record(_first_record("8rsa_ADT.sdf"), backend, gen, opts)
    for pa, pb in zip(a, b):
        assert pa.type_label == pb.type_label
        assert abs(pa.delta_e - pb.delta_e) < 1e-2


def test_ref_restricts_rmsd_but_not_energy():
    backend = MMFFBackend()
    gen = ETKDGv3Generator(random_seed=42)
    base = analyze_record(_first_record("4jpe_1M7.sdf"), backend, gen,
                          Options(max_confs=20))[0]
    with_ref = analyze_record(_first_record("4jpe_1M7.sdf"), backend, gen,
                              Options(max_confs=20, ref_query=_ref_query()))[0]
    d0, d1 = _by_type(base), _by_type(with_ref)
    # deltaE is independent of the reference used for inRMSD
    for t in d0:
        assert abs(d0[t].delta_e - d1[t].delta_e) < 1e-6
    # input still aligns to itself over the scaffold subset
    assert d1["input"].in_rmsd < 1e-2
    # scaffold-restricted RMSD drops the flexible side chains -> smaller for glb Min
    assert d1["glb Min"].in_rmsd <= d0["glb Min"].in_rmsd + 1e-6
    assert d1["glb Min"].in_rmsd > 0.0


def test_premin_runs_and_ladder_sane():
    # exercise the -preMin path (flat-bottom restrained MMFF pre-min of the glb-Min
    # conformers) end to end; ladder must stay sane. (MMFF pre-min + MMFF scoring is
    # redundant but valid -- the CLI no-ops that combo; analyze_record does not.)
    backend = MMFFBackend()
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=20, num_threads=1, premin_ff="MMFF94s")
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), backend, gen, opts)
    assert [p.type_label for p in poses] == EXPECTED_TYPES
    d = _by_type(poses)
    assert abs(d["glb Min"].delta_e) < 1e-6
    assert d["input"].delta_e >= -1e-6


def test_opth_runs_and_is_sane():
    backend = MMFFBackend()
    gen = ETKDGv3Generator(random_seed=42)
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), backend, gen,
                                  Options(max_confs=20, opt_h=True))
    assert [p.type_label for p in poses] == EXPECTED_TYPES
    assert is_ok
    d = _by_type(poses)
    assert abs(d["glb Min"].delta_e) < 1e-6
    assert d["input"].delta_e >= -1e-6


# --------------------------------------------------------------------------------------------- #
# glb-Min physicality sanity check (docs/AIMNet2_Backend.md, "Collapsed geometries")
#
# An NNP with no short-range repulsion scores a COLLAPSED geometry as spuriously LOW, so a correct
# optimizer converges there and it wins min() -> glb-Min is a non-molecule and strain is OVER-reported.
# _select_physical_glb rejects any glb-Min candidate whose MINIMIZED geometry is unphysical, for ALL
# backends (it lives in analyze_record, downstream of the backend).
# --------------------------------------------------------------------------------------------- #
def _mol_with_conformers(coords_list):
    """A small mol (3 atoms) carrying one conformer per entry in coords_list (each (3,3))."""
    m = Chem.RWMol()
    for _ in range(3):
        m.AddAtom(Chem.Atom(6))
    m.AddBond(0, 1, Chem.BondType.SINGLE)
    m.AddBond(1, 2, Chem.BondType.SINGLE)
    mol = m.GetMol()
    for coords in coords_list:
        conf = Chem.Conformer(3)
        for i, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        mol.AddConformer(conf, assignId=True)
    return mol


_PHYS = [(0, 0, 0), (1.5, 0, 0), (3.0, 0, 0)]         # dmin 1.5 Å -- fine
_COLLAPSED = [(0, 0, 0), (0.1, 0, 0), (1.5, 0, 0)]    # dmin 0.1 Å -- impossible


def test_min_pairwise_distance():
    assert _min_pairwise_distance(np.array(_PHYS, dtype=float)) == pytest.approx(1.5)
    assert _min_pairwise_distance(np.array(_COLLAPSED, dtype=float)) == pytest.approx(0.1)


def test_select_physical_glb_excludes_collapsed(capsys):
    # conf 0 is COLLAPSED and has the LOWEST energy -- the naive argmin would pick it.
    mol = _mol_with_conformers([_COLLAPSED, _PHYS, _PHYS])
    prepared = Prepared(mol=mol, payload=None)
    candidates = [(-100.0, 0), (-10.0, 1), (-5.0, 2)]
    e, cid = _select_physical_glb(prepared, candidates, "lig")
    assert (e, cid) == (-10.0, 1)                      # the lowest-energy PHYSICAL conformer
    err = capsys.readouterr().err
    assert "conformer 0" in err and "COLLAPSED" in err


def test_select_physical_glb_all_collapsed_raises():
    mol = _mol_with_conformers([_COLLAPSED, _COLLAPSED])
    prepared = Prepared(mol=mol, payload=None)
    with pytest.raises(ValueError, match="unphysical geometry"):
        _select_physical_glb(prepared, [(-100.0, 0), (-50.0, 1)], "lig")


class _CollapsingBackend(MMFFBackend):
    """MMFF, but its batch minimizer drives the lowest-energy conformer into a clash -- a stand-in for
    the AIMNet2 NNP hole, using a real backend so the whole ladder runs."""
    def minimize_batch(self, prepared, conf_ids, *, max_iters=2000, num_threads=1):
        energies = super().minimize_batch(prepared, conf_ids,
                                          max_iters=max_iters, num_threads=num_threads)
        worst = min(range(len(energies)), key=lambda i: energies[i])
        conf = prepared.mol.GetConformer(conf_ids[worst])          # collapse two atoms together
        p0 = conf.GetAtomPosition(0)
        conf.SetAtomPosition(1, Point3D(p0.x + 0.20, p0.y, p0.z))  # 0.20 Å -- impossible
        energies[worst] = min(energies) - 500.0                    # ...and make it "win"
        return energies


def test_analyze_record_excludes_collapsed_glb_candidate(capsys, monkeypatch):
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=20, num_threads=1)
    rec = _first_record("4jpe_1M7.sdf")

    poses, _ = analyze_record(rec, _CollapsingBackend(), gen, opts)
    glb = _by_type(poses)["glb Min"]
    err = capsys.readouterr().err
    assert "COLLAPSED" in err and "excluded" in err
    # the reported glb-Min must be a physical conformer, not the -500 collapsed one
    assert _min_pairwise_distance(glb.mol.GetConformer(glb.conf_id).GetPositions()) \
        >= _MIN_INTERATOMIC_DIST

    # SHOWN TO FAIL: with the check disabled (threshold 0), the collapsed conformer wins glb-Min.
    monkeypatch.setattr("strain_energy.analysis._MIN_INTERATOMIC_DIST", 0.0)
    poses2, _ = analyze_record(rec, _CollapsingBackend(), gen, opts)
    glb2 = _by_type(poses2)["glb Min"]
    assert _min_pairwise_distance(glb2.mol.GetConformer(glb2.conf_id).GetPositions()) < 0.85


# --------------------------------------------------------------------------------------------- #
# Ladder-rung / loc-Min physicality (docs/AIMNet2_Backend.md, "Collapsed geometries")
#
# _select_physical_glb guards glb-Min (which has ~500 fallback candidates). The ladder rungs and
# loc-Min have ONE geometry each, so a collapse there routes the whole record to -bad. And a collapsed
# loc-Min must NOT be substituted as glb-Min (its e_loc is spuriously low). Measured: 9vrr_A1ETL's
# loc-Min collapsed to dmin 0.38 Å.
# --------------------------------------------------------------------------------------------- #
def test_collapsed_poses_detects_unphysical_ladder_pose():
    mol = _mol_with_conformers([_PHYS, _COLLAPSED, _PHYS])
    poses = [Pose("loc Min", mol, 0, -10.0), Pose("cstr 0.2A", mol, 1, -5.0),
             Pose("glb Min", mol, 2, -8.0)]
    assert _collapsed_poses(poses) == ["cstr 0.2A"]           # only the collapsed one
    assert _collapsed_poses([poses[0], poses[2]]) == []       # all physical


class _CollapsingLocMinBackend(MMFFBackend):
    """MMFF, but the FREE minimization (loc-Min: no fixed atoms, no restraints) collapses two atoms
    and reports a spuriously low energy -- a stand-in for the AIMNet2 NNP hole in the crystal-pose
    relaxation. input/H-opt (fixed atoms) and cstr rungs (restraints) are untouched."""
    def minimize(self, prepared, conf_id=-1, *, fixed_atoms=None, restraints=None, max_iters=2000):
        e = super().minimize(prepared, conf_id, fixed_atoms=fixed_atoms,
                             restraints=restraints, max_iters=max_iters)
        if not fixed_atoms and not restraints:               # == loc-Min, the only free minimize
            conf = prepared.mol.GetConformer(conf_id)
            p0 = conf.GetAtomPosition(0)
            conf.SetAtomPosition(1, Point3D(p0.x + 0.20, p0.y, p0.z))   # collapse -> dmin 0.20 Å
            return -1.0e6                                    # ...and spuriously low, to test substitution
        return e


def test_collapsed_loc_min_flags_bad_and_is_not_substituted(capsys):
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), _CollapsingLocMinBackend(),
                                  ETKDGv3Generator(random_seed=42), Options(max_confs=20, num_threads=1))
    assert not is_ok                                         # collapsed loc-Min -> -bad
    assert "[collapse]" in capsys.readouterr().err
    glb = _by_type(poses)["glb Min"]
    # the collapsed loc-Min (-1e6) must NOT have been substituted as glb-Min
    assert glb.energy > -1.0e5, "collapsed loc-Min was wrongly substituted as glb-Min"
    assert _min_pairwise_distance(glb.mol.GetConformer(glb.conf_id).GetPositions()) \
        >= _MIN_INTERATOMIC_DIST


class _LowPhysicalLocMinBackend(MMFFBackend):
    """loc-Min stays PHYSICAL but 100 kcal/mol below glb -- the genuine 'ETKDG missed the basin' case
    that SHOULD substitute loc as glb and flag -bad (regression: the loc_physical guard must not break
    this path)."""
    def minimize(self, prepared, conf_id=-1, *, fixed_atoms=None, restraints=None, max_iters=2000):
        e = super().minimize(prepared, conf_id, fixed_atoms=fixed_atoms,
                             restraints=restraints, max_iters=max_iters)
        return e - 100.0 if (not fixed_atoms and not restraints) else e


def test_physical_loc_min_below_glb_still_substitutes_and_flags_bad():
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), _LowPhysicalLocMinBackend(),
                                  ETKDGv3Generator(random_seed=42), Options(max_confs=20, num_threads=1))
    assert not is_ok                                         # loc beats glb -> flagged
    glb = _by_type(poses)["glb Min"]
    # a PHYSICAL loc-Min below glb IS substituted (glb-Min deltaE is 0 by definition)
    assert abs(glb.delta_e) < 1e-6


# --------------------------------------------------------------------------------------------- #
# near-local-Min rungs (docs plan: "add near-local-Min ladder rungs")
# --------------------------------------------------------------------------------------------- #
class _NearLocMinBackend(MMFFBackend):
    """Captures loc-Min's geometry+energy (the single free-minimize call), then plants a
    near-identical (RMSD~0) but lower-energy conformer into the glb-Min ensemble at
    conf_ids[0] -- a deterministic fixture for the near-local-Min rung tests."""
    def __init__(self, *, offset=-5.0):
        super().__init__()
        self.loc_coords = None
        self.loc_energy = None
        self.offset = offset

    def minimize(self, prepared, conf_id=-1, *, fixed_atoms=None, restraints=None, max_iters=2000):
        e = super().minimize(prepared, conf_id, fixed_atoms=fixed_atoms,
                             restraints=restraints, max_iters=max_iters)
        if not fixed_atoms and not restraints and self.loc_coords is None:
            self.loc_coords = prepared.mol.GetConformer(conf_id).GetPositions().copy()
            self.loc_energy = e
        return e

    def minimize_batch(self, prepared, conf_ids, *, max_iters=2000, num_threads=1):
        energies = super().minimize_batch(prepared, conf_ids, max_iters=max_iters,
                                          num_threads=num_threads)
        conf = prepared.mol.GetConformer(conf_ids[0])
        for i, (x, y, z) in enumerate(self.loc_coords):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        energies[0] = self.loc_energy + self.offset
        return energies


def test_near_local_min_picks_up_close_lower_energy_candidate():
    backend = _NearLocMinBackend(offset=-5.0)
    poses, _ = analyze_record(_first_record("4jpe_1M7.sdf"), backend,
                              ETKDGv3Generator(random_seed=42),
                              Options(max_confs=20, num_threads=1))
    d = _by_type(poses)
    for label in ("near local Min (0.5A)", "near local Min (1A)"):
        assert d[label].energy == pytest.approx(backend.loc_energy - 5.0, abs=1e-3)
        assert d[label].energy < d["loc Min"].energy - 1.0


def test_near_local_min_falls_back_to_loc_min_when_ensemble_has_no_close_candidate():
    poses, _ = analyze_record(_first_record("4jpe_1M7.sdf"), MMFFBackend(),
                              ETKDGv3Generator(random_seed=42),
                              Options(max_confs=20, num_threads=1))
    d = _by_type(poses)
    # with only 20 real ETKDG conformers, none land within 0.5A of loc Min after independent
    # free minimization (measured empirically, not assumed -- matches the 0.5A hit-rate of
    # 2/10 found on real ligands at n=500; see docs/Architecture.md).
    assert d["near local Min (0.5A)"].energy == pytest.approx(d["loc Min"].energy, abs=1e-9)
    assert d["near local Min (0.5A)"].conf_id == d["loc Min"].conf_id


class _NearLocMinCollapsedBackend(MMFFBackend):
    """Plants a near-identical-to-loc-Min (RMSD~0) but COLLAPSED, spuriously-low-energy
    conformer into the ensemble -- tests that the near-local-Min pool excludes unphysical
    candidates even when they're geometrically close to loc Min."""
    def __init__(self):
        super().__init__()
        self.loc_coords = None
        self.loc_energy = None

    def minimize(self, prepared, conf_id=-1, *, fixed_atoms=None, restraints=None, max_iters=2000):
        e = super().minimize(prepared, conf_id, fixed_atoms=fixed_atoms,
                             restraints=restraints, max_iters=max_iters)
        if not fixed_atoms and not restraints and self.loc_coords is None:
            self.loc_coords = prepared.mol.GetConformer(conf_id).GetPositions().copy()
            self.loc_energy = e
        return e

    def minimize_batch(self, prepared, conf_ids, *, max_iters=2000, num_threads=1):
        energies = super().minimize_batch(prepared, conf_ids, max_iters=max_iters,
                                          num_threads=num_threads)
        conf = prepared.mol.GetConformer(conf_ids[0])
        for i, (x, y, z) in enumerate(self.loc_coords):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        p0 = conf.GetAtomPosition(0)
        conf.SetAtomPosition(1, Point3D(p0.x + 0.20, p0.y, p0.z))  # collapse -> impossible
        energies[0] = self.loc_energy - 1000.0                     # spuriously low
        return energies


def test_near_local_min_excludes_collapsed_candidate_even_if_close():
    backend = _NearLocMinCollapsedBackend()
    poses, _ = analyze_record(_first_record("4jpe_1M7.sdf"), backend,
                              ETKDGv3Generator(random_seed=42),
                              Options(max_confs=20, num_threads=1))
    d = _by_type(poses)
    for label in ("near local Min (0.5A)", "near local Min (1A)"):
        near = d[label]
        assert near.energy > backend.loc_energy - 900.0    # NOT the collapsed -1000 candidate
        assert _min_pairwise_distance(near.mol.GetConformer(near.conf_id).GetPositions()) \
            >= _MIN_INTERATOMIC_DIST


def test_constraint_params_flat_vs_harmonic():
    widths, ks, labels = _constraint_params(Options(harmonic=False))
    assert widths == _FLAT_WIDTHS
    assert ks == _FLAT_K
    assert labels == _FLAT_LABELS
    assert labels == ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]

    widths, ks, labels = _constraint_params(Options(harmonic=True))
    assert widths == _HARM_WIDTHS
    assert ks == _HARM_K
    assert labels == _HARM_LABELS


def test_poses_to_mols_tags_and_props():
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), MMFFBackend(),
                                  ETKDGv3Generator(random_seed=42), Options(max_confs=20, num_threads=1))
    assert is_ok
    mols = poses_to_mols(poses, "record_name_x", Options(max_confs=20, num_threads=1))
    assert len(mols) == len(poses)
    for pose, mol in zip(poses, mols):
        assert mol.GetProp("type") == pose.type_label
        assert float(mol.GetProp("deltaE")) == pytest.approx(pose.delta_e, abs=0.005)
        assert float(mol.GetProp("inRMSD")) == pytest.approx(pose.in_rmsd, abs=0.005)
        assert mol.GetProp("_orig_name_") == "record_name_x"


def test_poses_to_mols_output_best_keeps_only_the_selected_pose():
    poses, is_ok = analyze_record(_first_record("4jpe_1M7.sdf"), MMFFBackend(),
                                  ETKDGv3Generator(random_seed=42), Options(max_confs=20, num_threads=1))
    assert is_ok
    # a generous RMSD cutoff that keeps several poses eligible
    opts = Options(max_confs=20, num_threads=1, max_rmsd=5.0)
    mols = poses_to_mols(poses, "record_name_x", opts)
    eligible = [p for p in poses if p.in_rmsd <= opts.max_rmsd]
    best = min(eligible, key=lambda p: p.delta_e)
    assert len(mols) == 1
    assert mols[0].GetProp("type") == best.type_label
