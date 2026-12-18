"""Per-molecule strain-energy ladder driver."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from . import io
from .backends import EnergyBackend
from .generators import ConformerGenerator


def _warn(msg):
    print(msg, file=sys.stderr)


# Minimum interatomic distance (Å) a physically possible geometry can have. In a real molecule the
# smallest atom-atom distance IS a bond length (the shortest X-H bond), so "closer than any bond can
# possibly be" is a chemistry-grounded clash test. Used to reject COLLAPSED glb-Min candidates: an NNP
# with no short-range repulsion (AIMNet2) scores a collapsed geometry as spuriously LOW, so a correct
# optimizer converges there and it wins min(). See docs/AIMNet2_Backend.md, "Collapsed geometries".
# Measured, NOT guessed: over 30,000 ETKDG conformers the min-pairwise-distance distribution is sharply
# bimodal with an EMPTY gap in [0.50, 0.94] Å, so any threshold there drops the identical clashed set.
_MIN_INTERATOMIC_DIST = 0.85


def _min_pairwise_distance(positions: np.ndarray) -> float:
    """Smallest distance between any two atoms. In a healthy molecule this is the shortest BOND."""
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def _select_physical_glb(prepared_gen, candidates, name):
    """Lowest-energy glb-Min candidate whose MINIMIZED geometry is physical.

    ``candidates`` is an iterable of ``(energy, conf_id)``. Walks in ascending energy and returns the
    first candidate whose minimized geometry passes the ``_MIN_INTERATOMIC_DIST`` clash test; every
    collapsed candidate below it is warned about and skipped (a collapsed conformer at high energy was
    never competing for glb-Min, so it stays silent). Raises if none survive -> the record is routed to
    -bad by cli._run_one.

    The geometry is read from ``prepared_gen.mol``, which every backend mutates in place with the
    minimized coordinates and is the same object the glb-Min pose is built from -- so this checks
    exactly what would be reported. See docs/AIMNet2_Backend.md, "Collapsed geometries".
    """
    mol = prepared_gen.mol
    for e, cid in sorted(candidates, key=lambda t: t[0]):
        d = _min_pairwise_distance(mol.GetConformer(cid).GetPositions())
        if d >= _MIN_INTERATOMIC_DIST:
            return e, cid
        _warn(f"[glb-min] {name}: conformer {cid} minimized to a COLLAPSED geometry "
              f"(atoms {d:.3f} Å apart < {_MIN_INTERATOMIC_DIST} Å) with a spuriously low energy "
              f"{e:.3f} kcal/mol; excluded from glb-Min candidacy.")
    raise ValueError(
        f"every glb-Min candidate minimized to an unphysical geometry "
        f"(< {_MIN_INTERATOMIC_DIST} Å); the conformer pool is unusable")


def _collapsed_poses(poses):
    """Ladder poses whose MINIMIZED geometry is unphysical -- an NNP hole (docs/AIMNet2_Backend.md,
    "Collapsed geometries"). Returns their type labels.

    `_select_physical_glb` guards glb-Min, which has ~500 candidates to fall back on. The ladder rungs
    and loc-Min have exactly one geometry each, so there is nothing to fall back to -- a collapse there
    makes the record untrustworthy (its energy is a spurious NNP-hole value) and it is routed to -bad.
    Never fires for classical backends: a clash costs a huge POSITIVE FF energy, so MMFF/OpenFF/xTB
    never minimize INTO one.
    """
    out = []
    for p in poses:
        d = _min_pairwise_distance(p.mol.GetConformer(p.conf_id).GetPositions())
        if d < _MIN_INTERATOMIC_DIST:
            out.append(p.type_label)
    return out

# Flat-bottom (default): widths vary, force constant fixed at 5.0 kcal/mol/Å².
_FLAT_WIDTHS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
_FLAT_K = [5.0] * len(_FLAT_WIDTHS)
_FLAT_LABELS = ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]
# Harmonic (-harmonic): width 0, force constant decreases.
_HARM_WIDTHS = [0.0] * 5
_HARM_K = [4.0, 1.0, 0.25, 0.0625, 0.016]
_HARM_LABELS = ["1/4", "1", "4", "16", "64"]

_H_PRERELAX_ITERS = 200
_FULL_ITERS = 2000

# glb-Min conformer pre-minimization (flat-bottom, heavy-atom restrained; W=1.0 / K=50).
# Relieves crude ETKDG local strain before the backend's glb-Min search, while the stiff
# W-radius wall blocks torsional basin-hopping (energy-safe: glb-Min then minimizes freely,
# so the restraint touches only the starting geometry). The restraint is NOT optional: an
# unrestrained free MMFF pre-min merges conformer basins and loses the true minimum (it
# failed the "never worse than no pre-min" gate on 2/20 molecules).
#
# STATUS -- see docs/AIMNet2_Backend.md:
#  * AIMNet2: NO LONGER JUSTIFIED (measured, n=25, post glb-Min-polish fix). It is SLOWER
#    (0.85x: it costs ~9.7 s/mol and converged-system compaction already captures the FIRE
#    saving it used to provide), and its apparent accuracy benefit was an artifact -- it was
#    compensating for FIRE under-convergence, which the now-working LBFGS polish fixes
#    properly. Effect on the REPORTED glb-Min: -0.279 kcal/mol, 95% CI [-0.913, +0.176]
#    (CI spans zero; better on only 13/25). REMOVED from `cli._PREMIN_AUTO_BACKENDS`.
#  * gfn2-xtb-alpb: KEEP -- measured separately (n=25) and the verdict is the
#    OPPOSITE: 1.50x FASTER with pre-min (2988 -> 1990 s/mol; the pre-min itself costs only
#    23.6 s) and no accuracy effect (+0.054 kcal/mol, 95% CI [-0.006, +0.130], spans zero).
#    Two reasons the verdicts differ: (1) ANCopt costs orders of magnitude more per conformer
#    than AIMNet2's batched-GPU FIRE, so pre-min's fixed MMFF cost is negligible here and
#    dominant there; (2) this backend has batch_matches_serial=True and properly minimizes ALL
#    ~500 conformers, so it never had the no-op-polish confound that pre-min was silently
#    compensating for on AIMNet2.
_PREMIN_W = 1.0
_PREMIN_K = 50.0
_PREMIN_ITERS = 1000


@dataclass
class Options:
    max_confs: int = 500
    harmonic: bool = False
    opt_h: bool = False
    num_threads: int = 1
    max_rmsd: float = 999.0        # -outputBest
    ref_query: Chem.Mol | None = None  # -ref fragment (with 3D coords)
    premin_ff: str | None = None  # -preMin: FF to pre-relax glb-Min confs, or None


@dataclass
class Pose:
    type_label: str
    mol: Chem.Mol
    conf_id: int
    energy: float
    delta_e: float = 0.0
    in_rmsd: float = 0.0


def _add_conformer_copy(mol: Chem.Mol, src_conf_id: int) -> int:
    conf = Chem.Conformer(mol.GetConformer(src_conf_id))
    return mol.AddConformer(conf, assignId=True)


def _constraint_params(options: Options):
    if options.harmonic:
        return _HARM_WIDTHS, _HARM_K, _HARM_LABELS
    return _FLAT_WIDTHS, _FLAT_K, _FLAT_LABELS


def _premin_conformers(gen: Chem.Mol, premin_ff: str) -> None:
    """Flat-bottom heavy-atom-restrained FF pre-minimization of ``gen``'s conformers,
    IN PLACE, to shorten the downstream glb-Min (see docs/AIMNet2_Backend.md).

    Best-effort: on FF parametrization/minimization failure the raw ETKDG
    coordinates are left untouched (pre-min is an optimization, never a correctness
    requirement) — the record is still scored normally from raw coords.
    """
    from .backends import MMFFBackend, OpenFFBackend
    if premin_ff == "MMFF94s":
        pm = MMFFBackend(variant="MMFF94s")
    elif premin_ff == "openff-2.2.0":
        pm = OpenFFBackend()
    else:
        return
    heavy = io.heavy_atom_indices(gen)
    restraints = [(idx, _PREMIN_W, _PREMIN_K) for idx in heavy]
    try:
        prepared = pm.prepare(gen)
        for c in gen.GetConformers():
            pm.minimize(prepared, c.GetId(), restraints=restraints,
                        max_iters=_PREMIN_ITERS)
    except Exception as e:  # noqa: BLE001 - pre-min is best-effort
        _warn(f"[premin] {premin_ff} pre-min failed ({type(e).__name__}: {e}); "
              f"using raw ETKDG coords")


def analyze_record(record: Chem.Mol, backend: EnergyBackend,
                   generator: ConformerGenerator, options: Options) -> tuple[list[Pose], bool]:
    """Run the full ladder for one input record.

    Returns (ordered poses, is_ok). is_ok is False when the local minimum beats
    the ETKDG "global" minimum (record should be routed to -bad).
    """
    is_ok = True
    mol = io.add_hydrogens(record)
    all_atoms = list(range(mol.GetNumAtoms()))
    heavy = io.heavy_atom_indices(mol)

    prepared = backend.prepare(mol)

    # conf 0 = input pose: pre-relax hydrogens (heavy atoms fixed) so the added
    # H aren't at raw idealized positions. This is the inRMSD reference geometry.
    ref_conf = 0
    e_input = backend.minimize(prepared, ref_conf, fixed_atoms=heavy,
                               max_iters=_H_PRERELAX_ITERS)
    poses: list[Pose] = [Pose("input", mol, ref_conf, e_input)]

    # H opt: full hydrogens-only optimization from the input geometry.
    hopt_conf = _add_conformer_copy(mol, ref_conf)
    e_hopt = backend.minimize(prepared, hopt_conf, fixed_atoms=heavy,
                              max_iters=_FULL_ITERS)
    poses.append(Pose("H opt", mol, hopt_conf, e_hopt))

    # -optH: constrained series + loc Min start from the H-optimized geometry.
    start_conf = hopt_conf if options.opt_h else ref_conf

    # Constrained series (restrain all atoms toward the start geometry).
    widths, ks, labels = _constraint_params(options)
    for w, k, label in zip(widths, ks, labels):
        c = _add_conformer_copy(mol, start_conf)
        restraints = [(idx, w, k) for idx in all_atoms]
        e = backend.minimize(prepared, c, restraints=restraints, max_iters=_FULL_ITERS)
        poses.append(Pose(f"cstr {label}A", mol, c, e))

    # loc Min: free minimization from the start geometry.
    loc_conf = _add_conformer_copy(mol, start_conf)
    e_loc = backend.minimize(prepared, loc_conf, max_iters=_FULL_ITERS)
    poses.append(Pose("loc Min", mol, loc_conf, e_loc))

    # glb Min: ETKDG conformers -> free-minimize all -> lowest energy.
    gen = generator.generate(mol, options.max_confs, num_threads=options.num_threads)
    if options.premin_ff:
        _premin_conformers(gen, options.premin_ff)
    prepared_gen = backend.prepare(gen)
    conf_ids = [c.GetId() for c in gen.GetConformers()]
    energies = backend.minimize_batch(prepared_gen, conf_ids,
                                      max_iters=_FULL_ITERS,
                                      num_threads=options.num_threads)
    name = record.GetProp("_Name") if record.HasProp("_Name") else ""
    if not backend.batch_matches_serial:
        # The top-K refine path (batch searches, minimize re-ranks the best few) was removed with
        # the design-B batched-LBFGS fix: minimize_batch now IS the batched form of minimize, so
        # every backend is batch_matches_serial=True and glb-Min comes straight from the batch. A
        # backend that sets this False no longer has a supported glb-Min path -- fail loudly rather
        # than silently mis-report. See docs/AIMNet2_Backend.md.
        raise NotImplementedError(
            f"{getattr(backend, 'name', type(backend).__name__)}: batch_matches_serial=False is no "
            f"longer supported (the top-K glb-Min refine path was removed in design B)")
    # glb-Min = the lowest-energy conformer whose MINIMIZED geometry is physical. The energy check
    # alone is not enough: an NNP with no short-range repulsion scores a collapsed conformer as
    # spuriously low, so the raw argmin could report a non-molecule and OVER-report strain.
    # See docs/AIMNet2_Backend.md, "Collapsed geometries".
    e_glb, best_cid = _select_physical_glb(prepared_gen, zip(energies, conf_ids), name)
    glb_pose = Pose("glb Min", gen, best_cid, e_glb)

    # Sanity check: if the local min is >0.5 kcal below the "global" min, ETKDG missed it —
    # substitute local as global and flag the record. But ONLY if loc-Min is itself physical: an
    # NNP with no short-range repulsion can minimize the free crystal-pose relaxation INTO a hole
    # (measured, 9vrr_A1ETL), giving a spuriously low e_loc; letting that substitute as
    # glb-Min would poison every deltaE. See docs/AIMNet2_Backend.md, "Collapsed geometries".
    loc_physical = (_min_pairwise_distance(mol.GetConformer(loc_conf).GetPositions())
                    >= _MIN_INTERATOMIC_DIST)
    if loc_physical and e_loc + 0.5 < e_glb:
        glb_pose = Pose("glb Min", mol, loc_conf, e_loc)
        e_glb = e_loc
        is_ok = False
    poses.append(glb_pose)

    # near-local-Min rungs: lowest-energy candidate within R of loc Min, pooling loc Min
    # itself with the physical members of the already-generated glb-Min ensemble. Answers
    # "how much better can we do within a small structural budget of loc Min," distinct from
    # glb Min's unrestricted search and from the cstr-0.5A/1.0A rungs (which are restrained
    # minimizations FROM THE INPUT pose, not an RMSD-filtered search anchored on loc Min).
    # Measured, not assumed, to be a non-degenerate signal (n=10 pdb_2A ligands, AIMNet2,
    # maxConfs=500; see docs/Architecture.md): 1.0A found a genuine improvement on 7/10 ligands,
    # 0.5A on 2/10 (one by 27.9 kcal/mol).
    heavy_map_loc = [(i, i) for i in heavy]
    ensemble_candidates = sorted(
        ((e, cid) for e, cid in zip(energies, conf_ids)
         if _min_pairwise_distance(gen.GetConformer(cid).GetPositions()) >= _MIN_INTERATOMIC_DIST),
        key=lambda t: t[0])
    for radius, label in ((0.5, "0.5A"), (1.0, "1A")):
        best_e, best_mol, best_cid = e_loc, mol, loc_conf
        for e, cid in ensemble_candidates:
            if e >= best_e:
                break  # sorted ascending -- nothing further can improve on best_e
            rmsd = rdMolAlign.AlignMol(gen, mol, prbCid=cid, refCid=loc_conf,
                                       atomMap=heavy_map_loc)
            if rmsd <= radius:
                best_e, best_mol, best_cid = e, gen, cid
        poses.append(Pose(f"near local Min ({label})", best_mol, best_cid, best_e))

    # glb-Min is guarded by _select_physical_glb, but the ladder rungs and loc-Min are not -- and they
    # can collapse into an NNP hole too (their `minimize` is the same optimizer on the same PES). A
    # collapsed pose has a garbage energy, so the record is untrustworthy: route it to -bad.
    collapsed = _collapsed_poses(poses)
    if collapsed:
        _warn(f"[collapse] {name}: pose(s) {collapsed} minimized to an unphysical geometry "
              f"(< {_MIN_INTERATOMIC_DIST} Å) -- an NNP hole; routing to -bad.")
        is_ok = False

    # deltaE relative to the global minimum, and inRMSD vs the input reference.
    ref_map = None
    if options.ref_query is not None:
        from .rmsd import substructure_atom_map
        ref_map = substructure_atom_map(mol, options.ref_query)

    for p in poses:
        p.delta_e = p.energy - e_glb
        p.in_rmsd = _pose_rmsd(p, mol, ref_conf, options.ref_query, ref_map)

    return poses, is_ok


def _pose_rmsd(pose: Pose, ref_mol: Chem.Mol, ref_conf: int,
               ref_query: Chem.Mol | None, ref_map) -> float:
    """Superpose the pose onto the reference and return heavy-atom RMSD."""
    if ref_query is not None:
        # align pose atoms -> ref-fragment atoms (over matched substructure)
        atom_map = [(pose_idx, q_idx) for pose_idx, q_idx in ref_map]
        return rdMolAlign.AlignMol(pose.mol, ref_query, prbCid=pose.conf_id,
                                   atomMap=atom_map)
    # default: heavy-atom identity map onto the input pose (conf 0 of ref_mol)
    atom_map = [(i, i) for i in io.heavy_atom_indices(pose.mol)]
    return rdMolAlign.AlignMol(pose.mol, ref_mol, prbCid=pose.conf_id,
                               refCid=ref_conf, atomMap=atom_map)


def poses_to_mols(poses: list[Pose], record_name: str, options: Options) -> list[Chem.Mol]:
    """Convert poses to tagged output mols, applying -outputBest if set."""
    selected = poses
    if options.max_rmsd < 999.0:
        eligible = [p for p in poses if p.in_rmsd <= options.max_rmsd]
        if eligible:
            best = min(eligible, key=lambda p: p.delta_e)
            selected = [best]
        else:
            selected = []
    return [io.make_pose(p.mol, p.conf_id, type_label=p.type_label,
                         delta_e=p.delta_e, in_rmsd=p.in_rmsd,
                         record_name=record_name) for p in selected]
