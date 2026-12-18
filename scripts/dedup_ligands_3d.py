#!/usr/bin/env python
"""Dedupe near-identical ligand conformations within a single SDF file.

Ligand SDFs (e.g. the combined output of filtered_for_strain_energy.py)
can contain many near-identical poses of the same CCD ligand recurring
across different PDB entries, which would distort strain-energy
statistics. This script groups records by CCD ID, confirms grouped
instances are really the same molecule (via InChIKey), 3D-aligns them,
and greedily discards any instance whose best-fit RMSD to an
already-kept instance is < 2 A -- keeping the best-resolution instance
of each near-duplicate cluster.

    python scripts/dedup_ligands_3d.py \\
        -in data/pdb_2A/filtered_for_strain_energy.sdf.gz \\
        -out data/pdb_2A/filtered_for_strain_energy_dedup.sdf.gz
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from strain_energy import io

RMSD_THRESHOLD = 2.0  # Angstroms


@dataclass
class Instance:
    order: int
    mol: Chem.Mol
    ccd_id: str
    resolution: float | None
    kept: bool = False


def _warn(*msg):
    print(*msg, file=sys.stderr)


def group_key(mol: Chem.Mol) -> str | None:
    if mol.HasProp("CCD_ID"):
        return mol.GetProp("CCD_ID")
    return None


def get_resolution(mol: Chem.Mol, order: int) -> float | None:
    if mol.HasProp("RESOLUTION"):
        try:
            return float(mol.GetProp("RESOLUTION"))
        except ValueError:
            pass
    _warn(f"[dedup] record #{order}: no RESOLUTION property, falling back to read order")
    return None


def record_id(inst: Instance) -> str:
    if inst.mol.HasProp("PDB_ID"):
        return f"{inst.mol.GetProp('PDB_ID')}_{inst.ccd_id}"
    return f"{inst.ccd_id}#{inst.order}"


def dedup_group(instances: list[Instance]) -> tuple[list[Instance], list[tuple[Instance, Instance, float]]]:
    """Split by InChIKey, then greedily cluster each subgroup in 3D.

    Returns (kept, discarded) where discarded is a list of
    (instance, duplicate_of, rmsd) tuples.
    """
    by_inchikey: dict[str, list[Instance]] = defaultdict(list)
    for inst in instances:
        try:
            key = Chem.MolToInchiKey(inst.mol)
        except Exception as exc:
            _warn(f"[dedup] record #{inst.order}: InChIKey computation failed ({exc}), treating as unique")
            key = f"__error__:{inst.order}"
        by_inchikey[key].append(inst)

    if len(by_inchikey) > 1:
        _warn(f"[dedup] CCD_ID {instances[0].ccd_id}: split into {len(by_inchikey)} "
              f"InChIKey subgroups (differing observed atom sets), deduping independently")

    kept: list[Instance] = []
    discarded: list[tuple[Instance, Instance, float]] = []

    for subgroup in by_inchikey.values():
        subgroup.sort(key=lambda inst: (
            inst.resolution if inst.resolution is not None else float("inf"),
            inst.order,
        ))

        representatives: list[Instance] = []
        for inst in subgroup:
            duplicate_of = None
            best_rmsd = None
            for rep in representatives:
                probe = Chem.Mol(inst.mol)  # copy: GetBestRMS mutates the probe
                try:
                    rmsd = rdMolAlign.GetBestRMS(probe, rep.mol)
                except Exception as exc:
                    _warn(f"[dedup] record #{inst.order} vs #{rep.order}: alignment failed ({exc}), treating as distinct")
                    continue
                if rmsd < RMSD_THRESHOLD:
                    duplicate_of = rep
                    best_rmsd = rmsd
                    break
            if duplicate_of is not None:
                discarded.append((inst, duplicate_of, best_rmsd))
            else:
                representatives.append(inst)

        kept.extend(representatives)

    return kept, discarded


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-in", "--in", dest="in_path", required=True,
                    help="single input SDF file (not a directory, not a glob)")
    p.add_argument("-out", "--out", dest="out_path", required=True,
                    help="output SDF path for deduped molecules")
    args = p.parse_args(argv)

    in_path = Path(args.in_path)
    if not in_path.is_file():
        p.error(f"-in must be a single existing file, got: {args.in_path}")

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Instance]] = defaultdict(list)
    n_read = 0
    n_unparsable = 0
    n_unknown_ccd = 0
    order = 0

    for mol in io.read_records(str(in_path)):
        n_read += 1
        if mol is None:
            n_unparsable += 1
            order += 1
            continue
        ccd_id = group_key(mol)
        if ccd_id is None:
            _warn(f"[dedup] record #{order}: no CCD_ID property, skipping")
            n_unknown_ccd += 1
            order += 1
            continue
        resolution = get_resolution(mol, order)
        groups[ccd_id].append(Instance(order=order, mol=mol, ccd_id=ccd_id, resolution=resolution))
        order += 1

    report_rows = []
    n_kept = 0
    n_discarded = 0

    for ccd_id, instances in groups.items():
        if len(instances) == 1:
            kept, discarded = instances, []
        else:
            kept, discarded = dedup_group(instances)

        for inst in kept:
            inst.kept = True
            report_rows.append([record_id(inst), ccd_id, True, "", "", inst.resolution])
            n_kept += 1

        for inst, dup_of, rmsd in discarded:
            report_rows.append([record_id(inst), ccd_id, False, record_id(dup_of), f"{rmsd:.3f}", inst.resolution])
            n_discarded += 1

    kept_insts = sorted((i for g in groups.values() for i in g if i.kept), key=lambda i: i.order)
    with io.SDFWriter(str(out_path)) as writer:
        for inst in kept_insts:
            writer.write(inst.mol)

    report_path = out_path.parent / "dedup_report.csv"
    with open(report_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "ccd_id", "kept", "duplicate_of", "rmsd", "resolution"])
        writer.writerows(report_rows)

    _warn(
        f"[dedup] read {n_read}, unparsable {n_unparsable}, unknown CCD {n_unknown_ccd}, "
        f"groups {len(groups)}, kept {n_kept}, discarded {n_discarded} -> {out_path} "
        f"(report: {report_path})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
