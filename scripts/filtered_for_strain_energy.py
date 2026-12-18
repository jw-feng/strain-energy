#!/usr/bin/env python
"""Filter a batch of ligand SDFs down to drug-like molecules suitable for
strain-energy analysis, writing survivors to a single combined SDF.

Filters (all must pass):
    250 <= MW      <= 600
           RotBonds <= 7
    50   <= TPSA     <= 130
           HDonors  <= 5
    0    <= cLogP   <= 6
    no metal chelation (CHELATES_METAL SD property set to a non-empty value)
    heavy atoms restricted to {C, N, O, S, F, Cl, Br}
    no macrocycles (ring size >= 12)
    no cyclic allenes (cumulated double bonds trapped in a ring < 8 atoms)
    no bicyclo[1.1.1]pentane cores (rigid cage, hard for ETKDGv3 to embed)
    explicit CCD_ID blocklist (known ETKDGv3-unembeddable ligands)

    python scripts/filtered_for_strain_energy.py \\
        -in data/lee_et_al_ligands/ligands/*.sdf -out filtered.sdf

    python scripts/filtered_for_strain_energy.py \\
        -in_dir data/pdb_2A/ligands -out filtered.sdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors

from strain_energy import io

MW_MIN, MW_MAX = 250, 600
MAX_ROTBONDS = 7
TPSA_MIN, TPSA_MAX = 50, 130
MAX_HDONORS = 5
LOGP_MIN, LOGP_MAX = 0, 6
ALLOWED_ELEMENTS = {"C", "N", "O", "S", "F", "Cl", "Br"}
MACROCYCLE_RING_SIZE = 12
CYCLIC_ALLENE_SMARTS = Chem.MolFromSmarts("[R]=[R]=[R]")
MIN_CYCLIC_ALLENE_RING_SIZE = 8  # smaller rings can't accommodate allene (~180 deg) geometry
BICYCLOPENTANE = Chem.MolFromSmiles("C1C2CC1C2")
# Ligands confirmed unembeddable by ETKDGv3 (RDKit distance-geometry embedding
# never converges) without a generalizable structural pattern to filter on --
# e.g. G9P (PDB 3ki4) is a legitimate but rigid, doubly-bridged tetracyclic
# cage whose two independent ring bridges over-constrain the geometry.
BLOCKED_CCD_IDS = {"G9P"}


def _has_infeasible_cyclic_allene(mol) -> bool:
    matches = mol.GetSubstructMatches(CYCLIC_ALLENE_SMARTS)
    if not matches:
        return False
    for match in matches:
        match_set = set(match)
        for ring in mol.GetRingInfo().AtomRings():
            if match_set <= set(ring) and len(ring) < MIN_CYCLIC_ALLENE_RING_SIZE:
                return True
    return False


def passes_filters(mol) -> bool:
    if mol.HasProp("CCD_ID") and mol.GetProp("CCD_ID") in BLOCKED_CCD_IDS:
        return False

    if mol.HasProp("CHELATES_METAL") and mol.GetProp("CHELATES_METAL").strip():
        return False

    elements = {atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1}
    if not elements <= ALLOWED_ELEMENTS:
        return False

    if any(len(ring) >= MACROCYCLE_RING_SIZE for ring in mol.GetRingInfo().AtomRings()):
        return False

    if _has_infeasible_cyclic_allene(mol):
        return False

    if mol.HasSubstructMatch(BICYCLOPENTANE):
        return False

    mw = Descriptors.MolWt(mol)
    rotbonds = Descriptors.NumRotatableBonds(mol)
    tpsa = Descriptors.TPSA(mol)
    hdonors = Descriptors.NumHDonors(mol)
    clogp = Descriptors.MolLogP(mol)

    return (
        MW_MIN <= mw <= MW_MAX
        and rotbonds <= MAX_ROTBONDS
        and TPSA_MIN <= tpsa <= TPSA_MAX
        and hdonors <= MAX_HDONORS
        and LOGP_MIN <= clogp <= LOGP_MAX
    )


def _warn(*msg):
    print(*msg, file=sys.stderr)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-in", "--in", dest="in_paths", nargs="+", default=None,
                    help="input SDF file(s), e.g. a shell glob")
    p.add_argument("-in_dir", "--in_dir", dest="in_dir", default=None,
                    help="directory of *.sdf/*.sdf.gz files, scanned directly "
                         "(avoids shell arg-list limits on large batches)")
    p.add_argument("-out", "--out", dest="out_path", required=True,
                    help="output SDF path for molecules passing all filters")
    args = p.parse_args(argv)

    paths = list(args.in_paths) if args.in_paths else []
    if args.in_dir:
        in_dir = Path(args.in_dir)
        paths += [str(f) for f in sorted(in_dir.glob("*.sdf")) + sorted(in_dir.glob("*.sdf.gz"))]
    if not paths:
        p.error("must provide -in and/or -in_dir")

    n_read = 0
    n_unparsable = 0
    n_descriptor_errors = 0
    n_written = 0

    writer = io.SDFWriter(args.out_path)
    try:
        for path in paths:
            for mol in io.read_records(path):
                n_read += 1
                if mol is None:
                    n_unparsable += 1
                    continue

                try:
                    keep = passes_filters(mol)
                except Exception as exc:
                    name = mol.GetProp("_Name") if mol.HasProp("_Name") else "<unnamed>"
                    _warn(f"[filter] {path}:{name}: descriptor computation failed ({exc}), skipping")
                    n_descriptor_errors += 1
                    continue

                if keep:
                    writer.write(mol)
                    n_written += 1
    finally:
        writer.close()

    n_rejected = n_read - n_unparsable - n_descriptor_errors - n_written
    _warn(
        f"[filter] read {n_read}, unparsable {n_unparsable}, "
        f"descriptor errors {n_descriptor_errors}, rejected {n_rejected}, "
        f"written {n_written} -> {args.out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
