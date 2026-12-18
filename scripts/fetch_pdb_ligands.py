#!/usr/bin/env python3
"""
fetch_pdb_ligands.py

Fetch MMCIF structures for a list of PDB IDs and extract small molecule
ligands into per-(entry, chain) SDF files.

Output: data/ligands/{pdbid}_{chain}.sdf
"""

import argparse
import csv
import logging
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import URLError

import gemmi
from rdkit import Chem

# ---------------------------------------------------------------------------
# Exclusion list: solvents, salts, ions, cryoprotectants, buffer components
# ---------------------------------------------------------------------------

EXCLUDED = {
    # Water
    "HOH", "DOD", "WAT", "O",
    # Monatomic ions
    "NA", "K", "CL", "BR", "I", "F", "MG", "CA", "ZN", "FE", "FE2",
    "MN", "CO", "NI", "CU", "CD", "HG", "PT", "AU", "AG", "BA", "SR",
    "CS", "RB", "LI", "AL", "CR", "MO", "W", "V", "SE", "AS", "PB",
    "TL", "BI", "XE", "KR", "IOD",
    # Polyatomic ions / salts
    "SO4", "SUL", "PO4", "HPO", "H2S", "NO3", "CO3", "ACT", "ACY",
    "OAC", "CL4", "CIT", "TBR",
    # Cryoprotectants & precipitants
    "GOL", "EDO", "MPD", "DMS", "PEG", "PGE", "PG4", "PG6", "PE4",
    "P6G", "PGO", "EOH", "IPA", "EGL", "BME", "1PE", "2PE",
    # Buffer / reagent components
    "MES", "EPE", "TRS", "BTB", "FMT", "ACE", "TRIS", "DTT", "TCE",
    "DIO", "THF", "ACN", "DMF", "IMD", "IMI", "MSE",
    # Unknown / placeholder atoms (CCD type_symbol "X", not a real element)
    "UNX", "UNL", "DUM",
}

# Elements that disqualify a residue from being treated as an organic ligand.
EXCLUDED_ELEMENTS = {
    # Alkali metals
    "Li", "Na", "K", "Rb", "Cs",
    # Alkaline earth metals
    "Mg", "Ca", "Sr", "Ba",
    # Transition metals
    "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    # Post-transition metals / metalloids
    "Al", "Ga", "In", "Tl", "Sn", "Pb", "Bi", "As",
    # Lanthanides
    "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    # Other
    "Xe", "Kr",
}

# Metals that can coordinate ligands (noble gases excluded).
_COORD_METALS = EXCLUDED_ELEMENTS - {"Xe", "Kr"}

# Maximum metal–donor distance for coordination bond detection.
_COORD_DIST = 2.8  # Å

# ---------------------------------------------------------------------------
# RCSB URL templates
# ---------------------------------------------------------------------------

MMCIF_URL = "https://files.rcsb.org/download/{pdbid}.cif"
CCD_URL   = "https://files.rcsb.org/ligands/download/{code}.cif"

# ---------------------------------------------------------------------------
# Bond order mapping from CCD vocabulary to RDKit
# ---------------------------------------------------------------------------

BOND_TYPE = {
    "SING": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
    "AROM": Chem.BondType.AROMATIC,
}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _fetch(url: str, dest: Path) -> bool:
    """Download url -> dest; skip if already cached. Returns success."""
    if dest.exists():
        return True
    try:
        urlretrieve(url, dest)
        time.sleep(0.05)
        return True
    except (URLError, OSError) as exc:
        logging.warning("fetch failed %s: %s", url, exc)
        return False


def load_pdb_ids(path: Path, id_col: str) -> list[str]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [row[id_col].strip().lower() for row in rows if row[id_col].strip()]


# ---------------------------------------------------------------------------
# MMCIF / CCD parsing
# ---------------------------------------------------------------------------

def ligand_residues(structure: gemmi.Structure) -> dict[str, list]:
    """
    Return {chain_id: [(res_name, seqid_str, atoms)]} for the first model,
    excluding polymers, water, and EXCLUDED residue names.

    atoms = [(name, element_symbol, x, y, z)]  — heavy atoms only,
    first alt-loc only when multiple conformers exist.
    """
    result: dict[str, list] = defaultdict(list)
    model = structure[0]

    for chain in model:
        for res in chain:
            if res.name in EXCLUDED:
                continue
            et = res.entity_type
            if et in (gemmi.EntityType.Polymer,
                      gemmi.EntityType.Water,
                      gemmi.EntityType.Branched):
                continue
            # Also skip standard amino acids / nucleotides that land as Unknown
            if et == gemmi.EntityType.Unknown:
                std = gemmi.find_tabulated_residue(res.name)
                if std.is_amino_acid() or std.is_nucleotide():
                    continue

            heavy = []
            seen_names: set[str] = set()
            for a in res:
                if a.element.is_hydrogen:
                    continue
                # skip non-primary alt-locs
                if a.altloc not in ("\x00", " ", "A", ""):
                    continue
                if a.name in seen_names:
                    continue
                seen_names.add(a.name)
                heavy.append((a.name, a.element.name, a.pos.x, a.pos.y, a.pos.z))

            if heavy:
                elems = {a[1].capitalize() for a in heavy}
                if elems & EXCLUDED_ELEMENTS:
                    logging.debug("%s/%s/%s: skipped (contains %s)",
                                  chain.name, res.name, str(res.seqid),
                                  elems & EXCLUDED_ELEMENTS)
                    continue
                result[chain.name].append((res.name, str(res.seqid), heavy))

    return dict(result)


def load_ccd(res_name: str, ccd_dir: Path) -> dict | None:
    """
    Fetch CCD CIF for res_name and parse atom/bond tables.
    Returns {"atom_index": {name: int}, "elements": [...], "bonds": [...]}
    or None on failure.
    """
    dest = ccd_dir / f"{res_name}.cif"
    if not _fetch(CCD_URL.format(code=res_name), dest):
        return None

    try:
        doc = gemmi.cif.read(str(dest))
        block = doc.sole_block()
    except Exception as exc:
        logging.warning("CCD parse failed %s: %s", res_name, exc)
        return None

    as_str = gemmi.cif.as_string
    atom_ids   = [as_str(v) for v in block.find_values("_chem_comp_atom.atom_id")]
    elements   = [as_str(v) for v in block.find_values("_chem_comp_atom.type_symbol")]
    charges    = [as_str(v) for v in block.find_values("_chem_comp_atom.charge")]
    atom_index = {name: i for i, name in enumerate(atom_ids)}

    bonds = []
    bond_table = block.find([
        "_chem_comp_bond.atom_id_1",
        "_chem_comp_bond.atom_id_2",
        "_chem_comp_bond.value_order",
        "_chem_comp_bond.pdbx_aromatic_flag",
    ])
    for row in bond_table:
        a1   = as_str(row[0])
        a2   = as_str(row[1])
        order = as_str(row[2])
        arom  = as_str(row[3])
        bonds.append((a1, a2, order, arom.strip().upper() == "Y"))

    return {"atom_index": atom_index, "elements": elements, "charges": charges, "bonds": bonds}


# ---------------------------------------------------------------------------
# Molecule construction
# ---------------------------------------------------------------------------

def build_mol(res_name: str, atoms: list, ccd: dict) -> Chem.Mol | None:
    """
    Construct an RDKit Mol using CCD connectivity and crystal coordinates.
    Hydrogens are omitted (not present in typical crystal structures).
    """
    atom_index = ccd["atom_index"]
    elements   = ccd["elements"]
    charges    = ccd["charges"]

    obs = {a[0]: a for a in atoms}   # name -> (name, elem, x, y, z)
    idx_map: dict[str, int] = {}      # ccd atom name -> mol atom index
    conf_rows: list[tuple[int, float, float, float]] = []

    rwmol = Chem.RWMol()

    try:
        for atom_name, (_, elem, x, y, z) in obs.items():
            if atom_name not in atom_index:
                logging.debug("%s: observed atom %s absent from CCD", res_name, atom_name)
                continue
            ccd_idx = atom_index[atom_name]
            ccd_elem = elements[ccd_idx].capitalize()
            atom = Chem.Atom(ccd_elem)
            try:
                charge = int(charges[ccd_idx])
            except (IndexError, ValueError):
                charge = 0
            if charge:
                atom.SetFormalCharge(charge)
            mol_idx = rwmol.AddAtom(atom)
            idx_map[atom_name] = mol_idx
            conf_rows.append((mol_idx, x, y, z))

        if not conf_rows:
            return None

        for a1, a2, order, aromatic in ccd["bonds"]:
            if a1 not in idx_map or a2 not in idx_map:
                continue
            btype = BOND_TYPE.get(order, Chem.BondType.SINGLE)
            rwmol.AddBond(idx_map[a1], idx_map[a2], btype)

        mol = rwmol.GetMol()

        conf = Chem.Conformer(mol.GetNumAtoms())
        for mol_idx, x, y, z in conf_rows:
            conf.SetAtomPosition(mol_idx, (x, y, z))
        mol.AddConformer(conf, assignId=True)
    except Exception as exc:
        logging.warning("%s: mol construction failed (%s), skipping", res_name, exc)
        return None

    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        logging.warning("%s: sanitization failed (%s), retrying without properties", res_name, exc)
        try:
            Chem.SanitizeMol(
                mol,
                Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            )
        except Exception:
            return None

    return mol


# ---------------------------------------------------------------------------
# Metal chelation detection
# ---------------------------------------------------------------------------

def _chelated_metals(structure: gemmi.Structure,
                     chain_id: str, res_name: str, seqid: str) -> set[str]:
    """Return element symbols of metals coordinated by this residue.

    Checks explicit metalc bonds from _struct_conn first; falls back to a
    distance search (≤ _COORD_DIST Å) if none are annotated.
    """
    metals: set[str] = set()

    # 1. Explicit metalc bonds
    for conn in structure.connections:
        if conn.type != gemmi.ConnectionType.MetalC:
            continue
        for lig_p, metal_p in ((conn.partner1, conn.partner2),
                                (conn.partner2, conn.partner1)):
            if lig_p.chain_name != chain_id or lig_p.res_id.name != res_name:
                continue
            try:
                ch = structure[0][metal_p.chain_name]
                for res in ch:
                    for atom in res:
                        if atom.name == metal_p.atom_name:
                            metals.add(atom.element.name.capitalize())
            except Exception:
                pass

    if metals:
        return metals

    # 2. Distance-based fallback
    model = structure[0]
    lig_positions = [
        atom.pos
        for ch in model if ch.name == chain_id
        for res in ch if res.name == res_name and str(res.seqid) == seqid
        for atom in res if not atom.element.is_hydrogen
    ]

    for ch in model:
        for res in ch:
            for atom in res:
                elem = atom.element.name.capitalize()
                if elem not in _COORD_METALS or atom.element.is_hydrogen:
                    continue
                if any(lpos.dist(atom.pos) <= _COORD_DIST for lpos in lig_positions):
                    metals.add(elem)

    return metals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-in", "--in", dest="in_csv", required=True,
                         help="Input CSV containing a column of PDB IDs")
    parser.add_argument("-id_col", "--id_col", required=True,
                         help="Name of the column in the input CSV holding PDB IDs")
    parser.add_argument("-out_dir", "--out_dir", required=True,
                         help="Base output directory (mmcif/, ccd/, ligands/ subdirs are created under it)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    out_dir = Path(args.out_dir)
    mmcif_dir = out_dir / "mmcif"
    ccd_dir = out_dir / "ccd"
    ligand_dir = out_dir / "ligands"
    for d in (mmcif_dir, ccd_dir, ligand_dir):
        d.mkdir(parents=True, exist_ok=True)

    pdb_ids = load_pdb_ids(Path(args.in_csv), args.id_col)
    logging.info("Processing %d PDB entries", len(pdb_ids))

    ccd_cache: dict[str, dict | None] = {}
    n_written = 0

    for pdbid in pdb_ids:
        mmcif_path = mmcif_dir / f"{pdbid}.cif"
        if not _fetch(MMCIF_URL.format(pdbid=pdbid), mmcif_path):
            logging.warning("%s: download failed, skipping", pdbid)
            continue

        try:
            structure = gemmi.read_structure(str(mmcif_path))
        except Exception as exc:
            logging.warning("%s: parse failed: %s", pdbid, exc)
            continue

        chain_map = ligand_residues(structure)
        if not chain_map:
            logging.info("%s: no ligands", pdbid)
            continue

        seen_ccd: set[str] = set()  # deduplicate by CCD_ID across chains/copies
        ligand_idx = 0

        for chain_id, residues in chain_map.items():
            for res_name, seqid, atoms in residues:
                if res_name in seen_ccd:
                    logging.debug("%s/%s/%s: duplicate CCD_ID, skipping", pdbid, chain_id, res_name)
                    continue

                if res_name not in ccd_cache:
                    ccd_cache[res_name] = load_ccd(res_name, ccd_dir)
                ccd = ccd_cache[res_name]
                if ccd is None:
                    logging.warning("%s/%s/%s: no CCD entry", pdbid, chain_id, res_name)
                    continue

                mol = build_mol(res_name, atoms, ccd)
                if mol is None:
                    logging.warning("%s/%s/%s: mol build failed", pdbid, chain_id, res_name)
                    continue

                seen_ccd.add(res_name)
                ligand_idx += 1

                mol.SetProp("_Name",  f"{pdbid}_{res_name}")
                mol.SetProp("PDB_ID",   pdbid)
                mol.SetProp("CHAIN",    chain_id)
                mol.SetProp("CCD_ID",   res_name)
                mol.SetProp("RES_NUM",  seqid)
                mol.SetProp("RESOLUTION", f"{structure.resolution:.3g}")
                chelated = _chelated_metals(structure, chain_id, res_name, seqid)
                if chelated:
                    mol.SetProp("CHELATES_METAL", ",".join(sorted(chelated)))

                out = ligand_dir / f"{pdbid}_{res_name}.sdf"
                with Chem.SDWriter(str(out)) as writer:
                    writer.write(mol)
                n_written += 1

        if ligand_idx:
            logging.info("  %s -> %d unique ligand(s)", pdbid, ligand_idx)

    logging.info("Done. Total ligands written: %d", n_written)


if __name__ == "__main__":
    main()
