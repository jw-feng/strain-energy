"""inRMSD computation and superposition onto a reference.

All ladder poses descend from one AddHs-ed RDKit mol with identical atom
ordering, so the atom correspondence is known: we use a fixed heavy-atom
identity map rather than GetBestRMS (no automorphism search needed, and it
avoids a symmetry-search performance trap). AlignMol both superposes the probe
onto the reference in place AND returns the RMSD over the mapped atoms.
"""
from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from .io import heavy_atom_indices


def align_to_reference(probe: Chem.Mol, ref: Chem.Mol,
                       atom_map: list[tuple[int, int]] | None = None) -> float:
    """Superpose ``probe`` onto ``ref`` in place; return heavy-atom RMSD.

    ``atom_map`` is a list of (probeIdx, refIdx) pairs. When omitted, a
    heavy-atom identity map is used (same molecule, same atom order).
    """
    if atom_map is None:
        atom_map = [(i, i) for i in heavy_atom_indices(probe)]
    return rdMolAlign.AlignMol(probe, ref, atomMap=atom_map)


def substructure_atom_map(mol: Chem.Mol, ref_query: Chem.Mol) -> list[tuple[int, int]]:
    """Map ``ref_query`` (a -ref fragment) onto ``mol`` for alignment/RMSD.

    Returns (molIdx, refIdx) pairs over the matched substructure. Raises
    ValueError if the fragment does not match.
    """
    match = mol.GetSubstructMatch(ref_query)
    if not match:
        raise ValueError("-ref fragment does not match input molecule")
    # match[i] is the atom in `mol` corresponding to ref atom i
    return [(match[i], i) for i in range(len(match))]
