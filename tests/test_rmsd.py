"""Tests for align_to_reference / substructure_atom_map in rmsd.py.

Run: pytest -q (in the strain_energy conda env).
"""
import os

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from strain_energy.rmsd import align_to_reference, substructure_atom_map
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")


def _mol(smiles="c1ccccc1CCO", seed=1):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def _translate(mol, dx=5.0):
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + dx, p.y, p.z))
    return out


def test_identical_coords_rmsd_is_zero():
    ref = _mol()
    probe = Chem.Mol(ref)
    rmsd = align_to_reference(probe, ref)
    assert rmsd == pytest.approx(0.0, abs=1e-6)


def test_rigid_translation_superposes_to_zero():
    ref = _mol()
    probe = _translate(ref, dx=5.0)
    rmsd = align_to_reference(probe, ref)
    assert rmsd == pytest.approx(0.0, abs=1e-4)
    # probe was superposed onto ref in place
    np.testing.assert_allclose(probe.GetConformer().GetPositions(),
                                ref.GetConformer().GetPositions(), atol=1e-3)


def test_genuinely_perturbed_conformer_has_positive_rmsd():
    ref = _mol()
    probe = Chem.Mol(ref)
    AllChem.EmbedMolecule(probe, randomSeed=999)  # different embedding
    rmsd = align_to_reference(probe, ref)
    assert rmsd > 0.1


def test_rmsd_is_heavy_atom_only_perturbing_h_leaves_it_near_zero():
    ref = _mol()
    probe = Chem.Mol(ref)
    conf = probe.GetConformer()
    heavy = set(io.heavy_atom_indices(probe))
    for atom in probe.GetAtoms():
        if atom.GetIdx() not in heavy:  # H atom
            p = conf.GetAtomPosition(atom.GetIdx())
            conf.SetAtomPosition(atom.GetIdx(), Point3D(p.x + 2.0, p.y + 2.0, p.z + 2.0))
    rmsd = align_to_reference(probe, ref)
    assert rmsd == pytest.approx(0.0, abs=1e-3)


def test_substructure_atom_map_matches_by_element():
    mol = _mol("c1ccccc1CCO")
    query = Chem.MolFromSmiles("c1ccccc1")
    query = Chem.AddHs(query) if False else query  # keep query heavy-atom-only
    atom_map = substructure_atom_map(mol, query)
    assert len(atom_map) == query.GetNumAtoms()
    for mol_idx, ref_idx in atom_map:
        assert mol.GetAtomWithIdx(mol_idx).GetSymbol() == query.GetAtomWithIdx(ref_idx).GetSymbol()


def test_substructure_atom_map_no_match_raises():
    mol = _mol("CCO")
    query = Chem.MolFromSmiles("c1ccccc1")
    with pytest.raises(ValueError, match="does not match"):
        substructure_atom_map(mol, query)
