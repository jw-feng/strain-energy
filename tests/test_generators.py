"""Tests for ETKDGv3Generator in generators.py.

Run: pytest -q (in the strain_energy conda env).
"""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from strain_energy.generators import ETKDGv3Generator


def _mol(smiles="CCO"):
    return Chem.AddHs(Chem.MolFromSmiles(smiles))


def test_determinism_same_seed_gives_identical_coords():
    mol = _mol()
    gen = ETKDGv3Generator(random_seed=42)
    a = gen.generate(mol, 5)
    b = gen.generate(mol, 5)
    assert a.GetNumConformers() == b.GetNumConformers() > 0
    for ca, cb in zip(a.GetConformers(), b.GetConformers()):
        np.testing.assert_array_equal(ca.GetPositions(), cb.GetPositions())


def test_different_seed_gives_different_coords():
    mol = _mol()
    a = ETKDGv3Generator(random_seed=42).generate(mol, 3)
    b = ETKDGv3Generator(random_seed=7).generate(mol, 3)
    pa = a.GetConformer(0).GetPositions()
    pb = b.GetConformer(0).GetPositions()
    assert not np.allclose(pa, pb)


def test_generate_returns_distinct_mol_and_does_not_mutate_input():
    mol = _mol()
    assert mol.GetNumConformers() == 0
    out = ETKDGv3Generator(random_seed=42).generate(mol, 3)
    assert out is not mol
    assert mol.GetNumConformers() == 0  # input untouched
    assert out.GetNumConformers() > 0


def test_conformer_count_is_at_most_requested():
    mol = _mol()
    out = ETKDGv3Generator(random_seed=42).generate(mol, 10)
    assert 0 < out.GetNumConformers() <= 10


def test_num_threads_2_still_succeeds():
    mol = _mol()
    out = ETKDGv3Generator(random_seed=42).generate(mol, 5, num_threads=2)
    assert out.GetNumConformers() > 0


def test_embed_failure_raises_valueerror():
    # RDKit's ETKDG embedder is remarkably permissive (even isolated atoms/ion pairs embed), so
    # there's no reliable small-molecule input that reaches EmbedMultipleConfs and returns zero
    # conformers without RDKit itself erroring earlier (e.g. "molecule has no atoms"). Instead,
    # verify the raise path directly against EmbedMultipleConfs returning nothing, mirroring what
    # generate() checks (`work.GetNumConformers() == 0`), rather than relying on a fragile
    # real-world embed failure that could silently stop firing on an RDKit version bump.
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AllChem, "EmbedMultipleConfs", lambda *a, **k: -1)
        with pytest.raises(ValueError, match="ETKDGv3 failed to embed"):
            ETKDGv3Generator(random_seed=42).generate(mol, 5)
