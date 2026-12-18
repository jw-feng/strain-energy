"""Tests for SDF/SDF.gz read-write round-tripping in io.py.

Run: pytest -q (in the strain_energy conda env).
"""
import gzip
import os

from rdkit import Chem
from rdkit.Chem import AllChem

from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")

# Deliberately malformed molblock: counts line claims 2 atoms but the atom
# block is garbage, so RDKit's parser fails and the record comes back as None.
_BROKEN_BLOCK = """broken
  garbage

  2  1  0  0  0  0  0  0  0  0999 V2000
not a valid atom line at all
M  END
$$$$
"""


def _make_mol(smiles, name, seed=1):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    mol.SetProp("_Name", name)
    return mol


def test_plain_sdf_roundtrip(tmp_path):
    mol = _make_mol("CCO", "ethanol")
    path = str(tmp_path / "out.sdf")

    w = io.SDFWriter(path)
    w.write(mol)
    w.close()

    recs = list(io.read_records(path))
    assert len(recs) == 1
    assert recs[0].GetNumAtoms() == mol.GetNumAtoms()
    assert recs[0].GetProp("_Name") == "ethanol"


def test_gz_sdf_roundtrip_is_actually_gzipped(tmp_path):
    mol = _make_mol("CCO", "ethanol")
    path = str(tmp_path / "out.sdf.gz")

    w = io.SDFWriter(path)
    w.write(mol)
    w.close()

    with open(path, "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"  # gzip magic number

    recs = list(io.read_records(path))
    assert len(recs) == 1
    assert recs[0].GetNumAtoms() == mol.GetNumAtoms()
    assert recs[0].GetProp("_Name") == "ethanol"


def test_gz_and_plain_read_same_content(tmp_path):
    mols = [_make_mol("CCO", "ethanol"), _make_mol("c1ccccc1", "benzene", seed=2)]

    plain_path = str(tmp_path / "multi.sdf")
    gz_path = str(tmp_path / "multi.sdf.gz")
    for path in (plain_path, gz_path):
        w = io.SDFWriter(path)
        for m in mols:
            w.write(m)
        w.close()

    plain_recs = list(io.read_records(plain_path))
    gz_recs = list(io.read_records(gz_path))
    assert len(plain_recs) == len(gz_recs) == 2
    for p, g in zip(plain_recs, gz_recs):
        assert p.GetProp("_Name") == g.GetProp("_Name")
        assert p.GetNumAtoms() == g.GetNumAtoms()


def test_read_first_record_plain_and_gz(tmp_path):
    mols = [_make_mol("CCO", "ethanol"), _make_mol("c1ccccc1", "benzene", seed=2)]

    plain_path = str(tmp_path / "multi.sdf")
    gz_path = str(tmp_path / "multi.sdf.gz")
    for path in (plain_path, gz_path):
        w = io.SDFWriter(path)
        for m in mols:
            w.write(m)
        w.close()

    assert io.read_first_record(plain_path).GetProp("_Name") == "ethanol"
    assert io.read_first_record(gz_path).GetProp("_Name") == "ethanol"


def test_unparsable_record_yields_none_plain_and_gz(tmp_path):
    good = _make_mol("CCO", "ethanol")
    good_block = Chem.MolToMolBlock(good) + "$$$$\n"

    plain_path = tmp_path / "mixed.sdf"
    plain_path.write_text(good_block + _BROKEN_BLOCK)

    gz_path = tmp_path / "mixed.sdf.gz"
    with gzip.open(gz_path, "wt") as fh:
        fh.write(good_block + _BROKEN_BLOCK)

    for path in (str(plain_path), str(gz_path)):
        recs = list(io.read_records(path))
        assert len(recs) == 2
        assert recs[0] is not None
        assert recs[1] is None


def test_real_fixture_roundtrip_through_gzip(tmp_path):
    """Sanity check against an actual multi-record fixture, not just synthetic mols."""
    src = os.path.join(MOLS, "five_mols.sdf")
    plain_recs = list(io.read_records(src))

    gz_path = str(tmp_path / "five_mols.sdf.gz")
    w = io.SDFWriter(gz_path)
    for m in plain_recs:
        w.write(m)
    w.close()

    gz_recs = list(io.read_records(gz_path))
    assert len(gz_recs) == len(plain_recs)
    for p, g in zip(plain_recs, gz_recs):
        assert p.GetProp("PDB_ID") == g.GetProp("PDB_ID")
        assert p.GetNumAtoms() == g.GetNumAtoms()
