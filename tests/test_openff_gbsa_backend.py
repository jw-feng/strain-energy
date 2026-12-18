"""Regression tests for OpenFFGBSABackend (GBSA-OBC2 implicit water on top of
OpenFF). Needs openff-toolkit/openmm (same deps as the vacuum OpenFF backend) --
skipped automatically if those aren't importable. Run: pytest -q (in the
strain_energy conda env). See docs/Classical_Backends.md.
"""
import os

import pytest

pytest.importorskip("openff.toolkit")
pytest.importorskip("openmm")

from rdkit import Chem
from rdkit.Chem import AllChem

from strain_energy.analysis import Options, analyze_record
from strain_energy.backends import OpenFFBackend, OpenFFGBSABackend, _mbondi2_params
from strain_energy.generators import ETKDGv3Generator
from strain_energy import io

MOLS = os.path.join(os.path.dirname(__file__), "mols")
EXPECTED_TYPES = ["input", "H opt", "cstr 0.2A", "cstr 0.3A", "cstr 0.4A",
                  "cstr 0.5A", "cstr 0.6A", "cstr 0.7A", "cstr 0.8A",
                  "cstr 0.9A", "cstr 1.0A", "loc Min", "glb Min",
                  "near local Min (0.5A)", "near local Min (1A)"]


def _first_record(name):
    return next(io.read_records(os.path.join(MOLS, name)))


@pytest.fixture(scope="module")
def backend():
    return OpenFFGBSABackend()


def test_nonbonded_method_is_nocutoff(backend):
    """GBSAOBCForce gives wrong results under a cutoff nonbonded method unless
    the reaction-field dielectric is reset first (see prepare()'s guard). Assert
    the vacuum System this repo builds is actually NoCutoff, so a future
    Sage/Interchange version bump that introduces a cutoff would be caught
    here instead of silently mishandled."""
    import openmm
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    prepared = backend.prepare(mol)
    system = prepared.payload.system
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    assert nb.getNonbondedMethod() == openmm.NonbondedForce.NoCutoff


def test_gbsa_force_present_after_prepare(backend):
    import openmm
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    prepared = backend.prepare(mol)
    system = prepared.payload.system
    gbsa_forces = [f for f in system.getForces() if isinstance(f, openmm.GBSAOBCForce)]
    assert len(gbsa_forces) == 1
    assert gbsa_forces[0].getNumParticles() == mol.GetNumAtoms()


def test_gbsa_lowers_energy_vs_vacuum(backend):
    """GBSA should make the same geometry's energy more negative than vacuum
    (favorable solvation), matching this session's gbsa_bench.py benchmark."""
    mol = io.add_hydrogens(_first_record("8rsa_ADT.sdf"))
    vac_backend = OpenFFBackend()

    prepared_gbsa = backend.prepare(mol)
    prepared_vac = vac_backend.prepare(mol)
    e_gbsa = backend.single_point(prepared_gbsa, 0)
    e_vac = vac_backend.single_point(prepared_vac, 0)

    assert e_gbsa < e_vac


def test_ladder_shape_and_sanity(backend):
    gen = ETKDGv3Generator(random_seed=42)
    opts = Options(max_confs=10, num_threads=1)
    poses, _ = analyze_record(_first_record("8rsa_ADT.sdf"), backend, gen, opts)

    assert [p.type_label for p in poses] == EXPECTED_TYPES
    by_type = {p.type_label: p for p in poses}
    assert abs(by_type["glb Min"].delta_e) < 1e-6
    assert by_type["input"].delta_e >= -1e-6


def test_mbondi2_params_matches_known_radii_scales():
    # methanol: C, O, H(x1 on O), H(x3 on C) -- exercises C, O, plain-H rows
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    params = _mbondi2_params(mol)
    assert len(params) == mol.GetNumAtoms()
    by_symbol = {}
    for atom, (r_nm, scale) in zip(mol.GetAtoms(), params):
        by_symbol.setdefault(atom.GetSymbol(), []).append((r_nm, scale))
    # C: 1.70 A -> 0.170 nm, scale 0.72
    assert by_symbol["C"][0] == pytest.approx((0.170, 0.72))
    # O: 1.50 A -> 0.150 nm, scale 0.85
    assert by_symbol["O"][0] == pytest.approx((0.150, 0.85))
    # plain H (bonded to C, not N): 1.20 A -> 0.120 nm, scale 0.85
    assert by_symbol["H"][0] == pytest.approx((0.120, 0.85))


def test_mbondi2_params_uses_hn_row_for_hydrogen_on_nitrogen():
    # methylamine: N-H hydrogens get the larger "HN" radius (1.30A), not plain H (1.20A)
    mol = Chem.AddHs(Chem.MolFromSmiles("CN"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    params = _mbondi2_params(mol)
    n_atom = next(a for a in mol.GetAtoms() if a.GetSymbol() == "N")
    h_on_n = next(a for a in n_atom.GetNeighbors() if a.GetSymbol() == "H")
    h_on_c = next(a for a in mol.GetAtoms()
                 if a.GetSymbol() == "H" and a.GetIdx() != h_on_n.GetIdx()
                 and any(nb.GetSymbol() == "C" for nb in a.GetNeighbors()))
    r_hn, _ = params[h_on_n.GetIdx()]
    r_h, _ = params[h_on_c.GetIdx()]
    assert r_hn == pytest.approx(0.130)  # HN row
    assert r_h == pytest.approx(0.120)   # plain H row
    assert r_hn > r_h


def test_mbondi2_params_unknown_element_raises():
    mol = Chem.AddHs(Chem.MolFromSmiles("C[Si](C)(C)C"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    with pytest.raises(ValueError, match="no mbondi2 GB radius"):
        _mbondi2_params(mol)
