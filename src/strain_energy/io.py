"""SDF input/output, hydrogen handling, and pose tagging.

Both plain ``.sdf`` and gzip-compressed ``.sdf.gz`` are supported for reading
and writing, dispatched on the path's suffix.
"""
from __future__ import annotations

import gzip
from typing import Iterator

from rdkit import Chem


def _is_gz(path: str) -> bool:
    return path.endswith(".gz")


def read_records(path: str) -> Iterator[Chem.Mol]:
    """Yield one sanitized RDKit mol per SDF record, hydrogens kept as-is.

    Records that fail to parse yield ``None`` so the caller can route them to
    ``-bad`` rather than aborting the whole run.
    """
    if _is_gz(path):
        with gzip.open(path, "rb") as fh:
            supplier = Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True)
            yield from supplier
    else:
        supplier = Chem.SDMolSupplier(path, removeHs=False, sanitize=True)
        yield from supplier


def read_first_record(path: str) -> Chem.Mol | None:
    """Return the first record of an SDF (or SDF.gz), or ``None`` if empty."""
    return next(iter(read_records(path)), None)


def add_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    """Add explicit hydrogens with 3D coordinates.

    Many PDB-ligand SDFs are heavy-atom only; every backend needs explicit H.
    ``addCoords=True`` places them on the existing heavy-atom frame. If the mol
    already has explicit H this is effectively a no-op.
    """
    return Chem.AddHs(mol, addCoords=True)


def heavy_atom_indices(mol: Chem.Mol) -> list[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]


def make_pose(template: Chem.Mol, conf_id: int, *, type_label: str,
              delta_e: float, in_rmsd: float, record_name: str) -> Chem.Mol:
    """Build a single-conformer output mol tagged with type/deltaE/inRMSD.

    ``record_name`` is the original input record's title, preserved under
    ``_orig_name_`` since ``_Name`` below is overwritten with the ladder-step
    label -- otherwise a multi-record input's per-molecule identity would be
    lost on output.
    """
    pose = Chem.Mol(template, quickCopy=False, confId=conf_id)
    # carry over input SD properties, then add ours
    pose.SetProp("type", type_label)
    pose.SetProp("deltaE", f"{delta_e:.2f}")
    pose.SetProp("inRMSD", f"{in_rmsd:.2f}")
    pose.SetProp("_orig_name_", record_name)
    pose.SetProp("_Name", f"{type_label} dE={delta_e:.2f} {in_rmsd:.2f}")
    return pose


class SDFWriter:
    """Thin RDKit ``SDWriter`` wrapper that writes each mol as-is (explicit
    hydrogens included) and transparently gzip-compresses ``.sdf.gz`` paths,
    dispatched on the path suffix.
    """

    def __init__(self, path: str):
        self._fh = gzip.open(path, "wt") if _is_gz(path) else None
        self._writer = Chem.SDWriter(self._fh if self._fh is not None else path)

    def write(self, mol: Chem.Mol) -> None:
        self._writer.write(mol)

    def close(self) -> None:
        self._writer.close()
        if self._fh is not None:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
