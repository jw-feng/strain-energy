#!/usr/bin/env python
"""Fan a combined strain-energy output (and optional -bad file) out into one
SDF per original input molecule, grouped by the `_orig_name_` SD tag that
`poses_to_mols`/`io.make_pose` now stamp on every output pose.

Needed because `strain-energy` writes every input record's full ladder into a
single `-out` file, and batch workflows often want one file per molecule
named `<input_stem>_<moleculename>.sdf`.

Usable as a library function (`split_by_orig_name`, so a batch driver can
avoid a subprocess per file) or standalone:

    python scripts/split_by_orig_name.py --combined-out out.sdf \\
        --combined-bad bad.sdf --dest-dir results/MMFF94s \\
        --input-stem my_ligands
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict

from strain_energy import io

_UNTITLED = "_untitled_"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_.-]")


def _safe_name(name: str) -> str:
    """Sanitize an `_orig_name_` value for use in a filename."""
    name = name.strip() or _UNTITLED
    return _UNSAFE_CHARS.sub("_", name)


def split_by_orig_name(combined_out: str, combined_bad: str | None,
                       dest_dir: str, input_stem: str,
                       force: bool = False) -> dict[str, int]:
    """Group poses from `combined_out`/`combined_bad` by `_orig_name_` and
    write each group to `<dest_dir>/<input_stem>_<moleculename>.sdf`.

    Returns {moleculename: pose_count} for the groups actually written (skips
    groups whose destination file already exists unless `force`). Missing or
    zero-record `combined_out` (e.g. the sole input record was unparsable and
    never reached `-out`/`-bad`) yields an empty dict, not an error.
    """
    groups: dict[str, list] = defaultdict(list)
    for path in (combined_out, combined_bad):
        # Zero-byte files occur when every input record was unparsable (never
        # reached -out/-bad at all) -- Chem.SDMolSupplier raises OSError on an
        # empty file rather than yielding zero records, so skip it explicitly.
        if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        for mol in io.read_records(path):
            if mol is None:
                continue
            name = mol.GetProp("_orig_name_") if mol.HasProp("_orig_name_") else ""
            groups[_safe_name(name)].append(mol)

    os.makedirs(dest_dir, exist_ok=True)
    written: dict[str, int] = {}
    for name, mols in groups.items():
        out_path = os.path.join(dest_dir, f"{input_stem}_{name}.sdf")
        if os.path.exists(out_path) and not force:
            written[name] = len(mols)
            continue
        writer = io.SDFWriter(out_path)
        try:
            for mol in mols:
                writer.write(mol)
        finally:
            writer.close()
        written[name] = len(mols)

    return written


def _warn(*msg):
    print(*msg, file=sys.stderr)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combined-out", required=True, help="combined strain-energy -out SDF")
    p.add_argument("--combined-bad", help="combined strain-energy -bad SDF, if any")
    p.add_argument("--dest-dir", required=True, help="directory for per-molecule output files")
    p.add_argument("--input-stem", required=True,
                   help="input filename without extension, used as the output filename prefix")
    p.add_argument("--force", action="store_true", help="overwrite existing per-molecule files")
    args = p.parse_args(argv)

    written = split_by_orig_name(args.combined_out, args.combined_bad,
                                 args.dest_dir, args.input_stem, force=args.force)
    _warn(f"[split] {args.input_stem}: {len(written)} molecules -> {args.dest_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
