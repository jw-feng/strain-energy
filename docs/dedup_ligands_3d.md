# Plan: `scripts/dedup_ligands_3d.py` — dedupe near-identical ligand conformations within a single SDF file

## Context

The same CCD ligand code frequently recurs many times within a batch of fetched/filtered ligand SDFs — confirmed at scale in `data/pdb_2A/ligands/`, where e.g. `NAG` appears 220+ times and `FAD` 147+ times. For strain-energy statistics, many near-identical poses of the same ligand would distort results by over-weighting whichever molecules happen to be over-represented in the PDB. This script removes redundant instances: within each CCD-ID group, verify the instances really are the same molecule, 3D-align them, and greedily discard any instance whose best-fit RMSD to an already-kept instance is < 2 Å.

The script originally took a directory's worth of one-ligand-per-file inputs (`fetch_pdb_ligands.py`'s `<pdbid>_<ccdid>.sdf` convention) and wrote a directory of kept files back out via `shutil.copy2`. That broke once the real workflow shifted to deduping a single **combined** multi-record SDF (the output of `filtered_for_strain_energy.py`): every kept molecule shared the same source file, so `shutil.copy2` re-copied the *entire* input onto itself for every kept record, producing an output "deduped" file that was actually just a full copy of the input (same size, same mtime). Per direction, the fix narrows scope instead of generalizing it further: the script now takes exactly **one** input file and writes exactly **one** output file — `-in <file> -out <file>`, no directory or glob support on either side.

## Approach

1. **Read** the single input file via `strain_energy.io.read_records()`, assigning each record a monotonic `order` index as it's read (preserves original position for output ordering and as a resolution tiebreaker).

2. **Group** records by CCD ID, read from each mol's `CCD_ID` SD tag (set by `fetch_pdb_ligands.py`, preserved through `filtered_for_strain_energy.py`). Records without the tag are logged and skipped — there's no filename to fall back to parsing anymore, since all records share one input filename.

3. **Confirm same molecule** within a CCD-ID group: compute InChIKey (`Chem.MolToInchiKey(mol)`) for each instance and split the group into subgroups by identical InChIKey (differing observed atom subsets for the same CCD code shouldn't be 3D-aligned against each other). Log a warning whenever a group splits into more than one InChIKey subgroup; each subgroup is still deduplicated independently.

4. **Resolution lookup**: read directly from each mol's `RESOLUTION` SD property. If absent, fall back to read order and log a warning.

5. **Greedy 3D clustering** within each same-InChIKey subgroup, processing instances sorted by resolution ascending (ties broken by read order):
   - Maintain a list of kept representatives (empty at subgroup start).
   - For each instance, compare against each current representative using `rdMolAlign.GetBestRMS(probe_copy, ref_mol)` (symmetry-aware best-fit alignment/RMSD). **Always pass a deep copy of the probe** (`Chem.Mol(probe)`) since `GetBestRMS` mutates the probe's coordinates as a side effect.
   - If RMSD < 2.0 Å against any representative, discard this instance (stop at first hit). Otherwise, add it as a new representative (kept).

6. **Output**: mark kept instances (`inst.kept = True`) rather than writing immediately. After all groups are processed, collect every kept instance across all groups, sort by original `order`, and write them via `strain_energy.io.SDFWriter` to `-out <file>` — one write pass, one output file, record order matching the input's. **No byte-identical-copy guarantee anymore**: RDKit's `SDWriter` re-serializes each mol (this was an explicit, accepted tradeoff — the old `shutil.copy2` byte-identical behavior only worked because of the one-file-per-ligand assumption that's no longer true in general).

   Also writes `dedup_report.csv` alongside the output file (same parent directory), columns `record_id, ccd_id, kept, duplicate_of, rmsd, resolution`. `record_id` is `f"{pdb_id}_{ccd_id}"` from the mol's `PDB_ID`/`CCD_ID` SD properties (falling back to `f"{ccd_id}#{order}"` if `PDB_ID` is absent) — this replaces the old `file` column, which is no longer a useful row identifier now that every row shares one source filename.

## Implementation

`scripts/dedup_ligands_3d.py`, following the same conventions as `scripts/filtered_for_strain_energy.py` (`from strain_energy import io`, `argparse` with `main(argv=None) -> int`, `_warn()` stderr helper).

```
python3 scripts/dedup_ligands_3d.py \
    -in data/pdb_2A/filtered_for_strain_energy.sdf.gz \
    -out data/pdb_2A/filtered_for_strain_energy_dedup.sdf.gz
```

- `-in`/`--in` (required): a single input SDF file. Errors clearly if given a directory or a nonexistent path.
- `-out`/`--out` (required): output SDF path for the deduped molecules. `dedup_report.csv` is written next to it (same parent directory).
- `RMSD_THRESHOLD = 2.0` module-level constant.

Key functions:
- `group_key(mol) -> str | None` — CCD ID from the `CCD_ID` SD tag (`None`, logged and skipped, if absent).
- `get_resolution(mol, order) -> float | None` — reads the `RESOLUTION` SD property, `None` (+ warning) if absent or unparsable.
- `record_id(inst) -> str` — `PDB_ID`/`CCD_ID`-derived row identifier for the report, unique per record regardless of shared source file.
- `dedup_group(instances) -> (kept, discarded)` — the InChIKey-split + greedy-RMSD-clustering logic; `discarded` entries carry `(instance, duplicate_of, rmsd)`.
- `main()` — orchestrates reading, grouping, per-group dedup, single-pass output writing (order-preserving), and report writing.

## Verification (as actually performed)

Tested against `data/pdb_2A/filtered_for_strain_energy.sdf.gz` (the real combined output of `filtered_for_strain_energy.py`, 9,446 records at test time):

- **Fixed-bug confirmation**: output file is 3,261,320 bytes vs. the 3,944,016-byte input — genuinely smaller/deduped, not a raw copy (the pre-fix bug produced an output byte-identical in size to the whole input).
- **Full run**: 9,446 read, 0 unparsable, 7,516 CCD-ID groups, 7,631 kept, 1,815 discarded as near-duplicates; `kept + discarded == read` confirmed (7,631 + 1,815 = 9,446).
- **Order preservation**: every one of the 7,631 kept records in the output, identified by `(PDB_ID, CCD_ID)`, forms an exact ordered subsequence of the original input's record order (verified programmatically, not just spot-checked).
- **Report integrity**: all 9,446 `dedup_report.csv` rows have a unique `record_id`; every `duplicate_of` value on a discarded row resolves to some kept row's `record_id`.
- **Input validation**: passing a directory (`-in data/pdb_2A/ligands`) produces a clear argparse usage error (`-in must be a single existing file`) instead of misbehaving.

## Status: Implemented and verified (2026-07-11)

Original single-ligand-per-file version committed as `170d077`. Rewritten for single-combined-file input/output per the above; not yet committed.
