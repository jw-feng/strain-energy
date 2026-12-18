# Plan: Parameterize `scripts/fetch_pdb_ligands.py` with CLI args

## Context

`scripts/fetch_pdb_ligands.py` (currently untracked, written outside this session) downloads mmCIF structures for a list of PDB IDs and extracts small-molecule ligands into per-(entry, ligand) SDF files. Right now its inputs are hardcoded: it reads PDB IDs from a fixed path `data/lee_et_al_pdbs_for_strain_analysis.txt` (a plain text list, header skipped, one ID per line) — a file that doesn't actually exist in the repo — and writes everything under a fixed `data/` tree (`data/mmcif/`, `data/ccd/`, `data/ligands/`).

This session's earlier work produced `data/pdb_res2.0_ligand.csv` (columns `pdb_id,resolution`) via `scripts/search_pdb_ligand_resolution.py`. To chain the two scripts together (and support other CSV sources later), `fetch_pdb_ligands.py` needs to take its input list, ID column, and output location as CLI arguments instead of hardcoded constants.

## Approach

Add `argparse` to `main()`:
- `-in` / `--in` (required): path to input CSV.
- `-id_col` / `--id_col` (required): name of the column in that CSV holding PDB IDs.
- `-out_dir` / `--out_dir` (required): base output directory. Preserve the existing subdirectory layout, but rooted here instead of under a fixed `data/`:
  - `<out_dir>/mmcif/` — cached downloaded mmCIF files (unchanged caching behavior via `_fetch`)
  - `<out_dir>/ccd/` — cached CCD dictionary CIFs
  - `<out_dir>/ligands/` — final per-ligand SDF outputs (this is what `LIGAND_DIR` currently is)

Example invocation matching the requested example input:
```
python3 scripts/fetch_pdb_ligands.py -in data/pdb_res2.0_ligand.csv -id_col pdb_id -out_dir data/pdb_res2.0_ligands
```

## Implementation

In `scripts/fetch_pdb_ligands.py`:
1. Remove the module-level hardcoded `DATA_DIR`, `MMCIF_DIR`, `CCD_DIR`, `LIGAND_DIR`, `PDB_LIST` constants (lines 25-30).
2. Replace `load_pdb_ids(path)` (lines 116-118, currently a plain-text reader that skips line 1 and lowercases) with a CSV-based reader, e.g. `load_pdb_ids(path: Path, id_col: str) -> list[str]` using `csv.DictReader`, extracting `row[id_col]`, stripping/lowercasing, and skipping blank values — mirroring the `csv.DictReader` pattern already used in `search_pdb_ligand_resolution.py`.
3. In `main()`: build an `argparse.ArgumentParser`, parse `-in`/`-id_col`/`-out_dir`, derive `mmcif_dir = out_dir / "mmcif"`, `ccd_dir = out_dir / "ccd"`, `ligand_dir = out_dir / "ligands"` from the parsed `-out_dir`, create all three with `mkdir(parents=True, exist_ok=True)` (same as current lines 334-335), and thread these paths into the existing logic (`_fetch`, `load_ccd`, the final `SDWriter` output path) in place of the old module constants.
4. No changes needed to the core extraction logic (`ligand_residues`, `load_ccd`, `build_mol`, `_chelated_metals`) — only where paths are sourced from.

## Verification

- Run against a small slice of `data/pdb_res2.0_ligand.csv` (e.g. first ~5-10 rows copied to a temp CSV, or by temporarily limiting the loop) to keep the RCSB download volume small during testing:
  ```
  python3 scripts/fetch_pdb_ligands.py -in <small_test_csv> -id_col pdb_id -out_dir <tmp_out_dir>
  ```
- Confirm `<tmp_out_dir>/mmcif/`, `<tmp_out_dir>/ccd/`, `<tmp_out_dir>/ligands/` are created and populated as expected, and that at least one output SDF has valid 3D coordinates and expected `PDB_ID`/`CCD_ID` properties (spot check with RDKit or by eye).
- Confirm passing a wrong `-id_col` name fails clearly (KeyError/explicit error) rather than silently producing an empty run.

## Status: Implemented and verified (2026-07-10)

- Committed as `62eae6f` ("Parameterize fetch_pdb_ligands.py with CLI args").
- Verified against a 7-row slice of `data/pdb_res2.0_ligand.csv`: 3 ligands extracted with valid 3D coordinates and expected SD tags; a bad `-id_col` raised a clear `KeyError`.
- Verified against the full Lee et al. benchmark list (`lee_et_al_pdbs_for_strain_analysis.txt`, `-id_col STRUCID`, 401 entries): 454 ligand SDFs written, 399/401 entries produced ≥1 ligand, 0 download/parse failures, 4 RDKit sanitization warnings (all recovered via the existing fallback path).
