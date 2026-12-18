# Plan: Search RCSB PDB for resolution ≤ 2.0 Å structures with a small-molecule ligand

## Context

`scripts/search_pdb_ligand_resolution.py` lists PDB IDs meeting two criteria: crystallographic/EM resolution ≤ 2.0 Å, and presence of at least one small-molecule (non-polymer) ligand. Its output (`data/pdb_res2.0_ligand.csv`) seeds the ligand strain-energy dataset in `data/pdb_2A/`.

Repo survey confirmed:
- No existing RCSB/PDB search code anywhere (`rcsb`, `pypdb`, `biotite`, `requests` usage all absent from `src/` and `scripts/`).
- `requests` (v2.34.2) is already importable in the `strain_energy` conda env, so no new dependency needs to be added for a one-off script.
- No precedent for output format — this will produce a plain list, not integrate into the existing SDF-ladder pipeline.

Per user's answers: ligand filter = "any non-polymer/small-molecule ligand, will post-process later" (no drug-likeness filtering now); mode = save a reusable one-off Python script; scope = no cap, return the full matching set.

## Approach

Use the **RCSB PDB Search API** (`https://search.rcsb.org/rcsbsearch/v2/query`), which supports exactly this kind of attribute query without needing to download any structure files.

Query: an AND group of two terminal nodes:
1. `rcsb_entry_info.resolution_combined` operator `less_or_equal` value `2.0`
2. `rcsb_entry_info.nonpolymer_entity_count` operator `greater` value `0`

`return_type: "entry"` gives back one 4-character PDB ID per matching entry (deduplicated automatically, no need to worry about multiple ligand entities per entry).

Pagination: the API returns `total_count` in the response and supports `request_options.paginate.{start,rows}`. Loop over pages (e.g. 1000 rows per page) until all results are collected, since no cap was requested and this could be tens of thousands of IDs.

## Implementation

New script: `scripts/search_pdb_ligand_resolution.py`
- `build_query(resolution_max=2.0)` — constructs the JSON query body described above. Request `"return_type": "entry"` with `results_content_type` sufficient to also retrieve resolution per entry (via `request_options.results_verbosity`/attribute return, or a follow-up per-ID lookup) — needed since the CSV must report each entry's actual resolution, not just the ID.
- `fetch_all_hits(query, page_size=1000)` — POSTs to the search endpoint, loops pagination using `total_count`, returns `(pdb_id, resolution)` pairs for every match. Include a short delay/retry on transient HTTP errors since this is an unauthenticated public API.
- `main()` — CLI with `argparse`: optional `--resolution` (default 2.0), required `-out`/`--out` (output CSV path, no default). Writes a CSV with header `pdb_id,resolution`, one row per entry, sorted by PDB ID.

No changes to `pyproject.toml`/`environment.yml` are needed since `requests` is already available; if the user later wants it pinned for reproducibility, that's a 1-line addition to `environment.yml`.

## Verification

- Run the script against the live RCSB API and sanity-check: total count returned is in a plausible range (tens of thousands, consistent with public knowledge that a large fraction of the ~230k-entry PDB has resolution ≤ 2 Å X-ray/EM structures with bound ligands).
- Spot-check a handful of returned IDs (e.g. look up 2-3 on rcsb.org or cross-reference against known ligand-bound high-res structures already in `tests/mols/`, such as `4wpf`/`8rsa`/`3gcs`) to confirm they satisfy both criteria, and that the reported resolution column matches rcsb.org.
- Confirm output CSV has header `pdb_id,resolution`, no duplicate IDs, and every row's resolution is ≤ the requested threshold.

## Status: Implemented and verified (2026-07-10)

- Committed as `36fc2a7` ("Add RCSB PDB search script for resolution + ligand filtering"), pushed to `origin/dev`.
- Bug caught during verification: `rcsb_entry_info.resolution_combined` is an array per entry (some entries report multiple resolution values), and the initial implementation took index `[0]` instead of the value that actually satisfies the filter — 11 entries slipped through with a reported resolution >2.0. Fixed to take `min(resolution_combined)`, matching how the search API's filter actually matches (qualifies if *any* value in the array is ≤ threshold).
- Final run: `data/pdb_res2.0_ligand.csv` — 89,697 PDB entries, resolution range 0.48–2.0 Å, no duplicate IDs, all rows ≤ 2.0 Å after the fix.
