# Architecture

`strain_energy` measures the **conformational strain** of 3D ligand poses. For each input record it
builds a *ladder* of related conformations, from the pose as given to the global minimum, and reports
each one's energy relative to that minimum (`deltaE`). It is a Python/RDKit port of chemalot's
`sdfMMConfAnalysis.pl` (originally OpenEye szybki/omega2).

This document describes how the code works now. The individual backends are described in
[Backends.md](Backends.md) and the per-backend docs it links to. Where this document and the code
disagree, the code is right.

## Module map

| module | role |
| --- | --- |
| `cli.py` | argument parsing, parallel execution (serial / CPU process pool / GPU worker pool), streaming output, progress logging |
| `analysis.py` | `analyze_record`: the per-record ladder, glb-Min selection, sanity checks, `deltaE` and `inRMSD` |
| `backends.py` | the `EnergyBackend` contract and the six backends |
| `generators.py` | `ConformerGenerator` contract and `ETKDGv3Generator` |
| `io.py` | SDF / SDF.gz reading and writing, hydrogen addition, output pose tagging |
| `rmsd.py` | substructure atom mapping for `-ref`; an identity-map alignment helper |

Console entry point: `strain-energy` → `strain_energy.cli:main`.

## Per-record pipeline (`analysis.analyze_record`)

1. **Add hydrogens.** `io.add_hydrogens` calls `Chem.AddHs(mol, addCoords=True)`. Many PDB-derived
   inputs are heavy-atom only, and every backend needs explicit hydrogens. Existing explicit
   hydrogens are kept.
2. **`backend.prepare(mol)`** builds the per-molecule state (force-field parameters, OpenMM System,
   net charge, …).
3. **Ladder rungs**, each a copy of the input conformer minimized by `backend.minimize`:

   | pose `type` | what it is |
   | --- | --- |
   | `input` | input pose; heavy atoms fixed, hydrogens relaxed for `_H_PRERELAX_ITERS` (200) iterations. Added hydrogens sit at idealized positions, so a raw single point would be artificially high. This geometry is the `inRMSD` reference |
   | `H opt` | same constraint (heavy atoms fixed), full `_FULL_ITERS` (2000) iterations |
   | `cstr 0.2A` … `cstr 1.0A` | 9 rungs. Every atom gets a flat-bottom restraint toward the start geometry, width 0.2, 0.3, …, 1.0 Å, k = 5 kcal/mol/Å² (`_FLAT_WIDTHS`, `_FLAT_K`) |
   | `loc Min` | free minimization from the start geometry |

   With `-harmonic` the constrained series is instead 5 rungs of width 0 with
   k = 4, 1, 0.25, 0.0625, 0.016 (`_HARM_*`), labelled `cstr 1/4A`, `cstr 1A`, `cstr 4A`, `cstr 16A`,
   `cstr 64A`.

   The **start geometry** for the constrained series and `loc Min` is the `input` geometry, or the
   `H opt` geometry with `-optH`.
4. **glb-Min search.** `ETKDGv3Generator` embeds up to `-maxConfs` (default 500) conformers
   (`randomSeed=42`, `useRandomCoords=True`, so runs are reproducible). If `-preMin` is active, the
   conformers are pre-relaxed first (see below). Then `backend.prepare` runs on the conformer
   ensemble, and `backend.minimize_batch` free-minimizes **every** conformer.
5. **glb-Min selection** (`_select_physical_glb`). Candidates are walked in ascending energy, and the
   first whose *minimized* geometry has no interatomic distance below `_MIN_INTERATOMIC_DIST`
   (0.85 Å) wins. Collapsed candidates are skipped with a warning. If none survive, the record fails
   and goes to `-bad`. This guard exists for ML potentials, which can score a collapsed atom clash as
   spuriously low; see [AIMNet2_Backend.md](AIMNet2_Backend.md). It never fires for the classical or
   semiempirical backends.
6. **Sanity check.** If `loc Min` is physical and more than 0.5 kcal/mol below glb-Min, the conformer
   search missed that basin. `loc Min` is substituted as glb-Min and the record is flagged.
7. **Near-local-minimum rungs.** `near local Min (0.5A)` and `near local Min (1A)` are the
   lowest-energy candidate within that heavy-atom RMSD of `loc Min`, taken from `loc Min` itself plus
   the physical members of the glb-Min ensemble. They fall back to `loc Min` when nothing qualifies.
   They answer "how much lower can the energy go within a small structural distance of `loc Min`",
   which is different from both the unrestricted glb-Min and the restrained `cstr` rungs. Measured on
   10 PDB ligands (AIMNet2, `-maxConfs 500`): the 1 Å rung improved on `loc Min` for 7 of 10 ligands
   and the 0.5 Å rung for 2 of 10, once by 27.9 kcal/mol.
8. **Collapse check** (`_collapsed_poses`). If any ladder pose minimized to an unphysical geometry,
   the record is flagged.
9. **`deltaE = E(pose) − E(glb Min)`** for every pose, and **`inRMSD`**, computed by
   `rdMolAlign.AlignMol` with a heavy-atom identity map onto the `input` pose. `AlignMol` also moves
   each pose onto the reference, so the written ladder is superimposed. With `-ref`, alignment and
   RMSD use only the atoms that match the reference fragment (`rmsd.substructure_atom_map`). This
   changes `inRMSD` and the overlay frame, not the energies.

The default ladder is therefore **15 poses**: `input`, `H opt`, 9 × `cstr`, `loc Min`, `glb Min`,
2 × `near local Min` (11 with `-harmonic`). `tests/test_cli.py::LADDER_POSES` pins the count.

`analyze_record` returns `(poses, is_ok)`. `is_ok` is False after a sanity-check substitution (step
6) or a collapsed pose (step 8).

### Which rung to use

For pose QC, the recommended strain value is the **`cstr 0.4A`** rung's `deltaE`. That is the pose
relaxed with every atom restrained to within about 0.4 Å, scored against glb-Min. The raw `input`
rung is fitted to electron density and carries crystallographic error. It is not a stationary
point of any force field, so its `deltaE` overstates strain. `cstr 0.4A` removes that error while
staying close to the pose.

### `-preMin`

`analysis._premin_conformers` pre-relaxes every ETKDG conformer with MMFF94s or OpenFF before the
backend's glb-Min search. Every heavy atom gets a flat-bottom restraint (W = 1.0 Å, K = 50,
1000 iterations). The restraint is required: an unrestrained pre-min merged conformer basins and
lost the true minimum on 2 of 20 molecules (measured). Pre-min only changes starting geometries;
the backend still minimizes freely afterwards. It is best-effort: if parametrization fails, raw ETKDG
coordinates are used.

`cli._resolve_premin` turns it on by default (MMFF94s) only for `gfn2-xtb-alpb`, where it was
measured 1.5× faster with no accuracy effect. It is off by default for every other backend. An
explicit `-preMin` value always wins, and a pre-min force field equal to the scoring force field is
dropped as a no-op.

## The backend contract (`backends.EnergyBackend`)

```python
class EnergyBackend(ABC):
    name: str
    batch_matches_serial: bool = True

    def prepare(self, mol) -> Prepared: ...
    def single_point(self, prepared, conf_id=-1) -> float: ...
    def minimize(self, prepared, conf_id=-1, *, fixed_atoms=None,
                 restraints=None, max_iters=2000) -> float: ...
    def minimize_batch(self, prepared, conf_ids, *, max_iters=2000,
                       num_threads=1) -> list[float]: ...   # default: loop minimize
```

- **Units.** Every energy is kcal/mol, so `deltaE` means the same thing for every backend.
- **Coordinates.** `minimize` and `minimize_batch` write the relaxed geometry back into the RDKit
  conformer in place; `single_point` leaves it untouched. The ladder outputs the minimized poses, so
  backends that work in another coordinate system (OpenMM, ASE, the `xtb` binary) must copy positions
  back.
- **Reported energy.** `minimize` returns the energy of the final geometry *without* the
  restraint or fixed-atom terms. That unconstrained energy is the strain energy.
- **Restraints** are `[(atom_idx, width, k), ...]` with `E = 0.5·k·(d − w)²` for `d > w`
  (k in kcal/mol/Å², w and d in Å, d measured from the starting position). Every backend implements
  the same formula, so a given `(w, k)` means the same thing everywhere. Fixed atoms must stay
  exactly fixed.
- **`batch_matches_serial`.** glb-Min comes from `minimize_batch`; the rungs come from `minimize`.
  `deltaE` subtracts the two, so they must converge on the same footing: the same potential, optimizer
  and tolerance. All six backends satisfy this. `analyze_record` raises `NotImplementedError` for a
  backend that sets it to False, because the old "search, then refine the top K" path was removed.
- `prepare` runs twice per record: once on the ladder molecule and once on the ETKDG ensemble (a
  different `Chem.Mol`). For OpenFF, that means parametrization and NAGL charges run twice.

Conformer generation (`ConformerGenerator`) is a separate plug-in point and is independent of the
energy backend.

## Failure handling

Each record runs inside `cli._run_one`'s `try/except`, so one bad record never aborts a run.

| outcome | `-bad` given | `-bad` not given |
| --- | --- | --- |
| unparsable record, or an exception during the ladder (sanitization, parametrization, unsupported element, SCF failure, no physical glb-Min candidate, …) | input record written to `-bad` | warned and dropped |
| `is_ok = False` (sanity-check substitution or collapsed pose) | full ladder written to `-bad` | full ladder written to `-out`, with a warning |

Only global problems (bad arguments, unreadable paths, a crashed worker process) stop the run.

## Execution and parallelism (`cli.main`)

`main` reads every record into memory, takes this shard's slice if `-nShards`/`-shard` are given
(`records[shard::nShards]`, whole records, so per-shard outputs can simply be concatenated), and
picks one of three execution paths.

**Serial** (one record, or `-nCPU 1`). One backend in the main process. `-nCPU` becomes
`Options.num_threads` and is used inside the record: ETKDG embedding, MMFF's
`MMFFOptimizeMoleculeConfs`, and the thread pools in `gfn2-xtb-alpb` and `aimnet2-alpb-sp`'s
`minimize_batch`. OpenFF and the AIMNet2 GPU batch ignore it.

**CPU process pool** (two or more records and `-nCPU ≥ 2`). A `ProcessPoolExecutor` with `-nCPU`
workers. Each worker builds its own backend once (`_init_worker`) and runs whole records with
`num_threads = 1`, so the two levels of parallelism never multiply. Details:
- The start method comes from `STRAIN_ENERGY_MP_START` (default `fork`). Under `spawn`, every worker
  re-imports the full RDKit/OpenFF/torch/OpenMM stack, which is slow at high worker counts.
- Results are written in completion order (`as_completed`), not input order. Every pose carries its
  own `type`, `deltaE`, `inRMSD` and `_orig_name_`, so order doesn't matter downstream.
- If a worker dies abruptly (native crash, OOM kill), `BrokenProcessPool` is caught: remaining work is
  cancelled, a `[fatal]` line is logged, and `main` returns 1 instead of hanging.

**GPU worker pool** (`aimnet2` / `aimnet2-alpb-sp` with `-nGPU N > 0` and CUDA visible). `spawn`
context, one long-lived process per GPU (`N` is capped at the visible device count and the record
count). Each worker sets `CUDA_VISIBLE_DEVICES` before importing torch, so it sees its GPU as
`cuda:0`. Records go through a shared task queue. `-nCPU // N` threads per worker are used for ETKDG.
`_drain_gpu_results` polls with a timeout and aborts with exit code 1 if all workers have died with
results still outstanding.

A GPU backend **without** the pool (`-nGPU 0`, or no CUDA): with a GPU visible, it runs serially on
that one GPU (a CPU pool would put N workers on one device), with a warning if `-nCPU > 1`. Without
CUDA it runs on CPU and may use the CPU pool.

### Invariants worth knowing

- **Results don't depend on `-nCPU`.** Records reach workers through `_dump_record` / `_load_record`,
  which carry float64 coordinates alongside `Mol.ToBinary()`. `ToBinary` (and therefore plain pickle)
  stores coordinates as float32. That ~2e-6 Å truncation once shifted `deltaE` by up to
  1.156 kcal/mol for OpenFF, because the minimizer started from a slightly different geometry.
  Guarded by exact comparisons in `test_cli.py::test_ncpu1_vs_ncpu4_same_pose_set` and
  `::test_openff_through_the_cli_pool_ncpu1_matches_ncpu2`.
- **Native thread pools are pinned to 1.** `_limit_native_threads` sets `OMP_NUM_THREADS`,
  `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 1
  in `main` and in every worker. `backends._cap_torch_threads` also pins torch's inter-op pool, which
  no environment variable controls. Without both, N workers × (one thread per core) exhausted the
  thread limit on many-core hosts.

## Input and output (`io.py`)

- `-in`, `-out`, `-bad` and `-ref` all accept `.sdf` or `.sdf.gz`, chosen by suffix. Records are read
  with `removeHs=False, sanitize=True`; one that fails to parse yields `None`.
- Each output pose is a single-conformer copy of the molecule with the input's SD properties plus
  `type`, `deltaE` (2 decimals), `inRMSD` (2 decimals) and `_orig_name_` (the input title). The title
  becomes `{type} dE={deltaE} {inRMSD}`. `scripts/split_by_orig_name.py` groups a combined output
  back into one file per input molecule using `_orig_name_`.
- `-outputBest R` keeps only the lowest-`deltaE` pose with `inRMSD ≤ R`, or nothing if no pose
  qualifies.
- **Progress.** `_Progress` logs `[progress] done/total molecules done (bad) -- elapsed, ~remaining`
  to stderr at most every 30 s, plus on the last record. It counts results in the driver because
  gzip output can't be watched on disk mid-run.

## CLI options

| option | meaning |
| --- | --- |
| `-in`, `-out` | input and output SDF (required) |
| `-forcefield` | backend; see [Backends.md](Backends.md). Default `MMFF94s` |
| `-ref` | 3D reference fragment for alignment and `inRMSD` |
| `-bad` | where problem records go (see Failure handling) |
| `-nCPU` | CPU workers (default 1) |
| `-nGPU` | GPU workers for `aimnet2` / `aimnet2-alpb-sp` (default 0) |
| `-maxConfs` | ETKDG conformers for the glb-Min search (default 500) |
| `-outputBest` | keep only the best pose within this `inRMSD` |
| `-harmonic` | harmonic instead of flat-bottom restraints |
| `-optH` | constrained series and `loc Min` start from `H opt` |
| `-preMin` | `none`, `MMFF94s` or `openff-2.2.0`; default depends on the backend |
| `-nShards`, `-shard` | process only `records[shard::nShards]` |
| `-debug` | accepted, currently has no effect |

## Tests

`pytest -q`. Inputs are in `tests/mols/`: five PDB ligands (`3gcs_BAX`, `3mpa_SB2`, `4ek6_10K`,
`4jpe_1M7`, `8rsa_ADT`), `five_mols.sdf` (all five), `4jpe_1M7_scaffold.sdf` (a `-ref` fragment) and
`4wpf_3SN.sdf`. Backend test modules skip themselves when their optional dependency is missing
(`aimnet`/`ase`, `tblite`, the `xtb` binary, OpenFF), and `test_gpu_pool_multi.py` needs two or more
CUDA devices. Check the skip count before treating a green run as full coverage.

## Differences from the original Perl/OpenEye tool

| original | this port |
| --- | --- |
| omega2 conformer search | RDKit ETKDGv3 |
| szybki MMFF94S + Sheffield solvation | pluggable backends: gas-phase and implicit-solvent options |
| `sdfConformerSampler` OH/NH rotamer sampling | dropped |
| entropy (`-entropy AN`, `deltaS`, `deltaG`) | dropped; only `deltaE` |
| `-szybkiOpt`, `-omegaOpt`, `-sampleOtherMin` | dropped |
| `sdfAlign.pl -method sss` for `inRMSD` | `AlignMol` with an identity map, or a substructure map with `-ref` |

The restraint parameters come from the Perl `constrVals` tables. Exact numeric agreement with szybki
isn't expected: the force-field engines differ, and szybki may use a different factor-of-½ convention.
