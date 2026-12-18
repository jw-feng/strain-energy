# The AIMNet2 backends: `aimnet2` and `aimnet2-alpb-sp`

Reference for `AIMNet2Backend` and its solvated subclass `AIMNet2ALPBSinglePointBackend` in
`src/strain_energy/backends.py`. For the shared pipeline and contract see
[Architecture.md](Architecture.md); for the other backends see [Backends.md](Backends.md).

## `aimnet2`: `AIMNet2Backend`

AIMNet2 is a neural-network potential (model `aimnet2-wb97m-d3_0`, roughly ωB97M-D3 quality) from
the `aimnet` package, driven through ASE and torch. It is gas phase. Energies come out in eV and are
converted to kcal/mol (`_EV_TO_KCAL`). Absolute energies are around −6×10⁵ kcal/mol, so only
`deltaE` is meaningful.

- **Calculator.** One `AIMNet2Calculator` per process, loaded on first use (`_calculator`) and reused
  for every molecule. Model weights download on first use and are cached. `device=None` picks CUDA
  if available, otherwise CPU. CPU works but is slow; production runs need a GPU.
- **Charge.** `Chem.GetFormalCharge(mol)` is passed with every evaluation. A wrong charge silently
  corrupts the energies.
- **`single_point`.** One forward pass through `AIMNet2ASE`.
- **`minimize`** (the 12 ladder calls: `input`, `H opt`, 9 × `cstr`, `loc Min`). ASE `LBFGS` to `_AIMNET2_FMAX` = 0.02 eV/Å.
  `fixed_atoms` → ASE `FixAtoms`. `restraints` → `_FlatBottomRestraint`, an ASE constraint that adds
  `0.5·k·(d − w)²` to the energy and forces (k converted from kcal/mol/Å² to eV/Å²). Coordinates are
  written back, and the reported energy is a fresh `single_point`, so the restraint is excluded.
- **`minimize_batch`** (glb-Min). All conformers go into one flat `(N_total, 3)` tensor tagged by
  `mol_idx`, AIMNet2Calculator's multi-system format: one forward pass scores every conformer.
  `_batched_lbfgs` then minimizes **every** conformer to the same `_AIMNET2_FMAX`. Details below.
- **`batch_matches_serial = True`.** `_batched_lbfgs` reproduces ASE's LBFGS, so glb-Min and the
  ladder rungs use the same optimizer at the same tolerance.

### `_batched_lbfgs`

A batched copy of ASE 3.28.0's `LBFGS`, so the batch gives the same answer as the serial `minimize`:

- the same variant: fixed initial inverse Hessian `H0 = 1/α` (`_LBFGS_ALPHA` = 70), history length
  `_LBFGS_MEMORY` = 100 (ASE's default; if it differs, batch and serial diverge), no line search,
  per-atom step cap `_LBFGS_MAXSTEP` = 0.2 Å, and convergence on the per-atom max force tested
  *before* each step;
- separate LBFGS history per conformer. A shared history would mix curvature from unrelated
  conformers;
- **float64 optimizer state**, with only the model's forward pass in float32. This is required: near
  convergence, `s = pos − r0` is ~1e-5 Å against ~10 Å coordinates, and float32 keeps about one
  significant digit. A float32 build left 131 of 500 conformers unconverged and diverged from serial
  by up to 95 kcal/mol (measured). float64 cost nothing measurable;
- **converged-system compaction**: a conformer that reaches `fmax` is frozen and dropped from the
  evaluated batch, so the straggler tail gets cheaper;
- a curvature guard (`rho = 0` where `|y·s|` underflows) for frozen systems, the only intentional
  deviation from ASE;
- conformers still running at `max_iters` are re-scored at their final geometry, so every returned
  energy belongs to the returned coordinates. Non-converged conformers are reported to stderr, and
  non-finite energies are set to `+inf` so they can't win.

There's no physicality guard inside the optimizer. Collapsed conformers are handled at selection
time (next section).

### Collapsed geometries (the "NNP hole")

ETKDG occasionally embeds a conformer with two atoms almost on top of each other. A classical force
field gives that a huge positive energy, so it never wins glb-Min. AIMNet2 has no short-range
repulsion and no training data below ~0.5 Å, so its energy keeps *decreasing* as the atoms collapse,
and a correct optimizer converges there. Measured with ASE's own serial LBFGS on `7hiu_A1BCP`
conformer 206 (ETKDG minimum distance 0.415 Å): converged at 0.019 eV/Å, final minimum distance
0.003 Å, energy 5.15 kcal/mol *below* the real minimum. As glb-Min, that over-reports strain.

The defect is in the potential, not the optimizer, so the fix checks the result instead of changing
the optimizer:

- `analysis._select_physical_glb` takes the lowest-energy glb-Min candidate whose **minimized**
  geometry has no interatomic distance below `_MIN_INTERATOMIC_DIST` = 0.85 Å. Collapsed candidates
  are skipped with a warning; if none survive, the record goes to `-bad`.
- A collapsed `loc Min` is never substituted as glb-Min, and any collapsed ladder pose flags the
  record (`_collapsed_poses`). On `9vrr_A1ETL`, all 12 ladder poses collapsed, even the fixed-heavy-atom
  rungs through their free hydrogens, and the record now goes to `-bad`.

The threshold comes from data. Over 30,000 ETKDG conformers (150 ligands), the minimum interatomic
distance has an empty gap: 4 conformers below 0.50 Å, **none** in [0.50, 0.94) Å, and the
population starts at the shortest X–H bond (0.94 Å). Any threshold in the gap gives the same result.
Clashed conformers are rare (0.057% of conformers) but affect many ligands (15% had at least one, and
9 of 11 of those ligands had their glb-Min collapse before the fix). The checks apply to every
backend, but only fire for the ML potentials.

Rejecting clashed conformers *before* minimization was tried and reverted: it checks the input
rather than the geometry that's actually reported. Repairing clashes with `-preMin MMFF94s` gave a
worse glb-Min on 8 of 11 clash-containing ligands and cost 1.7× more (15.2 vs 8.8 s per ligand).

### Neighbour-list buffer pinning (`_pin_neighbor_buffer`)

aimnet's `AdaptiveNeighborList` grows its `max_neighbors` buffer 1.5× on overflow, and also
*shrinks* it to fit each molecule it sees. Because one calculator is reused for every molecule, a run
of sparse ligands drove the buffer down (measured 112 → 64 → 32), and the next denser ligand then had
its neighbour list **silently truncated**. Truncation hides the overflow, so the buffer never grew
back. The result was force errors up to 9.10 eV/Å (against a 0.02 eV/Å convergence target), energy
errors up to 138 kcal/mol, and a glb-Min off by 124.7 kcal/mol on one ligand.

Only the batched path builds a neighbour matrix; the serial ASE path stays dense below 120 atoms. So
the ladder rungs were correct and glb-Min was corrupted. `_pin_neighbor_buffer` swaps the neighbour
lists' class for a subclass that allows growth but not shrinking. Guarded by
`test_neighbor_buffer_never_shrinks_across_molecules`, which fails on an unpinned calculator.

### Running it

- `-nGPU N` starts one worker process per GPU. Without `-nGPU`, a visible GPU runs records serially
  on that GPU, and without CUDA it runs on CPU (see
  [Architecture.md](Architecture.md#execution-and-parallelism-climain)).
- `-preMin` is off by default for both AIMNet2 backends: measured slower and no more accurate (see
  Measurements).
- Very severe collapses can make the neighbour list allocate a lot of memory: one needed 7.88 GiB,
  which ran out of memory on a 9 GB GPU but completed on a 32 GB one. On a small GPU such a record
  fails and goes to `-bad`.

## `aimnet2-alpb-sp`

`AIMNet2ALPBSinglePointBackend` adds an implicit-water correction to AIMNet2 without changing any
geometry. `-sp` means *single-point*: every pose and conformer is still minimized on the AIMNet2
**gas-phase** surface, and the solvent term is evaluated once at the final geometry:

    E(G) = E_AIMNet2^gas(G) + ( E_xTB^ALPB(G) − E_xTB^gas(G) )

The bracket is the GFN2-xTB solvation energy, from two in-process `tblite` single points (with and
without `solvation=("alpb", "water")`).

- **Overrides only two methods.** `single_point` adds the correction. The inherited `minimize` ends
  with `self.single_point`, so every ladder rung gets the correction automatically.
  `minimize_batch` must also be overridden, because the inherited batch reads energies straight off
  the LBFGS tensor and would otherwise choose glb-Min by gas energy.
- **Every conformer is corrected, not a top-K subset.** The gas-phase and solvated minima are often
  different conformers: in the experiment below, the solvated winner's gas-phase rank had a median of
  15 and a maximum of 385 out of ~500.
- **Threads.** The corrections in `minimize_batch` run in a `ThreadPoolExecutor` with `num_threads`
  workers. tblite releases the GIL during the calculation (2.44× measured with threads). Geometries
  are read into arrays in the calling thread first, because RDKit `Mol` objects aren't thread-safe.
- **Failures.** A tblite exception or non-finite energy raises `RuntimeError`; it is never silently
  replaced with 0. In a ladder rung that sends the record to `-bad`. In `minimize_batch` only that
  conformer is scored `+inf` and skipped, with a warning.
- **`batch_matches_serial = True`** still holds: the optimizer is unchanged, and the same correction
  is applied to both paths.

**Measured basis.** It is "arm A" of a 51-ligand comparison against "arm B", which relaxes
geometries on the combined gas + solvation surface. Arm B was 78–120× more expensive (median about
80 min per ligand). At the `cstr 0.4A` rung the two agreed closely for the median ligand (median
|Δstrain| 0.14 kcal/mol, 2–6% of ligands changing sign). They diverged for large (more than 30 heavy
atoms) or charged ligands (median |Δ| 0.33–0.40, 9–18% sign changes). Arm A is shipped as the
default; arm B was not productionized.

## Constants and tests

| item | value | test |
| --- | --- | --- |
| `_AIMNET2_FMAX` | 0.02 eV/Å, for every reported energy (ladder and glb-Min) | `test_minimize_batch_actually_converges_to_fmax` |
| `_LBFGS_MEMORY` | 100 (ASE default) | `test_minimize_batch_is_the_batched_form_of_minimize` |
| `_LBFGS_ALPHA`, `_LBFGS_MAXSTEP` | 70.0, 0.2 Å | same |
| `_MIN_INTERATOMIC_DIST` (`analysis.py`) | 0.85 Å | `test_select_physical_glb_excludes_collapsed`, `test_analyze_record_excludes_collapsed_glb_candidate`, `test_collapsed_poses_detects_unphysical_ladder_pose` |
| `batch_matches_serial` | `True` (both backends) | `test_batch_matches_serial_is_true` (both test files) |
| batched energy belongs to returned geometry | n/a | `test_minimize_batch_energy_matches_returned_geometry` |
| glb-Min not above an independent serial LBFGS reference | n/a | `test_glb_min_is_not_above_full_lbfgs_reference` |
| neighbour buffer never shrinks | n/a | `test_neighbor_buffer_never_shrinks_across_molecules` |
| solvation: gas + ΔG, glb-Min chosen on solvated energy, SCF failure excluded, threads match serial | n/a | `tests/test_aimnet2_solv_backend.py` |

Both test modules skip without `aimnet` and `ase`; the solvated one also needs `tblite`.

## Design rationale and measurements

These come from development benchmarks whose scripts aren't in the repository.

**Why glb-Min minimizes all ~500 conformers.** An earlier design ran a batched FIRE search to rank
conformers and LBFGS-polished only the 10 best. Against a ground truth where every conformer was
LBFGS-minimized (120 ligands, `-maxConfs 500`), the true minimum was outside the top 10 for 65.8% of
ligands, and glb-Min was too high by a mean of 0.291 kcal/mol (p90 0.955, max 2.166), which
under-reports strain. No affordable K fixed it:

| K | 1 | 5 | 10 | 30 | 50 | 100 | 200 | 300 | 500 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean gap (kcal/mol) | 0.776 | 0.429 | 0.291 | 0.196 | 0.163 | 0.071 | 0.019 | 0.012 | 0.000 |

Three ways of minimizing all of them were compared (30 ligands, production settings):

| design | s/ligand (glb-Min search) | unconverged | gap vs ground truth (mean) |
| --- | --- | --- | --- |
| A: FIRE to 0.03, then LBFGS to 0.02 | 19.5 | 1 | +0.052 |
| **B: LBFGS to 0.02 from raw ETKDG (shipped)** | **9.0** | 1 | **+0.030** |
| F: FIRE alone to 0.02 (control) | 19.9 | 33 | +1.431 |

Design B is faster than the old top-10 search (about 25 s per ligand), minimizes every conformer, and
reproduces the ground truth to a mean of +0.010 and a maximum of 0.105 kcal/mol end to end (6 ligands,
`-maxConfs 500`). The full 15-pose ladder takes about 22 s per ligand on an RTX 5090.

**How close batch and serial are.** A single batched evaluation matches the serial one to
0.0001 kcal/mol. Over a whole LBFGS trajectory, float32 forward-pass noise can send a conformer that
sits between two nearly equal basins into a different one (about 0.5 kcal/mol apart), and which
one is GPU-dependent. That noise is symmetric, not a bias, and glb-Min agrees with a serial ground
truth to about 0.1 kcal/mol.

**`-preMin` is off for AIMNet2** (n = 25, `-maxConfs 500`): 0.85× speed (16.2 vs 13.8 s per
molecule, 9.7 s of it pre-min), and no significant effect on glb-Min (−0.279 kcal/mol, 95% CI
[−0.913, +0.176], better on 13 of 25). On the clash-containing ligands it was worse, as noted above.

**`-bad` rate**: 2.0% (6 of 300, 95% CI [0.4%, 3.6%]). Every flagged record had a physical `loc Min`
below the whole minimized conformer pool, meaning ETKDG never sampled the crystal-pose basin. That is
a conformer coverage gap, not a search bug.

**Speed-ups that were tried and rejected:**
- `torch.compile` (`compile_model=True`): 3× *slower*. AIMNet2 trims its neighbour matrix to the
  observed maximum on every call, so tensor shapes keep changing and Dynamo keeps recompiling.
- TF32: 1.11× faster for +0.284 kcal/mol error; AIMNet2 is limited by neighbour gathers, not matrix
  multiplies.
- fp16/bf16: not applicable; the model is float32-native.
- Loosening `_AIMNET2_FMAX`: 4.9× faster for +2.06 kcal/mol error.

**Lesson worth keeping.** Before the neighbour-buffer fix, batched and serial energies disagreed by
about 1 kcal/mol, and several wrong explanations were built on top of that disagreement. When two
code paths that should compute the same number don't, treat it as a bug, not as a tolerance to
widen.
