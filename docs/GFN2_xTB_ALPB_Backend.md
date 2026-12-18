# The `gfn2-xtb-alpb` backend

`GFN2XTBALPBBackend` (`src/strain_energy/backends.py`) scores and minimizes with **GFN2-xTB**
(semiempirical tight-binding QM) in **ALPB implicit water**. Solvent is on for every calculation:
all ladder rungs and every glb-Min conformer are minimized in water, so `deltaE` is a solvent-phase
strain with no gas/solvent mixing.

```bash
strain-energy -in poses.sdf -out ladder.sdf -forcefield gfn2-xtb-alpb -nCPU 32
```

It needs two things from `environment.yml`: the **`tblite`** Python package (`tblite-python`) and the
**`xtb`** binary on `PATH` (`xtb=6.7.1`). There is no gas-phase GFN2-xTB backend. The solvent is a
constructor argument (`solvent="water"`), but the CLI always uses water.

## How it works: two engines, split by what the call needs

xtb exposes ALPB in two ways, and each is better at one job, so the backend uses both:

| call | used for | engine | optimizer and convergence |
| --- | --- | --- | --- |
| `minimize` with `fixed_atoms` or `restraints` | `input`, `H opt`, the 9 `cstr` rungs (11 calls per record) | in-process `tblite.ase.TBLite(method="GFN2-xTB", solvation=("alpb", "water"))` | `ase.optimize.LBFGS` to `_XTB_FMAX` = 0.02 eV/Å, with ASE `FixAtoms` and the shared `_FlatBottomRestraint` |
| `minimize` with neither | `loc Min` | `xtb mol.xyz --gfn 2 --chrg N --alpb water --opt` subprocess | xtb's native ANCopt at its default ("normal") thresholds |
| `minimize_batch` | every glb-Min conformer (up to `-maxConfs`) | same `xtb --opt` subprocess, one per conformer | same as `loc Min` |
| `single_point` | the reported energy after a constrained `minimize` | in-process tblite | n/a |

- **Constrained path.** This is structurally the same as `AIMNet2Backend.minimize`, with tblite as
  the calculator. `FixAtoms` holds fixed atoms exactly, and the restraint uses the same
  `E = 0.5·k·(d − w)²` as every other backend. The reported energy is a fresh `single_point` at the
  final geometry, so it excludes the restraint term.
- **Free path.** `_run_opt` writes an XYZ file into a fresh `TemporaryDirectory`, runs `xtb`, and
  reads the optimized geometry and energy back from `xtbopt.xyz` (Hartree → kcal/mol). Each call gets
  its own directory, so parallel workers never share xtb's scratch files. `max_iters` is ignored on
  this path; ANCopt uses its own iteration limit.
- **Charge** is `Chem.GetFormalCharge(mol)`, passed as `charge=` to tblite and `--chrg` to xtb.
- **`minimize_batch`** spreads conformers over a `ThreadPoolExecutor` with `num_threads` workers.
  Each `xtb` subprocess runs with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, and the CPU work
  happens outside Python, so threads give real parallelism. Geometries are read from the RDKit `Mol`
  in the calling thread before dispatch, and results are written back serially, because RDKit `Mol`
  objects aren't thread-safe. `num_threads` is `-nCPU` for a single-record run and 1 inside a CPU
  pool worker (see [Architecture.md](Architecture.md#execution-and-parallelism-climain)).
- **`batch_matches_serial = True`.** `minimize_batch` runs exactly the same `_run_opt` as the free
  `minimize`, and xtb is deterministic for a given input geometry.
  `test_minimize_batch_threaded_matches_serial` checks this.
- **`-preMin MMFF94s` is on by default** for this backend (`cli._PREMIN_AUTO_BACKENDS`); see the
  measurements below.

### Energy footing between the two paths

`deltaE` subtracts a constrained-path energy (tblite) from glb-Min (xtb binary). Both engines compute
the same GFN2-xTB/ALPB energy: on the same geometry, tblite reproduces the `xtb` binary to about
4e-8 Eh (measured), so the subtraction is unbiased. The two paths do use different optimizers with
different stopping rules (ASE LBFGS at 0.02 eV/Å versus ANCopt's defaults), so rung and glb-Min
geometries are converged to similar, not identical, tolerances.

### Failure behaviour

Any `xtb` failure (non-zero exit) raises `RuntimeError`, and so does a tblite exception. In
`minimize_batch`, the first failing conformer re-raises out of the thread pool. Either way the whole
record goes to `-bad` (or is dropped without `-bad`). This differs from `aimnet2-alpb-sp`, which
excludes a single failed conformer and carries on.

## Tests

`tests/test_gfn2xtb_backend.py` skips itself unless `tblite` imports and `xtb` is on `PATH`.

- `test_fixed_atoms_are_exact`: heavy atoms move less than 1e-8 Å during a fixed-atom `minimize`.
- `test_restraint_stays_within_flat_bottom_width`: restrained atoms stay close to the flat-bottom
  width.
- `test_ladder_shape_and_sanity`: full ladder through `analyze_record`.
- `test_minimize_batch_threaded_matches_serial`: the threaded batch gives the same energies as the
  serial loop.

## Design rationale and measurements

These results come from development benchmarks whose scripts aren't in the repository. They explain
why the backend looks the way it does.

**Why every conformer is minimized in solvent, not just scored.** Scoring ALPB as a single point on
geometries optimized with another method was unreliable. On 25 ligands with geometries from
`openff-2.2.0`, a full xTB/ALPB energy evaluated at those geometries agreed with full reoptimization
on which pose was more stable only 60% of the time, with swings over 150 kcal/mol. (Note that
`aimnet2-alpb-sp` is a different setup: it adds only the ALPB *minus* gas xTB difference to
AIMNet2's own energy.)

**Why not xtb-python.** Its ASE calculator only supports GBSA, not ALPB. This was confirmed in the
ASE wrapper, the `Solvent` enum and the C header. tblite's Python API does expose ALPB, which is why
the in-process path uses tblite.

**Why not xtb's own constraints.** xtb's `$fix` block is not exactly rigid: a fixed atom drifted
about 0.011 Å in a test. The `input` and `H opt` rungs need heavy atoms to stay exactly at the input
geometry. xtb's `$constrain` block supports distance, angle and dihedral constraints, but not a
flat-bottom restraint toward each atom's own starting position.

**Why the free path stays on the `xtb` binary.** tblite is only an SCF engine, so with it the
geometry must be optimized by a Cartesian ASE optimizer. xtb's ANCopt works in approximate normal
coordinates and needs far fewer steps. On a 67-atom ligand (`7gzv_A1AK3`, free optimization in ALPB
water):

| optimizer | steps | wall time | final energy |
| --- | --- | --- | --- |
| ANCopt (`xtb --opt`) | ~28 | ~1.71 s | −102.977389 Eh |
| tblite + ASE LBFGS | 116 | 5.49 s | −102.977195 Eh |

The free glb-Min search is the dominant cost, so routing it through ASE would make the backend about
3× slower there.

**The current hybrid versus the earlier all-`xtb`-binary version.** The constrained path used to be
a custom scipy L-BFGS-B loop calling `xtb --grad` hundreds of times per record. Replacing it with
in-process tblite changed `deltaE` by a median of 0.010 and a mean of 0.044 kcal/mol over 182 poses,
and made the backend about 1.7× faster overall.

**`-preMin MMFF94s`** (n = 25 stratified ligands, `-maxConfs 500`):

| | per molecule |
| --- | --- |
| no pre-min | 2,988 s |
| with pre-min | 1,990 s (23.6 s of it the pre-min) |

That is 1.50× faster, with no measurable effect on the reported glb-Min: +0.054 kcal/mol, 95% CI
[−0.006, +0.130]. Pre-min's fixed MMFF cost is small next to an ANCopt search over ~500 conformers.
For AIMNet2 the same pre-min was measured slower and is off by default
([AIMNet2_Backend.md](AIMNet2_Backend.md)).

**Solvation changes `deltaE`.** After full reoptimization in ALPB water, glb-Min-derived poses came
out on average 2.50 kcal/mol more stable relative to input-derived poses than in the gas phase (21 of
25 ligands). That agrees with the independent GBSA-OBC2 result for OpenFF (−2.57 kcal/mol, 22 of 25;
[Classical_Backends.md](Classical_Backends.md)).

**Production `-bad` rate.** 59 of 7,625 ligands (0.77%), in line with `openff-2.2.0` (0.66%) and
`MMFF94s` (1.0%).

## Limitations

- No gas-phase option, and the CLI can't change the solvent.
- `max_iters` has no effect on `loc Min` or glb-Min, which use ANCopt's own limit.
- A single xTB failure anywhere sends the whole record to `-bad`.
- Slow: roughly half an hour per ligand at the default settings.
