# The classical backends: `MMFF94s`, `openff-2.2.0`, `openff-2.2.0-gbsa`

Reference for the three force-field backends in `src/strain_energy/backends.py`. For the shared
contract and pipeline see [Architecture.md](Architecture.md); for the other backends see
[Backends.md](Backends.md).

## `MMFF94s`: `MMFFBackend`

- `prepare`: `MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")`. Raises if MMFF has no
  parameters for the molecule, which sends the record to `-bad`.
- `single_point`: `ff.CalcEnergy()` on a fresh `MMFFGetMoleculeForceField`.
- `minimize`: fresh force field per call. `fixed_atoms` → `ff.AddFixedPoint` (exact: the atom's
  degrees of freedom are removed, not held by a stiff spring). `restraints` →
  `ff.MMFFAddPositionConstraint(idx, width, k)`, which implements exactly
  `E = 0.5·k·(d − w)²` for `d > w` (verified empirically, including the ½). Returns a fresh
  `single_point`, so the restraint term is excluded.
- `minimize_batch`: one `MMFFOptimizeMoleculeConfs(numThreads=num_threads)` call. It runs in RDKit's
  C++ OpenMP threads with the GIL released, so `-nCPU` gives real parallelism in a single-record run.
  - Results come back indexed by conformer **position**, so they are mapped to conformer **IDs**
    explicitly. Indexing by ID only worked by luck for contiguous IDs; with IDs `[0, 1, 3, 4]` it
    silently returned the wrong energy for ID 3 and then raised `IndexError`. Guarded by
    `test_mmff_minimize_batch_indexes_by_conformer_id_not_position`.
  - Conformers that didn't converge in `max_iters` are counted and reported to stderr, because their
    energies are upper bounds. A too-high glb-Min under-reports strain. None fail at the default 2000
    iterations (0 of 30 measured).

## `openff-2.2.0`: `OpenFFBackend`

OpenFF is parametrize-then-minimize with OpenMM, not a live force-field object:

- **Force field**: `openff_unconstrained-2.2.0.offxml` (the CLI name stays `openff-2.2.0`). The
  default Sage file constrains X–H bond lengths. That is wrong for minimization energetics, and
  OpenMM refuses a constraint on a massless particle, which breaks the fixed-atom method below.
- **Charges**: NAGL `openff-gnn-am1bcc-1.0.0.pt`, a graph-network approximation of AM1-BCC, assigned
  before `create_interchange`. Stock OpenFF AM1-BCC needs OpenEye or AmberTools, neither of which is
  in the environment. This is a deliberate difference from a default OpenFF setup.
- **`prepare`**: charges, then `ForceField(...).create_interchange(...).to_openmm()`. Only the OpenMM
  `System` is cached. `_cap_torch_threads()` runs first, because NAGL's torch would otherwise start
  an inter-op thread pool sized to every CPU (see Architecture.md, "Native thread pools").
- **`single_point` / `minimize`** (ladder rungs): `_context` clones the cached System, adds any
  constraints to the clone, and builds a fresh `Context`. The minimizer is
  `LocalEnergyMinimizer.minimize`, and energies are converted to kcal/mol.
  - `fixed_atoms`: particle mass set to 0 in the clone. OpenMM's minimizer leaves massless
    particles in place. There's no `AddFixedPoint` equivalent.
  - `restraints`: a `CustomExternalForce`, `0.5*k*(step(r-w)*(r-w))^2` with
    `r = sqrt(dx²+dy²+dz²+1e-8)`, with k and w converted to kJ/mol/nm² and nm. Same formula as MMFF.
    The `1e-8` matters: every atom starts exactly at its reference (r = 0), where the bare `1/r` in
    the force gives NaN.
- **`minimize_batch`** (glb-Min): **one** `Context` on the cached System, reused for every conformer
  (`setPositions` → minimize → read energy and positions). glb-Min is unconstrained, so no clone or
  extra force is needed. Conformers are minimized one after another; `num_threads` is ignored. In a
  single-record run, OpenFF uses only one core for glb-Min.
- **Platform**: `Reference` (the default). It looks wrong, but for ligands it was **6× faster** than
  OpenMM's CPU platform (0.45 ms vs 2.71 ms per 200-iteration minimize, 37 atoms); the CPU platform's
  thread overhead doesn't pay off at this size. `platform="CUDA"` works (energies within 0.1–0.15
  kcal/mol of Reference), but it isn't faster: each ladder call builds a new Context and pays CUDA
  kernel compilation (~1 s per call vs ~11 ms on CPU).

### Performance notes (measured)

- **Reusing one Context in `minimize_batch` is essential.** Rebuilding per conformer meant ~500
  System clones and ~1000 Context creations per molecule. On a 512-core node, per-worker throughput
  collapsed about 1000× going from `-nCPU 1` to 100, with workers stuck in the kernel (VM-lock / TLB
  shootdown contention). Reusing one Context restored scaling: ~1370× total throughput at `-nCPU 100`,
  and about 2× faster even single-threaded, with bit-identical energies.
- **Don't extend that to the ladder.** The ladder performs about 24 System clones per molecule.
  Caching a Context for `single_point` and free `minimize` made `single_point` 32× cheaper but the
  whole run only ~1% faster (NAGL and the minimizations dominate), and it gave no scaling benefit, so
  it was reverted. Real CLI, 20 molecules per worker:

  | `-nCPU` | clone per call (current), mol/s/worker | cached Context, mol/s/worker |
  | --- | --- | --- |
  | 16 | 0.2276 | 0.2488 |
  | 64 | 0.1471 | 0.1448 |
  | 128 | 0.0714 | 0.0715 |

  Per-worker throughput still drops about 3.2× from 16 to 128 workers, identically in both columns,
  so System clones aren't the cause. That slowdown is unexplained.
- `MMFFBackend.minimize` builds a second force field for its closing `single_point`. That costs about
  1% (measured 1.01×) and isn't worth optimizing, even in `-preMin`, where the returned energy is
  discarded.
- OpenFF was the backend most affected by the old float32 record-serialization bug (`deltaE` shifted
  up to 1.156 kcal/mol depending on `-nCPU`). `test_cli.py::test_openff_through_the_cli_pool_ncpu1_matches_ncpu2`
  runs OpenFF through the CLI pool to guard it.

## `openff-2.2.0-gbsa`: `OpenFFGBSABackend`

`OpenFFBackend` plus **GBSA-OBC2 implicit water**. It overrides only `prepare`: after
`OpenFFBackend.prepare` builds the vacuum System, it adds an OpenMM `GBSAOBCForce`:

- solvent dielectric 78.3, solute dielectric 1.0 (constructor arguments);
- per-atom mbondi2 radii and OBC scale factors from `_MBONDI2`, with hydrogen bonded to nitrogen
  using the `HN` row;
- per-atom charges read back from the System's `NonbondedForce`, so GB and Coulomb use the same NAGL
  charges;
- if the `NonbondedForce` ever uses a cutoff method, the reaction-field dielectric is set to 1.0,
  as OpenMM's GBSA documentation requires. Sage ligands currently use `NoCutoff`, and
  `test_nonbonded_method_is_nocutoff` pins that.

Everything else (`single_point`, `minimize`, `minimize_batch`, fixed atoms, restraints) works on
`prepared.payload.system`, so the solvent term is active in **all ladder rungs and every glb-Min
conformer**. Both terms of `deltaE` are solvated.

**Gas versus solvent.** The two OpenFF backends differ by exactly one force. Measured on `8rsa_ADT`:
`openff-2.2.0` has `NonbondedForce`, `PeriodicTorsionForce`, `HarmonicAngleForce`,
`HarmonicBondForce` and `CMMotionRemover`; `openff-2.2.0-gbsa` has the same list plus
`GBSAOBCForce`. `OpenFFBackend` never adds solvation, so it's gas phase.

**Element coverage.** `_MBONDI2` covers H, C, N, O, F, S, P, Cl, Br and I, which is every element in
the 7,625-ligand PDB dataset this was built for. Any other element (B, Se, Si, …) raises, and the
record goes to `-bad`, where plain `openff-2.2.0` would have handled it.

**If you ever cache anything in `prepare`**: the GBSA force is added *after* `super().prepare()`
returns. Anything built during `super().prepare()` would bind to the vacuum System and silently
report gas-phase energies.

**`-preMin` caveat.** `cli._resolve_premin` treats a pre-min force field as a no-op only when its
name equals the scoring backend's. `-preMin openff-2.2.0` with `-forcefield openff-2.2.0-gbsa` is
therefore *not* dropped: conformers are pre-relaxed in gas-phase OpenFF before the GBSA search. That's
harmless (glb-Min still minimizes freely in solvent), but it's extra work. Pre-min is off by default
for this backend.

## Measurements

**Batch and serial agree exactly.** All three backends reach 0.0000 kcal/mol between
`minimize_batch` and `minimize` from the same start, and the batch energy equals a `single_point` at
the geometry it produced. Guarded by `test_minimize_batch_is_on_the_same_footing_as_minimize`.

**Solvation reshuffles the ladder.** On one fixed geometry of `8rsa_ADT`, gas −114.298 → GBSA
−140.666 kcal/mol (ΔG_solv −26.4). That offset depends on geometry, so it doesn't cancel in `deltaE`:

| pose (same ligand, seed, `-maxConfs 20`) | `openff-2.2.0` `deltaE` | `openff-2.2.0-gbsa` `deltaE` | shift |
| --- | --- | --- | --- |
| `input` | 30.256 | 29.334 | −0.92 |
| `loc Min` | 4.448 | 1.720 | −2.73 |

Across 25 ligands (11–44 heavy atoms), after full reoptimization in GBSA, glb-Min-derived poses came
out on average 2.57 kcal/mol more stable relative to input-derived poses than in the gas phase (22 of
25). That agrees with the independent GFN2-xTB/ALPB result (−2.50, 21 of 25;
[GFN2_xTB_ALPB_Backend.md](GFN2_xTB_ALPB_Backend.md)).

**Cost.** Adding GBSA costs about 0.02–0.10 s per pose to reoptimize, small next to OpenFF's ~1 s
per molecule for NAGL charges. Even GBSA single points on gas-phase OpenFF geometries agreed with full
reoptimization on which pose was more stable 88% of the time (n = 25). The backend still minimizes
everything in solvent, as required.

**Production `-bad` rates** (7,625 ligands): `openff-2.2.0` 50 (0.66%), `MMFF94s` 79 (1.0%).

## Reference

| item | value | where | test |
| --- | --- | --- | --- |
| `batch_matches_serial` | `True` (all three) | `EnergyBackend` default | `test_minimize_batch_is_on_the_same_footing_as_minimize` |
| MMFF variant | `MMFF94s` | `MMFFBackend.__init__` | n/a |
| OpenFF force field | `openff_unconstrained-2.2.0.offxml` | `OpenFFBackend.__init__` | n/a |
| OpenFF charges | NAGL `openff-gnn-am1bcc-1.0.0.pt` | `OpenFFBackend.__init__` | n/a |
| OpenMM platform | `Reference` | `OpenFFBackend.__init__` | n/a |
| GBSA radii | mbondi2 (`_MBONDI2`) | `backends.py` | `test_mbondi2_params_*` |
| GBSA dielectrics | solvent 78.3, solute 1.0 | `OpenFFGBSABackend.__init__` | `test_gbsa_lowers_energy_vs_vacuum` |
