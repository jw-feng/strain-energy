# Backends

`-forcefield` chooses the force field **and** the backend class. All six implement the
`EnergyBackend` contract described in [Architecture.md](Architecture.md#the-backend-contract-backendsenergybackend):
kcal/mol energies, in-place coordinates, the same flat-bottom restraint formula, and
`batch_matches_serial = True`.

| `-forcefield` | class | energy model | solvent | hardware | extra dependencies | details |
| --- | --- | --- | --- | --- | --- | --- |
| `MMFF94s` (default) | `MMFFBackend` | RDKit MMFF94s | gas | CPU | none | [Classical_Backends.md](Classical_Backends.md) |
| `openff-2.2.0` | `OpenFFBackend` | OpenFF Sage 2.2.0 (unconstrained), NAGL AM1-BCC charges, OpenMM | gas | CPU | OpenFF toolkit, NAGL, OpenMM | [Classical_Backends.md](Classical_Backends.md) |
| `openff-2.2.0-gbsa` | `OpenFFGBSABackend` | as `openff-2.2.0` + GBSA-OBC2 | implicit water, in every minimization | CPU | as above | [Classical_Backends.md](Classical_Backends.md) |
| `aimnet2` | `AIMNet2Backend` | AIMNet2 `aimnet2-wb97m-d3_0` (ML potential, ~ωB97M-D3) | gas | GPU preferred | `aimnet`, `ase`, torch | [AIMNet2_Backend.md](AIMNet2_Backend.md) |
| `aimnet2-alpb-sp` | `AIMNet2ALPBSinglePointBackend` | AIMNet2 geometry; energy + GFN2-xTB ALPB solvation correction | implicit water, energies only (single-point) | GPU preferred | as above + `tblite` | [AIMNet2_Backend.md](AIMNet2_Backend.md#aimnet2-alpb-sp) |
| `gfn2-xtb-alpb` | `GFN2XTBALPBBackend` | GFN2-xTB (semiempirical QM) | ALPB implicit water, in every minimization | CPU | `tblite` and the `xtb` binary on PATH | [GFN2_xTB_ALPB_Backend.md](GFN2_xTB_ALPB_Backend.md) |

## Choosing one

- **`MMFF94s`** is the fast default and the closest match to the original szybki MMFF94S workflow.
- **`openff-2.2.0`** is a more modern classical force field. It is slower than MMFF because of
  per-molecule parametrization and NAGL charge assignment.
- **`openff-2.2.0-gbsa`** adds implicit water at almost no extra cost over `openff-2.2.0`. Solvation
  changes `deltaE`; it doesn't cancel out (see the classical doc).
- **`aimnet2`** is close to DFT quality and needs a GPU for production use: about 22 s per ligand for
  the full ladder at `-maxConfs 500` on an RTX 5090 (measured).
- **`aimnet2-alpb-sp`** keeps AIMNet2's gas-phase geometries and adds a solvation energy to every
  pose and conformer. The solvent changes the energies and which conformer is glb-Min, but never the
  structures.
- **`gfn2-xtb-alpb`** relaxes every pose and all conformers in implicit water with semiempirical QM.
  It is the slowest: about 1,990 s per ligand at `-maxConfs 500` with the default `-preMin MMFF94s`
  (measured, n = 25).

## Solvent support at a glance

| | geometry relaxed in solvent | energies include solvent |
| --- | --- | --- |
| `MMFF94s`, `openff-2.2.0`, `aimnet2` | no | no |
| `openff-2.2.0-gbsa` | yes (GBSA-OBC2) | yes |
| `aimnet2-alpb-sp` | no | yes (ALPB single-point) |
| `gfn2-xtb-alpb` | yes (ALPB) | yes |

There is no gas-phase GFN2-xTB backend, and no AIMNet2 backend that relaxes geometries in solvent.

## Adding a backend

Subclass `EnergyBackend`, add the name to `cli._FORCEFIELDS` and a branch to `cli.build_backend`. If
it needs a GPU, add it to `cli._GPU_BACKENDS`. Things to get right:

- Return kcal/mol and write minimized coordinates back into the conformer.
- Hold `fixed_atoms` exactly fixed, and implement restraints with the shared formula.
- Return the unconstrained energy from `minimize`.
- Make `minimize_batch` converge to the same footing as `minimize`; this is what keeps
  `batch_matches_serial = True` honest. A test like
  `tests/test_mmff_openff_backends.py::test_minimize_batch_is_on_the_same_footing_as_minimize`
  is the way to check it.
- Don't touch the shared RDKit `Mol` from worker threads; read coordinates into arrays first, as
  `GFN2XTBALPBBackend.minimize_batch` does.
