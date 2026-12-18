# strain_energy

Conformational **strain-energy analysis** of 3D molecule poses. For each input pose
(e.g. a docked or crystallographic ligand), it reports how much energy the pose costs
relative to the molecule's relaxed conformations — a standard check on whether a pose is
physically plausible.

It is a Python/RDKit port of chemalot's `sdfMMConfAnalysis.pl` (originally OpenEye
szybki/omega2). Conformers come from RDKit ETKDGv3; energies and minimization run through
a **pluggable backend**:

| `-forcefield` | Backend | Notes |
|---|---|---|
| `MMFF94s` (default) | RDKit MMFF94s | fast, gas phase |
| `openff-2.2.0` | OpenFF Sage 2.2.0 via OpenMM | NAGL AM1-BCC charges; gas phase |
| `openff-2.2.0-gbsa` | OpenFF Sage 2.2.0 + GBSA-OBC2 via OpenMM | implicit water (mbondi2 radii) |
| `aimnet2` | AIMNet2 ML potential | ~ωB97M-D3 quality; gas phase; GPU strongly preferred |
| `aimnet2-alpb-sp` | AIMNet2 + GFN2-xTB/ALPB single-point | AIMNet2 gas-phase geometries; adds an xTB ALPB(water) solvation correction (via `tblite`); GPU strongly preferred |
| `gfn2-xtb-alpb` | GFN2-xTB + ALPB implicit water | semiempirical QM; CPU; needs `tblite` and the `xtb` binary on PATH; slow (~30–50 min/ligand at default `-maxConfs`) |

For each record it emits a **ladder** of poses — `input`, `H opt`, nine flat-bottom
constrained relaxations (`cstr 0.2A` … `cstr 1.0A`; five with `-harmonic`), `loc Min`,
`glb Min`, and `near local Min (0.5A)` / `near local Min (1A)` (the lowest-energy conformer
within that heavy-atom RMSD of `loc Min`) — each tagged with `deltaE` (strain energy vs.
the global minimum) and `inRMSD` (heavy-atom RMSD to the input, output superimposed).

See [docs/Architecture.md](docs/Architecture.md) for how it works and
[docs/Backends.md](docs/Backends.md) for choosing a backend.

## Installation

Requires conda. The scientific dependencies (RDKit, the OpenFF stack, OpenMM, PyTorch,
`xtb`, `tblite`) come from conda-forge; `ase` and `aimnet` are pip.

```bash
# 1. create the environment (RDKit / OpenFF / OpenMM / AIMNet2 / xTB deps)
conda env create -f environment.yml
conda activate strain_energy

# 2. install this package (editable)
pip install -e .
```

This puts the `strain-energy` command on your PATH and makes `import strain_energy`
available.

### Editable (`-e`) vs. regular install

The `-e` flag decides whether the env runs your **working tree** or a **copy** of it:

| | `pip install -e .` (editable) | `pip install .` (regular) |
|---|---|---|
| What lands in `site-packages/` | a one-line `.pth` file pointing at `src/` (no code copied) | the package's `.py` files, copied in full |
| Source of truth at import time | `src/strain_energy/` in this repo | the copy in `site-packages/` |
| Effect of editing / `git pull` the source | **live** — next Python process runs the new code, no reinstall | **none** — the copy is frozen until you re-run `pip install .` |
| Effect of deleting/moving `src/` | **breaks** the command (`ModuleNotFoundError`) — the pointer dangles | unaffected — the env has its own copy |
| Re-install needed after code edits | no | yes, every time |

**Use editable (`-e`)** while developing — which is the default recommendation above —
so your edits take effect immediately. Note it only tracks changes to existing source
files; changing packaging metadata (new dependency, renamed console-script entry point,
restructured layout) still needs a re-run of `pip install -e .` to regenerate the entry
point and metadata.

**Use a regular `pip install .`** when you want a **frozen snapshot** pinned in the env
that won't move as you keep editing the repo — e.g. to run long jobs off a stable version
while developing on the side. It copies the code at install time (your current working
tree, committed or not), so commit/checkout the revision you want before installing, and
re-run `pip install .` to pick up later changes. A clean pattern is to put the frozen copy
in a **separate env** (`conda create -n strain_energy_prod ...; pip install .`) so your dev
env stays editable. To switch an env back to editable, just `pip install -e .` again.

**Already have the `sdf_tools` env?** It covers the RDKit / OpenFF / OpenMM
dependencies (enough for `MMFF94s`, `openff-2.2.0`, `openff-2.2.0-gbsa`), but not
`aimnet`, `ase`, `tblite` or the `xtb` binary needed by the AIMNet2 and xTB backends.
Install those first (versions as in `environment.yml`), or use the `strain_energy` env:

```bash
conda activate sdf_tools
conda install -c conda-forge xtb=6.7.1 tblite-python=0.6.0   # xTB backends
pip install ase==3.28.0 aimnet==0.2.0                         # AIMNet2 backends
pip install -e .
```

**GPU (AIMNet2):** the default conda-forge PyTorch is a CPU build. On a CUDA node,
install a GPU-enabled PyTorch matching your CUDA version so AIMNet2 runs on the GPU. The
backend also works on CPU (correct, just slow). AIMNet2 model weights download from Google
Cloud Storage on first use.

## Usage

```bash
# default MMFF94s backend
strain-energy -in poses.sdf -out ladder.sdf

# OpenFF Sage 2.2.0, parallel over 4 CPUs, problem records to bad.sdf
strain-energy -in poses.sdf -out ladder.sdf -bad bad.sdf -nCPU 4 -forcefield openff-2.2.0

# AIMNet2 ML potential
strain-energy -in poses.sdf -out ladder.sdf -forcefield aimnet2

# measure strain of a conserved core only (align/RMSD over a reference fragment)
strain-energy -in poses.sdf -out ladder.sdf -ref scaffold.sdf

# output only the single lowest-deltaE pose within 1.0 A of the input
strain-energy -in poses.sdf -out best.sdf -outputBest 1.0
```

### Options

| Option | Description |
|---|---|
| `-in` / `-out` | input / output SDF (required) |
| `-forcefield` | `MMFF94s` (default), `openff-2.2.0`, `openff-2.2.0-gbsa`, `aimnet2`, `aimnet2-alpb-sp`, or `gfn2-xtb-alpb` — selects force field **and** backend |
| `-ref` | 3D reference fragment (SDF); restricts alignment/inRMSD to the matched substructure |
| `-bad` | records with problems are written here. Without `-bad`, records that fail with an error are warned and dropped; records flagged by the sanity checks (`loc Min` below the ETKDG `glb Min`, or a collapsed pose) keep their full ladder and go to `-out` with a warning |
| `-nCPU` | CPU workers |
| `-nGPU` | GPU workers (`aimnet2`, `aimnet2-alpb-sp`); default 0 |
| `-preMin` | pre-relax glb-Min conformers with `MMFF94s`/`openff-2.2.0` (flat-bottom restrained) before scoring; default `MMFF94s` for `gfn2-xtb-alpb` (~1.5× faster there), else `none` |
| `-maxConfs` | ETKDGv3 conformers for the global-minimum search (default 500) |
| `-outputBest` | output only the lowest-`deltaE` pose with `inRMSD` ≤ this value |
| `-harmonic` | harmonic instead of flat-bottom restraints |
| `-optH` | constrained series starts from the H-optimized geometry |
| `-nShards` / `-shard` | split the input across N independent jobs (e.g. a SLURM array): this job processes records `shard, shard+N, …`; merge the per-shard outputs afterward |
| `-debug` | accepted but currently has no effect |

Output SD tags per pose: `type`, `deltaE`, `inRMSD` (title: `{type} dE={deltaE} {inRMSD}`).

## Tests

```bash
conda activate strain_energy   # or sdf_tools
pytest -q
```

Uses the poses in `tests/mols/` (five PDB-ligand structures plus a 5-record file).
Backend-specific test modules skip themselves when an optional dependency is missing
(`aimnet`/`ase`, `tblite`, the `xtb` binary, the OpenFF stack) and the multi-GPU tests need
≥2 CUDA devices, so check the skip count: a green run does not mean every backend was
exercised.

## Data

`data/` contains only structures derived from the RCSB PDB (CC0):

- `pdb_res2.0_ligand.csv`: PDB entries at ≤ 2.0 Å resolution with a small-molecule ligand
  (`scripts/search_pdb_ligand_resolution.py`)
- `pdb_2A/filtered_for_strain_energy*.sdf.gz`: the ligand set prepared for strain analysis
  (`scripts/fetch_pdb_ligands.py`, `scripts/filtered_for_strain_energy.py`,
  `scripts/dedup_ligands_3d.py`) and the `strain-energy` results for each backend
- `pdb_2A/run_strain_energy.sh`: an example run over that set
