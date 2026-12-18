"""Pluggable energy backends.

All backends return energies in **kcal/mol** so deltaE is consistent across
them. Contract:

* ``prepare(mol)``  -> opaque Prepared handle (per-molecule state, built once)
* ``single_point(prepared, conf_id)`` -> energy; coordinates untouched
* ``minimize(prepared, conf_id, ...)`` -> energy; relaxes the conformer IN PLACE

``minimize`` returns the *unconstrained* potential energy of the final geometry
(restraint/fixed terms are excluded), which is the strain energy we report.

Restraints are ``[(atom_idx, width, force_k), ...]`` applying the flat-bottom /
harmonic penalty ``E = 0.5 * k * (d - w)^2`` for ``d > w`` (k in kcal/mol/Å²,
w in Å, d = distance from the reference/input position).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from rdkit import Chem
from rdkit.Chem import AllChem

# eV -> kcal/mol
_EV_TO_KCAL = 23.060547830619026
# AIMNet2 minimization tolerance (eV/Å): the max-force threshold every *reported* energy is
# converged to. Used by BOTH paths -- serial ASE-LBFGS in `AIMNet2Backend.minimize` (the 13
# ladder rungs) and the batched `_batched_lbfgs` in `AIMNet2Backend.minimize_batch` (glb-Min,
# over ALL ~500 conformers). Both run the SAME optimizer to the SAME tolerance, so
# `deltaE = E(pose) - E(glb_min)` subtracts two energies on identical footing -- which is why
# `batch_matches_serial = True` (design B, docs/AIMNet2_Backend.md).
_AIMNET2_FMAX = 0.02

# ASE LBFGS parameters, replicated by `_batched_lbfgs` so the batched glb-Min search reproduces
# the serial `minimize` (ASE's default LBFGS). Read from ase/optimize/lbfgs.py (ase 3.28.0):
# initial inverse Hessian is FIXED at H0 = 1/alpha (NOT the usual gamma = (s.y)/(y.y) scaling),
# history length `memory`, no line search, and `maxstep` caps the PER-ATOM max displacement.
# `memory` MUST match ASE's default (100) or the batched path diverges from the serial one and
# `batch_matches_serial = True` stops holding.
_LBFGS_MEMORY = 100
_LBFGS_ALPHA = 70.0        # H0 = 1/alpha
_LBFGS_DAMPING = 1.0
_LBFGS_MAXSTEP = 0.2       # Å, per-atom max displacement
# kJ/mol -> kcal/mol
_KJ_TO_KCAL = 1.0 / 4.184

_TORCH_THREADS_CAPPED = False


def _cap_torch_threads() -> None:
    """Pin PyTorch's CPU thread pools to 1 (once per process).

    ``OMP_NUM_THREADS`` (set by cli._limit_native_threads) caps torch's *intra-op*
    pool, but torch's *inter-op* pool defaults to the CPU count and is NOT
    controlled by any env var -- only ``set_num_interop_threads``. On a many-core
    host (e.g. 512 cores) each worker would otherwise spin up hundreds of interop
    threads; N workers x that exhausts the host's thread capacity and the native
    runtime aborts (``terminate called without an active exception`` / EAGAIN)
    before a single molecule finishes. Must run before torch starts any parallel
    region, hence at the top of the first torch-using call.
    """
    global _TORCH_THREADS_CAPPED
    if _TORCH_THREADS_CAPPED:
        return
    _TORCH_THREADS_CAPPED = True
    try:
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # interop pool already started; can't change it now
    except Exception:
        pass  # torch not importable (e.g. MMFF-only env): nothing to cap


@dataclass
class Prepared:
    """Per-molecule prepared state. ``payload`` is backend-specific."""
    mol: Chem.Mol
    payload: Any = None


class EnergyBackend(ABC):
    name: str = "abstract"

    # Does `minimize_batch` converge to the same energies as `minimize`? True when
    # both use the same optimizer/force field (the default `minimize_batch` just
    # loops `minimize`; every shipped backend overrides it with the batched form of
    # its own `minimize`). glb-Min comes from `minimize_batch` and the ladder rungs
    # from `minimize`, so deltaE is only unbiased if this holds. All six backends set
    # True; analysis.analyze_record raises NotImplementedError for False (the old
    # search-then-refine-top-K path was removed).
    batch_matches_serial: bool = True

    @abstractmethod
    def prepare(self, mol: Chem.Mol) -> Prepared: ...

    @abstractmethod
    def single_point(self, prepared: Prepared, conf_id: int = -1) -> float: ...

    @abstractmethod
    def minimize(self, prepared: Prepared, conf_id: int = -1, *,
                 fixed_atoms: Sequence[int] | None = None,
                 restraints: Sequence[tuple[int, float, float]] | None = None,
                 max_iters: int = 2000) -> float: ...

    def minimize_batch(self, prepared: Prepared, conf_ids: Sequence[int], *,
                       max_iters: int = 2000, num_threads: int = 1) -> list[float]:
        """Free-minimize each conformer; return energies. Overridable for speed."""
        return [self.minimize(prepared, c, max_iters=max_iters) for c in conf_ids]


# --------------------------------------------------------------------------- #
# Backend 1 — RDKit MMFF94s
# --------------------------------------------------------------------------- #
class MMFFBackend(EnergyBackend):
    name = "mmff"

    def __init__(self, variant: str = "MMFF94s"):
        self.variant = variant

    def prepare(self, mol: Chem.Mol) -> Prepared:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=self.variant)
        if props is None:
            raise ValueError("MMFF parameters unavailable for this molecule")
        return Prepared(mol=mol, payload=props)

    def single_point(self, prepared: Prepared, conf_id: int = -1) -> float:
        ff = AllChem.MMFFGetMoleculeForceField(prepared.mol, prepared.payload,
                                               confId=conf_id)
        return ff.CalcEnergy()

    def minimize(self, prepared: Prepared, conf_id: int = -1, *,
                 fixed_atoms=None, restraints=None, max_iters: int = 2000) -> float:
        ff = AllChem.MMFFGetMoleculeForceField(prepared.mol, prepared.payload,
                                               confId=conf_id)
        for idx in fixed_atoms or []:
            ff.AddFixedPoint(int(idx))
        for idx, width, k in restraints or []:
            ff.MMFFAddPositionConstraint(int(idx), float(width), float(k))
        ff.Initialize()
        ff.Minimize(maxIts=max_iters)
        # report pure (unconstrained) energy of the resulting geometry
        return self.single_point(prepared, conf_id)

    def minimize_batch(self, prepared: Prepared, conf_ids, *,
                       max_iters: int = 2000, num_threads: int = 1) -> list[float]:
        import sys
        res = AllChem.MMFFOptimizeMoleculeConfs(prepared.mol, numThreads=num_threads,
                                                maxIters=max_iters,
                                                mmffVariant=self.variant)
        # `res` is indexed by conformer POSITION, but `conf_ids` are conformer IDs. Those
        # coincide only for a freshly embedded mol (ids 0..N-1) -- which is all
        # analyze_record ever passes, so indexing res[conf_id] happened to work. It breaks
        # the moment a conformer is removed or reordered: with ids [0,1,3,4] it returns
        # position 3's energy for id 3 (SILENTLY WRONG, verified) and then IndexErrors on
        # id 4. Map ids -> positions explicitly.
        pos = {c.GetId(): i for i, c in enumerate(prepared.mol.GetConformers())}
        rows = [res[pos[c]] for c in conf_ids]
        # res[i] is (not_converged, energy). Reporting an unconverged conformer's energy
        # silently overstates its minimum -- and since deltaE = E(pose) - E(glb_min), a
        # too-high glb-Min UNDER-reports strain. Don't fail (glb-Min takes the min over
        # many conformers, so a few stragglers are usually harmless), but don't hide it.
        n_bad = sum(1 for r in rows if r[0] != 0)
        if n_bad:
            print(f"[mmff] {n_bad}/{len(rows)} conformers did not converge in {max_iters} "
                  f"iterations; their energies are upper bounds", file=sys.stderr)
        return [r[1] for r in rows]


# --------------------------------------------------------------------------- #
# Backend 2 — OpenFF Sage 2.2.0 (via OpenMM); charges via NAGL
# --------------------------------------------------------------------------- #
@dataclass
class _OpenFFPayload:
    system: Any            # openmm.System (unconstrained)
    n_particles: int


class OpenFFBackend(EnergyBackend):
    name = "openff"

    # unconstrained variant: correct for minimization/single-point (no rigid X-H
    # bonds), and required so H-opt can zero heavy-atom masses without OpenMM's
    # "constraint cannot involve a massless particle" error.
    def __init__(self, forcefield: str = "openff_unconstrained-2.2.0.offxml",
                 nagl_model: str = "openff-gnn-am1bcc-1.0.0.pt",
                 platform: str = "Reference"):
        self.forcefield = forcefield
        self.nagl_model = nagl_model
        self.platform = platform

    def prepare(self, mol: Chem.Mol) -> Prepared:
        from openff.toolkit import Molecule, ForceField
        from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper

        _cap_torch_threads()  # before NAGL touches torch, else interop pool blows up
        offmol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
        offmol.assign_partial_charges(partial_charge_method=self.nagl_model,
                                      toolkit_registry=NAGLToolkitWrapper())
        ff = ForceField(self.forcefield)
        inter = ff.create_interchange(offmol.to_topology(),
                                      charge_from_molecules=[offmol])
        system = inter.to_openmm()
        return Prepared(mol=mol, payload=_OpenFFPayload(system=system,
                                                        n_particles=mol.GetNumAtoms()))

    # -- OpenMM helpers ----------------------------------------------------- #
    def _positions_nm(self, mol: Chem.Mol, conf_id: int):
        from openmm import unit
        conf = mol.GetConformer(conf_id)
        pts = conf.GetPositions()  # Angstrom
        return (pts * 0.1) * unit.nanometer

    def _context(self, system, positions_nm, fixed_atoms=None, restraints=None):
        import openmm
        from openmm import unit
        # clone so per-rung modifications don't touch the cached system
        sys2 = openmm.XmlSerializer.clone(system) if hasattr(openmm.XmlSerializer, "clone") \
            else openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
        if fixed_atoms:
            for idx in fixed_atoms:
                sys2.setParticleMass(int(idx), 0.0)
        if restraints:
            # epsilon in the sqrt regularizes the 1/r force singularity at r=0
            # (every atom starts exactly at its reference position).
            force = openmm.CustomExternalForce(
                "0.5*k*(step(r-w)*(r-w))^2;"
                "r=sqrt((x-x0)^2+(y-y0)^2+(z-z0)^2+1e-8)")
            for pname in ("k", "w", "x0", "y0", "z0"):
                force.addPerParticleParameter(pname)
            pos = positions_nm.value_in_unit(unit.nanometer)
            for idx, width, kk in restraints:
                idx = int(idx)
                k_kj_nm2 = float(kk) * 4.184 * 100.0   # kcal/Å² -> kJ/nm²
                w_nm = float(width) * 0.1
                x0, y0, z0 = pos[idx]
                force.addParticle(idx, [k_kj_nm2, w_nm, x0, y0, z0])
            sys2.addForce(force)
        integ = openmm.VerletIntegrator(1.0 * unit.femtosecond)
        platform = openmm.Platform.getPlatformByName(self.platform)
        ctx = openmm.Context(sys2, integ, platform)
        ctx.setPositions(positions_nm)
        return ctx

    def _energy_kcal(self, ctx) -> float:
        from openmm import unit
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        return e.value_in_unit(unit.kilocalorie_per_mole)

    def single_point(self, prepared: Prepared, conf_id: int = -1) -> float:
        pos = self._positions_nm(prepared.mol, conf_id)
        ctx = self._context(prepared.payload.system, pos)
        return self._energy_kcal(ctx)

    def minimize(self, prepared: Prepared, conf_id: int = -1, *,
                 fixed_atoms=None, restraints=None, max_iters: int = 2000) -> float:
        import openmm
        from openmm import unit
        pos = self._positions_nm(prepared.mol, conf_id)
        ctx = self._context(prepared.payload.system, pos,
                            fixed_atoms=fixed_atoms, restraints=restraints)
        openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=max_iters)
        state = ctx.getState(getPositions=True)
        # write relaxed coordinates back into the RDKit conformer (in Angstrom)
        newpos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        conf = prepared.mol.GetConformer(conf_id)
        for i in range(prepared.mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(newpos[i][0]), float(newpos[i][1]),
                                     float(newpos[i][2])))
        # report pure (unconstrained) energy of the final geometry
        return self.single_point(prepared, conf_id)

    def minimize_batch(self, prepared: Prepared, conf_ids, *,
                       max_iters: int = 2000, num_threads: int = 1) -> list[float]:
        """Free-minimize every conformer reusing ONE OpenMM ``Context``.

        The ABC default loops ``self.minimize``, which rebuilds a ``Context``
        *and clones the System* (XML serialize/deserialize) per conformer -- for
        a 500-conformer glb-Min that is ~500 System clones + ~1000 Context
        creations per molecule. Profiling on a 512-core CPU node showed this allocation churn
        causes severe kernel VM-lock / TLB-shootdown contention at scale:
        per-worker throughput collapsed ~1000x from nCPU 1 to nCPU 100 (workers
        pinned on-CPU in the kernel, clock un-throttled). glb-Min is
        unconstrained, so a single ``Context`` built directly on the cached
        System (no clone, no added forces) serves every conformer -- setPositions
        -> minimize -> read, no per-conformer rebuild. Energy is read straight
        from that context (unconstrained == the reported strain energy), so no
        separate ``single_point`` context either.
        """
        import openmm
        from openmm import unit
        mol = prepared.mol
        n_atoms = mol.GetNumAtoms()
        integ = openmm.VerletIntegrator(1.0 * unit.femtosecond)
        platform = openmm.Platform.getPlatformByName(self.platform)
        ctx = openmm.Context(prepared.payload.system, integ, platform)
        energies = []
        for cid in conf_ids:
            ctx.setPositions(self._positions_nm(mol, cid))
            openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=max_iters)
            state = ctx.getState(getPositions=True, getEnergy=True)
            newpos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            conf = mol.GetConformer(cid)
            for i in range(n_atoms):
                conf.SetAtomPosition(i, (float(newpos[i][0]), float(newpos[i][1]),
                                         float(newpos[i][2])))
            energies.append(
                state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
        return energies


# --------------------------------------------------------------------------- #
# Backend 2b — OpenFF Sage 2.2.0 + GBSA-OBC2 implicit water solvation
# --------------------------------------------------------------------------- #
# mbondi2 GB radii (Angstrom) / OBC scaling factors, keyed by element symbol.
# H bonded to N gets the "HN" row (larger radius) instead of the plain H row.
_MBONDI2 = {
    "H": (1.20, 0.85), "HN": (1.30, 0.85), "C": (1.70, 0.72), "N": (1.55, 0.79),
    "O": (1.50, 0.85), "F": (1.50, 0.88), "S": (1.80, 0.96), "P": (1.85, 0.86),
    "Cl": (1.70, 0.80), "Br": (1.50, 0.80), "I": (1.50, 0.80),
}


def _mbondi2_params(mol: Chem.Mol):
    """Per-atom (radius_nm, OBC_scale), in ``mol``'s atom order."""
    out = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym == "H" and any(n.GetSymbol() == "N" for n in atom.GetNeighbors()):
            sym = "HN"
        if sym not in _MBONDI2:
            raise ValueError(f"no mbondi2 GB radius for element {sym!r}")
        r, s = _MBONDI2[sym]
        out.append((r / 10.0, s))  # Angstrom -> nm
    return out


class OpenFFGBSABackend(OpenFFBackend):
    """OpenFFBackend + GBSA-OBC2 implicit water, layered onto the same vacuum
    System (mbondi2 radii + the NAGL/AM1BCC charges OpenFFBackend already
    computes). Only ``prepare()`` is overridden -- every other method already
    operates generically on ``prepared.payload.system``, so ladder rungs *and*
    the ``minimize_batch`` glb-Min search over all ETKDG conformers pick up the
    added solvent term automatically. See docs/Classical_Backends.md.
    """
    name = "openff-2.2.0-gbsa"

    def __init__(self, *args, solvent_dielectric: float = 78.3,
                 solute_dielectric: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.solvent_dielectric = solvent_dielectric
        self.solute_dielectric = solute_dielectric

    def prepare(self, mol: Chem.Mol) -> Prepared:
        import openmm
        from openmm import unit
        prepared = super().prepare(mol)
        system = prepared.payload.system
        nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
        if nb.getNonbondedMethod() != openmm.NonbondedForce.NoCutoff:
            # GBSAOBCForce docs: a cutoff nonbonded method gives wrong GBSA
            # results unless the reaction-field approximation is turned off.
            nb.setReactionFieldDielectric(1.0)
        gbsa = openmm.GBSAOBCForce()
        gbsa.setSolventDielectric(self.solvent_dielectric)
        gbsa.setSoluteDielectric(self.solute_dielectric)
        for i, (radius_nm, screen) in enumerate(_mbondi2_params(mol)):
            charge, _, _ = nb.getParticleParameters(i)
            gbsa.addParticle(charge.value_in_unit(unit.elementary_charge), radius_nm, screen)
        system.addForce(gbsa)
        return prepared


# --------------------------------------------------------------------------- #
# Backend 3 — AIMNet2 ML potential (GPU)
# --------------------------------------------------------------------------- #
@dataclass
class _AIMNet2Payload:
    charge: int
    ase_atoms_cache: Any = None


def _pin_neighbor_buffer(calc) -> None:
    """Stop AIMNet2's AdaptiveNeighborList from SHRINKING its buffer between molecules.

    THE BUG THIS FIXES (upstream, in `aimnet`; measured here).
    `AdaptiveNeighborList.__call__` sizes a `max_neighbors` buffer, GROWS it 1.5x on
    `NeighborOverflowError` -- and also SHRINKS it to fit whatever molecule it just saw
    (aimnet/calculators/calculator.py:198-200). We cache ONE calculator per worker process and push
    every molecule through it, so a run of sparse ligands drives the buffer down (measured:
    112 -> 64 -> 32) and the next DENSER ligand then has its neighbour list **silently truncated**:
    atoms simply lose neighbours and the forces are wrong.

    It never recovers. Truncation caps the observed neighbour count AT the buffer size, so the
    grow-on-overflow path never fires again -- once it sticks low, every later molecule is wrong.

    MEASURED, identical coordinates, fresh calculator vs. one warmed on 9 other ligands:
        |dF| up to 9.10 eV/A   -- against the _AIMNET2_FMAX = 0.02 eV/A convergence target
        |dE| up to 138 kcal/mol
    With the shrink forbidden, the same comparison collapses to |dF| 4e-6 eV/A, |dE| 1e-4 kcal/mol.

    BLAST RADIUS -- only the BATCHED path. `single_point`/`minimize` go through `AIMNet2ASE`, which
    passes a dense (1, N, 3) tensor; below `nb_threshold` (120 atoms) the calculator skips
    `make_nbmat` entirely, so it never touches this buffer. `minimize_batch` passes a flat
    (N_total, 3) + `mol_idx` and always builds the neighbour matrix. So the 13 ladder rungs were
    CLEAN and glb-Min was CORRUPTED -- i.e. `deltaE = E(pose) - E(glb Min)` was subtracting a
    poisoned subtrahend from clean minuends, by up to 124 kcal/mol on one measured ligand.

    We only forbid the shrink; growth-on-overflow is left intact. The buffer therefore settles at
    the high-water mark across all molecules a worker sees, which is what it should have been.
    """
    nb = getattr(calc, "_nblist", None)
    if nb is None or getattr(type(nb), "_pinned_by_strain_energy", False):
        return

    base = type(nb)

    class _GrowOnlyNeighborList(base):
        _pinned_by_strain_energy = True

        def __call__(self, *args, **kwargs):
            before = self.max_neighbors
            out = super().__call__(*args, **kwargs)
            if self.max_neighbors < before:
                self.max_neighbors = before
            return out

    # rebind the instance's class: _GrowOnlyNeighborList adds no state, so this is safe and keeps
    # the buffer (and every other attribute) the calculator already set up.
    for attr in ("_nblist", "_nblist_lr", "_nblist_dftd3"):
        inst = getattr(calc, attr, None)
        if inst is not None and type(inst) is base:
            inst.__class__ = _GrowOnlyNeighborList


class AIMNet2Backend(EnergyBackend):
    name = "aimnet2"
    # `minimize_batch` is the batched form of `minimize`: the same ASE-equivalent LBFGS, to
    # the same `_AIMNET2_FMAX`, over ALL ~500 conformers -- so glb-Min sits on the ladder's
    # footing and no glb-Min-specific refinement is needed. (design B, docs/AIMNet2_Backend.md)
    batch_matches_serial = True

    def __init__(self, model: str = "aimnet2-wb97m-d3_0", device: str | None = None):
        self.model = model
        self.device = device
        self._calc = None  # loaded once per process

    def _calculator(self):
        if self._calc is None:
            from aimnet.calculators import AIMNet2Calculator
            self._calc = AIMNet2Calculator(model=self.model, device=self.device)
            _pin_neighbor_buffer(self._calc)
        return self._calc

    def _ase_atoms(self, mol: Chem.Mol, conf_id: int):
        from ase import Atoms
        conf = mol.GetConformer(conf_id)
        numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
        positions = conf.GetPositions()
        return Atoms(numbers=numbers, positions=positions)

    def _ase_calc(self, charge: int):
        from aimnet.calculators.aimnet2ase import AIMNet2ASE
        return AIMNet2ASE(self._calculator(), charge=charge)

    def prepare(self, mol: Chem.Mol) -> Prepared:
        charge = Chem.GetFormalCharge(mol)
        return Prepared(mol=mol, payload=_AIMNet2Payload(charge=charge))

    def single_point(self, prepared: Prepared, conf_id: int = -1) -> float:
        atoms = self._ase_atoms(prepared.mol, conf_id)
        atoms.calc = self._ase_calc(prepared.payload.charge)
        return float(atoms.get_potential_energy()) * _EV_TO_KCAL

    def minimize(self, prepared: Prepared, conf_id: int = -1, *,
                 fixed_atoms=None, restraints=None, max_iters: int = 2000) -> float:
        from ase.optimize import LBFGS
        from ase.constraints import FixAtoms
        atoms = self._ase_atoms(prepared.mol, conf_id)
        atoms.calc = self._ase_calc(prepared.payload.charge)
        constraints = []
        if fixed_atoms:
            constraints.append(FixAtoms(indices=[int(i) for i in fixed_atoms]))
        if restraints:
            constraints.append(_FlatBottomRestraint(restraints,
                                                    atoms.get_positions()))
        if constraints:
            atoms.set_constraint(constraints)
        LBFGS(atoms, logfile=None).run(fmax=_AIMNET2_FMAX, steps=max_iters)
        # write relaxed coordinates back into the RDKit conformer
        conf = prepared.mol.GetConformer(conf_id)
        newpos = atoms.get_positions()
        for i in range(prepared.mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(newpos[i][0]), float(newpos[i][1]),
                                     float(newpos[i][2])))
        return self.single_point(prepared, conf_id)

    def minimize_batch(self, prepared: Prepared, conf_ids, *,
                       max_iters: int = 2000, num_threads: int = 1) -> list[float]:
        """Free-minimize EVERY conformer in one batched GPU LBFGS; return their energies.

        The batched form of ``minimize``: a batched ASE-equivalent LBFGS
        (``_batched_lbfgs``) relaxes all ~500 conformers simultaneously to ``_AIMNET2_FMAX``
        -- the same optimizer and tolerance the serial ``minimize`` uses -- via
        AIMNet2Calculator's ``mol_idx``-segmented input (all conformers concatenated into one
        flat (N_total, 3) tensor). So glb-Min = min over these energies sits on the ladder's
        footing, and ``batch_matches_serial = True``.

        Design B (docs/AIMNet2_Backend.md): NO FIRE pre-relaxation, NO top-K pruning
        -- every conformer is properly minimized, exactly as MMFF/OpenFF/xTB do. A conformer
        that collapses into an NNP hole (docs/AIMNet2_Backend.md, "Collapsed geometries") is rejected downstream by
        analysis._select_physical_glb, not by an optimizer-side guard.

        MUTATES ``prepared.mol``'s conformer coordinates in place with the minimized geometry
        (analysis emits the glb-Min pose from them). Any serial reference for comparison must be
        built from an INDEPENDENTLY embedded mol, or ASE finds the geometry already converged,
        takes zero steps, and hands your own answer back.
        """
        import sys
        import numpy as np
        import torch

        calc = self._calculator()
        mol = prepared.mol
        device = calc.device
        n_atoms = mol.GetNumAtoms()
        n_confs = len(conf_ids)

        numbers_single = torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()],
                                      dtype=torch.int64)
        coords = np.empty((n_confs, n_atoms, 3), dtype=np.float32)
        for i, cid in enumerate(conf_ids):
            coords[i] = mol.GetConformer(cid).GetPositions()
        x = torch.from_numpy(coords.reshape(-1, 3)).to(device=device, dtype=torch.float32)
        numbers = numbers_single.repeat(n_confs).to(device)
        mol_idx = torch.repeat_interleave(torch.arange(n_confs, device=device), n_atoms)
        charge = torch.full((n_confs,), float(prepared.payload.charge),
                            dtype=torch.float32, device=device)

        x, energies_ev, converged = _batched_lbfgs(
            calc, x, numbers, mol_idx, charge, n_confs, n_atoms,
            max_iters=max_iters, fmax=_AIMNET2_FMAX)

        n_bad = int((~converged).sum())
        if n_bad:
            # A non-converged conformer's energy is an upper bound; too-high glb-Min UNDER-reports
            # strain. glb-Min takes a min over many conformers so stragglers are usually harmless,
            # but don't hide it (mirrors MMFFBackend.minimize_batch).
            print(f"[aimnet2] {n_bad}/{n_confs} conformers did not converge in {max_iters} "
                  f"iterations; their energies are upper bounds", file=sys.stderr)

        newpos = x.detach().cpu().numpy().reshape(n_confs, n_atoms, 3)
        for i, cid in enumerate(conf_ids):
            conf = mol.GetConformer(cid)
            for a in range(n_atoms):
                conf.SetAtomPosition(a, (float(newpos[i, a, 0]), float(newpos[i, a, 1]),
                                         float(newpos[i, a, 2])))
        return [float(e) * _EV_TO_KCAL for e in energies_ev.tolist()]


def _batched_lbfgs(calc, x, numbers, mol_idx, charge, n_systems, n_atoms, *,
                   max_iters: int = 2000, fmax: float = _AIMNET2_FMAX,
                   memory: int = _LBFGS_MEMORY, alpha: float = _LBFGS_ALPHA,
                   damping: float = _LBFGS_DAMPING, maxstep: float = _LBFGS_MAXSTEP,
                   dtype=None):
    """Batched ASE-equivalent LBFGS over ``n_systems`` conformers of ONE molecule.

    The batched form of ``AIMNet2Backend.minimize``'s serial ASE-LBFGS: every conformer of the
    same molecule has the same atom count, so the state is a clean (n_sys, n_atoms, 3) tensor.
    Forces/energy come from one batched AIMNet2Calculator call per step (``mol_idx`` segments atoms
    by system); ASE's two-loop recursion is dot products over the flattened 3N vectors, which batch
    to ``(s*q).sum(dim=(1,2))`` -> ``(n_sys,)``. Reproduces ASE's exact variant (ase/optimize/lbfgs.py,
    ase 3.28.0): fixed H0 = 1/alpha, ``memory`` history, no line search, per-atom ``maxstep`` cap, and
    convergence on per-atom max force tested BEFORE the step -- so ``batch_matches_serial`` holds.

    CONVERGED-SYSTEM COMPACTION: a system whose max atomic force drops below ``fmax`` is frozen and
    removed from the *evaluated* batch, so the shrinking tail is proportionally cheaper.

    THE OPTIMIZER STATE IS float64 (``dtype`` default). This is a correctness requirement, not a
    micro-optimization: ASE runs the whole LBFGS in float64 numpy (only the FORCES come from the
    float32 model). The killer is ``s = pos - r0`` near convergence -- a ~1e-5 A step against ~10 A
    coordinates keeps ~1 significant digit in float32, and ``rho = 1/(y.s)`` amplifies it. Measured
    (a float32 build): 131/500 conformers failed to converge and batched-vs-serial
    energies diverged by up to 95 kcal/mol. Only ``calc.eval`` sees float32.

    CURVATURE GUARD (the only deliberate deviation from ASE): ASE computes ``rho = 1/(y.s)``
    unconditionally, but a frozen/compacted system has s = y = 0, so we set ``rho = 0`` wherever
    ``|y.s|`` underflows. This fires only where ASE would have produced inf/NaN anyway.

    NO physicality guard. A conformer that collapses into an NNP hole (docs/AIMNet2_Backend.md, "Collapsed geometries")
    is minimized faithfully to its (spurious) stationary point and rejected downstream by
    analysis._select_physical_glb -- the optimizer stays a faithful optimizer.

    Returns (x_flat, energies_ev, converged_mask). The energy is the energy OF the returned geometry:
    converged systems are frozen at their converged point, and stragglers that exhaust ``max_iters``
    are re-scored at their final coordinates (else the reported energy would be one step stale).
    """
    import torch

    device = x.device
    H0 = 1.0 / alpha
    eps = 1e-30
    F64 = dtype if dtype is not None else torch.float64

    pos = x.view(n_systems, n_atoms, 3).to(F64)
    energies = torch.zeros((n_systems,), device=device, dtype=F64)
    converged = torch.zeros((n_systems,), dtype=torch.bool, device=device)
    steps = torch.zeros((n_systems,), dtype=torch.long, device=device)

    s_hist: list = []       # each (n_sys, n_atoms, 3)
    y_hist: list = []
    rho_hist: list = []     # each (n_sys,)
    r0 = None               # previous positions
    f0 = None               # previous FORCES (ASE stores forces, not the gradient)

    active_sys = torch.arange(n_systems, device=device)

    for _ in range(max_iters):
        n_act = int(active_sys.numel())
        if n_act == 0:
            break

        # --- gather the still-active systems into a compacted batch ---------- #
        if n_act == n_systems:
            coord_a, numbers_a, midx_a = pos.reshape(-1, 3), numbers, mol_idx
        else:
            sel_atom = active_sys.repeat_interleave(n_atoms) * n_atoms + \
                torch.arange(n_atoms, device=device).repeat(n_act)
            coord_a = pos.reshape(-1, 3)[sel_atom]
            numbers_a = numbers[sel_atom]
            midx_a = torch.arange(n_act, device=device).repeat_interleave(n_atoms)

        # the MODEL is float32-native: cast down for the eval, cast the forces straight back up
        out = calc.eval({"coord": coord_a.detach().clone().to(torch.float32), "numbers": numbers_a,
                         "mol_idx": midx_a, "charge": charge[active_sys]}, forces=True)
        e_a = out["energy"].detach().to(F64)
        f_a = out["forces"].detach().to(F64).view(n_act, n_atoms, 3)
        energies[active_sys] = e_a            # energy AT the current (unstepped) geometry

        # --- convergence: ASE's criterion, per-atom max force, tested BEFORE the step -------- #
        fmax_per_sys = f_a.norm(dim=2).max(dim=1).values                # (n_act,)
        keep = fmax_per_sys >= fmax
        converged[active_sys[~keep]] = True    # frozen here; their pos/energy are final
        if not bool(keep.any()):
            break

        # --- scatter forces back full-width so the history algebra stays simple -------------- #
        forces = torch.zeros_like(pos)
        forces[active_sys] = f_a
        act_mask = torch.zeros((n_systems,), dtype=torch.bool, device=device)
        act_mask[active_sys[keep]] = True      # only LIVE systems learn and step

        # --- ASE `update`: build the history (lbfgs.py:182-199), live systems only ----------- #
        if r0 is not None:
            s0 = (pos - r0) * act_mask[:, None, None]
            y0 = (f0 - forces) * act_mask[:, None, None]               # = grad_now - grad_prev
            ys = (y0 * s0).sum(dim=(1, 2), dtype=torch.float64)
            rho0 = torch.where(ys.abs() > eps, 1.0 / ys,
                               torch.zeros_like(ys)).to(pos.dtype)     # curvature guard
            s_hist.append(s0); y_hist.append(y0); rho_hist.append(rho0)
            if len(s_hist) > memory:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)

        # --- ASE two-loop recursion (lbfgs.py:135-152), batched ------------------------------ #
        loopmax = len(s_hist)
        q = -forces                                                    # the gradient
        a_coef = [None] * loopmax
        for i in range(loopmax - 1, -1, -1):
            a_i = rho_hist[i] * (s_hist[i] * q).sum(dim=(1, 2), dtype=torch.float64).to(pos.dtype)
            a_coef[i] = a_i
            q = q - a_i[:, None, None] * y_hist[i]
        z = H0 * q
        for i in range(loopmax):
            b_i = rho_hist[i] * (y_hist[i] * z).sum(dim=(1, 2), dtype=torch.float64).to(pos.dtype)
            z = z + s_hist[i] * (a_coef[i] - b_i)[:, None, None]
        p = -z

        # --- ASE `determine_step` (lbfgs.py:169-179): cap the PER-ATOM max displacement ------ #
        longest = p.norm(dim=2).max(dim=1).values                      # (n_sys,)
        scale = torch.where(longest >= maxstep, maxstep / (longest + 1e-30),
                            torch.ones_like(longest))
        dr = p * scale[:, None, None] * damping

        r0 = pos.clone()
        f0 = forces.clone()
        pos = pos + dr * act_mask[:, None, None]
        steps[act_mask] += 1
        active_sys = active_sys[keep]

    # --- off-by-one fix: `energies` for still-active systems was recorded BEFORE their last step,
    # so re-score them at their FINAL geometry (the returned energy must be the energy of the
    # returned coordinates -- glb-Min pose consistency). ---------------------------------------- #
    if int(active_sys.numel()) > 0:
        n_act = int(active_sys.numel())
        sel_atom = active_sys.repeat_interleave(n_atoms) * n_atoms + \
            torch.arange(n_atoms, device=device).repeat(n_act)
        out = calc.eval({"coord": pos.reshape(-1, 3)[sel_atom].detach().clone().to(torch.float32),
                         "numbers": numbers[sel_atom],
                         "mol_idx": torch.arange(n_act, device=device).repeat_interleave(n_atoms),
                         "charge": charge[active_sys]}, forces=False)
        energies[active_sys] = out["energy"].detach().to(F64)

    # belt-and-braces: a non-finite energy (e.g. an extreme collapse) must not win min(); +inf keeps
    # it out. (analysis._select_physical_glb also excludes collapsed geometries by their coordinates.)
    energies[~torch.isfinite(energies)] = float("inf")
    return pos.reshape(-1, 3), energies, converged


class AIMNet2ALPBSinglePointBackend(AIMNet2Backend):
    """Arm A (production): AIMNet2 gas-phase geometry + GFN2-xTB/ALPB solvation single-point.

    Every geometry relaxes on the AIMNet2 **gas** surface (inherited ``minimize`` /
    ``minimize_batch`` / ``_ase_calc``); the REPORTED energy of any geometry is

        E(G) = E_AIMNet2^gas(G) + ( E_xTB^ALPB(G) - E_xTB^gas(G) )

    -- the AIMNet2 intramolecular energy plus an additive xTB implicit-solvent (dGsolv)
    single-point correction. Productionized from the n=51 solvent A/B experiment
    (Arm A). See docs/AIMNet2_Backend.md, "aimnet2-alpb-sp" for the full design.

    A thin subclass of AIMNet2Backend: ``prepare`` and ``minimize`` are inherited unchanged
    (``minimize`` ends by calling ``single_point``, now solvation-corrected, at the inherited
    production ``_AIMNET2_FMAX``). Only ``single_point`` and ``minimize_batch`` are overridden to
    add dGsolv -- the latter because the inherited batched path reads energies straight off the
    GPU LBFGS tensor, bypassing ``single_point``, and would otherwise select glb-Min by GAS energy
    while every ladder rung reports gas+solvSP.
    """
    name = "aimnet2-alpb-sp"

    def __init__(self, model: str = "aimnet2-wb97m-d3_0", device: str | None = None,
                 solvent: str = "water", gfn: str = "2"):
        super().__init__(model=model, device=device)
        self.solvent = solvent
        self._method = f"GFN{gfn}-xTB"

    def _tblite_calc(self, charge: int, solvated: bool):
        from tblite.ase import TBLite
        kw = dict(method=self._method, charge=int(charge), verbosity=0)
        if solvated:
            kw["solvation"] = ("alpb", self.solvent)
        return TBLite(**kw)

    def _delta_solv_from_arrays(self, numbers, positions, charge: int) -> float:
        """dGsolv(G) = E_xTB^ALPB(G) - E_xTB^gas(G), kcal/mol, from plain arrays (no RDKit ``Mol``
        access -- safe to call from a worker thread; see ``minimize_batch``).

        Raises ``RuntimeError`` on ANY tblite failure -- a raised SCF exception OR a non-finite
        energy (tblite exposes no explicit SCF-converged flag, so a raise / non-finite energy is
        the only convergence signal). Do NOT silently substitute 0.0: scoring an SCF-failed
        conformer as gas-only is the latent bug flagged by the A/B experiment, whose prototype
        used a soft (value, ok) check instead).
        """
        import math
        from ase import Atoms
        atoms = Atoms(numbers=list(numbers), positions=positions)
        try:
            atoms.calc = self._tblite_calc(charge, solvated=True)
            e_alpb = float(atoms.get_potential_energy())
            atoms.calc = self._tblite_calc(charge, solvated=False)
            e_gas = float(atoms.get_potential_energy())
        except Exception as exc:  # noqa: BLE001 -- any tblite failure = non-converged SCF
            raise RuntimeError(f"tblite SCF failed (charge {charge})") from exc
        if not (math.isfinite(e_alpb) and math.isfinite(e_gas)):
            raise RuntimeError(f"tblite returned a non-finite energy (charge {charge})")
        return (e_alpb - e_gas) * _EV_TO_KCAL

    def _delta_solv(self, mol: Chem.Mol, conf_id: int, charge: int) -> float:
        """Mol-based wrapper for single-threaded call sites (``single_point`` / ``minimize``)."""
        conf = mol.GetConformer(conf_id)
        numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
        return self._delta_solv_from_arrays(numbers, conf.GetPositions(), charge)

    def single_point(self, prepared: Prepared, conf_id: int = -1) -> float:
        e_gas = super().single_point(prepared, conf_id)
        return e_gas + self._delta_solv(prepared.mol, conf_id, prepared.payload.charge)

    def minimize_batch(self, prepared: Prepared, conf_ids, *,
                       max_iters: int = 2000, num_threads: int = 1) -> list[float]:
        """Batched gas glb-Min search (inherited), then add dGsolv to EVERY conformer's energy.

        The inherited ``AIMNet2Backend.minimize_batch`` relaxes every conformer on the gas surface
        (mutating ``prepared.mol`` to the relaxed geometries) and returns pure-gas energies read
        straight off the GPU LBFGS tensor. glb-Min must be selected on THIS backend's gas+solvSP
        score, not gas alone (the experiment's Finding 1: gas-rank of the solvated winner median
        15, max 385), so dGsolv is added to EVERY conformer -- not a top-k subset (see
        docs/AIMNet2_Backend.md, "aimnet2-alpb-sp").

        Thread-safety: RDKit ``Mol`` reads are not thread-safe (see
        ``GFN2XTBALPBBackend.minimize_batch``), so every relaxed geometry is read into plain arrays
        in THIS thread up front; the threaded ``_score`` worker touches only arrays. tblite's CFFI
        binding releases the GIL during compute, so the ``ThreadPoolExecutor`` gives real Python-thread
        concurrency (``OMP_NUM_THREADS`` is pinned to 1 process-wide by ``cli._limit_native_threads``,
        the regime measured safe: tblite's own OpenMP contends with Python threads above it).

        Per-conformer failure handling: a tblite SCF failure scores that conformer ``+inf`` (excluded
        from glb-Min by ``analysis._select_physical_glb``, which walks candidates in ascending energy),
        with one stderr warning -- NOT a whole-batch abort, NOT a silent gas-only score.
        """
        import sys
        conf_ids = list(conf_ids)
        gas_energies = super().minimize_batch(prepared, conf_ids,
                                              max_iters=max_iters, num_threads=num_threads)
        charge = prepared.payload.charge
        mol = prepared.mol
        # read geometries in THIS thread -- workers must never touch the shared RDKit Mol
        # (see GFN2XTBALPBBackend.minimize_batch, backends.py, same discipline)
        numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
        jobs = [(cid, numbers, mol.GetConformer(cid).GetPositions()) for cid in conf_ids]

        def _score(args):
            (cid, nums, pos), e_gas = args
            try:
                return e_gas + self._delta_solv_from_arrays(nums, pos, charge)
            except RuntimeError:
                print(f"[aimnet2-alpb-sp] conformer {cid}: tblite SCF failed; "
                      f"excluded from glb-Min", file=sys.stderr)
                return float("inf")

        pairs = list(zip(jobs, gas_energies))
        if num_threads <= 1 or len(pairs) <= 1:
            return [_score(p) for p in pairs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=num_threads) as ex:
            return list(ex.map(_score, pairs))   # ex.map preserves input order


class _FlatBottomRestraint:
    """ASE constraint adding E = 0.5*k*(d-w)^2 (d>w) toward reference positions.

    Force constants are kcal/mol/Å²; ASE works in eV/Å, so convert.
    """
    def __init__(self, restraints, reference_positions):
        self.restraints = [(int(i), float(w), float(k)) for i, w, k in restraints]
        self.ref = {int(i): reference_positions[int(i)].copy()
                    for i, _, _ in restraints}

    def adjust_positions(self, atoms, newpositions):
        pass  # restraint acts through forces/energy, not position projection

    def adjust_forces(self, atoms, forces):
        import numpy as np
        pos = atoms.get_positions()
        for idx, w, k in self.restraints:
            k_ev = k / _EV_TO_KCAL  # kcal/Å² -> eV/Å²
            d_vec = pos[idx] - self.ref[idx]
            d = np.linalg.norm(d_vec)
            if d > w and d > 1e-9:
                # F = -dE/dx = -k*(d-w)*(d_vec/d)
                forces[idx] -= k_ev * (d - w) * (d_vec / d)

    def adjust_potential_energy(self, atoms):
        import numpy as np
        pos = atoms.get_positions()
        e = 0.0
        for idx, w, k in self.restraints:
            k_ev = k / _EV_TO_KCAL
            d = np.linalg.norm(pos[idx] - self.ref[idx])
            if d > w:
                e += 0.5 * k_ev * (d - w) ** 2
        return e


# --------------------------------------------------------------------------- #
# Backend 5 — GFN2-xTB (semiempirical QM) + ALPB implicit water (hybrid)
# --------------------------------------------------------------------------- #
# Hartree -> kcal/mol (for the native-ANCopt CLI free-minimization path)
_HARTREE_TO_KCAL = 627.5094740631
# ASE-LBFGS force convergence (eV/A) for the in-process tblite restrained/
# fixed-atom path -- matches _AIMNET2_FMAX. tblite ALPB energies agree with the
# xtb-CLI ANCopt path to ~4e-8 Eh (verified), so the two paths sit on the same
# energy footing and their deltaE is unbiased.
_XTB_FMAX = _AIMNET2_FMAX


@dataclass
class _XTBPayload:
    charge: int


class GFN2XTBALPBBackend(EnergyBackend):
    """GFN2-xTB (semiempirical tight-binding QM) + ALPB implicit water.

    Hybrid design (see docs/GFN2_xTB_ALPB_Backend.md), because xtb exposes
    ALPB two different ways with complementary strengths:

    * **Restrained / fixed-atom rungs** (input, H-opt, 9 constrained rungs --
      11 calls/ligand): in-process via ``tblite``'s ASE calculator
      (``tblite.ase.TBLite(solvation=("alpb", solvent))``), driven by
      ``ase.optimize.LBFGS`` and the SAME ``FixAtoms`` / ``_FlatBottomRestraint``
      constraints ``AIMNet2Backend`` uses -- fixed atoms are held exact, and the
      flat-bottom Cartesian-position restraint is expressed directly. (xtb's own
      CLI ``$fix`` was found to drift ~0.011 A, and its ``$constrain`` can't
      express this restraint; xtb-python's ASE calc supports only GBSA, not
      ALPB -- hence tblite specifically, whose Python API does expose ALPB.)
    * **Free minimization** (loc-Min, and every ``minimize_batch`` glb-Min
      conformer -- the dominant cost): fast native ``xtb --opt --alpb water``
      (ANCopt) via CLI subprocess. ANCopt's internal coordinates converge in
      ~3x fewer steps than ASE Cartesian LBFGS, so this stays on the CLI path.

    ``minimize_batch`` overrides the ABC default to fan the (embarrassingly
    parallel) glb-Min conformers across a thread pool -- each conformer is an
    independent single-threaded ``xtb`` subprocess, so ``num_threads`` of them
    run concurrently on distinct cores. It still takes the fast native-ANCopt
    path per conformer, so results are unchanged. Needs both ``tblite`` (Python)
    and the ``xtb`` CLI binary.
    """
    name = "gfn2-xtb-alpb"
    batch_matches_serial = True

    def __init__(self, solvent: str = "water", gfn: str = "2"):
        self.solvent = solvent
        self.gfn = gfn
        self._method = f"GFN{gfn}-xTB"   # tblite method string, e.g. "GFN2-xTB"

    def prepare(self, mol: Chem.Mol) -> Prepared:
        charge = Chem.GetFormalCharge(mol)
        return Prepared(mol=mol, payload=_XTBPayload(charge=charge))

    # -- tblite / ASE helpers (restrained + fixed-atom path) ------------------ #
    def _ase_atoms(self, mol: Chem.Mol, conf_id: int):
        from ase import Atoms
        conf = mol.GetConformer(conf_id)
        numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
        return Atoms(numbers=numbers, positions=conf.GetPositions())

    def _ase_calc(self, charge: int):
        from tblite.ase import TBLite
        return TBLite(method=self._method, charge=charge,
                      solvation=("alpb", self.solvent), verbosity=0)

    # -- xtb CLI helpers (free-minimization ANCopt path) ---------------------- #
    def _symbols_coords(self, mol: Chem.Mol, conf_id: int):
        import numpy as np
        conf = mol.GetConformer(conf_id)
        symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        coords = np.array(conf.GetPositions(), dtype=float)
        return symbols, coords

    def _write_xyz(self, path, symbols, coords_ang):
        with open(path, "w") as f:
            f.write(f"{len(symbols)}\n\n")
            for s, (x, y, z) in zip(symbols, coords_ang):
                f.write(f"{s:2s} {x:20.12f} {y:20.12f} {z:20.12f}\n")

    def _run_xtb(self, args, cwd):
        import os
        import subprocess
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        res = subprocess.run(["xtb", *args], cwd=cwd, capture_output=True,
                             text=True, env=env)
        if res.returncode != 0:
            raise RuntimeError(
                f"xtb failed (args={args}): {res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        return res

    def _run_opt(self, symbols, coords_ang, charge):
        """One `xtb --opt --alpb water` call (native ANCopt); parse the
        optimized xtbopt.xyz -> (E_kcal, coords_ang [N,3])."""
        import tempfile
        import os
        import re
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            self._write_xyz(os.path.join(d, "mol.xyz"), symbols, coords_ang)
            self._run_xtb(["mol.xyz", "--gfn", self.gfn, "--chrg", str(charge),
                          "--alpb", self.solvent, "--opt"], cwd=d)
            with open(os.path.join(d, "xtbopt.xyz")) as f:
                lines = f.read().splitlines()
            n = int(lines[0])
            m = re.search(r"energy:\s*(-?\d+\.\d+)", lines[1])
            e_hartree = float(m.group(1))
            coords = np.array([[float(x) for x in ln.split()[1:4]]
                               for ln in lines[2:2 + n]])
        return e_hartree * _HARTREE_TO_KCAL, coords

    def _write_back(self, mol, conf_id, coords_ang):
        conf = mol.GetConformer(conf_id)
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(coords_ang[i][0]), float(coords_ang[i][1]),
                                     float(coords_ang[i][2])))

    # -- EnergyBackend contract ------------------------------------------------ #
    def single_point(self, prepared: Prepared, conf_id: int = -1) -> float:
        atoms = self._ase_atoms(prepared.mol, conf_id)
        atoms.calc = self._ase_calc(prepared.payload.charge)
        return float(atoms.get_potential_energy()) * _EV_TO_KCAL

    def minimize(self, prepared: Prepared, conf_id: int = -1, *,
                 fixed_atoms=None, restraints=None, max_iters: int = 2000) -> float:
        if not fixed_atoms and not restraints:
            # fast path: native ANCopt via CLI -- used by loc-Min and (via the
            # ABC-default minimize_batch) every glb-Min ETKDG conformer. Kept on
            # the CLI because ANCopt converges in ~3x fewer steps than ASE LBFGS.
            symbols, coords = self._symbols_coords(prepared.mol, conf_id)
            e, final_coords = self._run_opt(symbols, coords, prepared.payload.charge)
            self._write_back(prepared.mol, conf_id, final_coords)
            return e

        # restrained / fixed-atom path: in-process tblite ALPB via ASE, reusing
        # the same FixAtoms + _FlatBottomRestraint machinery as AIMNet2Backend.
        from ase.optimize import LBFGS
        from ase.constraints import FixAtoms
        atoms = self._ase_atoms(prepared.mol, conf_id)
        atoms.calc = self._ase_calc(prepared.payload.charge)
        constraints = []
        if fixed_atoms:
            constraints.append(FixAtoms(indices=[int(i) for i in fixed_atoms]))
        if restraints:
            constraints.append(_FlatBottomRestraint(restraints, atoms.get_positions()))
        if constraints:
            atoms.set_constraint(constraints)
        LBFGS(atoms, logfile=None).run(fmax=_XTB_FMAX, steps=max_iters)
        self._write_back(prepared.mol, conf_id, atoms.get_positions())
        # report the pure (unconstrained) energy of the final geometry
        return self.single_point(prepared, conf_id)

    def minimize_batch(self, prepared: Prepared, conf_ids, *,
                       max_iters: int = 2000, num_threads: int = 1) -> list[float]:
        """Free-minimize every conformer via independent native-ANCopt ``xtb``
        calls, fanned across ``num_threads`` worker threads.

        The batched form of ``minimize``'s free (unrestrained) path -- used for
        every glb-Min ETKDG conformer, the dominant cost. Each conformer is a
        separate single-threaded ``xtb --opt`` subprocess (``_run_xtb`` pins
        ``OMP_NUM_THREADS=1``), so the CPU work happens *outside* the GIL: a
        THREAD pool gives real parallelism with none of a process pool's cost --
        no pickling the shared ``Mol``, no re-importing the stack per worker.
        This is where a single-ligand ``-nCPU N`` run (cli's nested-parallelism
        policy routes ``N -> num_threads``) finally uses its cores instead of
        grinding ~500 conformers one-at-a-time on one.

        Thread-safety: RDKit ``Mol`` reads/mutations are not thread-safe, so
        workers never touch it -- every conformer's geometry is read up front in
        this thread, the pure ``_run_opt`` (plain arrays in, ``(E, coords)`` out)
        runs in the workers, and the optimized coordinates are written back here
        serially. ``xtb`` is deterministic per input geometry, so the batched
        energies are identical to looping ``minimize`` and
        ``batch_matches_serial`` still holds. ``max_iters`` is ignored on this
        native-ANCopt path, matching ``minimize``'s fast path.
        """
        charge = prepared.payload.charge
        conf_ids = list(conf_ids)
        # read geometries in THIS thread; workers see only plain arrays
        jobs = [(cid, *self._symbols_coords(prepared.mol, cid)) for cid in conf_ids]

        if num_threads <= 1 or len(jobs) <= 1:
            results = {cid: self._run_opt(sym, xyz, charge)
                       for cid, sym, xyz in jobs}
        else:
            from concurrent.futures import ThreadPoolExecutor
            results = {}
            with ThreadPoolExecutor(max_workers=num_threads) as ex:
                fut_to_cid = {ex.submit(self._run_opt, sym, xyz, charge): cid
                              for cid, sym, xyz in jobs}
                for fut in fut_to_cid:            # re-raises on any xtb failure
                    results[fut_to_cid[fut]] = fut.result()

        energies = []
        for cid in conf_ids:                     # write back serially, in order
            e, coords = results[cid]
            self._write_back(prepared.mol, cid, coords)
            energies.append(e)
        return energies
