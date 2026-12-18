"""Conformer generation (pluggable). Currently RDKit ETKDGv3."""
from __future__ import annotations

from abc import ABC, abstractmethod

from rdkit import Chem
from rdkit.Chem import AllChem


class ConformerGenerator(ABC):
    @abstractmethod
    def generate(self, mol: Chem.Mol, n_confs: int, *, num_threads: int = 1) -> Chem.Mol:
        """Return a copy of ``mol`` carrying up to ``n_confs`` embedded conformers."""


class ETKDGv3Generator(ConformerGenerator):
    """RDKit ETKDGv3 embedding (replaces omega2).

    NB ETKDG occasionally emits a conformer with an atom clash (it does not always resolve one). This
    is NOT filtered here: for a classical force field the clash costs a huge positive energy and never
    wins glb-Min, and for an NNP the collapsed-geometry artifact is caught downstream where it matters
    -- analysis._select_physical_glb rejects any glb-Min candidate whose MINIMIZED geometry is
    unphysical. See docs/AIMNet2_Backend.md, "Collapsed geometries".
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed

    def generate(self, mol: Chem.Mol, n_confs: int, *, num_threads: int = 1) -> Chem.Mol:
        work = Chem.Mol(mol)
        work.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = self.random_seed
        params.numThreads = num_threads
        params.useRandomCoords = True
        AllChem.EmbedMultipleConfs(work, numConfs=n_confs, params=params)
        if work.GetNumConformers() == 0:
            raise ValueError("ETKDGv3 failed to embed any conformer")
        return work
