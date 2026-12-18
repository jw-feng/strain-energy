"""strain_energy: conformational strain-energy analysis of 3D molecule poses.

Port of chemalot's sdfMMConfAnalysis.pl. Conformers from RDKit ETKDGv3; energies
and minimization through a pluggable backend: RDKit MMFF94s, OpenFF Sage 2.2.0
(gas or GBSA-OBC2 water), the AIMNet2 ML potential (gas, or with a GFN2-xTB/ALPB
solvation single-point), or GFN2-xTB with ALPB water. See docs/Architecture.md.
"""

__version__ = "0.1.0"
