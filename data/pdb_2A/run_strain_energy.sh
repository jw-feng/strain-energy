# example on how to run strain-energy for the ligands in data/pdb_2A/filtered_for_strain_energy_dedup.sdf.gz
strain-energy \
    -in  data/pdb_2A/filtered_for_strain_energy_dedup.sdf.gz \
    -out data/pdb_2A/filtered_for_strain_energy_dedup.mmff94s.post_guard_out.sdf.gz \
    -bad data/pdb_2A/filtered_for_strain_energy_dedup.mmff94s.post_guard_bad.sdf.gz \
    -forcefield MMFF94s \
    -maxConfs 500 \
    -nCPU 300
