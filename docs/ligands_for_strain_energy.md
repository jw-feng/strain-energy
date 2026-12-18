1. search_pdb_ligand_resolution.py
python scripts/search_pdb_ligand_resolution.py -out data/pdb_res2.0_ligand.csv
2. fetch_pdb_ligands.py 
python scripts/fetch_pdb_ligands.py -in data/pdb_res2.0_ligand.csv -id_col pdb_id -out_dir data/pdb_2A/
3. filtered_for_strain_energy.py 
python scripts/filtered_for_strain_energy.py -in_dir data/pdb_2A/ligands/ -out data/pdb_2A/filtered_for_strain_energy.sdf.gz
4. dedup_ligands_3d.py
python scripts/dedup_ligands_3d.py -in data/pdb_2A/filtered_for_strain_energy.sdf.gz -out data/pdb_2A/filtered_for_strain_energy_dedup.sdf.gz
