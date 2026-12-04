# Samples, splits and pairs: visual object properties

| File | Content |
|---|---|
| `abo_mass_samples_and_splits.csv` | ABO mass set (2,145 manifest rows, 2,049 valid images, 50 categories): ids, category, mass (kg, log2), `valid` / `invalid_reason`, `random_split` (train 1,627 / val 206 / test 216), `in_random_test_predictions`, `loco_heldout_category` (49 categories with >= 15 images, 2,045 held-out predictions). The full manifest with relative image and mask paths is `paco_material_abo_mass/manifests/probe_repo_data/manifests/abo_mass136.parquet`. |
| `abo_material_instances.csv` | ABO material set: 3,183 instances, 8 materials, seen-material split (`split_s1`) and hold-out fold (`fold_s2`). |
| `abo_material_pairs.parquet` | all ABO pairs (94,398; split, subset, test kind, instance ids, materials, categories, label, pair id). Test pairs: 3,158 seen, 12,695 held-out (unseen-unseen, 4 folds), 1,455 same-category. |
| `genesis_friction_samples_and_splits.csv` | Genesis friction set used by Table 19 and Figures 2-4, 11: 128 episodes, 32 groups, labels (mean speed, friction coefficient) and the train/val/test assignment for the three split seeds (64/32/32). The scene definitions are released with the Genesis data package (see `manifests/genesis_states_dynamics/`). |
| `manifest_checks.json` | counts and identity checks (below). |

For PACO material readouts, use the common manifest and split definitions in
`paco_material_abo_mass/manifests/`. Figures 2(b) and 3(b) use the LTX-2.5 results on
40,561 instances, including 13,893 test pairs in the seen-material split. The pair list is
`paco_common/reference_lists_main/pairs_all.tsv` under that manifest directory.

## Canonical instance tables (`canon/features/material_pair/{abo,paco}/vitl16/index.parquet`)
Row order of every material feature store and read-out (`feature_row`), with instance ids, material, split (`split_s1`), hold-out fold
(`fold_s2`), validity and relative image / mask paths (`/legacy_project_root/...` = `${DATA_ROOT}/...`). ABO: 3,183 rows; PACO: 41,249 rows.
The PACO table is identical to `paco_material_abo_mass/manifests/canon/features/material_pair/paco/vitl16/index.parquet`.
`code/visual_properties_layers_scale/env.sh` points `CANON_ROOT` here.
