# Samples, splits and pairs: visual object properties

| File | Content |
|---|---|
| `abo_mass_samples_and_splits.csv` | ABO mass set (2,145 manifest rows, 2,049 valid images, 50 categories): ids, category, mass (kg, log2), `valid` / `invalid_reason`, `random_split` (train 1,627 / val 206 / test 216), `in_random_test_predictions`, `loco_heldout_category` (49 categories with >= 15 images, 2,045 held-out predictions). The full manifest with relative image and mask paths is `supplement_full_paco_20261112/manifests/probe_repo_data/manifests/abo_mass136.parquet`. |
| `abo_material_instances.csv` | ABO material set: 3,183 instances, 8 materials, seen-material split (`split_s1`) and hold-out fold (`fold_s2`). |
| `abo_material_pairs.parquet` | all ABO pairs (94,398; split, subset, test kind, instance ids, materials, categories, label, pair id). Test pairs: 3,158 seen, 12,695 held-out (unseen-unseen, 4 folds), 1,455 same-category. |
| `paco_ltx25_layerwise_own_subset_test_pairs.csv`, `..._test_instances.csv` | the older, smaller PACO pair subset of the LTX-2.5 layer-wise run (Figures 2(b), 3): 39,683 test pairs (8,229 seen, 6,978 held-out, 5,815 same-category), a strict subset of the common pair list. |
| `genesis_friction_samples_and_splits.csv` | Genesis friction set used by Table 20 and Figures 2-4, 11: 128 episodes, 32 groups, labels (mean speed, friction coefficient) and the train/val/test assignment for the three split seeds (64/32/32). The scene definitions are released with the Genesis data package (see `manifests/genesis_states_dynamics/`). |
| `manifest_checks.json` | counts and identity checks (below). |

PACO: every PACO number of this area uses the common PACO instance and pair lists released in
`supplement_full_paco_20261112/manifests/` (`probe_repo_data/manifests/material_pair_paco.parquet`, exclusion set
`material_invalid_union_v2.json`, `paco_common/reference_lists_main/pairs_all.tsv`). `manifest_checks.json` shows that the test
pairs of 22 of the 23 PACO prediction files of this area are identical to that list (66,222 test pair rows: 13,893 seen, 3,889 + 3,900 + 3,869
held-out unseen-unseen, 9,686 same-category, plus the seen-unseen / seen-seen pairs of the hold-out folds), the exception is the LTX-2.5 layer-wise run (own subset, above).

## Canonical instance tables (`canon/features/material_pair/{abo,paco}/vitl16/index.parquet`)
Row order of every material feature store and read-out (`feature_row`), with instance ids, material, split (`split_s1`), hold-out fold
(`fold_s2`), validity and relative image / mask paths (`/legacy_project_root/...` = `${DATA_ROOT}/...`). ABO: 3,183 rows; PACO: 41,249 rows.
The PACO table is identical to `supplement_full_paco_20261112/manifests/canon/features/material_pair/paco/vitl16/index.parquet`.
`code/visual_properties_layers_scale/env.sh` points `CANON_ROOT` here.
