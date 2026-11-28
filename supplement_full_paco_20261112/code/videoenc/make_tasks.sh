#!/bin/bash
set -uo pipefail
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to an absolute output directory}"
case "$OUTPUT_ROOT" in /*) ;; *) echo 'refuse: OUTPUT_ROOT must be absolute'; exit 8;; esac
OUTPUT_ROOT=$(realpath -e -- "$OUTPUT_ROOT") || exit 8
[ -d "$OUTPUT_ROOT" ] && [ "$OUTPUT_ROOT" != / ] || { echo 'refuse: invalid OUTPUT_ROOT'; exit 8; }
D=${OUTPUT_ROOT}; V=$D/videoenc; VC=${SUPP_CODE}/videoenc; O=$V/tasks; mkdir -p "$O"
U4=${PROBE_REPO}/data/manifests/material_invalid_union_v2_valid4.json
for M in videomaev2_g videoprism_l; do
  case $M in videomaev2_g) K=L10,L20,L30,L40; LAST=L40; NL=40; CH=10;; videoprism_l) K=L07,L14,L21,L28; LAST=L28; NL=28; CH=7;; esac
  F=$D/features/$M; R=$D/results/paco_full_$M; RP=$D/results/paco_repro_$M
  hdr(){ printf '#!/bin/bash\n# GPUS: %s\n# WHERE: %s\n# MEM_GB: %s\n' "$1" "$2" "$3"; [ -n "${4:-}" ] && printf '# AFTER: %s\n' "$4"; printf '# PACO material rerun for video encoder %s\nset -uo pipefail\n' "$M"; }
  ACT="source \"${CONDA_SH:-\$HOME/miniforge3/etc/profile.d/conda.sh}\" && conda activate diffusion_encoder && cd $V/wd"
  { hdr 1 batch 90; echo "# Feature extraction: all $NL layers in one pass; one forward pass stores both original-rule and fallback-rule pooling, then split into fbmax_all / fbmax4 / fbmaxlast / orig4 (about 1 GPU-hour, host memory about 40-60G)"
    echo "bash $VC/run_extract.sh $M $F"; } > $O/10_${M}_extract.sh
  { hdr 1 any 40 ${M}_extract; echo "# Old valid-subset reproduction: original-rule 4-layer store + frozen readout + material MLP (4 layers x 6 splits), compared item by item with the 2026-11-05 results (returns 0 only if diff <=1e-6; about 0.6 GPU-hours)"
    echo "bash $VC/run_readout.sh $M $F/orig4 $RP/frozen - || exit \$?"
    echo "bash $VC/run_mlp.sh $M $F/orig4 $RP/mlp $K || exit \$?"
    echo "$ACT"
    echo "python $VC/repro_check.py --model $M --new-frozen $RP/frozen --new-mlp $RP/mlp --keys $K --out $RP/repro_check.json"; } > $O/20_${M}_repro.sh
  { hdr 1 any 40 ${M}_repro; echo "# Unified evaluation (layer chosen on validation among 4 candidate layers): frozen readout on the fallback store (same instances and pairs as DINOv3/MAE), readout heads saved; per-item dataset check (about 0.1 GPU-hours)"
    echo "bash $VC/run_readout.sh $M $F/fbmax4 $R/frozen $R/heads/material_paco || exit \$?"
    echo "$ACT"
    echo "python $VC/dataset_check.py --model $M --store $F/fbmax4 --results $R/frozen --out-dir $R/dataset"; } > $O/30_${M}_full_readout.sh
  { hdr 1 any 40 ${M}_repro; echo "# Last layer: cosine/logistic regression/LDA (store holds only the last layer $LAST), readout heads saved (about 0.05 GPU-hours)"
    echo "bash $VC/run_readout.sh $M $F/fbmaxlast $R/lastlayer $R/heads/material_paco_lastlayer"; } > $O/32_${M}_lastlayer.sh
  { hdr 1 any 60 ${M}_repro; echo "# Layer-wise (all $NL layers) frozen readout: LDA on every layer + cosine/logistic regression/LDA on the validation-selected layer, readout heads saved (about 0.2 GPU-hours)"
    echo "bash $VC/run_readout.sh $M $F/fbmax_all $R/layerwise $R/heads/material_paco_layerwise"; } > $O/33_${M}_layerwise_readout.sh
  { hdr 1 any 40 ${M}_repro; echo "# Sensitivity: at least 4 hard cells, original rule without fallback (original-rule 4-layer store, --min-hard 4, LDA only; pair set differs from the main table, reported as is)"
    echo "bash $VC/run_readout.sh $M $F/orig4 $R/valid4 $R/heads/material_paco_valid4 --min-hard 4 --union $U4 --final-readouts R3"; } > $O/34_${M}_valid4.sh
  { hdr 1 any 30 ${M}_repro; echo "# Check: run the MLP readout twice on the same old-subset features with the same seeds and compare the run-to-run difference with the reproduction difference (record only, does not block later tasks; about 0.2 GPU-hours)"
    echo "$ACT"
    echo "python $VC/mlp_rerun_check.py --model $M --rp $RP --feat $F/orig4 --last $LAST"; } > $O/35_${M}_mlp_rerun_check.sh
  MLPT=""
  for c in 0 1 2 3; do
    lo=$((c*CH+1)); hi=$(((c+1)*CH)); KS=$(seq -f "L%02g" -s, $lo $hi)
    { hdr 1 any 40 ${M}_repro; echo "# Material MLP (layers $lo-$hi of all layers x 6 splits; fallback store; units with DONE are skipped; about 1 GPU-hour)"
      echo "bash $VC/run_mlp.sh $M $F/fbmax_all $R/mlp $KS"; } > $O/31_${M}_mlp_c$c.sh
    MLPT=$MLPT,${M}_mlp_c$c
  done
  { hdr 0 any 20 ${M}_full_readout,${M}_lastlayer,${M}_layerwise_readout,${M}_valid4$MLPT; echo "# Summaries (unified evaluation/last layer/4 layers/layer-wise/sensitivity/confidence intervals), readout-head archiving, automatic acceptance (CPU only)"
    echo "bash $VC/finalize.sh $M $K $LAST $NL"; } > $O/40_${M}_finalize.sh
  { hdr 0 any 4 ${M}_finalize,${M}_mlp_rerun_check; echo "# After automatic acceptance passes, delete this model's features (only $F; model weights and other directories untouched)"
    printf 'OUTPUT_ROOT=%q bash %q\n' "$D" "$SUPP_CODE/tasks/90_${M}_delete_features.sh"; } > "$O/90_${M}_delete_features.sh"
done
{ printf '#!/bin/bash\n# GPUS: 0\n# WHERE: any\n# MEM_GB: 8\n# AFTER: videomaev2_g_finalize,videoprism_l_finalize\nset -uo pipefail\n'
  echo "# Supplementary tables: rankings under each protocol on the same test pairs as the main leaderboard (including the two video encoders of this run); main leaderboard and release directories untouched"
  echo "source \"${CONDA_SH:-\$HOME/miniforge3/etc/profile.d/conda.sh}\" && conda activate diffusion_encoder && cd $V/wd"
  echo "python $VC/ranking.py --out $D/results/paco_videoenc_supplement"; } > $O/95_videoenc_ranking.sh
chmod +x $O/*.sh; ls $O | tr '\n' ' '
