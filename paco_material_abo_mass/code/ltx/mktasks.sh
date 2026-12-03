#!/bin/bash
set -euo pipefail
RUN=${OUTPUT_ROOT}
S=$RUN/ltx/tasks_staged; rm -f $S/*.sh; mkdir -p $S
ENV="source \${SUPP_CODE}/ltx/env.sh"
mk() {
  local NN=$1 NAME=$2 G=$3 W=$4 MEM=$5 AF=$6; shift 6
  local f=$S/${NN}_ltx25_${NAME}.sh
  { echo '#!/bin/bash'; echo "# GPUS: $G"; echo "# WHERE: $W"; [ "$AF" != - ] && echo "# AFTER: $AF"; echo "# MEM_GB: $MEM"
    echo "# LTX-2.5 (full-PACO re-run). Re-entrant: extraction skips DONE parts/keys; readouts skip DONE outputs."
    echo 'set -uo pipefail'; echo "$ENV"; echo 'echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"'
    printf '%s\n' "$@"; } > $f
  chmod +x $f
}
PEXT='extract ltxfb_v2f:all paco_material $FEAT/all --part 0/8 || exit 1   # no-op once merged'
MEXT='extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part 0/2 || exit 1   # no-op once merged'

mk 10 ext_all_mass 1 any 60 - \
  'extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part 0/2 && extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part 1/2'
P8=""; for i in $(seq 0 7); do
  mk 10 ext_all_paco_p${i}of8 1 batch 110 - "extract ltxfb_v2f:all paco_material \$FEAT/all --part $i/8"
  P8+="${P8:+,}ltx25_ext_all_paco_p${i}of8"; done

mk 20 ro_v2f_mass 1 any 40 ltx25_ext_all_mass "$MEXT" \
  'mkview view_v2f mass136 $(v2fkeys mass) || exit 1' \
  'readout mass $FEAT/view_v2f $RES/v2f_mass $RES/v2f_mass/heads/frozen_mass || exit 1' \
  'act diffusion_encoder; python $LC/compare.py mass_v2f'
for V in repro full; do
  FB="true  # fallback OFF = original rule, old subset"; [ $V = full ] && FB='export LTX_ZERO_HARD_FALLBACK=max_cover LTX_FB_REPORT=$RES/v2f_paco_full/fallback'
  mk 20 ro_v2f_paco_$V 1 any 60 $P8 "$PEXT" \
    'mkview view_v2f paco_material $(v2fkeys paco) || exit 1' "$FB" \
    "readout paco \$FEAT/view_v2f \$RES/v2f_paco_$V \$RES/v2f_paco_$V/heads/frozen_R0R1R3 || exit 1" \
    "act diffusion_encoder; python \$LC/compare.py paco_v2f --variant $V"
done
mk 20 ro_v2f_paco_valid4 1 any 60 $P8 "$PEXT" \
  'mkview view_v2f paco_material $(v2fkeys paco) || exit 1' \
  '# >= 4 hard patches sensitivity table: original rule, NO fallback; same frozen readout command as the earlier >= 4 hard patches run' \
  'readout paco $FEAT/view_v2f $RES/v2f_paco_valid4 $RES/v2f_paco_valid4/heads/frozen_R3 --union ${MATERIAL_MASK_DIR}/material_invalid_union_v2_valid4.json --min-hard 4 --final-readouts R3 || exit 1' \
  'act diffusion_encoder; python $LC/compare.py paco_v2f_valid4'
SH=""; for i in $(seq 0 9); do
  mk 21 mlp_v1mass_s${i}of10 1 any 12 ltx25_ro_v2f_mass \
    "act diffusion_encoder; export PYTHONPATH=\$C/src; cd \$RUN/ltx/wd && python \$LC/mass_mlp_v2f.py --model \$M --features-root \$FEAT/all --ridge-root \$RES/v2f_mass --out-root \$RES/mlp_mass_v1 --fold-shard $i/10"
  SH+="${SH:+,}ltx25_mlp_v1mass_s${i}of10"; done
mk 22 mlp_v1mass_heads 1 any 16 $SH \
  'act diffusion_encoder; export PYTHONPATH=$C/src MM1_RESULTS=$RES/mlp_mass_v1 MM1_HEADS=$RES/mlp_mass_v1/heads/mass_mlp MM1_FEAT=$FEAT/all' \
  'ls $RES/mlp_mass_v1/ltx25_22b__*/a_summary.json || { echo "a_summary.json missing (shard assembly did not run)"; exit 1; }' \
  'cd $RUN/ltx/wd && python $LC/mass_mlp_heads.py --model $M --item full_paco || exit 1' \
  'python $LC/compare.py mass_mlp_v1'
mk 21 mlp_v2f_paco_repro 1 any 30 ltx25_ro_v2f_paco_repro \
  'act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/mlp_v2f_paco_repro/results/paco_material MM_LOCKS_ROOT=$RES/mlp_v2f_paco_repro' \
  'cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys L29_s0.420 || exit 1' \
  'python $LC/compare.py mlp_v2f_paco --variant repro'
mk 21 mlp_v2f_paco_full 1 any 30 ltx25_ro_v2f_paco_full \
  'act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/mlp_v2f_paco_full/results/paco_material MM_LOCKS_ROOT=$RES/mlp_v2f_paco_full LTX_ZERO_HARD_FALLBACK=max_cover' \
  'K=$(python3 -c "import json;print(json.load(open(\"$RES/v2f_paco_full/material/paco/ltx25_22b/selected.json\"))[\"selected_key\"])") || exit 1; echo "selected key $K"' \
  'cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys $K || exit 1' \
  'python $LC/compare.py mlp_v2f_paco --variant full'

LWM='export LW_T2=$RES/lw_mass; LR=$RES/lw_mass/results/abo_mass/ltx25_22b'
MSEL='S=$(selected_sigma $RES/v2f_mass/mass136/ltx25_22b/selected.json) || exit 1; echo "mass selected sigma $S"'
mk 21 ro_lw_mass_ridge 1 any 40 ltx25_ro_v2f_mass "$MSEL" "$LWM" \
  'mkview view_lw_s$S mass136 $(lwkeys $S) || exit 1' \
  'readout mass $FEAT/view_lw_s$S $LR/ridge $LR/heads/ridge || exit 1' \
  'act diffusion_encoder; python $LC/compare.py lw_mass_ridge'
G=""; for g in 0 1 2 3 4 5; do a=$((g*8+1)); b=$((g*8+8))
  mk 21 mlp_lw_mass_id_g$g 1 any 10 ltx25_ro_v2f_mass "$MSEL" "$LWM" \
    "K=\$(python3 -c \"print(','.join(f'L{l}_s\$S' for l in range($a,$((b+1)))))\")" \
    'act diffusion_encoder; export PYTHONPATH=$C/src; cd $RUN/ltx/wd && python $LC/lw/mass_mlp_lw.py --model $M --keys $K --folds in_domain --features-root $FEAT/all --out-root $RES/lw_mass/results/abo_mass'
  G+="${G:+,}ltx25_mlp_lw_mass_id_g$g"; done
mk 22 mlp_lw_mass_loco_best 1 any 14 $G "$LWM" \
  'act diffusion_encoder; export PYTHONPATH=$C/src; cd $RUN/ltx/wd; K=$(python $LC/lw/mass_select_best.py $M) || exit 1; echo "best $K"' \
  'python $LC/lw/mass_mlp_lw.py --model $M --keys $K --folds all --features-root $FEAT/all --out-root $RES/lw_mass/results/abo_mass || exit 1' \
  'date "+%F %T" > $LR/MLP_FULL_BEST_DONE'
mk 21 mlp_lw_mass_anchor_full 1 any 14 ltx25_ext_all_mass "$LWM" \
  'act diffusion_encoder; export PYTHONPATH=$C/src; cd $RUN/ltx/wd && python $LC/lw/mass_mlp_lw.py --model $M --keys L29_s0.420 --folds all --features-root $FEAT/all --out-root $RES/lw_mass/results/abo_mass'
mk 23 cmp_lw_mass_mlp 0 any 4 ltx25_mlp_lw_mass_loco_best,ltx25_mlp_lw_mass_anchor_full \
  'act diffusion_encoder; python $LC/compare.py lw_mass_mlp'
mk 21 ro_lw_paco_repro 1 any 60 $P8 "$PEXT" \
  'PR=$RES/lw_paco_repro/results/paco_material/ltx25_22b' \
  'mkview view_lw_s0.420 paco_material $(lwkeys 0.420) || exit 1' \
  'readout paco $FEAT/view_lw_s0.420 $PR/frozen $PR/heads/frozen_R0R1R3 || exit 1' \
  'act diffusion_encoder; python $LC/compare.py lw_paco --variant repro'
mk 22 mlp_lw_paco_repro 1 any 30 ltx25_ro_lw_paco_repro \
  'act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/lw_paco_repro/results/paco_material MM_LOCKS_ROOT=$RES/lw_paco_repro' \
  'cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys L29_s0.420,L31_s0.420 || exit 1' \
  'python $LC/compare.py lw_paco_mlp --variant repro'
SEL='S=$(selected_sigma $RES/v2f_paco_full/material/paco/ltx25_22b/selected.json) || exit 1; echo "full-set selected sigma $S"'
mk 23 ro_lw_paco_full 1 any 60 ltx25_ro_v2f_paco_full "$SEL" \
  'export LTX_ZERO_HARD_FALLBACK=max_cover LTX_FB_REPORT=$RES/lw_paco_full/fallback; PR=$RES/lw_paco_full/results/paco_material/ltx25_22b' \
  'echo "$S" > $RES/lw_paco_full_SIGMA' \
  'mkview view_lw_s$S paco_material $(lwkeys $S) || exit 1' \
  'readout paco $FEAT/view_lw_s$S $PR/frozen $PR/heads/frozen_R0R1R3 || exit 1' \
  'act diffusion_encoder; python $LC/compare.py lw_paco --variant full || exit 1' \
  'if [ "$S" != 0.420 ]; then echo "sigma differs from the previous round: extra full-set LDA/logistic/cosine readout at 0.420 for continuity"; export LTX_FB_REPORT=$RES/lw_paco_full_s0.420/fallback; PR2=$RES/lw_paco_full_s0.420/results/paco_material/ltx25_22b; mkview view_lw_s0.420 paco_material $(lwkeys 0.420) || exit 1; readout paco $FEAT/view_lw_s0.420 $PR2/frozen $PR2/heads/frozen_R0R1R3 || exit 1; fi'
GG=""; for g in $(seq 0 11); do a=$((g*4+1)); b=$((g*4+4))
  mk 24 mlp_lw_paco_full_g$g 1 any 30 ltx25_ro_v2f_paco_full "$SEL" \
    'act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/lw_paco_full/results/paco_material MM_LOCKS_ROOT=$RES/lw_paco_full LTX_ZERO_HARD_FALLBACK=max_cover' \
    "K=\$(python3 -c \"print(','.join(f'L{l}_s\$S' for l in range($a,$((b+1)))))\")" \
    'cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys $K'
  GG+="${GG:+,}ltx25_mlp_lw_paco_full_g$g"; done
mk 25 cmp_lw_paco_mlp_full 0 any 8 $GG 'act diffusion_encoder; python $LC/compare.py lw_paco_mlp --variant full'

ALL=ltx25_ro_v2f_mass,ltx25_ro_v2f_paco_repro,ltx25_ro_v2f_paco_full,ltx25_ro_v2f_paco_valid4,ltx25_mlp_v1mass_heads,ltx25_mlp_v2f_paco_repro,ltx25_mlp_v2f_paco_full,ltx25_ro_lw_mass_ridge,ltx25_cmp_lw_mass_mlp,ltx25_ro_lw_paco_repro,ltx25_mlp_lw_paco_repro,ltx25_ro_lw_paco_full,ltx25_cmp_lw_paco_mlp_full
mk 40 check_all 1 any 16 $ALL 'act diffusion_encoder; python $LC/check_all.py'
mk 41 supp_tables 1 any 30 ltx25_check_all 'act diffusion_encoder; python $LC/supp_tables.py'
mk 90 clean_features 0 any 2 ltx25_check_all,ltx25_supp_tables 'bash $LC/clean_features.sh'
ls $S | wc -l
