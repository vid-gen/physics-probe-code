RUN=${OUTPUT_ROOT}
ROOT=${DATA_ROOT}
C=${PROBE_REPO}
LC=${SUPP_CODE}/ltx
FEAT=$RUN/features/ltx25_22b
RES=$RUN/results/ltx25_22b
M=ltx25_22b
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT CUBLAS_WORKSPACE_CONFIG=:4096:8
NW=${QR_NUM_WORKERS:-4}; [ "$NW" -gt 4 ] && NW=4
mkdir -p $RUN/ltx/wd
act() { source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate "$1"; }
extract() {
  local MA=$1 TK=$2 OR=$3; shift 3
  ( act ltx25_probe
    export HF_HUB_OFFLINE=1 HF_HOME=${MODEL_ROOT} HF_TOKEN_PATH=$HOME/.cache/huggingface/token PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$LC:$C/src
    cd $RUN/ltx/wd
    echo "[extract] $MA $TK -> $OR $* host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-} $(date '+%F %T')"
    /usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python $C/scripts/v2_fair/00_extract.py --model $MA --task $TK \
       --out-root $OR --num-workers $NW --progress-every 50 "$@" )
}
readout() {
  local TK=$1 FR=$2 OR=$3 HD=$4; shift 4
  local W=material; [ $TK = mass ] && W=mass
  ( act diffusion_encoder
    export LTX_KEY_VIEW=1 PYTHONPATH=$LC:$C/src V2F_SAVE_HEADS=$HD V2F_SAVE_HEADS_WHICH=$W V2F_SAVE_HEADS_TAG=$(basename $HD)
    mkdir -p $OR; cd $RUN/ltx/wd
    /usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python $LC/run_frozen_fb.py $C/scripts/v2_fair/e_r_run_readout.py \
      --tasks $TK --models $M --features-root $FR --out-root $OR --log $OR/readout_log.txt "$@" )
}
mkview() {
  local V=$1 TK=$2 KEYS=$3; local d=$FEAT/$V/$TK/$M k n
  mkdir -p $d
  for k in ${KEYS//,/ }; do
    [ -f $FEAT/all/$TK/$M/$k/DONE ] || { echo "[mkview] $TK/$k not DONE"; return 1; }
    [ -e $d/$k ] || ln -s $FEAT/all/$TK/$M/$k $d/$k
  done
  n=$(ls $d | wc -l); echo "[mkview] $V/$TK: $n keys"
}
v2fkeys() {
  python3 -c "import sys;P=['L10','L19','L29','L38','L48'];S=['0.000','0.150','0.255','0.420']+(['0.671'] if sys.argv[1]=='mass' else []);print(','.join(f'{p}_s{s}' for s in S for p in P))" $1
}
lwkeys() {
  python3 -c "import sys;print(','.join(f'L{l}_s{sys.argv[1]}' for l in range(1,49)))" $1
}
selected_sigma() {
  python3 -c "import json,sys;k=json.load(open(sys.argv[1]))['selected_key'];print(k.split('_s')[1])" "$1"
}
