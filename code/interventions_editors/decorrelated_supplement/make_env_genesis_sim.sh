#!/bin/bash
set -e
source ~/miniforge3/etc/profile.d/conda.sh
conda create -y -q -n genesis_sim python=3.12 > /dev/null
conda activate genesis_sim
pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q genesis-world==1.3.3 imageio imageio-ffmpeg
python -c "import genesis, torch; print('genesis', genesis.__version__, 'torch', torch.__version__)"
echo ENV_DONE
