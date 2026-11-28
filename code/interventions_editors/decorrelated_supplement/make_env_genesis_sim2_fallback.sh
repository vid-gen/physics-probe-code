#!/bin/bash
set -e
source ~/miniforge3/etc/profile.d/conda.sh
conda create -y -q -n genesis_sim2 --clone diffusion_encoder > /dev/null
conda activate genesis_sim2
pip install -q genesis-world==1.3.3
python -c "import genesis, torch; print('genesis', genesis.__version__, 'torch', torch.__version__)"
echo ENV_DONE
