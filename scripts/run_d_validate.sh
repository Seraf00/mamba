#!/bin/bash
cd ~/validate/mamba_d
export PATH=/mnt/d/Papers/Paper1/.venv-wsl/bin:$PATH
/mnt/d/Papers/Paper1/.venv-wsl/bin/python scripts/validate_colab_notebook.py /mnt/d/Papers/Paper1/colab_paper_d_fixed.ipynb \
  --repo ~/validate/mamba_d --camus /mnt/d/Papers/Paper1/data/CAMUS --work ~/validate/work_d \
  --epochs 1 --workers 4 --skip 3 4 11 12 --start 5 --ef-patients 3 --set "POSITION_MODELS=['mamba_unet_v1']" >> ~/validate/work_d/run.log 2>&1
echo "validator exit $?"
grep -E "^=== cell|REPORT" ~/validate/work_d/run.log | tail -40
