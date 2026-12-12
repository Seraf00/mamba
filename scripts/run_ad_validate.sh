#!/bin/bash
# Dry run of colab_paper_a_d.ipynb in WSL: every code cell, 1 epoch, long groups sampled.
# The repo is a copy of the working tree (tracked + untracked, not ignored), so nothing has to be pushed first.
# Part A's base controls (r1, r2 seeds, with weights) are seeded as if restored from Drive.
# Usage: bash scripts/run_ad_validate.sh [ECHONET_DIR]     (a real or fake EchoNet-Dynamic folder, WSL path)
set -u
SRC=/mnt/d/Papers/Paper1
REPO=~/validate/mamba_ad
# On D: -- the WSL disk image lives on C:, which filled up on 2026-12-12 (seeded checkpoints + training output).
WORK=/mnt/d/validate_work_ad
ECHONET=${1:-None}
export PATH=$SRC/.venv-wsl/bin:$PATH

rm -rf "$REPO" "$WORK"
mkdir -p "$REPO" "$WORK/drive_results"
(cd "$SRC" && git ls-files -co --exclude-standard | grep -v '^results' | rsync -a --files-from=- . "$REPO")
# Cell 4 copies CAMUS into the repo unless 100+ items are already there; a link avoids a 14 GB copy on C:.
ln -s "$SRC/data/CAMUS" "$REPO/data/CAMUS"
for g in r1_canonical r2_seed1 r2_seed2; do
  rsync -a --exclude='last.pth' --exclude='checkpoint_epoch_*' "$SRC/results_fixed/$g" "$WORK/drive_results/"
done
cp -r "$SRC/results_fixed/paper_a_review" "$SRC/results_fixed/benchmark_efficiency.csv" "$WORK/drive_results/"
[ "$ECHONET" != None ] && ECHONET="'$ECHONET'"

cd "$REPO"
$SRC/.venv-wsl/bin/python scripts/validate_colab_notebook.py $SRC/colab_paper_a_d.ipynb \
  --repo "$REPO" --camus $SRC/data/CAMUS --work "$WORK" --epochs 1 --workers 4 --ef-patients 3 --skip 2 \
  --set "RUN_A5=False" \
  --set "FAULT_CONDITIONS=['none', 'all']" \
  --set "ECHONET_DIR=$ECHONET" \
  --set "R3_ARGS=['--models', 'unet_v1', 'transunet', '--param_matched', '--wide_only', '--param_config', f'{RESULTS_DIR}/param_config_r3.json']" \
  --set "R4_ARGS=['--models', 'mamba_unet_v1', 'mamba_transunet', '--mamba_variants', 'mamba', 'mamba2', 'vmamba']" \
  --set "POSITION_MODELS=['mamba_unet_v1', 'mamba_transunet']" \
  > "$WORK/run.log" 2>&1
echo "validator exit $?"
grep -E "^=== cell|REPORT|FAIL|Error" "$WORK/run.log" | tail -60
