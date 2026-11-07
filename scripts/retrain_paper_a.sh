#!/usr/bin/env bash
# Retrain Paper A's 19 models with the 2026-11-07 fixes, then evaluate them.
#
#   bash scripts/retrain_paper_a.sh            # everything: train, then evaluate
#   bash scripts/retrain_paper_a.sh train      # training only
#   bash scripts/retrain_paper_a.sh evaluate   # evaluation only, after training
#
# Safe to re-run after a crash, reboot or sleep: --resume skips finished models and continues an
# interrupted one from its last 5-epoch save. Results go to results_fixed/, laid out like results_revision/,
# so the old results stay untouched. Keep the laptop plugged in and stop it sleeping: one DeepLabV3+ epoch
# stalled for 9 hours when it slept.
#
# Order puts the quick models first, so the leaderboard can be read after about 2 days while the two slow
# ones finish. DenseContextU-Net (and possibly FPN-UNet) does not fit at batch 8 in 8 GB: on this laptop the
# trainer falls back to micro-batches with gradient accumulation, a protocol deviation that must be stated.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results_fixed
DATA=data/CAMUS
COMMON=(--data_dir "$DATA" --output_dir "$OUT" --epochs 100 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
        --scheduler cosine --early_stopping 0 --pin full --mixed_precision --img_size 256 --skip_benchmark
        --num_workers 4 --resume --resume_every 5)
STEP=${1:-all}
mkdir -p "$OUT/logs"

train() {  # train <exp_name> <seed> <models...>
    local exp=$1 seed=$2; shift 2
    echo "== $(date '+%F %T') training $exp (seed $seed): $*"
    python scripts/train_all_models.py --exp_name "$exp" --seed "$seed" --models "$@" "${COMMON[@]}" \
        2>&1 | tee -a "$OUT/logs/$exp.log" | grep --line-buffered -E "^Training:|Epoch [0-9]+/100 \||Traceback|Error" || true
}

if [[ $STEP == all || $STEP == train ]]; then
    # About 32 h: the seven quick models at seed 42.
    train r1_canonical 42 unet_resnet nnunet deeplab_v3 unet_v1 unet_v2 transunet swin_unet
    # About 41 h: the seed replicates of the five seeded architectures.
    train r2_seed1 1 nnunet deeplab_v3 transunet unet_resnet unet_v1
    train r2_seed2 2 nnunet deeplab_v3 transunet unet_resnet unet_v1
    # About 73 h: the two slow models. If FP16 overflows, the divergence guard stops FPN-UNet; then rerun it
    # with: python scripts/train_all_models.py --exp_name r1_canonical --seed 42 --models fpn --amp_dtype bfloat16 ...
    train r1_canonical 42 fpn dense_context_unet
fi

if [[ $STEP == all || $STEP == evaluate ]]; then
    echo "== $(date '+%F %T') evaluating"
    for run in r1_canonical r2_seed1 r2_seed2; do
        python scripts/evaluate_all_models.py --checkpoint_dir "$OUT/$run" --data_dir "$DATA" --pin full
        python scripts/yolo/eval_baseline_ef.py --checkpoint-dir "$OUT/$run" --data-dir "$DATA" \
            --out "$OUT/$run/baseline_ef_native.json"
    done
    export PAPER_A_RESULTS="$PWD/$OUT"
    python scripts/paper_a_evidence.py --part dataset
    python scripts/paper_a_evidence.py --part boundary
    python scripts/paper_a_evidence.py --part fullhd
    python scripts/paper_a_evidence.py --part qualitative
    # Efficiency on this GPU for all nine, so Table 6 does not mix GPUs (TransUNet's architecture changed).
    python scripts/benchmark.py --models unet unet_v2 unet_resnet deeplab_v3 nnunet dense_context_unet swin_unet transunet fpn \
        --output results/benchmark_efficiency_fixed.csv
    echo "== $(date '+%F %T') done. Tables and text are regenerated next (see PROJECT_CHECKPOINT.md, phase 3)."
fi
