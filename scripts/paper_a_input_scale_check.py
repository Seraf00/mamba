"""Does the input-scaling defect change Paper A's results? Compare the r7_input_scale retrains against seed variation.

The r7 models were trained and must be evaluated with ``max_pixel_value=1.0`` in data/transforms.py, so inputs span
[-1, 1]; every other run used the default 255 and saw about [-1, -0.992]. Run after
evaluate_all_models.py and eval_baseline_ef.py have written r7_input_scale's evaluation and EF files.

Usage: python scripts/paper_a_input_scale_check.py
"""
import json
from pathlib import Path

import numpy as np

REV = Path(__file__).resolve().parents[1] / 'results_revision'
MODELS = ('nnunet', 'unet_resnet', 'deeplab_v3')
SEEDS = ('r1_canonical', 'r2_seed1', 'r2_seed2')


def metrics(run, m):
    e = json.loads((REV / run / 'evaluation' / 'evaluation_results.json').read_text())['results'][m]
    f = json.loads((REV / run / 'baseline_ef_native.json').read_text())[m]
    return {'dice': e['dice_mean'], 'hd95': e['hd95_mean'], 'ef_mae': f['ef_mae'], 'dice_frames': e['per_sample_dice']}


def main():
    from scipy.stats import wilcoxon
    report = {}
    for m in MODELS:
        seeds = [metrics(r, m) for r in SEEDS]
        new = metrics('r7_input_scale', m)
        row = {}
        for k in ('dice', 'hd95', 'ef_mae'):
            v = [s[k] for s in seeds]
            lo, hi = min(v), max(v)
            row[k] = {'fixed': new[k], 'seed42': v[0], 'seed_range': [lo, hi], 'change_vs_seed42': new[k] - v[0],
                      'outside_seed_range': not (lo <= new[k] <= hi)}
        a = np.asarray(new['dice_frames']).reshape(-1, 4).mean(1)
        b = np.asarray(seeds[0]['dice_frames']).reshape(-1, 4).mean(1)
        row['dice_patient_wilcoxon_p_vs_seed42'] = float(wilcoxon(a, b).pvalue)
        report[m] = row
        print(m)
        for k in ('dice', 'hd95', 'ef_mae'):
            r = row[k]
            print(f"  {k:7s} fixed {r['fixed']:.4f}  seed42 {r['seed42']:.4f}  seeds [{r['seed_range'][0]:.4f}, "
                  f"{r['seed_range'][1]:.4f}]  change {r['change_vs_seed42']:+.4f}  "
                  f"{'OUTSIDE seed range' if r['outside_seed_range'] else 'within seed range'}")
        print(f"  patient-level Wilcoxon on Dice vs seed 42: p = {row['dice_patient_wilcoxon_p_vs_seed42']:.3g}")
    order_old = sorted(MODELS, key=lambda m: -metrics('r1_canonical', m)['dice'])
    order_new = sorted(MODELS, key=lambda m: -report[m]['dice']['fixed'])
    report['dice_order_seed42'] = order_old
    report['dice_order_fixed'] = order_new
    print('Dice order, seed 42:', order_old, '| fixed inputs:', order_new)
    (REV / 'paper_a_review' / 'input_scale_check.json').write_text(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    main()
