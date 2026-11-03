#!/usr/bin/env python3
"""Audit every revision group after evaluation. Reports; changes nothing.

Single source for the audit, used by the Colab notebook and by
``finish_eval_local.py``. Per group it verifies:

  * the training ledger -- finished vs failed, and the amp_dtype mix, so a
    precision deviation is visible rather than buried;
  * a ``results.json`` on disk for every finished model;
  * that no training log went non-finite (this is what would have caught the
    dead ``r1_canonical/fpn`` run three weeks earlier);
  * that the evaluation covers exactly the finished set -- nothing missing,
    nothing extra, no error stubs;
  * that *every* model carries an injected ``ef_metrics`` block;
  * no good-mask-but-degenerate-metric;
  * that EF covers the same set with nothing skipped and nothing non-finite;
  * that ``session_out/<group>`` holds its four products.
"""

import argparse
import csv
import json
import math
from pathlib import Path

SESSIONS = ['r1_canonical', 'r2_seed1', 'r2_seed2', 'r3_param_matched',
            'r3b_param_matched_bf16', 'r4_ssm_batch8', 'r4b_ssm_bf16',
            'r5_position', 'r5b_position_bf16', 'r6_swin_replicate_bf16']


def final_check(results_dir, sessions=SESSIONS, session_out=None):
    root = Path(results_dir)
    sess_out = Path(session_out) if session_out else root / 'session_out'
    total_problems = 0

    for s in sessions:
        d = root / s
        if not d.exists():
            print(f'{s:<26} not present')
            continue

        problems = []
        ar = d / 'all_results.json'
        if not ar.exists():
            print(f'{s:<26} FAIL  no all_results.json')
            total_problems += 1
            continue
        recs = json.loads(ar.read_text())
        done = {r['display_name']: r for r in recs if 'error' not in r}
        failed = [r['display_name'] for r in recs if 'error' in r]

        # 1. every finished model has its own result, and no log went non-finite
        nan_arms, missing_res = [], []
        for name in done:
            if not (d / name / 'results.json').exists():
                missing_res.append(name)
                continue
            log = d / name / 'training_log.csv'
            if log.exists():
                try:
                    rows = list(csv.DictReader(log.open()))
                except Exception:
                    rows = []
                if any((r.get('val_loss') or '').strip().lower()
                       in ('nan', 'inf', '-inf') for r in rows):
                    nan_arms.append(name)
        if missing_res:
            problems.append(f'no results.json: {missing_res[:4]}')
        if nan_arms:
            problems.append(f'NaN training log: {nan_arms[:4]}')

        # 2. evaluation: coverage, stubs, injection, degenerate metrics
        ev = d / 'evaluation' / 'evaluation_results.json'
        ev_dice = {}
        if not ev.exists():
            problems.append('no evaluation_results.json')
        else:
            j = json.loads(ev.read_text())
            res = j.get('results', {})
            ev_dice = {k: v.get('dice_mean') for k, v in res.items()
                       if isinstance(v, dict)}
            if j.get('split') != 'test':
                problems.append(f"split is {j.get('split')!r}, not 'test'")
            stubs = [k for k, v in res.items()
                     if isinstance(v, dict) and 'dice_mean' not in v]
            if stubs:
                problems.append(f'error stubs: {stubs[:4]}')
            miss = sorted(set(done) - set(res))
            if miss:
                problems.append(f'not evaluated: {miss[:4]}')
            extra = sorted(set(res) - set(done) - set(stubs))
            if extra:
                problems.append(f'evaluated but not finished: {extra[:4]}')
            no_ef = [k for k, v in res.items()
                     if isinstance(v, dict) and 'dice_mean' in v
                     and not v.get('ef_metrics')]
            if no_ef:
                problems.append(f'no ef_metrics injected: {len(no_ef)} model(s)')
            bad = [f"{k} {v['dice_mean']:.3f}" for k, v in res.items()
                   if isinstance(v, dict) and isinstance(v.get('dice_mean'), float)
                   and v['dice_mean'] < 0.5
                   and done.get(k, {}).get('best_val_dice', 0) > 0.8]
            if bad:
                problems.append(f'val high but test degenerate: {bad[:4]}')

        # 3. EF: coverage, skipped patients, implausible values
        ef = d / 'baseline_ef_native.json'
        if not ef.exists():
            problems.append('no baseline_ef_native.json')
        else:
            e = {k: v for k, v in json.loads(ef.read_text()).items()
                 if not k.startswith('_')}
            miss = sorted(set(done) - set(e))
            if miss:
                problems.append(f'EF missing: {miss[:4]}')
            skipped = [k for k, v in e.items() if v.get('n_skipped')]
            if skipped:
                problems.append(f'EF skipped patients: {skipped[:4]}')
            # A poor segmentation legitimately has a poor EF -- the Swin arms
            # sit near 21% MAE at Dice 0.67 and that is the result, not a bug.
            # What cannot happen is a good mask with a wrecked EF, which is the
            # signature of the r2_seed2/unet_resnet failure (Dice 0.91, EF 44).
            wild = []
            for k, v in e.items():
                mae = v.get('ef_mae')
                if not isinstance(mae, (int, float)) or not math.isfinite(mae):
                    wild.append(f'{k} non-finite')
                elif mae > 15 and (ev_dice.get(k) or 0) > 0.85:
                    wild.append(f'{k} EF {mae:.1f} at Dice {ev_dice[k]:.3f}')
            if wild:
                problems.append(f'EF inconsistent with Dice: {wild[:4]}')

        # 4. session products
        q = sess_out / s
        n = len(list(q.glob('*'))) if q.exists() else 0
        if n < 4:
            problems.append(f'session_out has {n} files, want 4')

        amps = sorted({(r.get('amp_dtype') or 'unset') for r in done.values()})
        head = (f'{s:<26} {len(done):>3} ok, {len(failed):>2} failed, '
                f'amp={"+".join(amps)}')
        if problems:
            total_problems += len(problems)
            print(f'{head}   <-- {len(problems)} PROBLEM(S)')
            for p in problems:
                print(f'      - {p}')
        else:
            print(f'{head}   PASS')

    print()
    print('ALL CLEAR' if not total_problems
          else f'{total_problems} problem(s) across the programme')
    return total_problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results_dir', default='results_revision')
    ap.add_argument('--session_out', default=None)
    ap.add_argument('--sessions', nargs='*', default=SESSIONS)
    a = ap.parse_args()
    raise SystemExit(1 if final_check(a.results_dir, a.sessions,
                                      a.session_out) else 0)


if __name__ == '__main__':
    main()
