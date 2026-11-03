#!/usr/bin/env python3
"""Finish evaluation steps 2 and 3 on this machine instead of in Colab.

Everything these two steps need is already here: the checkpoints, the CAMUS
set, and the same pinned-determinism path. The original native-resolution EF
pass was run here too (``results/yolo/ef_pinned_run.log``, four groups, 32
models, ~3.5 min each), so the timing is measured rather than guessed.

Step 1 (``evaluate_all_models.py``) is deliberately NOT offered here. It
rewrites ``evaluation_results.json`` from scratch, which erases the per-patient
arrays step 3 injects into that same file, and it is already done for every
group. Re-running it is pure loss.

Both steps resume: a group whose products are complete is skipped, so an
interrupted run costs one group, not the whole pass.

Order matters. Step 3 must follow step 1, never precede it, for the reason
above. Step 2 writes its own file and is independent of both.

SSM groups (r4*, r5*) need the Mamba CUDA fast path, which on this machine
exists only under WSL -- see ``.venv-wsl``. Without it the fallback is roughly
100x slower, silently. Run this under WSL for those groups, or pass
--sessions to restrict it to the convolutional ones.

Usage
-----
    # what would run, and the time it would take
    python scripts/finish_eval_local.py --dry-run

    # EF, then injection, then the audit
    python scripts/finish_eval_local.py --steps 2 3 --check

    # just the baselines and widened controls (no Mamba kernels needed)
    python scripts/finish_eval_local.py --steps 2 3 \
        --sessions r1_canonical r2_seed1 r2_seed2 r3_param_matched \
                   r3b_param_matched_bf16
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_check import SESSIONS, final_check  # noqa: E402

# Measured on this machine, WSL, --pin full: 110.9 min for 32 models over four
# groups (3.8 / 3.1 / 3.7 / 3.4 min per model). Step 3 does two inference
# passes but no HD95/ASSD distance transforms, so it is lighter.
MIN_PER_MODEL = {2: 3.5, 3: 2.0}


def _finished(group: Path):
    """The models a group's own ledger calls finished."""
    ar = group / 'all_results.json'
    if not ar.exists():
        return set()
    try:
        return {m['display_name'] for m in json.loads(ar.read_text())
                if 'error' not in m}
    except (OSError, json.JSONDecodeError, KeyError):
        return set()


def _ef_complete(group: Path, verbose=True):
    """True when native-resolution EF covers every finished model.

    eval_baseline_ef.py writes its JSON once, after the last model, so a group
    is all-or-nothing. Completeness is judged against the ledger rather than
    against the directories on disk: a diverged or abandoned directory still
    holds a best_model.pth, so a directory scan would mark such a group
    permanently incomplete and re-run it on every pass.
    """
    f = group / 'baseline_ef_native.json'
    want = _finished(group)
    if not f.exists() or not want:
        return False
    try:
        have = {k for k in json.loads(f.read_text()) if not k.startswith('_')}
    except (OSError, json.JSONDecodeError):
        return False
    missing = sorted(want - have)
    if missing and verbose:
        print(f'  {group.name}: EF has {len(have & want)}/{len(want)}, '
              f'missing {missing[:3]}{" ..." if len(missing) > 3 else ""}')
    return not missing


def _inject_complete(group: Path, out: Path, verbose=True):
    """True when every finished model carries its injected EF block.

    Unlike step 2 this writes incrementally, so completeness is judged from the
    products themselves: a non-empty ``ef_metrics`` per finished model, and the
    four session_out files. A group repaired by re-running step 1 reappears
    here, because step 1 rewrites the file these arrays live in.
    """
    ev = group / 'evaluation' / 'evaluation_results.json'
    want = _finished(group)
    if not ev.exists() or not want:
        return False
    if not out.exists() or len(list(out.glob('*'))) < 4:
        return False
    try:
        res = json.loads(ev.read_text()).get('results', {})
    except (OSError, json.JSONDecodeError):
        return False
    missing = sorted(n for n in want if not (res.get(n) or {}).get('ef_metrics'))
    if missing and verbose:
        print(f'  {group.name}: injected {len(want) - len(missing)}/{len(want)}'
              f', missing {missing[:3]}{" ..." if len(missing) > 3 else ""}')
    return not missing


def plan(results: Path, sessions, steps, verbose=True):
    """[(step, group_name, n_models)] for the work that is not already done."""
    todo = []
    for s in sessions:
        d = results / s
        if not d.exists():
            if verbose:
                print(f'  {s}: not present, skipping')
            continue
        n = len(_finished(d))
        if 2 in steps and not _ef_complete(d, verbose):
            todo.append((2, s, n))
        if 3 in steps and not _inject_complete(
                d, results / 'session_out' / s, verbose):
            todo.append((3, s, n))
    return todo


def run(cmd):
    print('  $', ' '.join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd).returncode


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results_dir', default='results_revision')
    ap.add_argument('--data_dir', default='data/CAMUS')
    ap.add_argument('--sessions', nargs='*', default=SESSIONS)
    ap.add_argument('--steps', nargs='*', type=int, default=[2, 3],
                    choices=[2, 3])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pin', default='full',
                    help='determinism mode for the EF pass (default: full)')
    ap.add_argument('--batch_size', type=int, default=8,
                    help='step-3 batch size; lower it if a model runs out of '
                         'memory (eval-mode BN, so results do not change)')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the plan and the estimate, run nothing')
    ap.add_argument('--check', action='store_true',
                    help='run the full audit afterwards')
    a = ap.parse_args()

    results, data = Path(a.results_dir), Path(a.data_dir)
    if not results.is_dir():
        sys.exit(f'no results dir: {results}')
    if not data.is_dir():
        sys.exit(f'no data dir: {data}')

    print(f'results {results}  data {data}  python {sys.executable}')
    print()
    todo = plan(results, a.sessions, set(a.steps))
    if not todo:
        print('\nnothing to do -- steps 2 and 3 are complete for every group')
        if a.check:
            print()
            final_check(results, a.sessions)
        return

    print()
    est = sum(n * MIN_PER_MODEL[st] for st, _, n in todo)
    for st, s, n in todo:
        print(f'  step {st}  {s:<26} {n:>3} models  '
              f'~{n * MIN_PER_MODEL[st] / 60:.1f} h')
    print(f'\n{len(todo)} group-step(s), '
          f'{sum(n for _, _, n in todo)} model-passes, ~{est / 60:.1f} h')

    if a.dry_run:
        print('\ndry run -- nothing executed')
        return

    print()
    t0 = time.time()
    failures = []
    for st, s, n in todo:
        d = results / s
        print(f'--- step {st}: {s} ({n} models) ---', flush=True)
        t = time.time()
        if st == 2:
            rc = run([sys.executable, 'scripts/yolo/eval_baseline_ef.py',
                      '--checkpoint-dir', d, '--data-dir', data,
                      '--device', a.device, '--pin', a.pin,
                      '--out', d / 'baseline_ef_native.json'])
        else:
            rc = run([sys.executable, 'scripts/colab_session.py',
                      '--checkpoint_dir', d, '--data_dir', data,
                      '--device', a.device,
                      '--batch_size', str(a.batch_size),
                      '--out_dir', results / 'session_out' / s])
        mins = (time.time() - t) / 60
        if rc:
            failures.append((st, s, rc))
            print(f'  FAILED rc={rc} after {mins:.1f} min', flush=True)
        else:
            print(f'  done in {mins:.1f} min ({mins / max(n, 1):.1f} '
                  f'min/model)', flush=True)

    print(f'\ntotal {(time.time() - t0) / 60:.1f} min')
    if failures:
        for st, s, rc in failures:
            print(f'  step {st} {s}: rc={rc}')
        print('re-run this script to retry only what is still incomplete')

    if a.check:
        print()
        final_check(results, a.sessions)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
