"""Run a Colab notebook on a Linux machine, cell by cell, before spending Colab compute on it.

Executes every code cell in order with IPython, so `!` shell lines and `%` magics behave as on Colab.
Colab-only pieces are replaced:

  - google.colab is stubbed, so drive.mount() does nothing;
  - /content/mamba, /content/results and the Drive folders are mapped to local paths;
  - pip installs are skipped (check them separately with pip's --dry-run);
  - EPOCHS is lowered, so the whole programme runs in hours instead of days.

Stops at the first failing cell and writes a report.

Usage (from WSL, in a fresh clone of the branch Colab will use):
    python scripts/validate_colab_notebook.py colab_paper_a_fixed.ipynb \
        --repo ~/validate/mamba --camus /mnt/d/Papers/Paper1/data/CAMUS --work ~/validate/work --epochs 1
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path


def stub_colab(where: Path) -> None:
    pkg = where / 'google' / 'colab'
    pkg.mkdir(parents=True, exist_ok=True)
    (where / 'google' / '__init__.py').write_text('')
    (pkg / '__init__.py').write_text(
        'class _Drive:\n'
        '    def mount(self, *a, **k):\n'
        '        print("[validate] drive.mount skipped")\n'
        'drive = _Drive()\n')
    sys.path.insert(0, str(where))


def adapt(src: str, a) -> tuple:
    """Return (source to run, note) for one cell; source None means skip the cell."""
    if 'pip install -q {TORCH_SPEC}' in src:
        return None, 'skipped: Colab torch install'
    if re.search(r'^\s*!pip install', src, re.M) and 'git clone' not in src:
        return None, 'skipped: pip install'
    out = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith('!pip install') or s.startswith("!grep -viE '^(torch"):
            continue
        out.append(line)
    src = '\n'.join(out)
    work = Path(a.work)
    for old, new in (('/content/drive/MyDrive/CAMUS_public/database_nifti/', a.camus.rstrip('/') + '/'),
                     ('/content/drive/MyDrive/Paper1/results_fixed', str(work / 'drive_results')),
                     ('/content/drive/MyDrive', str(work / 'drive')),
                     ('/content/results', str(work / 'results')),
                     ('/content/mamba', a.repo)):
        src = src.replace(old, new)
    src = re.sub(r'^EPOCHS(\s*)=\s*\d+', rf'EPOCHS\1= {a.epochs}', src, flags=re.M)
    if a.ef_patients:  # scores only a few patients' EF, which is slow on 1-epoch masks
        # Only in shell commands: a plain string naming the script (e.g. a flag-check list) must stay a path.
        src = '\n'.join(l.replace('scripts/yolo/eval_baseline_ef.py',
                                  f'scripts/yolo/eval_baseline_ef.py --patients {a.ef_patients}')
                        if l.lstrip().startswith('!') else l for l in src.splitlines())
    if a.workers:
        src = re.sub(r'^NUM_WORKERS(\s*)=\s*\d+', rf'NUM_WORKERS\1= {a.workers}', src, flags=re.M)
    for assignment in a.set:  # e.g. POSITION_MODELS=['mamba_unet_v1'] to sample a long group
        name, value = assignment.split('=', 1)
        src = re.sub(rf'^{re.escape(name)}(\s*)=.*$', lambda m: f'{name}{m.group(1)}= {value}', src, flags=re.M)
    return src, ''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook')
    ap.add_argument('--repo', required=True, help='fresh clone of the branch Colab will check out')
    ap.add_argument('--camus', required=True, help='local folder of CAMUS patient folders')
    ap.add_argument('--work', required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--start', type=int, default=0, help='first code cell to run (to resume)')
    ap.add_argument('--workers', type=int, default=None, help='override NUM_WORKERS (less memory)')
    ap.add_argument('--ef-patients', type=int, default=None,
                    help='score EF on only the first N patients (the Simpson step is very slow on '
                         'the ragged masks of 1-epoch models)')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                    help='replace a top-level assignment in any cell, e.g. --set "POSITION_MODELS=[\'mamba_unet_v1\']"')
    ap.add_argument('--skip', type=int, nargs='*', default=[],
                    help='code cells already validated and not needed by later cells (e.g. the preflight and '
                         'fix check), skipped when resuming. Training cells can be re-run: finished models are '
                         'skipped by --resume in seconds.')
    a = ap.parse_args()
    a.repo = str(Path(a.repo).expanduser().resolve())
    a.work = str(Path(a.work).expanduser().resolve())
    Path(a.work).mkdir(parents=True, exist_ok=True)
    stub_colab(Path(a.work) / 'stubs')

    from IPython.core.interactiveshell import InteractiveShell
    shell = InteractiveShell.instance()
    # On Colab a failing `!command` does not fail its cell, so a crashed script can go unnoticed for
    # hours. Here any non-zero exit stops the run.
    _system = shell.system

    def strict_system(cmd):
        _system(cmd)
        code = shell.user_ns.get('_exit_code', 0)
        if code:
            raise RuntimeError(f'shell command exited with {code}: {cmd[:200]}')
    shell.system = strict_system
    nb = json.loads(Path(a.notebook).read_text(encoding='utf-8'))
    report = []
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    status = 0
    for k, cell in enumerate(code_cells):
        if k < a.start:
            continue
        if k in a.skip:
            print(f'\n=== cell {k}: skipped (--skip, validated earlier)', flush=True)
            report.append({'cell': k, 'status': 'skipped', 'note': 'validated earlier'})
            continue
        src, note = adapt(''.join(cell['source']), a)
        first = ''.join(cell['source']).strip().splitlines()[0][:70] if cell['source'] else ''
        if src is None:
            print(f'\n=== cell {k}: {note} | {first}', flush=True)
            report.append({'cell': k, 'status': 'skipped', 'note': note, 'first_line': first})
            continue
        print(f'\n=== cell {k}: running | {first}', flush=True)
        t0 = time.time()
        r = shell.run_cell(src, store_history=False)
        dt = round(time.time() - t0, 1)
        ok = r.success
        report.append({'cell': k, 'status': 'ok' if ok else 'FAILED', 'seconds': dt, 'first_line': first,
                       'error': repr(r.error_in_exec or r.error_before_exec) if not ok else None})
        print(f'=== cell {k}: {"ok" if ok else "FAILED"} in {dt}s', flush=True)
        if not ok:
            status = 1
            break
    Path(a.work, 'validation_report.json').write_text(json.dumps(report, indent=1))
    print('\nREPORT', json.dumps([(r['cell'], r['status'], r.get('seconds')) for r in report]))
    return status


if __name__ == '__main__':
    sys.exit(main())
