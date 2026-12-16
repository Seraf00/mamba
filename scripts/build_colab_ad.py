"""Build colab_paper_a_d.ipynb: one Colab notebook with a shared setup, then PART A and PART D, kept apart.

The shared cells and every Paper D cell are taken verbatim from colab_paper_d_fixed.ipynb (validated in WSL), so
the two cannot drift; only the group lists are renamed. The Paper A cells are new.

Usage: python scripts/build_colab_ad.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = json.loads((ROOT / 'colab_paper_d_fixed.ipynb').read_text(encoding='utf-8'))
D = [''.join(c['source']) for c in SRC['cells']]
cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')})


def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n')})


def take(i, *subs):
    s = D[i]
    for old, new in subs:
        assert old in s, (i, old)
        s = s.replace(old, new)
    return s


# ---------------------------------------------------------------------------------------------------------------
md(r"""
# Paper A and Paper D: Colab runs

One notebook, two papers. Run **Section 0** at the start of every session, then **only the part you want**.
Choose **Runtime > Change runtime type > G4 (RTX PRO 6000)**, the GPU every earlier round used.

| Part | Paper | What runs | G4 time | Needs |
|---|---|---|---|---|
| **A1** | A (CNN/Transformer benchmark, CBM) | Native-grid Dice for the nine models, the qualitative figure with the *nnU-Net-style* label, and the validation-split evaluation | ~30 min | Paper A's `r1_canonical` checkpoints on Drive |
| **A2** | A | *Optional.* Seeds 1 and 2 for the four single-seed models (Swin-UNet, FPN-UNet, UNet-V2, DenseContextU-Net), so all nine have three seeds | ~12 h | nothing else |
| **A3** | A | Evaluation of A2 (test metrics, native EF, quality strata) | ~30 min | A2 |
| **A5** | A | Official nnU-Net v2 (2D) on Paper A's split: its 100-epoch variant first, then the official 1000-epoch schedule | ~1-1.5 h + ~8-14 h (estimated; nnU-Net prints its epoch time) | nothing else |
| **A6** | A | Pipeline-fault ablation: U-Net V1 and TransUNet under 7 fault conditions, then their evaluation | ~4 h | nothing else |
| **A7** | A | EchoNet-Dynamic external validation of the nine canonical models | ~30 min | EchoNet-Dynamic on Drive at `ECHONET_DIR` |
| **A8** | A | Final check of every Paper A group, then the download list | minutes | A1-A7 |
| **D0** | D (SSM study) | mamba-ssm kernels, and a check that Paper A's runs are there as base controls | ~10 min | Paper A's `r1_canonical`, `r2_seed1`, `r2_seed2` on Drive |
| **R3-R6** | D | Widened controls, SSM arms, position ablation, optional Swin replicate | ~95 h (R5 is ~45 h of it) | D0 |
| **D-eval** | D | Evaluation of R3-R6 and the efficiency profile | a few hours | R3-R6 |

Everything is written to **Drive `MyDrive/Paper1/results_fixed`**, next to Paper A's existing runs. Paper A's
new groups are called `r2b_seed1` and `r2b_seed2`, so nothing Paper D reuses (`r1_canonical`, `r2_seed1`,
`r2_seed2`) is retrained or rewritten. A part can be run on its own, in any session, and resumed after a disconnect.

**Before running:** Colab checks out branch `revision-ef-fix` from GitHub, so the current code must be pushed first.
Section 0 stops with a message if it is older than this notebook.
""")

md("---\n# Section 0. Common setup (both papers, every session)")
md("## 0.1 Environment")
code(D[2])                                   # mount Drive
code(D[3])                                   # torch pin
code(take(5) + r"""

# This notebook's Paper A cells need two script changes from 2026-12-07.
_ev = open('scripts/paper_a_evidence.py').read()
if 'nativedice' not in _ev or 'nnU-Net-style' not in _ev:
    raise RuntimeError('scripts/paper_a_evidence.py predates this notebook (no nativedice part or old figure label). '
                       f'Push branch {BRANCH}, then re-run this cell.')
# ... and the 2026-12-12 additions: official nnU-Net v2, EchoNet-Dynamic, the fault ablation, the rebuilt SSM TransUNet.
for f, marker in (('scripts/nnunet_v2/camus_nnunet.py', 'def splits'), ('scripts/echonet_external.py', 'ORIENTATIONS'), ('data/faults.py', 'transunet_init'),
                  ('models/mamba_enhanced/mamba_transunet.py', 'class _SSMViTBlock')):
    if not os.path.exists(f) or marker not in open(f).read():
        raise RuntimeError(f'{f} is missing or out of date. Push branch {BRANCH}, then re-run this cell.')
print('2026-12-12 scripts present')
""")
code(D[7])                                   # env vars
md("## 0.2 Dataset")
code(D[9])
md("## 0.3 Settings\n\nSame canonical settings as every earlier round: batch 8, 100 epochs, no early stopping, `--pin full`.")
code(take(11,
          ("import shutil\n", "import shutil, hashlib\n"),
          ("# The groups this notebook trains and evaluates. Defined here, not in the evaluation cell,\n"
           "# so that any later cell can be re-run after a reconnect.\n"
           "SESSIONS = ['r3_param_matched', 'r4_ssm_batch8', 'r5_position']\n"
           "# Paper A's groups, reused as Paper D's base controls and seed floor. Never retrained here.\n"
           "REUSED = ['r1_canonical', 'r2_seed1', 'r2_seed2']\n",
           "# The groups each part trains and evaluates. Defined here, not in the evaluation cells,\n"
           "# so that any later cell can be re-run after a reconnect.\n"
           "# Paper A's finished runs: Paper D's base controls (r1) and seed floor (r2). Never retrained here.\n"
           "REUSED = ['r1_canonical', 'r2_seed1', 'r2_seed2']\n"
           "# PART A: seeds 1 and 2 of the four architectures that were trained once (optional, A2).\n"
           "A_SEED_MODELS = ['swin_unet', 'fpn', 'unet_v2', 'dense_context_unet']\n"
           "A_SESSIONS = ['r2b_seed1', 'r2b_seed2']\n"
           "# PART A, A6: controlled pipeline-fault ablation (data/faults.py). 'none' is the corrected pipeline\n"
           "# retrained on THIS GPU, so every fault is compared with a same-hardware control.\n"
           "FAULT_CONDITIONS = ['none', 'input_scale', 'flip', 'pivot', 'soft_select', 'transunet_init', 'all']\n"
           "FAULT_MODELS = ['unet_v1', 'transunet']\n"
           "FAULT_SESSIONS = [f'r7_fault_{c}' for c in FAULT_CONDITIONS]\n"
           "# PART A, A7: EchoNet-Dynamic on Drive (FileList.csv, VolumeTracings.csv, Videos/). None = skip A7.\n"
           "ECHONET_DIR = '/content/drive/MyDrive/EchoNet-Dynamic'\n"
           "# PART A, A5: nnU-Net v2's own trainers, run in this order. nnUNetTrainer_100epochs is nnU-Net's shipped\n"
           "# 100-epoch variant (25,000 steps, close to the baselines' 20,000); nnUNetTrainer is the official 1000 epochs.\n"
           "NNUNET_TRAINERS = ['nnUNetTrainer_100epochs', 'nnUNetTrainer']\n"
           "RUN_A2 = True   # optional: seeds 1, 2 of the four single-seed models (~12 h)\n"
           "RUN_A5 = True   # official nnU-Net v2\n"
           "RUN_A6 = True   # fault ablation\n"
           "# PART D: the SSM study. Add 'r6_swin_replicate' here if you run R6.\n"
           "D_SESSIONS = ['r3_param_matched', 'r4_ssm_batch8', 'r5_position']\n")))
md("## 0.4 Helpers")
code(D[12])                                  # run_group, Drive sync, offload
_fc = D[36].rstrip()
assert _fc.endswith('final_check(RESULTS_DIR, SESSIONS)')
# The fault groups (A6) feed only the fault table: Dice/HD95/EF, no quality strata. quality=False skips that check.
for _o, _n in (("def final_check(results_dir, sessions, session_out=None):",
                "def final_check(results_dir, sessions, session_out=None, quality=True):"),
               ("        if not (sess_out / s / 'quality_stratified.json').exists():",
                "        if quality and not (sess_out / s / 'quality_stratified.json').exists():")):
    assert _fc.count(_o) == 1, _o
    _fc = _fc.replace(_o, _n)
code(D[13] + '\n\n' + _fc[:-len('final_check(RESULTS_DIR, SESSIONS)')].rstrip())   # retry + final_check
md("## 0.5 Start of every session\n\nRestore pulls earlier progress back from Drive, preflight checks the machine, "
   "and the fix check confirms that this runtime trains with the corrected code.")
code(D[15])                                  # restore
code("!python scripts/preflight_colab.py --data-dir {DATA_DIR} --results-dir {RESULTS_DIR} \\\n"
     "    --shards {NUM_SHARDS} --workers {NUM_WORKERS}")
code(D[17])                                  # audit fixes

# ---------------------------------------------------------------------------------------------------------------
md(r"""
---
---
# PART A. Paper A: the CNN/Transformer benchmark (CBM)

Paper A's main training is finished; these cells add what the review asked for. No mamba-ssm is needed.

| Cell | What | Time (measured where stated) | Output in `results_fixed/` |
|---|---|---|---|
| A1 | native-grid Dice, Figure 4, validation-split evaluation | ~30 min | `paper_a_review/`, `<group>/evaluation_val/` |
| A2 | seeds 1, 2 of four single-seed models (optional) | ~12 h | `r2b_seed1`, `r2b_seed2` |
| A3 | evaluation of A2 | ~30 min | in those folders |
| A5 | official nnU-Net v2 on Paper A's split: 100 epochs, then the official 1000 | estimated ~1-1.5 h + ~8-14 h; nnU-Net prints its epoch time | `nnunet_v2/` |
| A6 | pipeline-fault ablation, 2 models x 7 conditions | ~4 h (U-Net V1 15 min, TransUNet 25 min per run at seed 42) | `r7_fault_*` |
| A7 | EchoNet-Dynamic external validation (needs the dataset on Drive) | ~30 min | `echonet/` |
| A8 | check, then download | | |
""")
md(r"""
## A1. Native-grid Dice and the qualitative figure (~15 min)

Table 1 scores each network on its own grid (256, and 224 for Swin-UNet). This scores all nine on the native grid,
like the boundary metrics, and redraws Figure 4 with the *nnU-Net-style* label.
""")
code(r"""
# Paper A's canonical checkpoints must be here (restore_from_drive above brings them from Drive).
canon = Path(RESULTS_DIR) / 'r1_canonical'
ckpts = sorted(p.parent.name for p in canon.glob('*/best_model.pth'))
if len(ckpts) != 9:
    raise RuntimeError(f'r1_canonical has {len(ckpts)} checkpoints, want 9: {ckpts}. If its weights were offloaded '
                       'from Drive, run A1 on your PC instead (the checkpoints are in D:/Papers/Paper1/results_fixed).')
os.environ['PAPER_A_RESULTS'] = RESULTS_DIR
!python scripts/paper_a_evidence.py --part nativedice
!python scripts/paper_a_evidence.py --part qualitative
!mkdir -p {RESULTS_DIR}/paper_a_review
!cp paper/figures/fig_qualitative.* {RESULTS_DIR}/paper_a_review/
save_to_drive()
""")
md(r"""
### A1b. The same models on the validation split (test-set reuse)

Every model's checkpoint was chosen on the validation split and every analysis was then run on the 50 test patients.
This scores the same checkpoints on the 50 validation patients, so the ranking can be checked on data no analysis
was tuned on. Written to `<group>/evaluation_val/`; the test results are untouched.
""")
code(r"""
for s in REUSED + A_SESSIONS:
    d = Path(RESULTS_DIR) / s
    if not d.exists() or s in _offloaded() or not any(d.glob('*/best_model.pth')):
        print(f'skip {s} (no checkpoints here)'); continue
    !python scripts/evaluate_all_models.py --checkpoint_dir {d} --data_dir {DATA_DIR} --pin full \
        --split val --output_dir {d}/evaluation_val
save_to_drive()
""")
md(r"""
## A2 (optional). Seeds 1 and 2 for the four single-seed models (~12 h)

Swin-UNet, FPN-UNet, UNet-V2 and DenseContextU-Net were trained at seed 42 only. Measured at seed 42 on this GPU:
FPN-UNet ~2.5 h and DenseContextU-Net ~2.7 h per run, the other two ~20-25 min, so about 6 h per seed. FPN-UNet's
FP16 run diverged at seed 42; the retry cell retrains any diverged run in bfloat16 and skips the rest in seconds.
It runs when `RUN_A2 = True` in section 0.3 (the default); set it to False there to skip it.
""")
code(r"""
if RUN_A2:
    for seed in (1, 2):
        group = f'r2b_seed{seed}'
        args = ['--models', *A_SEED_MODELS, '--seed', seed]
        run_group(group, args)
        save_to_drive()
        retry_diverged_bf16(group, args)
else:
    print('A2 not requested')
""")
md(r"""
## A3. Evaluation of A2 (~30 min)

In this order: test metrics first (they write the file from scratch), then EF, then the quality strata.
""")
code(take(31, ("for s in SESSIONS:", "for s in A_SESSIONS:")))
code(take(32, ("for s in SESSIONS:", "for s in A_SESSIONS:")))
code(take(33, ("for s in SESSIONS:", "for s in A_SESSIONS:")))
md(r"""
## A5. Official nnU-Net v2 on Paper A's split

The review asked for the real nnU-Net, not an nnU-Net-style network in this project's trainer. This runs nnU-Net v2
unchanged (its own planning, preprocessing and 2D configuration) with ONE fold whose training and validation patients
are Paper A's 400 and 50, then scores its test predictions with this project's own code at native resolution:
per-class Dice, HD95, ASSD and biplane EF (`scripts/nnunet_v2/camus_nnunet.py`; its `--selftest`, run first, must
print SELFTEST PASS).

Two of nnU-Net's own trainers run, one after the other (`NNUNET_TRAINERS`, section 0.3):

| Trainer | Epochs x steps | Why |
|---|---|---|
| `nnUNetTrainer_100epochs` | 100 x 250 = 25,000 | nnU-Net's shipped 100-epoch variant, close to the baselines' 100 x 200 = 20,000 steps: separates the method from the training length. Runs first, so the whole pipeline is proven in ~1-1.5 h |
| `nnUNetTrainer` | 1000 x 250 = 250,000 | the official schedule, the comparison the review asked for |

Results: `nnunet_v2/<trainer>/nnunet_v2_test.json` (and its training log); the test predictions are kept on Drive in
`MyDrive/Paper1/nnunet_v2/pred_test_<trainer>/`. nnU-Net compiles its network with `torch.compile` by default; if
training fails at its very first step, add `os.environ['nnUNet_compile'] = 'f'` before the cell and re-run it.

nnU-Net goes into its own virtual environment, so it cannot change the packages the other cells use. Its checkpoints
are written straight to Drive (`MyDrive/Paper1/nnunet_v2/nnUNet_results`), so after a disconnect re-run this cell:
training continues from nnU-Net's last checkpoint (`--c`, saved every 50 epochs).
""")
code(r"""
if RUN_A5:
    NNU = '/content/nnunet_env/bin'
    if not os.path.exists(f'{NNU}/nnUNetv2_train'):
        # Colab's Python has no ensurepip, so the venv is made without pip and the system pip installs into it.
        !python -m venv --clear --without-pip --system-site-packages /content/nnunet_env
        !python -m pip --python {NNU}/python install -q nnunetv2
    if not os.path.exists(f'{NNU}/nnUNetv2_train'):
        raise RuntimeError('nnU-Net v2 did not install; see the pip output above')
    os.environ['nnUNet_raw'] = '/content/nnUNet_raw'
    os.environ['nnUNet_preprocessed'] = '/content/nnUNet_preprocessed'
    os.environ['nnUNet_results'] = '/content/drive/MyDrive/Paper1/nnunet_v2/nnUNet_results'
    os.makedirs(os.environ['nnUNet_results'], exist_ok=True)
    NN_OUT = f'{RESULTS_DIR}/nnunet_v2'
    os.makedirs(NN_OUT, exist_ok=True)
    # The nnU-Net packages in this session's venv, for the paper's methods. A later session may install a newer
    # release, so every train and predict step appends what it ran with (nnunet_versions.json, synced to Drive).
    import datetime, json
    _show = !python -m pip --python {NNU}/python show nnunetv2 dynamic_network_architectures torch
    NN_VERSIONS = dict(zip([l.split(':', 1)[1].strip() for l in _show if l.startswith('Name:')],
                           [l.split(':', 1)[1].strip() for l in _show if l.startswith('Version:')]))
    print('nnU-Net packages:', NN_VERSIONS)
    def _record(out, action):
        f = Path(out) / 'nnunet_versions.json'
        log = json.loads(f.read_text()) if f.exists() else []
        log.append({'when': datetime.datetime.now().isoformat(timespec='seconds'), 'action': action, **NN_VERSIONS})
        f.write_text(json.dumps(log, indent=1))
    !python scripts/nnunet_v2/camus_nnunet.py evaluate --camus {DATA_DIR} --pred /content/nnunet_selftest \
        --out /content/nnunet_selftest.json --selftest
    if not os.path.exists('/content/nnUNet_raw/Dataset501_CAMUS/dataset.json'):
        !python scripts/nnunet_v2/camus_nnunet.py prepare --camus {DATA_DIR} --raw /content/nnUNet_raw
    if not os.path.exists('/content/nnUNet_preprocessed/Dataset501_CAMUS/nnUNetPlans.json'):
        !{NNU}/nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity
    !python scripts/nnunet_v2/camus_nnunet.py splits --preprocessed /content/nnUNet_preprocessed
    !cp /content/nnUNet_preprocessed/Dataset501_CAMUS/splits_final.json {NN_OUT}/
    for tr in NNUNET_TRAINERS:
        print(f'\n===== {tr} =====')
        run = Path(os.environ['nnUNet_results']) / 'Dataset501_CAMUS' / f'{tr}__nnUNetPlans__2d' / 'fold_0'
        if (run / 'checkpoint_final.pth').exists():
            print('already trained:', run)
        else:
            cont = '--c' if (run / 'checkpoint_latest.pth').exists() else ''
            os.makedirs(f'{NN_OUT}/{tr}', exist_ok=True)
            _record(f'{NN_OUT}/{tr}', 'train' + (' (resumed)' if cont else ''))
            !{NNU}/nnUNetv2_train 501 2d 0 -tr {tr} {cont}
        out = f'{NN_OUT}/{tr}'
        pred = f'/content/drive/MyDrive/Paper1/nnunet_v2/pred_test_{tr}'
        os.makedirs(out, exist_ok=True)
        _record(out, 'predict + evaluate')
        # nnU-Net's own log is .txt, which the Drive sync skips; one file per (re)start, joined in order.
        !cp {run}/../plans.json {out}/ && cat {run}/training_log_*.txt > {out}/nnunet_training.log
        !{NNU}/nnUNetv2_predict -i /content/nnUNet_raw/Dataset501_CAMUS/imagesTs -o {pred} \
            -d 501 -c 2d -f 0 -tr {tr} -chk checkpoint_final.pth
        !python scripts/nnunet_v2/camus_nnunet.py evaluate --camus {DATA_DIR} --pred {pred} \
            --out {out}/nnunet_v2_test.json --label "nnU-Net v2 ({tr}, 2d, fold 0 = Paper A train/val split)"
        save_to_drive()
else:
    print('A5 not requested')
""")
md(r"""
## A6. Pipeline-fault ablation (~4 h)

Paper A's first submission trained with five pipeline faults that were fixed on 2026-11-07. This retrains U-Net V1 and
TransUNet (seed 42, canonical settings) with each fault put back on its own and with all of them, plus a `none` control
on this GPU (`data/faults.py`; the faults are switched on through `CAMUS_FAULTS`, so no code differs between runs).
`transunet_init` applies to TransUNet only. Each run records its faults in `results.json`.
""")
code(r"""
def _with_faults(cond):
    # The context every training and evaluation call of one fault group runs in.
    import contextlib
    @contextlib.contextmanager
    def ctx():
        old = os.environ.pop('CAMUS_FAULTS', None)
        if cond != 'none':
            os.environ['CAMUS_FAULTS'] = cond
        try:
            yield
        finally:
            os.environ.pop('CAMUS_FAULTS', None)
            if old is not None:
                os.environ['CAMUS_FAULTS'] = old
    return ctx()

if RUN_A6:
    for cond in FAULT_CONDITIONS:
        group = f'r7_fault_{cond}'
        models = ['transunet'] if cond == 'transunet_init' else FAULT_MODELS
        args = ['--models', *models, '--seed', 42]
        with _with_faults(cond):
            run_group(group, args)
            save_to_drive()
            retry_diverged_bf16(group, args)
else:
    print('A6 not requested')
""")
code(r"""
# Evaluate each fault group under its own faults: input_scale also changes test-time input, and evaluate_all_models
# reads the TransUNet encoder each run used from its results.json.
EF_WORKERS = min(16, os.cpu_count() or 1)
for cond in FAULT_CONDITIONS:
    d = Path(RESULTS_DIR) / f'r7_fault_{cond}'
    if not d.exists() or not any(d.glob('*/results.json')):
        print(f'skip {d.name} (not trained)'); continue
    with _with_faults(cond):
        !python scripts/evaluate_all_models.py --checkpoint_dir {d} --data_dir {DATA_DIR} --pin full
        !python scripts/yolo/eval_baseline_ef.py --checkpoint-dir {d} --data-dir {DATA_DIR} --pin full \
            --workers {EF_WORKERS} --out {d}/baseline_ef_native.json
save_to_drive()
""")
md(r"""
## A7. EchoNet-Dynamic external validation (~30 min)

Upload EchoNet-Dynamic to Drive so that `ECHONET_DIR` (section 0.3) holds `FileList.csv`, `VolumeTracings.csv` and
`Videos/`. The nine canonical models are scored on its 1,277 TEST videos without retraining: LV Dice and HD95 (pixels)
against the expert tracings at ED and ES, and single-plane EF against the tracing EF and the recorded EF. The input
orientation is fixed beforehand on 40 TRAIN videos (`scripts/echonet_external.py`).
""")
code(r"""
canon = Path(RESULTS_DIR) / 'r1_canonical'
if not ECHONET_DIR or not os.path.exists(f'{ECHONET_DIR}/FileList.csv'):
    print(f'A7 skipped: no EchoNet-Dynamic at {ECHONET_DIR}')
elif len(list(canon.glob('*/best_model.pth'))) != 9:
    print('A7 skipped: r1_canonical weights are not here; run scripts/echonet_external.py on your PC instead')
else:
    !mkdir -p {RESULTS_DIR}/echonet
    !python scripts/echonet_external.py --echonet {ECHONET_DIR} --checkpoint_dir {canon} \
        --out {RESULTS_DIR}/echonet/echonet_r1_canonical.json
    save_to_drive()
""")
md("## A8. Check Paper A's new groups before downloading")
code("final_check(RESULTS_DIR, A_SESSIONS)\n# The fault groups need no quality strata (they feed only the fault table).\nfinal_check(RESULTS_DIR, FAULT_SESSIONS, quality=False)")
md(r"""
Then download from **Drive `MyDrive/Paper1/results_fixed`** into `D:\Papers\Paper1\results_fixed`:
`paper_a_review/`, `nnunet_v2/` (one folder of JSON files per nnU-Net trainer; the test masks are in Drive `MyDrive/Paper1/nnunet_v2/pred_test_<trainer>/` if you want them), `echonet/`, every
`<group>/evaluation_val/`, the folders `r7_fault_*`, and, if A2 ran, `r2b_seed1`, `r2b_seed2` and
`session_out/r2b_seed*`. The `.pth` weights are not needed for the papers. Claude then adds them to Paper A.
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
---
---
# PART D. Paper D: the state-space-model study

Trains Paper D's SSM arms and controls with the same corrected code as Paper A's final models. Paper A's
`r1_canonical`, `r2_seed1` and `r2_seed2` are Paper D's base controls and seed floor: reused, never retrained.
Any arm whose FP16 run diverges is retrained in bfloat16 by the cell after its group.
""")
md("## D0. SSM setup (every session that runs Part D)")
# There is no prebuilt mamba-ssm / causal-conv1d wheel for torch 2.11, and Colab's nvcc (13.0) does not match
# torch's CUDA (12.8), which torch refuses. So: install nvcc 12.8 beside it, compile for this GPU only, and keep
# the wheels on Drive. Plain Python (no "!") so "$" in the shell commands is not touched by IPython.
MAMBA_INSTALL = r'''# mamba-ssm + causal-conv1d, needed by every Part D group; Part A does not use it.
# No prebuilt wheel exists for torch 2.11, and torch refuses Colab's nvcc 13.0 (torch is built with CUDA 12.8).
# First session: install nvcc 12.8 beside it, compile both for this GPU only (~10-20 min), save the wheels to
# Drive. Later sessions with the same torch, Python and GPU install the saved wheels in seconds.
import glob, os, re, subprocess, sys
from pathlib import Path

# This cell needs Section 0 of this session: Drive mounted (the wheels are kept there), torch pinned, repo cloned.
if not os.path.isdir('/content/drive/MyDrive'):
    raise RuntimeError('Google Drive is not mounted: run Section 0 (0.1 Environment) first, then this cell.')
if not os.path.exists('/content/mamba/models/modules/mamba_block.py'):
    raise RuntimeError('The repository is not cloned: run Section 0 (0.1 Environment) first, then this cell.')
os.chdir('/content/mamba')
import torch
if not torch.__version__.startswith('2.11.0'):
    raise RuntimeError(f'torch {torch.__version__} is loaded, not 2.11.0: run Section 0 first. If it already ran, '
                       'restart the runtime (Runtime > Restart session) and run Section 0 again, then this cell.')

def _sh(cmd, env=None, log=None):
    r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    if log:
        Path(log).write_text(out)
    if r.returncode:
        print(out[-5000:])
        raise RuntimeError(f'failed: {cmd[:150]}' + (f' (full log {log})' if log else ''))
    return out

CAP = '%d%d' % torch.cuda.get_device_capability(0)
WHEELS = (f'/content/drive/MyDrive/Paper1/wheels/torch{torch.__version__}'
          f'_cp{sys.version_info[0]}{sys.version_info[1]}_sm{CAP}')
if len(glob.glob(f'{WHEELS}/*.whl')) < 2:
    CU = torch.version.cuda
    CUDA_HOME = f'/usr/local/cuda-{CU}'
    if not Path(f'{CUDA_HOME}/bin/nvcc').exists():
        v = CU.replace('.', '-')
        _sh('apt-get update -qq')
        if 'Candidate: (none)' in _sh(f'apt-cache policy cuda-nvcc-{v}') or not _sh(f'apt-cache policy cuda-nvcc-{v}').strip():
            osid = _sh('. /etc/os-release && echo ubuntu${VERSION_ID/./}').strip()
            _sh(f'wget -q https://developer.download.nvidia.com/compute/cuda/repos/{osid}/x86_64/cuda-keyring_1.1-1_all.deb'
                ' -O /tmp/cuda-keyring.deb && dpkg -i /tmp/cuda-keyring.deb && apt-get update -qq')
        pkgs = ' '.join(f'{p}-{v}' for p in ['cuda-nvcc', 'cuda-cudart-dev', 'cuda-cccl', 'cuda-nvrtc-dev',
                                           'cuda-profiler-api', 'cuda-nvtx', 'libcublas-dev', 'libcusparse-dev',
                                           'libcusolver-dev', 'libcurand-dev'])
        _sh(f'DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {pkgs}', log='/content/apt_cuda.log')
    print(_sh(f'{CUDA_HOME}/bin/nvcc --version').strip().splitlines()[-1])
    _sh('pip install -q ninja packaging')   # without ninja the extension compiles one file at a time
    # Each nvcc job can take 3-4 GB of RAM; a 16-job build can exhaust a smaller runtime (e.g. an L4 session).
    avail_gb = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]) / 2**20
    jobs = max(1, min(os.cpu_count() or 1, int(avail_gb // 4), 16))
    print(f'{os.cpu_count()} CPUs, {avail_gb:.0f} GB RAM free -> MAX_JOBS={jobs}')
    env = dict(os.environ, CUDA_HOME=CUDA_HOME, PATH=f'{CUDA_HOME}/bin:' + os.environ['PATH'],
               TORCH_CUDA_ARCH_LIST=f'{CAP[:-1]}.{CAP[-1]}', MAX_JOBS=str(jobs),
               CAUSAL_CONV1D_FORCE_BUILD='TRUE', MAMBA_FORCE_BUILD='TRUE')
    os.makedirs(WHEELS, exist_ok=True)
    for repo, tag, pkg in [('Dao-AILab/causal-conv1d', 'v1.7.0', 'causal_conv1d'),
                           ('state-spaces/mamba', 'v2.3.2.post1', 'mamba_ssm')]:
        src = f'/content/build_{pkg}'
        _sh(f'rm -rf {src} && git clone -q --depth 1 --branch {tag} https://github.com/{repo} {src}')
        setup = Path(f'{src}/setup.py').read_text()
        # Compile for this GPU only: the first -gencode pair (unconditional) becomes this GPU's, every other pair
        # becomes `pass` (keeps the if-blocks valid). Works for GPUs missing from setup.py's list (L4 = sm_89).
        pat = re.compile(r'^(\s*)cc_flag\.append\("-gencode"\)\n\s*cc_flag\.append\("arch=compute_(\w+),code=sm_\2"\)$',
                         re.M)
        seen = []
        def _one(m):
            seen.append(m)
            if len(seen) > 1:
                return m.group(1) + 'pass'
            return (f'{m.group(1)}cc_flag.append("-gencode")\n'
                    f'{m.group(1)}cc_flag.append("arch=compute_{CAP},code=sm_{CAP}")')
        setup = pat.sub(_one, setup)
        assert re.findall(r'arch=compute_(\w+)', setup) == [CAP], f'{pkg}: unexpected targets in setup.py'
        Path(f'{src}/setup.py').write_text(setup)
        print(f'building {pkg} {tag} for sm_{CAP} ...', flush=True)
        _sh(f'cd {src} && pip wheel --no-build-isolation --no-deps -w {WHEELS} .', env=env,
            log=f'/content/build_{pkg}.log')
_sh(f'pip install -q {WHEELS}/*.whl')
print('installed:', *sorted(Path(p).name for p in glob.glob(f'{WHEELS}/*.whl')), sep='\n  ')
'''
code(MAMBA_INSTALL
     + "\n# Never fall back to the pure-PyTorch scan: a missing or failing kernel stops the run instead (every\n"
       "# training/evaluation process started after this line inherits it). Part A must not set it.\n"
       "os.environ['MAMBA_REQUIRE_CUDA'] = '1'\n"
       "!MAMBA_REQUIRE_CUDA=1 python -c \"import models.modules.mamba_block as m; print('mamba kernels OK:', m.MAMBA_AVAILABLE, m.MAMBA2_CUDA_AVAILABLE, m.VMAMBA_CUDA_AVAILABLE)\"\n")
code(take(6,                                 # flags
          ("    h = subprocess.run([sys.executable, script, '--help'], capture_output=True, text=True).stdout\n",
           "    r = subprocess.run([sys.executable, script, '--help'], capture_output=True, text=True)\n"
           "    if r.returncode:   # --help crashed (e.g. a missing kernel), so its flags cannot be read: say why\n"
           "        raise RuntimeError(f'{script} --help failed, so this check cannot run. Fix this first:\\n'\n"
           "                           + (r.stderr or r.stdout)[-1500:])\n"
           "    h = r.stdout\n")))
code(D[16])                                  # preflight --need-mamba
code(D[18])                                  # base controls present
for i in range(19, 30):                      # R3, R4, R5, R6
    if "R3_ARGS = ['--models'" in D[i]:      # one line, so a dry run can replace it (--set R3_ARGS=...)
        code(take(i, ("'fpn',\n           '--param_matched'", "'fpn', '--param_matched'")))
        continue
    code(D[i]) if SRC['cells'][i]['cell_type'] == 'code' else md(
        take(i, ("to `SESSIONS` in\nsection 3", "to `D_SESSIONS` in\nsection 0.3"))
        if i == 28 else D[i].replace('## 5. Training', '## D1. Training'))
md(D[30].replace('## 6. Evaluation', '## D2. Evaluation'))
code(take(31, ("for s in SESSIONS:", "for s in D_SESSIONS:")))
code(take(32, ("for s in SESSIONS:", "for s in D_SESSIONS:")))
code(take(33, ("for s in SESSIONS:", "for s in D_SESSIONS:")))
code(D[34])                                  # efficiency profile
md("## D3. Check Paper D's groups before downloading")
code("final_check(RESULTS_DIR, D_SESSIONS)")
md(D[37])

# ---------------------------------------------------------------------------------------------------------------
md(take(38,
        ("2. Run section 1 (setup), section 2 (dataset) and section 3 (settings) again.\n"
         "3. Run section 4.",
         "2. Run Section 0 again (0.1 to 0.5), and for Part D also D0.\n"
         "3. In 0.5,"),
        ("(e.g. the R1 cell)", "(e.g. the A6 or R4 cell)")))
code(take(39, ("for g in REUSED + SESSIONS + ['r6_swin_replicate']:",
               "for g in REUSED + A_SESSIONS + FAULT_SESSIONS + D_SESSIONS + ['r6_swin_replicate']:")))

nb = {'cells': cells, 'metadata': SRC['metadata'], 'nbformat': SRC['nbformat'], 'nbformat_minor': SRC['nbformat_minor']}
for c in nb['cells']:   # store sources as line lists, as Jupyter does
    c['source'] = c['source'].splitlines(keepends=True)
out = ROOT / 'colab_paper_a_d.ipynb'
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print('wrote', out, len(cells), 'cells')
