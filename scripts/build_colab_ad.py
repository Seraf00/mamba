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
| **A1** | A (CNN/Transformer benchmark, CBM) | Native-grid Dice for the nine models, and the qualitative figure with the *nnU-Net-style* label | ~15 min | Paper A's `r1_canonical` checkpoints on Drive |
| **A2** | A | *Optional.* Seeds 1 and 2 for the four single-seed models (Swin-UNet, FPN-UNet, UNet-V2, DenseContextU-Net), so all nine have three seeds | ~12 h | nothing else |
| **A3** | A | Evaluation of A2 (test metrics, native EF, quality strata) | ~30 min | A2 |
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
           "# PART D: the SSM study. Add 'r6_swin_replicate' here if you run R6.\n"
           "D_SESSIONS = ['r3_param_matched', 'r4_ssm_batch8', 'r5_position']\n")))
md("## 0.4 Helpers")
code(D[12])                                  # run_group, Drive sync, offload
_fc = D[36].rstrip()
assert _fc.endswith('final_check(RESULTS_DIR, SESSIONS)')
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

Paper A's training is finished; these cells add what the review asked for. No mamba-ssm is needed. Results go to
`results_fixed/paper_a_review/` (A1) and `results_fixed/r2b_seed1`, `r2b_seed2` (A2).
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
## A2 (optional). Seeds 1 and 2 for the four single-seed models (~12 h)

Swin-UNet, FPN-UNet, UNet-V2 and DenseContextU-Net were trained at seed 42 only. Measured at seed 42 on this GPU:
FPN-UNet ~2.5 h and DenseContextU-Net ~2.7 h per run, the other two ~20-25 min, so about 6 h per seed. FPN-UNet's
FP16 run diverged at seed 42; the retry cell retrains any diverged run in bfloat16 and skips the rest in seconds.
Set `RUN_A2 = True` to run it.
""")
code(r"""
RUN_A2 = False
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
md("## A4. Check Paper A's new groups before downloading")
code("final_check(RESULTS_DIR, A_SESSIONS)")
md(r"""
Then download from **Drive `MyDrive/Paper1/results_fixed`** into `D:\Papers\Paper1\results_fixed`:
`paper_a_review/native_dice.json`, `paper_a_review/fig_qualitative.*`, and, if A2 ran, the folders `r2b_seed1`,
`r2b_seed2` and `session_out/r2b_seed*`. Claude then adds them to Paper A's tables and text.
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
code(take(4, ("needed by every group in this notebook", "needed by every Part D group; Part A does not use it")))
code(D[6])                                   # flags
code(D[16])                                  # preflight --need-mamba
code(D[18])                                  # base controls present
for i in range(19, 30):                      # R3, R4, R5, R6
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
        ("(e.g. the R1 cell)", "(e.g. the A2 or R4 cell)")))
code(take(39, ("for g in REUSED + SESSIONS + ['r6_swin_replicate']:",
               "for g in REUSED + A_SESSIONS + D_SESSIONS + ['r6_swin_replicate']:")))

nb = {'cells': cells, 'metadata': SRC['metadata'], 'nbformat': SRC['nbformat'], 'nbformat_minor': SRC['nbformat_minor']}
for c in nb['cells']:   # store sources as line lists, as Jupyter does
    c['source'] = c['source'].splitlines(keepends=True)
out = ROOT / 'colab_paper_a_d.ipynb'
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print('wrote', out, len(cells), 'cells')
