# Session handoff — CAMUS four-paper revision

**Read this first, then `REVISION_PROGRESS.md` (the detailed running log).**
A new chat session starts with no memory of the previous one except the files in
`~/.claude/projects/D--Papers-Paper1/memory/`, this repository, and any artifact
you are pointed at. This file is the bridge.

Last updated 2026-11-03 (all of R1-R6 trained, evaluated and downloaded; EF
orientation fixed; Papers A, B, C rewritten). Code on GitHub: `30f5a9c`; **everything
since is uncommitted** -- the papers' text, tables and figures, plus `fill_tables.py`,
`make_figures.py`, `colab_session.py` and two new scripts
(`final_check.py`, `finish_eval_local.py`). Commit only when the author says so.

## Where the work stands

Four manuscripts are being revised against two referee reports plus a
pre-submission audit. Training was re-run from scratch on one pinned GPU
(Colab G4, RTX PRO 6000 Blackwell, torch 2.11.0+cu128), because the original
runs had three defects: early stopping truncated 20 of 48 runs, batch size was
confounded with architecture, and EF was computed on the wrong grid.

| group | what | state |
|---|---|---|
| R1-R6 | all training | **done**, downloaded 2026-10-31, `verify_downloaded_results.py` passes (145 checkpoints) |
| eval step 1 | test Dice/HD95 (`evaluation_results.json`) | **done** on Colab, every group |
| eval step 2 | native-grid EF (`baseline_ef_native.json`) | **redone** in image orientation on the RTX 4060 under WSL, every group, 2026-11-03 |
| eval step 3 | per-patient EF + quality Dice (`session_out/<group>`) | **done** for all ten groups (conv on Windows, SSM under WSL); `final_check.py` ALL CLEAR 2026-11-01 |
| Paper A | tables, figures, prose | **done**, compiles (35 pp), strict prose lint clean; uncommitted |
| Papers B, C | tables and prose | **done** against `results_revision`, 2026-11-03: B is 4 pages + references page, C is 25 pp; uncommitted |
| Paper D | tables and prose | not started on the new results |

Paper A headline (test set): nnU-Net leads on Dice 0.9164 and HD95 3.95 mm; five
architectures sit within 0.0018 Dice behind it. EF does not rank those six (4.44-5.20 %,
DeepLabV3+ lowest, nnU-Net 4.80), and the ground-truth oracle is 0.84 %, so EF error is
segmentation error. Only nnU-Net's Dice lead survives the patient-level Wilcoxon test
and the seed replicates.

## EF orientation fix (found and finished 2026-11-03, uncommitted)

nibabel returns (x, y) arrays; the official Simpson code expects rows = y, so its
AV-plane search took the long lateral wall as the mitral plane. Masks now go in
transposed, with the spacing reversed, in `CAMUSEFCalculator.compute_ef`. On
ground-truth masks: val MAE 5.66 -> 0.22 (r 0.999), train 0.31 (r 0.992), test 5.44
-> 0.84 (0.22 without patient0217). Dice and HD95 are not affected. It agrees with the
CAMUS leaderboard's nnU-Net entry (EF 4.7, r .857; ours 4.80, .867).

- Guards: `scripts/test_ef_orientation.py` (run it; MAE must stay under 0.5), and the
  `_ef_orientation` marker, without which `fill_tables.py` and `make_journal_tables.py`
  refuse an EF file.
- `eval_baseline_ef.py --workers N` needs fork, so WSL only.
- All 145 models, the oracle, the three YOLO seeds, the filter results and the TF32
  ablation are regenerated. TF32 turned out to matter little (at most 0.36 MAE, 4 EF
  points on a patient); the old 0.88 and 14 points were the sideways search.
- Papers A, B and C are rewritten and compile. Also corrected: Paper A credited the
  2019 paper with "nnU-Net, 4.3 mm, ~9%". The 4.3 mm is the leaderboard's Ling entry
  (full Hausdorff), the ~9% has no source, and the leaderboard and Ling et al. are now
  cited. Evidence, old artefacts and old tables: `results_revision/_ef_orientation_check/`.
- `final_check.py` flags only `mamba_swin_unet_vmamba` (EF 15.82 at Dice 0.852). Swin
  arms sit at 13.5-44 and baseline Swin at 12.22, so it looks real; state it in Paper D.
- Paper D's prose and tables still carry sideways EF until they are regenerated.

## Do this next

1. **Paper A**: the response letter (from the audit artifact) and the journal
   choice are the author's. The main text says Computers in Biology and
   Medicine while the header comment still says Medical Image Analysis.
2. **Papers B and C** (YOLO): regenerated and rewritten. What is left is the
   author's: restore the four authors in Paper B's anonymised citation for
   camera-ready. The EF filter
   claims rest on `results_revision/r1_canonical/ef_filter_ablation_rtx4060.json`
   and `ef_filter_grid_rtx4060.json` (`scripts/yolo/ef_filter_grid.py`). The
   old "vanishes on the 256 grid" claim was false and is withdrawn.
3. **Paper D** (SSM): regenerate T1-T10 from `results_revision`, add a
   position-ablation table and section, rewrite prose, and fix the builder's
   R4 prose on `mamba_unet_v2_mamba2` (see below). Its probe loader needs a
   fallback for `results/hardware/ssm_shared_mem_ada.jsonl`. If step 3 must
   be redone, SSM groups run under WSL (`.venv-wsl`, the only place the Mamba
   kernels build) with `finish_eval_local.py --steps 3 --batch_size 4`.

## Open work, not blocking

Author names/affiliation/funding TODOs; two missing citations; TRACE-1.2 and
1.3; LAT-1 re-timing; response letters. Table T0 of Paper A overflows the
margin by 43 pt (it did before the revision too). Paper B's Y3 and Y2 tables
overhang the column by 6 and 12 pt; their content did not change in the regen.

Every `\paragraph{Title.}` in Paper A renders with a double period, because elsarticle
adds its own; it predates this work and is a one-pass cleanup.

## Findings Paper D must carry (validation Dice; confirm against test)

- The SSM gain tracks the parameter multiplier: where the block adds <=10 %
  parameters the deltas are at or below the seed floor; the large gains (FPN,
  DenseContext) are arms 2.5-5.4x their base. R3b splits it: fpn_wide
  explains FPN's whole gain, while widening DenseContext *hurts*, so capacity
  explains none of its gain. The honest claim is architecture-specific.
- bfloat16 costs about 0.012-0.021 Dice against float16 for the same arm, ten
  times the seed floor. Every bf16 row needs a precision column and a caveat.
- Widening Swin by depth hurts (0.7729 vs 0.8139): a finding, not a control.
- The published Mamba-2 {4 train, 6 fail} partition replicated exactly.

## Things that cost hours to rediscover

- `--early_stopping 0` did **not** disable early stopping until 2026-09-18: the
  Trainer has its own counter. Every run now logs
  `Early stopping (effective): OFF`; check that line.
- The widened DenseContext and FPN controls **overflow in fp16** and go NaN
  (epoch 14 and 4). They did this in the original submission too, where early
  stopping at epoch 25 hid it. They now run in bf16, and a divergence guard
  stops any non-finite run at that epoch.
- TransUNet and Swin widen by **depth, not width**. Width matches the parameter
  count but the pretrained weights cannot load, so the control would be a
  randomly initialised network against a pretrained one.
- `--pin full` costs the heavy convolutional models 1.5-2x. R1 took 7.4 h, not
  the 3.5 h an unpinned benchmark predicted. Do not trust unpinned timings.
- Concurrency does not help: 8 jobs gave 1.06x of 1 on the G4. `NUM_SHARDS = 1`.
- Never predict the Mamba-2 shared-memory requirement from a formula; read
  Triton's own `Required:` bytes. The published {4 train, 6 fail} split
  replicates on Blackwell. All six failures are the shared-memory ceiling
  (327808 or 655488 vs 101376); the notebook's R4 prose claiming
  `mamba_unet_v2_mamba2` fails on causal-conv1d's multiple-of-8 rule is wrong
  and must be corrected in the builder.
- **The Drive connector in Claude is a different Google account** from the
  one Colab writes to; read the downloaded `results_revision/` instead.
- `fill_tables.py` reads only `<group>/evaluation/evaluation_results.json`
  and skips folders starting with `_`. A `_replaced_*` copy once leaked a dead
  FPN run (0.8514) into the tables; keep superseded copies `_`-prefixed.
- `make_figures.py` takes its results from `fill_tables.load_all_results`;
  never merge groups by file mtime (that plotted seed 2 as canonical).
- fp16 divergence is not confined to the R3 controls: four R4 SSM arms went
  NaN too, while sibling arms of the same architectures finished. Treat fp16 as
  the suspect for any NaN, and rerun in bf16.

## Map

- `notebooks/colab_revision.ipynb` — the only thing to run on Colab. Generated
  by `scripts/build_colab_notebook.py`; **edit the builder, never the .ipynb**.
- `REVISION_PROGRESS.md` — full running log, newest section last.
- `results_revision/` — downloaded results (git-ignored). Every revised paper
  number comes from here.
- `results/` — the ORIGINAL pre-revision sessions. Papers B, C and D still
  quote these until they are regenerated. Do not delete.
- Tests, all runnable: `test_trainer_resume.py` (resume + guard + bf16),
  `test_notebook_sync.py` and `test_notebook_rungroup.py` (need rsync + CUDA,
  e.g. WSL `.venv-wsl`), `test_notebook_status.py`, `check_notebook_syntax.py`,
  `verify_downloaded_results.py`, `verify_offload.py`.

## Artifacts

- Referee response audit — https://claude.ai/artifact/9LVNaZT5oDp5kV2wLDupdn
- Four-paper revision plan — https://claude.ai/artifact/8MzK5d4CFHoc3Am65N9RLw
- Revision execution schedule — https://claude.ai/artifact/AGvfzwkEbdNp4fuHfsaZ8t
  (**stale**: its 61.8 h budget and item 06's shared-memory formula are both
  superseded by measurements above)
