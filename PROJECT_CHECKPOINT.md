# Project checkpoint: CAMUS papers A, C and D

*Written 2026-11-07. This is the single place to see where everything stands, what happens next, and how long each
step takes. Session-level detail is in `SESSION_HANDOFF.md`.*

## 1. Where each paper stands

| Paper | Folder | Target journal | State | Blocked by |
|---|---|---|---|---|
| **A**: 9-architecture benchmark | `paper/` | Computers in Biology and Medicine | Text, CBM rules, tables and figures done, **but results come from buggy training** | Retraining (section 3) |
| **C**: YOLO reproducibility study | `paper3_srep/` (Scientific Reports) | Scientific Reports | Detector results valid; **baseline comparison rows need A's new models** | A's retraining; A's preprint |
| **D**: SSM / Mamba integration | `D:/Papers/Paper2/paper/` | Computerized Medical Imaging and Graphics | Methods corrected; **every model trained with the bugs** | A GPU budget (section 6) |
| B: ISBI YOLO | `paper2/` | — | Dropped | — |

Nothing is committed (branch `revision-ef-fix`), and nothing is published.

## 2. What was found, and what is fixed

| # | Problem | Effect | Status |
|---|---|---|---|
| 1 | EF masks transposed before the official Simpson code | EF oracle error 5.44% instead of 0.84% | Fixed 2026-11-03, results regenerated |
| 2 | Methods described a different protocol (boundary loss, warm restarts, weight decay 1e-4, light augmentation) | Paper said what was not run | Fixed in A and D's text |
| 3 | **Input scaling**: images divided by 255 twice | Inputs in [-1, -0.992]; about 17 grey levels in FP16 training (3 for FPN in bfloat16) | **Fixed in code; models must be retrained** |
| 4 | **Flip**: `HorizontalFlip` mirrored the depth axis | About half the training images were upside down | **Fixed in code** |
| 5 | **Probe rotation** pivoted at the lateral edge, not the apex | Each rotation also shifted the heart | **Fixed in code** |
| 6 | "Best" checkpoint chosen on soft (softmax) Dice | Not the Dice that is reported | **Fixed in code** |
| 7 | TransUNet stitched a BiT ResNet to a separate ViT, with random position embeddings | Not TransUNet's real pretrained encoder | **Fixed: real R50+ViT-B/16 hybrid, matches timm to 3e-5** |
| 8 | Patients 0217 (test) and 0185 (train): 2CH masks paired with the opposite-phase images | Recorded EF 19%/9% against 50%/37% from the masks | Reported in A; a dataset issue, not ours |
| 9 | Table 6 caption said L4 and FP16 | It was the RTX PRO 6000 (Colab G4), in full precision | Fixed in A; D still says L4 in three places |

Fixes 3–7 are checked by `python scripts/test_audit_fixes.py`. Old checkpoints still load: the loader detects old
TransUNet checkpoints, and `CAMUS_LEGACY_INPUT_SCALE=1` reproduces any pre-fix number.

**Why retraining is necessary.** Retraining three models with fix 3 alone flipped the ranking (patient-level
p ≤ 0.003 for each): DeepLabV3+ 0.9122 → 0.9155, UNet-ResNet 0.9104 → 0.9151, nnU-Net 0.9164 → 0.9119. Paper A's
headline ("nnU-Net leads, pretraining does not help") came from the bugs.

## 3. What to do, exactly, and how long it takes

### Phase 0: before starting (15 minutes, you)
1. Decide where to train (see the table below). The laptop needs no money but about 6 days; the Colab RTX PRO 6000 needs
   about 10 hours of paid compute.
2. On the laptop: plug in the charger, and in Windows **Settings → System → Power** set "When plugged in, put my device
   to sleep after" to **Never**. One run lost 9 hours to sleep.
3. Close other GPU programs (the Docker ML stack in particular).

| Where | Training time | Cost | Caveat |
|---|---|---|---|
| Laptop RTX 4060 | about 6 days, continuous | none | DenseContextU-Net needs micro-batches (protocol deviation to state); FPN-UNet may spill memory |
| Colab RTX PRO 6000 (G4) | about 10 hours | paid compute units | Same GPU as before, so no hardware change in the paper |
| Both: laptop for the seven quick models and seeds, Colab for DenseContextU-Net and FPN-UNet | about 3 days | about 5 hours of Colab | Mixed hardware, to be stated |

### Phase 1 on Colab Pro (chosen route): about 10 hours of training, 1 hour of evaluation
1. The fixed code must be on GitHub: commit it and push branch `revision-ef-fix` to `Seraf00/mamba` (Claude can do
   this on your go-ahead).
2. In Colab, **File → Upload notebook**, choose `D:\Papers\Paper1\colab_paper_a_fixed.ipynb`.
3. **Runtime → Change runtime type → G4 (RTX PRO 6000)**, the same GPU as before.
4. Run the cells from top to bottom. Section 4's fix check must print "all checks passed"; R1 then takes about 7.5 h
   and R2 about 3 h, and section 6 evaluates everything. Progress is copied to Drive every 10 minutes.
5. If it disconnects: reconnect to G4, re-run sections 1–4, then the cell that was running. Nothing finished is lost.
6. When section 7 reports no problems, download **Drive `MyDrive/Paper1/results_fixed`** to
   `D:\Papers\Paper1\results_fixed`.

### Phase 1 on the laptop instead: about 6 days, automatic
One command, from Git Bash in `D:\Papers\Paper1`:

```bash
bash scripts/retrain_paper_a.sh train
```

| Step | Runs | Laptop time |
|---|---|---|
| Seven quick models, seed 42 | UNet-ResNet, nnU-Net, DeepLabV3+, UNet-V1, UNet-V2, TransUNet, Swin-UNet | about 31 h |
| Seed replicates | 5 architectures × seeds 1 and 2 | about 41 h |
| Two slow models, seed 42 | FPN-UNet, DenseContextU-Net | about 73 h |
| **Total** | **19 runs** | **about 145 h (6 days)** |

If it stops for any reason, run the same command again: finished models are skipped, and an interrupted one resumes
from its last 5-epoch save. Results go to `results_fixed/`; the old `results_revision/` stays untouched.

### Phase 2: evaluation (about 4–6 hours on the laptop, automatic)
```bash
bash scripts/retrain_paper_a.sh evaluate
```
Scores Dice, HD95, EF, the native-against-grid boundary evidence, full Hausdorff, the qualitative figure, and re-times
all nine models on one GPU for Table 6 (TransUNet's architecture changed, so its old timing no longer applies).

### Phase 3: regenerate and rewrite Paper A (about 1–2 days, Claude; then about 1 day, you)
All tables and figures regenerate from `results_fixed/` with the existing scripts. The text changes are listed in
section 4. Then you and your supervisors read it (section 7).

### Phase 4: Paper C (about half a day, Claude; then your review)
Regenerate the baseline rows and rewrite the comparisons (section 5).

### Phase 5: publish and submit (about half a day, you)
GitHub repo, Zenodo DOI, Paper A preprint, then submit A to CBM, then C to Scientific Reports. Steps are in
`submission_package/Zenodo_publishing_guide.md`.

### Timeline

| Day | Laptop only | With Colab for the slow models |
|---|---|---|
| 0 | Start training | Start training |
| 1–2 | Seven quick models done; first look at the new ranking | Same |
| 3 | Seeds done | Seeds done; slow models done on Colab |
| 6 | Slow models done | — |
| +1 | Evaluation | Evaluation |
| +2–3 | Paper A regenerated and rewritten, your review | Same |
| +4 | Paper C updated; publish; submit A | Same |
| **Total** | **about 10 days to submission** | **about 7 days** |

## 4. What changes in Paper A after retraining

**Regenerated automatically:** Tables 1–12 (architectures, Dice, IoU, boundary, ED/ES, EF, quality, efficiency,
pairwise tests, protocol, native-against-grid, seeds, intervals), the four figures, and the supplementary CSVs.

**Rewritten by hand:**

| Section | What changes |
|---|---|
| Title | Your choice; "From CNNs to Transformers" still oversells two non-CNN models |
| Abstract and highlights | New winner and numbers; the pretraining result becomes a finding |
| 1 Introduction | Contribution bullets with the new ranking |
| 3.1 Data | Drop the input-scaling disclosure (fixed), and keep a sentence on the earlier faulty round |
| 3.3 Training | Augmentation without the flip; corrected probe rotation; hard-Dice checkpoint selection; hybrid TransUNet; the GPU actually used; DenseContextU-Net micro-batching if trained on the laptop |
| 3.x Use of the test set | Add that an earlier round had pipeline faults, and how they were found |
| 4.1–4.6 Results | Every ranking sentence, the seed analysis, CD diagram text, HD95 tests, EF paragraph, quality, efficiency |
| 5 Discussion | "Which architecture wins", pretraining, nnU-Net's topology, protocol effects, limitations (remove the input-scaling item) |
| 6 Conclusion | New headline |
| Acknowledgements | The GPU actually used |

**Stays as is:** the EF orientation fault, the oracle check and patient 0217 (they do not depend on training), the
boundary-metric pitfall argument (its ratios are re-measured), the CBM declarations, ethics, data availability.

## 5. Paper C after Paper A's retraining

The YOLO detector itself is **not** affected: it reads 8-bit PNGs that ultralytics normalises correctly.

To change:
- Tables Y1 (detector against baselines), Y4 (pairwise tests), Y6 (EF), Y5 (baseline latency; TransUNet re-timed) and
  the comparison figure, regenerated from `results_fixed/`.
- Every sentence comparing the detector with the baselines. Sentences like "every detector seed is below all 19
  baseline runs" and "trails nnU-Net by 0.0051 Dice" may no longer hold: one fixed baseline already reached 3.92 mm HD95.
- The description of how the baselines were trained.
- The reference to Paper A, which needs A's preprint identifier (Scientific Reports rule).

## 6. Paper D: a decision for you

Every Paper D model, base and state-space alike, was trained with the bugs, so its comparisons are internally
consistent but not trustworthy in absolute terms, and the base models it compares against will change.

| Option | GPU time | Notes |
|---|---|---|
| Retrain all of D | about 95 h on the RTX PRO 6000 | Not feasible on the laptop (about 55 days, and the Mamba kernels only build under WSL) |
| Retrain D without the position ablation (68 runs) | about 50 h on the RTX PRO 6000 | Smaller paper, still the main question |
| Submit D as is with a disclosure | none | Not recommended: Paper A will show the base models were affected |
| Pause D until GPU credit is available | — | **Recommended**: finish A and C first |

D still says "NVIDIA L4" in three places (results section and Table T8); check those before D goes anywhere.

## 7. Your own checklist

Before submitting A:
- [ ] Pick the training option and keep the laptop awake
- [ ] Read the rewritten Methods 3.1–3.3 against `scripts/train_all_models.py` and `data/transforms.py`
- [ ] Check every number in the abstract and highlights against its table
- [ ] Decide the title
- [ ] Confirm the ethics statement fits your university's rules
- [ ] Supervisors read and approve the final PDF (the author-roles statement assumes it)
- [ ] Publish the repo and Zenodo record (guide in `submission_package/`) and send the links
- [ ] Post A as a preprint (C needs it)
- [ ] At submission: section "Medical Imaging: Image Processing and Reconstruction"; upload `highlights.docx`, the
      figures as separate files and both CSVs from `submission_package/Paper_A_CBM/`; fill in the declarations tool

## 8. Where things are

| What | Where |
|---|---|
| Paper A source and PDF | `paper/main.tex`, `review_pdfs/Paper_A_benchmark.pdf` |
| Paper C (Scientific Reports) | `paper3_srep/` |
| Paper D | `D:/Papers/Paper2/paper/` |
| CBM files for A | `submission_package/Paper_A_CBM/` |
| Zenodo guide | `submission_package/Zenodo_publishing_guide.md` |
| Clean public repo (fixed code) | `D:/Papers/camus-seg-benchmark/` |
| Zenodo package (old models, to be rebuilt) | `D:/Papers/camus-seg-benchmark-zenodo/` |
| Retraining script | `scripts/retrain_paper_a.sh` |
| Fix checks | `scripts/test_audit_fixes.py` |
| Old results / new results | `results_revision/` / `results_fixed/` (after retraining) |
| Input-scaling check runs | `results_revision/r7_input_scale/` |
| Session notes | `SESSION_HANDOFF.md` |
