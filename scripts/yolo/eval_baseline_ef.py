#!/usr/bin/env python3
"""
Recompute the nine Paper 1 baselines' ejection fraction at NATIVE resolution.

Why this exists
---------------
Paper 1's evaluator computed EF from predictions on the resized 256x256 grid
while passing the NATIVE pixel spacing. That yields left-ventricular volumes of
roughly 10 ml (physiologically impossible; the correct value is ~108 ml), and
the error does NOT cancel in the EF ratio as one might assume: on ground-truth
masks the two pipelines differ by 4.8% EF on average and up to 20.9% on
individual patients -- more than the spread between models in the published EF
table.

So YOLO EF computed natively cannot be placed beside Paper 1's EF numbers. This
script re-runs every baseline through the identical native-resolution pipeline
used for the YOLO rows, making the whole EF table commensurable.

Volumes come from `metrics.camus_ef_official`, whose functions were verified
bit-identical to the official CAMUS notebook (`script_camus_ef.ipynb`): max |EF
difference| 0.0000% across all 50 test patients. That check fed both the same
arrays, so it could not see that they were transposed; the test that does is
`scripts/test_ef_orientation.py`.

Usage:
    python scripts/yolo/eval_baseline_ef.py
    python scripts/yolo/eval_baseline_ef.py --models nnunet transunet
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data import CAMUSDataset, get_transforms  # noqa: E402
from metrics import CAMUSEFCalculator  # noqa: E402
from metrics.camus_ef_official import EF_ORIENTATION  # noqa: E402

# reuse Paper 1's own loader so construction/recovery behaviour is identical
from evaluate_all_models import (  # noqa: E402
    _construct_and_load, find_model_checkpoints, get_img_size,
)

# Input size comes from get_img_size(), which matches on substrings and so
# also catches mamba_swin_unet_* at 224 -- a plain dict keyed by the nine base
# names would silently evaluate those at 256.

DEFAULT_MODELS = [
    "unet_v1", "unet_v2", "unet_resnet", "deeplab_v3", "nnunet",
    "dense_context_unet", "swin_unet", "transunet", "fpn",
]


def pin_determinism(seed: int = 42, mode: str = "full") -> dict:
    """Make this evaluation bit-reproducible, and report what was pinned.

    Unpinned, re-running the identical checkpoints moves EF slightly. Ablated
    on preliminary FPN-UNet: unpinned 8.96 / 9.00, cuDNN determinism alone 9.02,
    deterministic algorithms alone 9.10, TF32 disabled alone 8.98, fully pinned
    8.98. Across the retrained baselines TF32 moves MAE by at most 0.36 and no
    patient by more than 4 EF points; pinned, every patient's EF matches across
    Windows/WSL, PyTorch 2.10/2.9.1 and skimage 0.26.0/0.25.2.

    These controls looked far more important before CAMUSEFCalculator.compute_ef
    fixed the mask orientation, when TF32 moved FPN-UNet by 0.88 and one patient
    by 14 EF points: the misplaced AV-plane search amplified flipped pixels.
    Numbers in ``results/hardware/ef_precision_ablation.json`` predate that.

    TF32 off is full FP32 and is the more accurate computation, so it is what
    ships.

    Must be called before any CUDA work. ``CUBLAS_WORKSPACE_CONFIG`` is set
    here rather than in the shell so a bare ``python eval_baseline_ef.py`` is
    reproducible too.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # ``mode`` exists so the individual controls can be ablated against each
    # other. "full" is the shipping configuration; the others are for
    # attributing a change to a specific flag.
    want_cudnn = mode in ("full", "cudnn")
    want_tf32  = mode in ("full", "tf32")
    want_algos = mode in ("full", "algos")

    torch.backends.cudnn.benchmark = not want_cudnn   # autotuning off when pinned
    torch.backends.cudnn.deterministic = want_cudnn
    torch.backends.cuda.matmul.allow_tf32 = not want_tf32
    torch.backends.cudnn.allow_tf32 = not want_tf32

    # warn_only: a few upsampling kernels have no deterministic implementation,
    # and this must not abort the run.
    torch.use_deterministic_algorithms(want_algos, warn_only=True)

    return {
        "mode": mode,
        "seed": seed,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def run_model(cfg: dict, data_dir: Path, device: torch.device):
    """Return {(patient, view, phase): (binary LV mask at native res, spacing)}.

    ``cfg`` is a model config in the shape ``find_model_checkpoints`` produces:
    registry ``name``, ``display_name``, ``checkpoint``, and -- for the SSM
    sessions -- ``mamba_type`` and any ``extra_kwargs`` the trainer used. Going
    through that structure rather than a bare name is what lets this script
    cover the Mamba, Mamba-2, VMamba and param-matched sessions, not just the
    nine base models it was written for.
    """
    size = get_img_size(cfg["name"])
    ds = CAMUSDataset(
        root_dir=str(data_dir), split="test",
        transform=get_transforms(split="val", img_size=(size, size)),
        include_info=True, include_native_mask=True,
    )
    model = _construct_and_load(cfg, device)
    model.to(device).eval()

    out: dict = {}
    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc=f'{cfg["display_name"]:24s}', ncols=80,
                      leave=False):
            s = ds[i]
            img = s["image"].unsqueeze(0).to(device).float()
            logits = model(img)
            # Some baselines return a dict (e.g. torchvision-style {'out': ...})
            # and some a tuple; Paper 1's evaluator handles both, so match it.
            if isinstance(logits, dict):
                logits = logits.get("out", next(iter(logits.values())))
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            pred = logits.argmax(1)                      # (1, size, size)

            nm = np.asarray(s["native_mask"])
            h, w = nm.shape[:2]
            pred_nat = F.interpolate(pred.unsqueeze(1).float(), size=(h, w),
                                     mode="nearest").squeeze(1).long().cpu().numpy()[0]
            out[(s["patient_id"], s["view"], s["phase"])] = (
                (pred_nat == 1).astype(np.uint8), tuple(s["pixel_spacing"]))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def largest_cc(m: np.ndarray) -> np.ndarray:
    """
    Keep only the biggest connected component of a binary LV mask.

    Simpson's method in `camus_ef_official` (and in the official CAMUS
    notebook) takes `find_contours(mask, 0.5)[0]` -- the FIRST contour, which
    is ordered by position, not area. Ground truth has a single clean
    component so this never bites, but model predictions can carry spurious
    blobs: on the retrained Swin-UNet 91 of 200 frames had >1 component, and
    removing this filter took EF MAE from 11.44% to 41.50% (r 0.587 to 0.206),
    because EF needs all four of a patient's masks and one bad frame ruins the
    patient. Seven of the nine baselines are unaffected (--filter-ablation).

    Filtering is therefore not cosmetic -- without it the EF column can be noise.
    """
    from scipy import ndimage

    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return (lab == (int(np.argmax(sizes)) + 1)).astype(np.uint8)


def _patient_ef(job: tuple):
    """One patient's EF, or the error text. Module-level so a pool can run it."""
    pid, a2e, a2s, sp2, a4e, a4s, sp4, ef = job
    try:
        return CAMUSEFCalculator(lv_label=1, n_disks=20).compute_ef(
            a2e, a2s, sp2, a4e, a4s, sp4, ef_ground_truth=ef, patient_id=pid)
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:60]}"


# Smoke tests only: score the first N test patients. None (the default) scores all of them.
MAX_PATIENTS = None


def ef_for(masks: dict, gt_ef: dict, use_largest_cc: bool = True, pool=None) -> dict:
    calc = CAMUSEFCalculator(lv_label=1, n_disks=20)
    skipped = []
    jobs = []
    patients = sorted({k[0] for k in masks})[:MAX_PATIENTS]
    for pid in patients:
        need = [(pid, "2CH", "ED"), (pid, "2CH", "ES"),
                (pid, "4CH", "ED"), (pid, "4CH", "ES")]
        if not all(k in masks for k in need):
            skipped.append((pid, "missing view/phase"))
            continue
        if any(masks[k][0].sum() == 0 for k in need):
            skipped.append((pid, "empty LV prediction"))
            continue
        (a2e, sp2), (a2s, _), (a4e, sp4), (a4s, _) = (masks[k] for k in need)
        if use_largest_cc:
            a2e, a2s, a4e, a4s = (largest_cc(x) for x in (a2e, a2s, a4e, a4s))
        jobs.append((pid, a2e, a2s, sp2, a4e, a4s, sp4, gt_ef.get(pid)))
    # pool.map keeps patient order, so the result cannot depend on --workers.
    for job, r in zip(jobs, pool.map(_patient_ef, jobs, chunksize=1) if pool
                      else map(_patient_ef, jobs)):
        if isinstance(r, str):
            skipped.append((job[0], r))
        else:
            calc.results.append(r)
    st = calc.compute_statistics()
    st["n_skipped"] = len(skipped)
    st["skipped"] = skipped
    # Persist per-patient EF. Only the oracle carried this before, so when the
    # aggregate moved between runs there was no way to identify which patient
    # flipped. Additive: existing consumers read the aggregate keys unchanged.
    st["per_patient"] = [
        {"patient_id": r.patient_id, "ef_pred": r.ef_percent,
         "ef_gt": r.ef_ground_truth, "edv_ml": r.edv_ml, "esv_ml": r.esv_ml}
        for r in calc.results
    ]
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", default=str(ROOT / "results" / "base_models"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "CAMUS"))
    ap.add_argument("--models", nargs="*", default=None,
                    help="Restrict to these display names. Default: every model "
                         "with a checkpoint under --checkpoint-dir.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for the pinned deterministic evaluation.")
    ap.add_argument("--pin", default="full",
                    choices=["full", "cudnn", "tf32", "algos", "off"],
                    help="Which determinism controls to apply. 'full' ships; "
                         "the rest isolate one control for ablation.")
    ap.add_argument("--out", default=None,
                    help="Output JSON. Defaults to baseline_ef_native.json for "
                         "the base_models session, else ef_native_<session>.json.")
    ap.add_argument("--no-largest-cc", action="store_true",
                    help="Disable the largest-connected-component filter. Used "
                         "to quantify what the filter is worth; the filtered "
                         "path is what ships.")
    ap.add_argument("--filter-ablation", action="store_true",
                    help="From ONE inference pass, score EF both with and "
                         "without the filter, and count the frames whose LV "
                         "has more than one component. Same GPU and pass for "
                         "both arms, so the difference is the filter alone.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Evaluate only the first N models (smoke test).")
    ap.add_argument("--patients", type=int, default=None,
                    help="Score only the first N test patients (smoke test; the output is then not a valid result).")
    ap.add_argument("--workers", type=int, default=1,
                    help="Processes for the Simpson step, which is CPU-only and "
                         "takes most of a model's time. Needs fork, so WSL or "
                         "Linux; the result does not depend on it.")
    args = ap.parse_args()
    global MAX_PATIENTS
    MAX_PATIENTS = args.patients

    # Before anything touches CUDA, so the forked workers inherit no GPU state.
    pool = None
    if args.workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(args.workers)

    determinism = pin_determinism(args.seed, args.pin)
    print(f"[determinism] mode={determinism['mode']} seed={determinism['seed']} "
          f"cudnn.benchmark={determinism['cudnn_benchmark']} "
          f"cudnn.deterministic={determinism['cudnn_deterministic']} "
          f"tf32={determinism['tf32_matmul']} ({determinism['gpu']})", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)

    # reference EF from the CAMUS cfg files
    gt_ef: dict[str, float] = {}
    for pid in [ln.strip() for ln in (ROOT / "data" / "splits" / "test.txt").read_text().splitlines() if ln.strip()]:
        cfg = data_dir / pid / "Info_4CH.cfg"
        if cfg.exists():
            for line in cfg.read_text().splitlines():
                if line.startswith("EF:"):
                    gt_ef[pid] = float(line.split(":", 1)[1])

    ckpt_dir = Path(args.checkpoint_dir)
    session = ckpt_dir.name
    configs = find_model_checkpoints(ckpt_dir)
    if args.models:
        wanted = set(args.models)
        configs = [c for c in configs if c["display_name"] in wanted]
    if args.limit:
        configs = configs[: args.limit]
    print(f"[{session}] {len(configs)} model(s) with checkpoints")
    print()

    results = {}
    for cfg in configs:
        name = cfg["display_name"]
        try:
            masks = run_model(cfg, data_dir, device)
            if args.filter_ablation:
                from scipy import ndimage
                multi = sum(ndimage.label(m)[1] > 1 for m, _ in masks.values())
                results[name] = {
                    "filtered": ef_for(masks, gt_ef, use_largest_cc=True, pool=pool),
                    "unfiltered": ef_for(masks, gt_ef, use_largest_cc=False, pool=pool),
                    "n_frames": len(masks),
                    "n_multi_component_frames": int(multi),
                }
                r = results[name]["unfiltered"]
                print(f"{name:20s} filtered MAE="
                      f"{results[name]['filtered'].get('ef_mae', float('nan')):6.2f}%  "
                      f"multi-component frames {multi}/{len(masks)}", flush=True)
            else:
                results[name] = ef_for(masks, gt_ef,
                                       use_largest_cc=not args.no_largest_cc, pool=pool)
                r = results[name]
            print(f"{name:20s} MAE={r.get('ef_mae', float('nan')):6.2f}%  "
                  f"bias={r.get('ef_bias', float('nan')):+6.2f}%  "
                  f"r={r.get('ef_correlation', float('nan')):.3f}  "
                  f"EDV={r.get('edv_mean', float('nan')):6.1f} ml  "
                  f"(skipped {r['n_skipped']})", flush=True)
        except Exception as e:
            print(f"[fail] {name}: {type(e).__name__}: {str(e)[:120]}", flush=True)

    if args.out:
        out = Path(args.out)
    elif session == "base_models":
        out = ROOT / "results" / "yolo" / "baseline_ef_native.json"
    else:
        out = ROOT / "results" / "yolo" / f"ef_native_{session}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Record what produced these numbers alongside them. The whole point of
    # pinning is that the table reproduces, and a reader (or a future re-run)
    # has to be able to tell which determinism settings a given artefact was
    # measured under. Consumers key on ``ef_mae``, so this entry is ignored by
    # load_ef_native and by the table generators.
    results["_determinism"] = determinism
    results["_ef_orientation"] = EF_ORIENTATION
    out.write_text(json.dumps(results, indent=1))

    print(f"\nSaved {out}")
    print("\nCompare against Paper 1's resized-grid EF table (paper/tables/T4_ef.tex);")
    print("a changed ranking means that table needs regenerating.")


if __name__ == "__main__":
    main()
