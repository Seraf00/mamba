#!/usr/bin/env python3
"""
Where the first-contour fault in the official Simpson code actually bites.

Paper C's filter ablation (eval_baseline_ef.py --filter-ablation) counts frames
whose LV has more than one component and scores EF with and without the filter.
This adds what that cannot show:

  * per frame, whether the filter changes the Simpson diameters at all. A stray
    component is only harmful if find_contours returns it first, so a frame can
    be multi-component and still be measured correctly;
  * the same ablation on the network grid rather than at native resolution,
    with the spacing scaled so that volumes stay physical. The native mask is a
    nearest-neighbour upsampling of that grid, so any component seen natively
    already exists there.

Usage:
    python scripts/yolo/ef_filter_grid.py --checkpoint-dir results_revision/r1_canonical \\
        --out results_revision/r1_canonical/ef_filter_grid_rtx4060.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "yolo"))

import eval_baseline_ef as E  # noqa: E402
from metrics.camus_ef_official import _compute_diameters  # noqa: E402


def frame_effect(masks: dict) -> dict:
    """Count multi-component frames, and those where the filter changes Simpson."""
    multi = changed = 0
    for m, sp in masks.values():
        if m.sum() == 0 or ndimage.label(m)[1] <= 1:
            continue
        multi += 1
        # Image orientation, as CAMUSEFCalculator.compute_ef passes them.
        d0, s0 = _compute_diameters(m.T.copy(), sp[::-1], 20)
        d1, s1 = _compute_diameters(E.largest_cc(m).T.copy(), sp[::-1], 20)
        changed += not (np.allclose(d0, d1) and np.isclose(s0, s1))
    return {"n_frames": len(masks), "multi_component": multi, "simpson_changed": changed}


def run_model(cfg: dict, data_dir: Path, device: torch.device):
    """Return (native masks, grid masks), both with the spacing that suits them."""
    size = E.get_img_size(cfg["name"])
    ds = E.CAMUSDataset(root_dir=str(data_dir), split="test",
                        transform=E.get_transforms(split="val", img_size=(size, size)),
                        include_info=True, include_native_mask=True)
    model = E._construct_and_load(cfg, device)
    model.to(device).eval()
    native, grid = {}, {}
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            logits = model(s["image"].unsqueeze(0).to(device).float())
            if isinstance(logits, dict):
                logits = logits.get("out", next(iter(logits.values())))
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            pred = logits.argmax(1)
            h, w = np.asarray(s["native_mask"]).shape[:2]
            nat = E.F.interpolate(pred.unsqueeze(1).float(), size=(h, w),
                                  mode="nearest").squeeze(1).long().cpu().numpy()[0]
            sp = tuple(s["pixel_spacing"])
            key = (s["patient_id"], s["view"], s["phase"])
            native[key] = ((nat == 1).astype(np.uint8), sp)
            grid[key] = ((pred[0].cpu().numpy() == 1).astype(np.uint8),
                         (sp[0] * h / size, sp[1] * w / size))
    del model
    torch.cuda.empty_cache()
    return native, grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "CAMUS"))
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    determinism = E.pin_determinism(a.seed, "full")
    device = torch.device("cuda")
    data_dir = Path(a.data_dir)
    gt_ef: dict[str, float] = {}
    for pid in [ln.strip() for ln in (ROOT / "data" / "splits" / "test.txt").read_text().splitlines() if ln.strip()]:
        for line in (data_dir / pid / "Info_4CH.cfg").read_text().splitlines():
            if line.startswith("EF:"):
                gt_ef[pid] = float(line.split(":", 1)[1])

    results = {"_determinism": determinism}
    for cfg in E.find_model_checkpoints(Path(a.checkpoint_dir)):
        name = cfg["display_name"]
        if a.models and name not in a.models:
            continue
        native, grid = run_model(cfg, data_dir, device)
        results[name] = {"native": frame_effect(native), "grid": frame_effect(grid)}
        for arm, masks in (("filtered", True), ("unfiltered", False)):
            st = E.ef_for(grid, gt_ef, use_largest_cc=masks)
            results[name]["grid"][arm] = {k: st.get(k) for k in
                                          ("ef_mae", "ef_correlation", "edv_mean",
                                           "n_patients", "n_skipped")}
        r = results[name]
        print(f"{name:20s} native {r['native']['multi_component']:3d} multi "
              f"{r['native']['simpson_changed']:3d} changed | "
              f"grid {r['grid']['multi_component']:3d} multi "
              f"{r['grid']['simpson_changed']:3d} changed  MAE "
              f"{r['grid']['filtered']['ef_mae']:.2f}/{r['grid']['unfiltered']['ef_mae']:.2f}",
              flush=True)
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
