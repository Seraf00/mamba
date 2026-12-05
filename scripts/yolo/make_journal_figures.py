#!/usr/bin/env python3
"""
Figures for the journal paper (paper3/figures), each read from the run artefacts.

    fig_encoding     the annulus problem and the filled-contour answer, on a real frame
    fig_forest       every configuration against the seed noise floor
    fig_compare      detector seeds against all baseline runs, and latency against resolution
    fig_qualitative  detector and nnU-Net against ground truth

CAMUS arrays load as (x, y), so frames are transposed for display: apex up.

Usage:
    python scripts/yolo/make_journal_figures.py
    python scripts/yolo/make_journal_figures.py --only forest compare
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# PAPER_A_RESULTS points at another results folder, such as the retrained results_fixed.
BASELINES = Path(os.environ.get("PAPER_A_RESULTS", ROOT / "results_revision"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "yolo"))

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "text.color": "#0b0b0b",
    "axes.labelcolor": "#52514e", "font.family": "DejaVu Sans",
})
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, BAND = "#0b0b0b", "#8a8984", "#e9e8e4"
RES = ROOT / "results" / "yolo"
OUT = ROOT / "paper3" / "figures"
GRADES = ["Good", "Medium", "Poor"]

FOREST_GROUPS = [
    ("Encoding", ["E1_seam", "E8_n32", "E10_seam_n32"]),
    ("Model", ["E2_v26s", "E2_v26m", "E2_v11n", "E2_v8n"]),
    ("Input size", ["E3_sz512", "E3_sz800", "E3_sz960"]),
    ("Mask prototypes", ["E4_mr2", "E4_mr1"]),
    ("Augmentation", ["E5_coco", "E5_none", "E5_echo_fliplr"]),
    ("Initialisation", ["E6_scratch"]),
    ("Training data", ["E7_seq"]),
    ("Boundary loss", ["E12_bw20", "E12_bw50", "E12_bw100"]),
    ("Loss gains, optimiser", ["E13_box_half", "E13_box_double", "E13_cls_double",
                               "E13_dfl_double", "E13_adamw", "E13_sgd"]),
]
SEEDS = ["E9_seed0", "E9_seed1", "E9_seed2"]
SHORT = {"E8_n32": "Filled, 32 vertices", "E10_seam_n32": "Seam, 32 vertices", "E1_seam": "Seam, 96 vertices"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def runs():
    return {r["run"]: r for r in csv.DictReader(open(RES / "all_runs.csv", encoding="utf-8"))}


def upright(a):
    return np.asarray(a).T


def overlay(ax, image, labels, title=None):
    """Grey frame with the three CAMUS structures tinted, apex up."""
    ax.imshow(upright(image), cmap="gray")
    lab = upright(labels)
    rgba = np.zeros((*lab.shape, 4))
    for c, col in ((1, BLUE), (2, AQUA), (3, ORANGE)):
        rgba[lab == c, :3] = matplotlib.colors.to_rgb(col)
        rgba[lab == c, 3] = 0.45
    ax.imshow(rgba)
    if title:
        ax.set_title(title, fontsize=8, color=INK)
    ax.axis("off")
    ax.set_anchor("N")


def test_picks():
    """First 4CH ED test frame per quality grade, as the benchmark's own grids choose."""
    from yolo_common import load_meta

    meta = load_meta(ROOT / "yolo_data" / "camus_edes")
    ids = (ROOT / "data" / "splits" / "test.txt").read_text().split()
    picks = {}
    for pid in ids:
        info = meta.get(f"{pid}_4CH_ED")
        if info and info.get("quality") in GRADES and info["quality"] not in picks:
            picks[info["quality"]] = f"{pid}_4CH_ED"
    return meta, picks


def frame(stem):
    import nibabel as nib

    pid, view, phase = stem.split("_")
    base = ROOT / "data" / "CAMUS" / pid / f"{pid}_{view}_{phase}"
    img = np.asarray(nib.load(str(base) + ".nii.gz").dataobj, dtype=float)
    lab = np.asarray(nib.load(str(base) + "_gt.nii").dataobj).astype(np.int64)
    return img, lab


def fig_encoding():
    from skimage.draw import polygon
    from skimage.measure import find_contours

    _, picks = test_picks()
    img, lab = frame(picks["Good"])

    def outline(mask, n=96):
        c = max(find_contours(mask.astype(float), 0.5), key=len)
        step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        t = np.linspace(0, step[-1], n, endpoint=False)
        return np.c_[np.interp(t, step, c[:, 0]), np.interp(t, step, c[:, 1])]

    def fill(poly):
        m = np.zeros(lab.shape, bool)
        rr, cc = polygon(poly[:, 0], poly[:, 1], lab.shape)
        m[rr, cc] = True
        return m

    disc, endo, la = outline(np.isin(lab, (1, 2))), outline(lab == 1), outline(lab == 3)
    recomposed = np.zeros(lab.shape, np.int64)
    recomposed[fill(la)] = 3
    recomposed[fill(disc)] = 2
    recomposed[fill(endo)] = 1

    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7))
    overlay(axes[0], img, lab, "(a) CAMUS labels")
    axes[1].imshow(upright(img), cmap="gray")
    for poly, col in ((disc, AQUA), (endo, BLUE), (la, ORANGE)):
        closed = np.r_[poly, poly[:1]]
        axes[1].plot(closed[:, 0], closed[:, 1], color=col, lw=1)  # transposed: x from axis 0
    axes[1].set_title("(b) Trained polygons", fontsize=8)
    axes[1].axis("off")
    axes[1].set_anchor("N")
    overlay(axes[2], img, recomposed, "(c) Recomposed labels")
    save(fig, "fig_encoding")


def fig_forest():
    from aggregate_results import RUN_LABEL

    R = runs()
    stock = R["E1_filled"]
    seeds = [R[s] for s in SEEDS]
    panels = (("hd95_mean", "HD95 (mm), lower is better", 1), ("dice_mean", "Mean Dice, higher is better", -1))
    rows, ticks = [], []
    y = 0
    for group, names in FOREST_GROUPS:
        ticks.append((y, group, True))
        y += 1
        for n in names:
            rows.append((y, n))
            ticks.append((y, SHORT.get(n, RUN_LABEL.get(n, n)), False))
            y += 1
        y += 0.4
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 6.6), sharey=True, gridspec_kw={"wspace": 0.08})
    counts = {}
    for ax, (key, xlabel, worse_sign) in zip(axes, panels):
        vals = [float(s[key]) for s in seeds]
        s0 = float(stock[key])
        floor = max(vals) - min(vals)
        ax.axvspan(s0 - floor, s0 + floor, color=BAND, zorder=0, lw=0)
        ax.axvline(s0, color=MUTED, lw=1, zorder=1)
        for v in vals:
            ax.plot([v, v], [-1.75, -1.05], color=INK, lw=1.4, solid_capstyle="round")
        n_worse = n_better = 0
        for yy, n in rows:
            v = float(R[n][key])
            d = (v - s0) * worse_sign
            worse, better = d > floor, d < -floor
            n_worse += worse
            n_better += better
            ax.plot(v, yy, "D" if worse else "o", ms=4.2 if worse else 4.5, color=ORANGE if worse else BLUE,
                    mec="white", mew=0.6, zorder=3, ls="none")
        counts[key] = (n_better, n_worse, len(rows), floor)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#e9e8e4", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([t[0] for t in ticks] + [-1.4])
    axes[0].set_yticklabels([t[1] for t in ticks] + ["Three seeds of stock"])
    for lab, t in zip(axes[0].get_yticklabels(), ticks + [(0, "", True)]):
        if t[2]:
            lab.set_fontweight("bold")
            lab.set_color(INK)
    axes[0].set_ylim(y, -2.3)
    axes[1].spines["left"].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", color=BLUE, ls="none", ms=4.5, label="Within the seed floor of stock"),
        plt.Line2D([], [], marker="D", color=ORANGE, ls="none", ms=4.2, label="Worse than stock by more than the floor"),
        plt.Line2D([], [], color=INK, lw=1.4, label="Individual seeds"),
        plt.Rectangle((0, 0), 1, 1, color=BAND, label="Stock (line) $\\pm$ seed floor"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.955))
    save(fig, "fig_forest")
    print("forest better/worse/total/floor:", counts)


def fig_compare():
    R = runs()
    groups = ("r1_canonical", "r2_seed1", "r2_seed2")
    base = []
    for g in groups:
        ev = json.loads((BASELINES / g / "evaluation" / "evaluation_results.json").read_text())["results"]
        for k, v in ev.items():
            if isinstance(v, dict) and v.get("hd95_mean") is not None:
                base.append((k, g, float(v["params_M"]), float(v["hd95_mean"])))
    det_h = [float(R[s]["hd95_mean"]) for s in SEEDS]
    assert len(base) == 19, len(base)
    # The caption and text state which baseline runs fall inside the detector's seed range; print it so a
    # regeneration against other baselines shows at once whether that statement still holds.
    inside = sorted((round(h, 3), k) for k, _, _, h in base if h <= max(det_h))
    print(f"detector seeds {min(det_h):.3f}-{max(det_h):.3f} mm; baseline runs at or below the worst seed: {inside}; "
          f"lowest other baseline run {min(h for _, _, _, h in base if h > max(det_h)):.3f} mm")

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"wspace": 0.38})
    a.scatter([x[2] for x in base], [x[3] for x in base], s=20, color=BLUE, edgecolor="white", lw=0.5, label="Baselines (19 runs)", zorder=3)
    a.scatter([2.7] * 3, det_h, s=24, marker="D", color=ORANGE, edgecolor="white", lw=0.5, label="YOLO26n-seg (3 seeds)", zorder=4)
    a.set_xscale("log")
    a.set_xticks([2, 5, 10, 20, 50, 100])
    a.set_xticklabels(["2", "5", "10", "20", "50", "100"])
    a.set_xlabel("Parameters (M, log scale)")
    a.set_ylabel("HD95 (mm)")
    a.grid(color="#e9e8e4", lw=0.5)
    a.set_axisbelow(True)
    # Label the best and the worst baseline; offsets are in points, TransUNet's to the left of its 3 runs.
    names = {"transunet": ("TransUNet (3 runs)", (-6, 7), "right"),
             "dense_context_unet": ("DenseContextU-Net", (5, -2), "left")}
    for k, g, p, h in base:
        if g == "r1_canonical" and k in names:
            label, off, ha = names[k]
            a.annotate(label, (p, h), xytext=off, textcoords="offset points", fontsize=7, color="#52514e", ha=ha)
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7)
    a.set_title("(a) Boundary error against model size", fontsize=8, loc="left")

    lat = json.loads((RES / "latency_fair.json").read_text())
    disp = {"unet_v1": "UNet-V1", "unet_v2": "UNet-V2", "unet_resnet": "UNet-ResNet", "deeplab_v3": "DeepLabV3+", "nnunet": "nnU-Net",
            "dense_context_unet": "DenseCtx", "fpn": "FPN-UNet", "transunet": "TransUNet", "swin_unet": "Swin-UNet (224/448)"}
    ends = []
    for k, v in lat["baselines"].items():
        lo, hi = v.get("raw_fwd_256") or v.get("raw_fwd_224"), v.get("raw_fwd_640") or v.get("raw_fwd_448")
        if lo and hi:
            b.plot([0, 1], [lo["median_ms"], hi["median_ms"]], color=BLUE, lw=1, marker="o", ms=3, zorder=2)
            ends.append([hi["median_ms"], disp.get(k, k), "#52514e"])
    y = lat["yolo"]
    y0, y1 = y["raw_fwd_256"]["median_ms"], y["raw_fwd_640"]["median_ms"]
    b.plot([0, 1], [y0, y1], color=ORANGE, lw=2, marker="D", ms=4, zorder=3)
    ends.append([y1, "YOLO26n-seg", ORANGE])
    b.set_yscale("log")
    b.set_xlim(-0.08, 1.0)
    b.set_xticks([0, 1])
    b.set_xticklabels(["256 px", "640 px"])
    ticks = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    lo_y, hi_y = b.get_ylim()
    b.set_yticks([t for t in ticks if lo_y <= t <= hi_y])
    b.set_yticklabels([str(t) for t in ticks if lo_y <= t <= hi_y])
    b.minorticks_off()
    b.set_ylabel("Raw forward latency (ms, log scale)")
    b.grid(axis="y", color="#e9e8e4", lw=0.5)
    b.set_axisbelow(True)
    # Direct labels, nudged apart on the log axis so none overlap.
    ends.sort()
    placed = []
    for v, name, col in ends:
        ly = np.log10(v)
        if placed and ly - placed[-1] < 0.13:
            ly = placed[-1] + 0.13
        placed.append(ly)
        b.annotate(name, xy=(1, v), xytext=(1.04, 10 ** ly), textcoords=("data", "data"), fontsize=6.3, color=col, va="center", annotation_clip=False,
                   arrowprops=dict(arrowstyle="-", color="#d7d6d1", lw=0.4, shrinkA=0, shrinkB=0))
    b.set_title("(b) Latency against input size", fontsize=8, loc="left")
    save(fig, "fig_compare")


def fig_qualitative():
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    from data import get_transforms
    from eval_baseline_ef import pin_determinism
    from eval_ef import predict_labelmap
    from evaluate_all_models import _construct_and_load, find_model_checkpoints

    pin_determinism(42, "full")
    meta, picks = test_picks()
    grades = [g for g in GRADES if g in picks]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(str(ROOT / "yolo_runs" / "E1_filled" / "weights" / "best.pt"))
    kw = dict(imgsz=640, conf=0.25, retina_masks=True, device=0 if device.type == "cuda" else "cpu", verbose=False)
    # The strongest baseline on both axes in the retrained benchmark (results_fixed): TransUNet.
    cfg = next(c for c in find_model_checkpoints(BASELINES / "r1_canonical") if c["display_name"] == "transunet")
    net = _construct_and_load(cfg, device).to(device).eval()
    tf = get_transforms(split="val", img_size=(256, 256))

    fig, axes = plt.subplots(3, len(grades), figsize=(6.6, 6.9), gridspec_kw={"wspace": 0.03, "hspace": 0.1})
    rows = ("Ground truth", "YOLO26n-seg (seed 0)", "TransUNet")
    for j, g in enumerate(grades):
        stem = picks[g]
        img, gt = frame(stem)
        norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
        png = ROOT / "yolo_data" / "camus_edes" / "images" / "test" / f"{stem}.png"
        yl = predict_labelmap(yolo, png, gt.shape[:2], "filled", kw)
        x = tf(image=norm.astype(np.float32), mask=gt.astype(np.uint8))["image"]
        x = torch.as_tensor(x).float()
        x = (x.unsqueeze(0) if x.ndim == 2 else x).unsqueeze(0).to(device)
        with torch.no_grad():
            out = net(x)
        out = out["out"] if isinstance(out, dict) else out[0] if isinstance(out, (tuple, list)) else out
        nn = F.interpolate(out.argmax(1, keepdim=True).float(), size=gt.shape[:2], mode="nearest")[0, 0].long().cpu().numpy()
        for i, lab in enumerate((gt, yl, nn)):
            overlay(axes[i][j], norm, lab)
        axes[0][j].set_title(f"{g} image quality", fontsize=8)
    for i, name in enumerate(rows):
        axes[i][0].text(-0.03, 0.5, name, transform=axes[i][0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    save(fig, "fig_qualitative")


FIGS = {"encoding": fig_encoding, "forest": fig_forest, "compare": fig_compare, "qualitative": fig_qualitative}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(FIGS), default=list(FIGS))
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default paper3/figures)")
    args = ap.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        FIGS[name]()


if __name__ == "__main__":
    main()
