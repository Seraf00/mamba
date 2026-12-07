"""Evidence Paper A's pre-submission review asked for, computed from the canonical checkpoints.

--part boundary  (GPU, ~15 min) per-frame HD95 three ways for all nine baselines:
                 native grid; 256 grid with the native spacing (the reporting error); 256 grid
                 with the spacing rescaled per axis (what a correct resized score would be).
--part dataset   (CPU) ED/ES frame order and quality grade for all 500 patients, and the
                 outlying test patient's EF with its phase labels as recorded and swapped.
--part qualitative  (GPU) rebuilds paper/figures/fig_qualitative from the canonical checkpoints.
--part fullhd    (GPU) full LV-endocardium Hausdorff at ED and ES, for the leaderboard comparison.
--part nativedice  (GPU, ~10 min) per-class Dice of all nine on the native grid, next to their own-grid Dice.

Writes results_revision/paper_a_review/{boundary_three_ways,dataset_audit}.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'yolo'))

# PAPER_A_RESULTS points at another results folder, such as the retrained results_fixed.
RESULTS = Path(os.environ.get('PAPER_A_RESULTS', ROOT / 'results_revision'))
OUT = RESULTS / 'paper_a_review'
DATA = ROOT / 'data' / 'CAMUS'
CANON = RESULTS / 'r1_canonical'
CLASSES = ('lv_endocardium', 'lv_epicardium', 'left_atrium')


def part_boundary():
    import torch
    import torch.nn.functional as F
    from data import CAMUSDataset, get_transforms
    from eval_baseline_ef import pin_determinism
    from evaluate_all_models import _construct_and_load, find_model_checkpoints, get_img_size
    from metrics import SegmentationMetrics

    det = pin_determinism(42, 'full')
    device = torch.device('cuda')

    def score(pred, gt, spacing):
        m = SegmentationMetrics(num_classes=4)
        m.update(pred, gt, spacing=[spacing])
        r = m.compute()
        return {c: float(r[f'hd95_{c}']) if f'hd95_{c}' in r else float('nan') for c in CLASSES}

    store = {}
    for cfg in find_model_checkpoints(CANON):
        size = get_img_size(cfg['name'])
        ds = CAMUSDataset(root_dir=str(DATA), split='test',
                          transform=get_transforms(split='val', img_size=(size, size)),
                          include_info=True, include_native_mask=True)
        model = _construct_and_load(cfg, device).to(device).eval()
        frames = []
        with torch.no_grad():
            for i in range(len(ds)):
                s = ds[i]
                out = model(s['image'].unsqueeze(0).to(device).float())
                if isinstance(out, dict):
                    out = out.get('out', next(iter(out.values())))
                if isinstance(out, (tuple, list)):
                    out = out[0]
                pred = out.argmax(1).cpu()
                gt = torch.as_tensor(np.asarray(s['mask'])).long().unsqueeze(0)
                nm = np.asarray(s['native_mask'])
                h, w = nm.shape[:2]
                gt_nat = torch.from_numpy(nm).long().unsqueeze(0)
                pred_nat = F.interpolate(pred.unsqueeze(1).float(), size=(h, w),
                                         mode='nearest').squeeze(1).long()
                sp = tuple(float(x) for x in s['pixel_spacing'])
                frames.append({
                    'patient': s['patient_id'], 'view': s['view'], 'phase': s['phase'],
                    'quality': s.get('quality'), 'native_shape': [h, w], 'spacing': sp,
                    'native': score(pred_nat, gt_nat, sp),
                    'grid_native_spacing': score(pred, gt, sp),
                    'grid_rescaled': score(pred, gt, (sp[0] * h / size, sp[1] * w / size)),
                })
        del model
        torch.cuda.empty_cache()
        store[cfg['name']] = frames
        native = np.nanmean([[f['native'][c] for c in CLASSES] for f in frames])
        print(cfg['name'], 'native HD95', round(float(native), 3), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'boundary_three_ways.json').write_text(json.dumps({'_determinism': det, 'models': store}))


def part_fullhd():
    """Full (100th-percentile) LV-endocardium Hausdorff at ED and ES, the statistic the leaderboard reports."""
    import torch
    import torch.nn.functional as F
    from data import CAMUSDataset, get_transforms
    from eval_baseline_ef import pin_determinism
    from evaluate_all_models import _construct_and_load, find_model_checkpoints, get_img_size
    from metrics.segmentation_metrics import HausdorffDistance

    pin_determinism(42, 'full')
    device = torch.device('cuda')
    out = {}
    for cfg in find_model_checkpoints(CANON):
        size = get_img_size(cfg['name'])
        ds = CAMUSDataset(root_dir=str(DATA), split='test',
                          transform=get_transforms(split='val', img_size=(size, size)),
                          include_info=True, include_native_mask=True)
        model = _construct_and_load(cfg, device).to(device).eval()
        vals = {'ED': [], 'ES': []}
        with torch.no_grad():
            for i in range(len(ds)):
                s = ds[i]
                o = model(s['image'].unsqueeze(0).to(device).float())
                o = o.get('out', next(iter(o.values()))) if isinstance(o, dict) else o
                o = o[0] if isinstance(o, (tuple, list)) else o
                pred = o.argmax(1).cpu()
                nm = np.asarray(s['native_mask'])
                gt = torch.from_numpy(nm).long().unsqueeze(0)
                pn = F.interpolate(pred.unsqueeze(1).float(), size=nm.shape[:2], mode='nearest').squeeze(1).long()
                sp = tuple(float(x) for x in s['pixel_spacing'])
                r = HausdorffDistance(percentile=None, spacing=sp)(pn, gt, class_idx=1)
                if 'class_1_hd' in r and np.isfinite(r['class_1_hd']):
                    vals[s['phase']].append(float(r['class_1_hd']))
        del model
        torch.cuda.empty_cache()
        out[cfg['name']] = {p: {'mean_mm': float(np.mean(v)), 'n': len(v)} for p, v in vals.items()}
        print(cfg['name'], json.dumps(out[cfg['name']]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'full_hausdorff_lv_endo.json').write_text(json.dumps(out, indent=1))


def part_nativedice(models=None, max_frames=0):
    """Per-class Dice on one common grid: every prediction upsampled to the native image by nearest neighbour.

    Table 1 scores each network on its own input grid (256, and 224 for Swin-UNet). This scores all nine on the
    native grid against the native expert mask, the same way the boundary metrics are computed, and keeps the
    own-grid Dice of the same frames so the two can be compared frame by frame. Dice is the project formula,
    2|A n B| / (|A| + |B|) with smoothing 1e-6, on labels 1 (LV cavity), 2 (myocardium) and 3 (left atrium).
    """
    import torch
    import torch.nn.functional as F
    from data import CAMUSDataset, get_transforms
    from eval_baseline_ef import pin_determinism
    from evaluate_all_models import _construct_and_load, find_model_checkpoints, get_img_size

    det = pin_determinism(42, 'full')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def dice(pred, gt):
        p, g = np.asarray(pred), np.asarray(gt)
        out = {}
        for k, c in enumerate(CLASSES, start=1):
            a, b = p == k, g == k
            out[c] = float((2.0 * np.logical_and(a, b).sum() + 1e-6) / (a.sum() + b.sum() + 1e-6))
        return out

    store = {}
    for cfg in find_model_checkpoints(CANON):
        if models and cfg['name'] not in models:
            continue
        size = get_img_size(cfg['name'])
        ds = CAMUSDataset(root_dir=str(DATA), split='test',
                          transform=get_transforms(split='val', img_size=(size, size)),
                          include_info=True, include_native_mask=True)
        model = _construct_and_load(cfg, device).to(device).eval()
        frames = []
        n = len(ds) if not max_frames else min(max_frames, len(ds))
        with torch.no_grad():
            for i in range(n):
                s = ds[i]
                out = model(s['image'].unsqueeze(0).to(device).float())
                if isinstance(out, dict):
                    out = out.get('out', next(iter(out.values())))
                if isinstance(out, (tuple, list)):
                    out = out[0]
                pred = out.argmax(1).cpu()
                nm = np.asarray(s['native_mask'])
                h, w = nm.shape[:2]
                pred_nat = F.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode='nearest').squeeze(1).long()
                frames.append({'patient': s['patient_id'], 'view': s['view'], 'phase': s['phase'],
                               'grid_size': size, 'native_shape': [h, w],
                               'native': dice(pred_nat[0].numpy(), nm),
                               'grid': dice(pred[0].numpy(), np.asarray(s['mask']))})
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        store[cfg['name']] = frames
        nat = np.mean([[f['native'][c] for c in CLASSES] for f in frames])
        grd = np.mean([[f['grid'][c] for c in CLASSES] for f in frames])
        print(f"{cfg['name']:20s} grid {size}: Dice {grd:.4f} on its grid, {nat:.4f} at native", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    name = 'native_dice.json' if not (models or max_frames) else 'native_dice_partial.json'
    (OUT / name).write_text(json.dumps({'_determinism': det, '_device': str(device), 'models': store}))
    print('wrote', OUT / name)


def part_qualitative():
    """Prediction contours against ground truth, one 4CH ED frame per view grade, with the apex magnified."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch
    from data import CAMUSDataset, get_transforms
    from eval_baseline_ef import pin_determinism
    from evaluate_all_models import _construct_and_load, find_model_checkpoints

    pin_determinism(42, 'full')
    device = torch.device('cuda')
    grades = ('Good', 'Medium', 'Poor')
    # Best, middle and last of the retrained benchmark (results_fixed): one from each part of Table 1.
    rows = (('transunet', 'TransUNet'), ('nnunet', 'nnU-Net-style'), ('dense_context_unet', 'DenseContextU-Net'))
    ds = CAMUSDataset(root_dir=str(DATA), split='test', transform=get_transforms(split='val', img_size=(256, 256)),
                      include_info=True, include_native_mask=False)
    picks = {}
    for i in range(len(ds)):
        s = ds[i]
        if s['view'] == '4CH' and s['phase'] == 'ED' and s.get('quality') in grades and s['quality'] not in picks:
            picks[s['quality']] = i
    cfgs = {c['name']: c for c in find_model_checkpoints(CANON)}
    colours = {'endo': '#e4572e', 'epi': '#3fb950', 'la': '#58a6ff'}

    def outlines(ax, mask, dashed):
        # Displayed transposed so that the apex is at the top, as in the other figures.
        m = np.asarray(mask).T
        parts = (('endo', m == 1), ('epi', (m == 1) | (m == 2)), ('la', m == 3))
        for name, b in parts:
            if b.any():
                ax.contour(b.astype(float), levels=[0.5], colors='white' if dashed else colours[name],
                           linewidths=0.8 if dashed else 1.1, linestyles='--' if dashed else '-')

    fig, axes = plt.subplots(len(rows), len(grades), figsize=(7.2, 7.4), constrained_layout=True)
    for r, (name, label) in enumerate(rows):
        model = _construct_and_load(cfgs[name], device).to(device).eval()
        for c, g in enumerate(grades):
            s = ds[picks[g]]
            with torch.no_grad():
                out = model(s['image'].unsqueeze(0).to(device).float())
            out = out['out'] if isinstance(out, dict) else out
            pred = out.argmax(1)[0].cpu().numpy()
            img = s['image'].numpy()[0].T
            gt = np.asarray(s['mask'])
            ax = axes[r][c]
            ax.imshow(img, cmap='gray', vmin=img.min(), vmax=img.max())
            outlines(ax, gt, True)
            outlines(ax, pred, False)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f'{g}-quality view', fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
            # The apex is the most error-prone region; magnify it in the black corner of the sector.
            ys, xs = np.nonzero((gt.T == 1) | (gt.T == 2))
            top = int(ys.min())
            cx = int(np.median(xs[ys < top + 12]))
            win = 34
            inset = ax.inset_axes([0.0, 0.62, 0.38, 0.38])
            inset.imshow(img, cmap='gray', vmin=img.min(), vmax=img.max())
            outlines(inset, gt, True)
            outlines(inset, pred, False)
            inset.set_xlim(cx - win, cx + win)
            inset.set_ylim(top + 2 * win - 8, top - 8)
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_edgecolor('white')
                spine.set_linewidth(0.8)
            ax.indicate_inset_zoom(inset, edgecolor='white', linewidth=0.6, alpha=0.9)
        del model
        torch.cuda.empty_cache()
    out = ROOT / 'paper' / 'figures' / 'fig_qualitative'
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{out}.pdf', bbox_inches='tight')
    print('wrote', out, {g: ds[i]['patient_id'] for g, i in picks.items()})


def _gt(pid, view, phase):
    import nibabel as nib
    img = nib.load(str(DATA / pid / f'{pid}_{view}_{phase}_gt.nii.gz'))
    z = img.header.get_zooms()
    return (np.asarray(img.dataobj).squeeze() == 1).astype(np.uint8), (float(z[0]), float(z[1]))


def _ef(pid, phases_2ch, phases_4ch):
    from metrics import CAMUSEFCalculator
    a2e, sp2 = _gt(pid, '2CH', phases_2ch[0])
    a2s, _ = _gt(pid, '2CH', phases_2ch[1])
    a4e, sp4 = _gt(pid, '4CH', phases_4ch[0])
    a4s, _ = _gt(pid, '4CH', phases_4ch[1])
    r = CAMUSEFCalculator(lv_label=1, n_disks=20).compute_ef(a2e, a2s, sp2, a4e, a4s, sp4, patient_id=pid)
    return {'ef': float(r.ef_percent), 'edv_ml': float(r.edv_ml), 'esv_ml': float(r.esv_ml)}


def _info(pid, view):
    out = {}
    for line in (DATA / pid / f'Info_{view}.cfg').read_text().splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            out[k.strip()] = v.strip()
    return out


def part_dataset():
    splits = {s: (ROOT / 'data' / 'splits' / f'{s}.txt').read_text().split() for s in ('train', 'val', 'test')}
    assert not (set(splits['train']) & set(splits['val']) or set(splits['train']) & set(splits['test'])
                or set(splits['val']) & set(splits['test']))
    patients = {}
    for split, ids in splits.items():
        for pid in ids:
            i2, i4 = _info(pid, '2CH'), _info(pid, '4CH')
            rec = {'split': split, 'ef': float(i2['EF']),
                   'quality': {'2CH': i2['ImageQuality'], '4CH': i4['ImageQuality']},
                   'frames': {'2CH': [int(i2['ED']), int(i2['ES'])], '4CH': [int(i4['ED']), int(i4['ES'])]}}
            patients[pid] = rec
    inverted = sorted(p for p, r in patients.items() if any(a > b for a, b in r['frames'].values()))
    n_both = sum(1 for p in inverted if all(a > b for a, b in patients[p]['frames'].values()))

    # EF from the ground-truth masks, for every patient whose ED/ES frame order is reversed.
    checks = {}
    for pid in inverted:
        r = patients[pid]
        as_labelled = _ef(pid, ('ED', 'ES'), ('ED', 'ES'))
        entry = {'split': r['split'], 'recorded_ef': r['ef'], 'frames': r['frames'], 'as_labelled': as_labelled}
        for view, name in (('2CH', 'swap_2ch'), ('4CH', 'swap_4ch')):
            if r['frames'][view][0] > r['frames'][view][1]:
                p2 = ('ES', 'ED') if view == '2CH' else ('ED', 'ES')
                p4 = ('ES', 'ED') if view == '4CH' else ('ED', 'ES')
                entry[name] = _ef(pid, p2, p4)
        checks[pid] = entry

    # Single-plane areas of the outlier, the most direct look at which frame is larger.
    areas = {f'{v}_{ph}': int(_gt('patient0217', v, ph)[0].sum()) for v in ('2CH', '4CH') for ph in ('ED', 'ES')}
    if 'patient0217' not in checks:
        checks['patient0217'] = {'recorded_ef': patients['patient0217']['ef'],
                                 'as_labelled': _ef('patient0217', ('ED', 'ES'), ('ED', 'ES'))}
    checks['patient0217']['areas_px'] = areas
    checks['patient0217']['swap_both'] = _ef('patient0217', ('ES', 'ED'), ('ES', 'ED'))

    quality = {}
    for split in splits:
        c = {}
        for pid in splits[split]:
            for v in ('2CH', '4CH'):
                q = patients[pid]['quality'][v]
                c[q] = c.get(q, 0) + 1
        quality[split] = c
    mixed = sum(1 for p in splits['test'] if patients[p]['quality']['2CH'] != patients[p]['quality']['4CH'])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'dataset_audit.json').write_text(json.dumps({
        'split_sizes': {k: len(v) for k, v in splits.items()}, 'overlap': 0,
        'inverted_patients': inverted, 'inverted_in_both_views': n_both, 'checks': checks,
        'view_quality_counts': quality, 'test_patients_with_differing_view_grades': mixed,
        'patients': patients}, indent=1))
    print('inverted', len(inverted), 'in both views', n_both, 'by split',
          {s: sum(1 for p in inverted if patients[p]['split'] == s) for s in splits})
    print('quality per view', quality, 'test patients with differing grades', mixed)
    for pid in sorted(checks):
        print(pid, json.dumps(checks[pid]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['boundary', 'dataset', 'qualitative', 'fullhd', 'nativedice'], required=True)
    ap.add_argument('--models', nargs='*', help='nativedice only: score these models (default all nine)')
    ap.add_argument('--max_frames', type=int, default=0, help='nativedice only: first N test frames (a quick test)')
    a = ap.parse_args()
    if a.part == 'nativedice':
        part_nativedice(a.models, a.max_frames)
    else:
        {'boundary': part_boundary, 'dataset': part_dataset, 'qualitative': part_qualitative,
         'fullhd': part_fullhd}[a.part]()
