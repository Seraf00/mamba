"""External validation on EchoNet-Dynamic: CAMUS-trained models scored on apical four-chamber videos, no retraining.

EchoNet-Dynamic (Ouyang et al., Nature 2020) gives, per video, an expert LV endocardial tracing at one end-diastolic
and one end-systolic frame (VolumeTracings.csv) and the clinically recorded EF (FileList.csv). For every model:

  * LV-cavity Dice and HD95 (pixels; the public videos carry no spacing) of label 1 against the tracing mask, on the
    112 x 112 video grid, at ED and at ES;
  * single-plane (A4C) method-of-disks EF from the predicted ED/ES masks, through the same contour, AV-plane and
    diameter routine as the CAMUS biplane EF (metrics/camus_ef_official._compute_diameters, V = pi/4 sum d^2 h),
    compared with the same EF from the tracing masks and with the recorded EF.

Preprocessing matches CAMUS evaluation: per-frame min-max to [0, 1], then the validation transform (resize to the
model's input size, Normalize). CAMUS arrays are nibabel (x, y), i.e. the display image transposed, so a video frame
(rows = depth) must be transposed before it reaches a network; whether it must also be mirrored laterally depends on
the two datasets' A4C conventions. That is not assumed: `--calibrate N` scores the four candidates (none, lr, T, T+lr)
on N videos of EchoNet's TRAIN split and fixes the best one for every model before the TEST split is touched.

The ED/ES label of each traced frame is assigned by tracing area (larger = ED), not by row order.

    python scripts/echonet_external.py --echonet /path/EchoNet-Dynamic \
        --checkpoint_dir results_fixed/r1_canonical --out results_fixed/echonet/echonet_r1.json
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'yolo'))

ORIENTATIONS = ('none', 'lr', 'T', 'T+lr')


def stem(name: str) -> str:
    return name[:-4] if name.lower().endswith('.avi') else name


def load_filelist(root: Path) -> dict:
    with open(root / 'FileList.csv', newline='') as f:
        return {stem(r['FileName']): r for r in csv.DictReader(f)}


def load_tracings(root: Path) -> dict:
    """{video: {frame: (n, 4) array of X1, Y1, X2, Y2}} in file order."""
    tr = defaultdict(lambda: defaultdict(list))
    with open(root / 'VolumeTracings.csv', newline='') as f:
        for r in csv.DictReader(f):
            tr[stem(r['FileName'])][int(float(r['Frame']))].append(
                [float(r['X1']), float(r['Y1']), float(r['X2']), float(r['Y2'])])
    return {v: {k: np.asarray(x) for k, x in d.items()} for v, d in tr.items()}


def tracing_mask(t: np.ndarray, shape) -> np.ndarray:
    """EchoNet's own construction: row 0 is the long axis; the chord ends of rows 1.. form the polygon."""
    from skimage.draw import polygon
    x = np.concatenate((t[1:, 0], np.flip(t[1:, 2])))
    y = np.concatenate((t[1:, 1], np.flip(t[1:, 3])))
    r, c = polygon(np.rint(y).astype(int), np.rint(x).astype(int), shape)
    m = np.zeros(shape, np.uint8)
    m[r, c] = 1
    return m


def read_frames(path: Path, wanted) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    out, i, last = {}, 0, max(wanted)
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        i += 1
    cap.release()
    return out


def to_model(img: np.ndarray, o: str) -> np.ndarray:
    if 'lr' in o:
        img = img[:, ::-1]
    if o.startswith('T'):
        img = img.T
    return np.ascontiguousarray(img)


def from_model(pred: np.ndarray, o: str) -> np.ndarray:
    if o.startswith('T'):
        pred = pred.T
    if 'lr' in o:
        pred = pred[:, ::-1]
    return np.ascontiguousarray(pred)


UPSCALE = 4   # 112 px -> 448 px before the CAMUS routine (see single_plane_volume)


def single_plane_volume(mask: np.ndarray, n_disks: int = 20) -> float:
    """A4C method of disks in pixel^3 (display orientation, isotropic pixels). EF is a ratio, so units cancel.

    The CAMUS routine finds the mitral plane with fixed pixel tolerances (a straight stretch within 8 px), tuned for
    CAMUS-sized masks. On a 112 x 112 EchoNet mask that tolerance covers a large part of the ventricle and the search
    can take a wall for the base: CAMUS ground-truth masks shrunk to 112 px give A4C EF biased by -9.4 points
    (MAE 9.55), and enlarging them 4x (nearest neighbour) before the routine brings it back to MAE 0.64, r 0.999.

    The routine also measures find_contours(...)[0], the first contour by position, not the largest. A fragment
    above the apex (a thin tip of an EchoNet tracing polygon can leave one) is found first and measured instead of
    the ventricle. So every mask, tracing or prediction, is reduced to its largest 4-connected component with holes
    filled, after the upscale, before the routine sees it.
    """
    import cv2
    from scipy import ndimage
    from metrics.camus_ef_official import _compute_diameters
    from eval_baseline_ef import largest_cc
    if mask.sum() == 0:
        return float('nan')
    mask = cv2.resize(mask.astype(np.uint8), (mask.shape[1] * UPSCALE, mask.shape[0] * UPSCALE),
                      interpolation=cv2.INTER_NEAREST)
    mask = ndimage.binary_fill_holes(largest_cc(mask)).astype(np.uint8)
    d, h = _compute_diameters(mask, (1.0, 1.0), n_disks)
    return float(np.pi / 4 * np.sum(np.asarray(d) ** 2) * h)


def ef_of(ed, es):
    v_ed, v_es = single_plane_volume(ed), single_plane_volume(es)
    return 100.0 * (v_ed - v_es) / v_ed if v_ed and np.isfinite(v_ed) and np.isfinite(v_es) else float('nan')


def build_cases(root: Path, split: str, limit: int, filelist: dict, tracings: dict):
    """[(video, recorded EF, {'ED': (frame, mask), 'ES': ...})] for videos with exactly two usable traced frames."""
    cases, skipped = [], defaultdict(int)
    names = sorted(v for v, r in filelist.items() if r.get('Split', '').upper() == split.upper())
    for v in names:
        if limit and len(cases) >= limit:
            break
        fr = tracings.get(v, {})
        if len(fr) != 2:
            skipped['not two traced frames'] += 1
            continue
        path = root / 'Videos' / f'{v}.avi'
        if not path.exists():
            skipped['video missing'] += 1
            continue
        frames = read_frames(path, set(fr))
        if set(frames) != set(fr):
            skipped['traced frame beyond video end'] += 1
            continue
        masks = {k: tracing_mask(t, frames[k].shape) for k, t in fr.items()}
        (a, b) = sorted(fr, key=lambda k: masks[k].sum(), reverse=True)    # larger area = ED
        cases.append((v, float(filelist[v]['EF']),
                      {'ED': (frames[a], masks[a]), 'ES': (frames[b], masks[b])}))
    return cases, dict(skipped)


def predict(model, img: np.ndarray, size: int, device, transform) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    x = img.astype(np.float64)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)                 # as CAMUSDataset.__getitem__
    t = transform(image=x.astype(np.float32), mask=np.zeros(x.shape, np.uint8))['image']
    t = (t if isinstance(t, torch.Tensor) else torch.from_numpy(t)).float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    with torch.no_grad():
        out = model(t.unsqueeze(0).to(device))
        if isinstance(out, dict):
            out = out.get('out', next(iter(out.values())))
        if isinstance(out, (tuple, list)):
            out = out[0]
        pred = out.argmax(1, keepdim=True).float()
        pred = F.interpolate(pred, size=img.shape, mode='nearest')
    return pred[0, 0].long().cpu().numpy()


_TRACING_EF = {}


def score(model, cfg, cases, orientation, device, with_ef=True):
    from data import get_transforms
    from evaluate_all_models import get_img_size
    from boundary_metrics import hd95
    from eval_baseline_ef import largest_cc
    size = get_img_size(cfg['name'])
    tf = get_transforms(split='val', img_size=(size, size))
    rows = []
    for v, ef_rec, ph in cases:
        rec = {'video': v, 'ef_recorded': ef_rec}
        lv = {}
        for p in ('ED', 'ES'):
            img, gt = ph[p]
            pr = from_model(predict(model, to_model(img, orientation), size, device, tf), orientation)
            m = largest_cc((pr == 1).astype(np.uint8))
            lv[p] = m
            inter = np.logical_and(m, gt).sum()
            rec[f'dice_{p}'] = float((2 * inter + 1e-6) / (m.sum() + gt.sum() + 1e-6))
            rec[f'hd95_px_{p}'] = hd95(m.astype(bool), gt.astype(bool), (1.0, 1.0)) if m.any() else float('nan')
        if with_ef:
            rec['ef_pred'] = ef_of(lv['ED'], lv['ES'])
            if v not in _TRACING_EF:   # the same for every model: compute it once per video
                _TRACING_EF[v] = ef_of(ph['ED'][1], ph['ES'][1])
            rec['ef_tracing'] = _TRACING_EF[v]
        rows.append(rec)
    return rows


def summarise(rows):
    def ok(k):
        return np.array([r[k] for r in rows if k in r and np.isfinite(r[k])], float)
    s = {'n_videos': len(rows)}
    for p in ('ED', 'ES'):
        s[f'dice_{p}_mean'] = float(ok(f'dice_{p}').mean())
        s[f'hd95_px_{p}_median'] = float(np.median(ok(f'hd95_px_{p}'))) if ok(f'hd95_px_{p}').size else None
    s['dice_mean'] = (s['dice_ED_mean'] + s['dice_ES_mean']) / 2
    if 'ef_pred' in rows[0]:
        for ref in ('ef_tracing', 'ef_recorded'):
            pairs = np.array([(r['ef_pred'], r[ref]) for r in rows
                              if np.isfinite(r['ef_pred']) and np.isfinite(r[ref])], float)
            d = pairs[:, 0] - pairs[:, 1]
            s[f'vs_{ref}'] = {'n': int(len(pairs)), 'mae': float(np.abs(d).mean()), 'bias': float(d.mean()),
                              'r': float(np.corrcoef(pairs.T)[0, 1]) if len(pairs) > 2 else None}
        pairs = np.array([(r['ef_tracing'], r['ef_recorded']) for r in rows if np.isfinite(r['ef_tracing'])], float)
        d = pairs[:, 0] - pairs[:, 1]
        s['tracing_oracle_vs_recorded'] = {'n': int(len(pairs)), 'mae': float(np.abs(d).mean()),
                                           'bias': float(d.mean()), 'r': float(np.corrcoef(pairs.T)[0, 1])}
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--echonet', required=True, help='folder with FileList.csv, VolumeTracings.csv and Videos/')
    ap.add_argument('--checkpoint_dir', default=str(ROOT / 'results_fixed' / 'r1_canonical'))
    ap.add_argument('--models', nargs='*', default=None, help='display names; default all in --checkpoint_dir')
    ap.add_argument('--split', default='TEST')
    ap.add_argument('--max_videos', type=int, default=0, help='smoke tests only; 0 = the whole split')
    ap.add_argument('--calibrate', type=int, default=40, help='TRAIN videos used to fix the orientation')
    ap.add_argument('--orientation', choices=ORIENTATIONS, default=None, help='skip calibration and use this one')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import torch
    from evaluate_all_models import _construct_and_load, find_model_checkpoints
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = Path(a.echonet)
    filelist, tracings = load_filelist(root), load_tracings(root)
    configs = find_model_checkpoints(Path(a.checkpoint_dir))
    if a.models:
        configs = [c for c in configs if c['display_name'] in set(a.models)]
    if not configs:
        raise SystemExit(f'no checkpoints in {a.checkpoint_dir}')
    print(f'{len(configs)} model(s) from {a.checkpoint_dir} on {device}')

    def load(cfg):
        m = _construct_and_load(cfg, device)
        return m.to(device).eval()

    calibration = None
    orientation = a.orientation
    if orientation is None:
        cal, cal_skip = build_cases(root, 'TRAIN', a.calibrate, filelist, tracings)
        print(f'calibration: {len(cal)} TRAIN videos (skipped {cal_skip})')
        calibration = {}
        for cfg in configs:
            m = load(cfg)
            calibration[cfg['display_name']] = {o: summarise(score(m, cfg, cal, o, device, with_ef=False))['dice_mean']
                                                for o in ORIENTATIONS}
            print(f"  {cfg['display_name']:22s} " +
                  '  '.join(f'{o}={d:.3f}' for o, d in calibration[cfg['display_name']].items()), flush=True)
            del m
        mean = {o: float(np.mean([c[o] for c in calibration.values()])) for o in ORIENTATIONS}
        orientation = max(mean, key=mean.get)
        calibration = {'videos': [c[0] for c in cal], 'per_model_dice': calibration, 'mean_dice': mean,
                       'chosen': orientation}
        print(f'orientation fixed from TRAIN: {orientation} (mean LV Dice {mean[orientation]:.3f})')

    cases, skipped = build_cases(root, a.split, a.max_videos, filelist, tracings)
    print(f'{a.split}: {len(cases)} videos (skipped {skipped})')
    results = {}
    for cfg in configs:
        t0 = time.time()
        m = load(cfg)
        rows = score(m, cfg, cases, orientation, device)
        del m
        s = summarise(rows)
        results[cfg['display_name']] = {'summary': s, 'per_video': rows}
        e = s.get('vs_ef_recorded', {})
        print(f"{cfg['display_name']:22s} Dice ED {s['dice_ED_mean']:.3f} ES {s['dice_ES_mean']:.3f}  "
              f"EF vs tracing MAE {s['vs_ef_tracing']['mae']:.2f}  vs recorded MAE {e.get('mae', float('nan')):.2f} "
              f"r {e.get('r') or float('nan'):.3f}  ({time.time() - t0:.0f} s)", flush=True)
    if results:
        o = next(iter(results.values()))['summary']['tracing_oracle_vs_recorded']
        print(f"tracing-mask single-plane EF vs recorded EF: MAE {o['mae']:.2f}, r {o['r']:.3f} (the floor)")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'checkpoint_dir': str(a.checkpoint_dir), 'split': a.split, 'orientation': orientation,
                               'calibration': calibration, 'skipped': skipped, 'ef_upscale': UPSCALE, 'ef_mask_clean': 'largest_cc+fill_holes',
                               'results': results}, indent=1))
    print(f'saved {out}')


if __name__ == '__main__':
    main()
