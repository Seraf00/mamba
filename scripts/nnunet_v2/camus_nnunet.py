"""Official nnU-Net v2 on CAMUS, on Paper A's split, scored exactly like Paper A's nine architectures.

Three steps, each a subcommand:

  prepare   Write nnU-Net's raw dataset (Dataset501_CAMUS): every ED/ES frame of the 450 train + val patients as a
            training case, the 50 test patients as imagesTs. Images and masks are copied unchanged (2D NIfTI, labels
            1 LV cavity, 2 myocardium, 3 left atrium), so nnU-Net sees the native resolution and spacing.
  splits    After nnUNetv2_plan_and_preprocess: write splits_final.json with ONE fold whose train/val are Paper A's
            400 train and 50 validation patients, so fold 0 uses the same data as the other models.
  evaluate  Score nnUNetv2_predict's test predictions at native resolution with the project's own code: per-class
            Dice (2|A n B| / (|A| + |B|), smoothing 1e-6), HD95 and ASSD in mm (scripts/yolo/boundary_metrics.py,
            bit-identical to metrics.segmentation_metrics), and biplane Simpson's EF through the same official
            CAMUS routine and largest-component filter as scripts/yolo/eval_baseline_ef.py.

Use (paths are examples):
    python scripts/nnunet_v2/camus_nnunet.py prepare  --camus data/CAMUS --raw $nnUNet_raw
    nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity
    python scripts/nnunet_v2/camus_nnunet.py splits   --preprocessed $nnUNet_preprocessed
    nnUNetv2_train 501 2d 0
    nnUNetv2_predict -i $nnUNet_raw/Dataset501_CAMUS/imagesTs -o pred -d 501 -c 2d -f 0
    python scripts/nnunet_v2/camus_nnunet.py evaluate --camus data/CAMUS --pred pred --out nnunet_v2_test.json

`evaluate --selftest` scores the ground truth itself, written the way nnU-Net writes predictions (SimpleITK, image
geometry copied): Dice 1, HD95 0 and the EF oracle's 0.84% MAE prove the evaluation and orientation are right.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'yolo'))

DATASET = 'Dataset501_CAMUS'
FRAMES = [(v, p) for v in ('2CH', '4CH') for p in ('ED', 'ES')]
CLASSES = ('lv_endocardium', 'lv_epicardium', 'left_atrium')   # labels 1, 2, 3, as in Paper A's tables


def split_ids(name):
    return [ln.strip() for ln in (ROOT / 'data' / 'splits' / f'{name}.txt').read_text().splitlines() if ln.strip()]


def find(folder: Path, stem: str) -> Path:
    for ext in ('.nii.gz', '.nii'):
        if (folder / f'{stem}{ext}').exists():
            return folder / f'{stem}{ext}'
    raise FileNotFoundError(folder / stem)


def write_nii_gz(src: Path, dst: Path, label: bool = False):
    """Copy one frame as .nii.gz, geometry unchanged. Label maps are stored as uint8 (CAMUS stores them as float)."""
    if src.name.endswith('.nii.gz') and not label:
        shutil.copyfile(src, dst)
        return
    import nibabel as nib
    img = nib.load(str(src))
    data = np.asarray(img.dataobj)
    if label:
        if not np.array_equal(data, np.rint(data)) or data.min() < 0 or data.max() > 3:
            raise ValueError(f'{src}: not a 0-3 label map')
        data = data.astype(np.uint8)
    hdr = img.header.copy()
    hdr.set_data_dtype(data.dtype)
    nib.save(nib.Nifti1Image(data, img.affine, hdr), str(dst))


def prepare(a):
    camus, out = Path(a.camus), Path(a.raw) / DATASET
    for sub in ('imagesTr', 'labelsTr', 'imagesTs'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    n_tr = 0
    for pid in split_ids('train') + split_ids('val'):
        for v, p in FRAMES:
            case = f'{pid}_{v}_{p}'
            write_nii_gz(find(camus / pid, case), out / 'imagesTr' / f'{case}_0000.nii.gz')
            write_nii_gz(find(camus / pid, f'{case}_gt'), out / 'labelsTr' / f'{case}.nii.gz', label=True)
            n_tr += 1
    n_ts = 0
    for pid in split_ids('test'):
        for v, p in FRAMES:
            case = f'{pid}_{v}_{p}'
            write_nii_gz(find(camus / pid, case), out / 'imagesTs' / f'{case}_0000.nii.gz')
            n_ts += 1
    (out / 'dataset.json').write_text(json.dumps({
        'channel_names': {'0': 'US'},          # not 'CT', so nnU-Net z-scores each image
        'labels': {'background': 0, 'LV': 1, 'MYO': 2, 'LA': 3},
        'numTraining': n_tr,
        'file_ending': '.nii.gz',
        'name': 'CAMUS (Paper A split)',
    }, indent=1))
    print(f'{out}: {n_tr} training cases (train + val patients), {n_ts} test cases')


def splits(a):
    d = Path(a.preprocessed) / DATASET
    if not d.is_dir():
        raise SystemExit(f'{d} does not exist: run nnUNetv2_plan_and_preprocess first')
    fold = {'train': [f'{pid}_{v}_{p}' for pid in split_ids('train') for v, p in FRAMES],
            'val': [f'{pid}_{v}_{p}' for pid in split_ids('val') for v, p in FRAMES]}
    (d / 'splits_final.json').write_text(json.dumps([fold], indent=1))
    print(f'{d / "splits_final.json"}: fold 0 = {len(fold["train"])} train / {len(fold["val"])} val cases '
          '(Paper A train / validation patients)')


def _write_like_nnunet(seg: np.ndarray, ref: Path, dst: Path):
    """Write a label map the way nnU-Net's SimpleITKIO does: geometry copied from the input image."""
    import SimpleITK as sitk
    ref_img = sitk.ReadImage(str(ref))
    # nnU-Net reads the image with SimpleITK (array axes reversed relative to nibabel) and writes the
    # prediction back in the same geometry. Reproduce that round trip from a nibabel-oriented array.
    out = sitk.GetImageFromArray(seg.T.astype(np.uint8))
    out.SetSpacing(ref_img.GetSpacing())
    out.SetOrigin(ref_img.GetOrigin())
    out.SetDirection(ref_img.GetDirection())
    sitk.WriteImage(out, str(dst), True)


def evaluate(a):
    from data.camus_dataset import CAMUSPatient, load_nifti
    from boundary_metrics import hd95, assd
    from eval_baseline_ef import ef_for, EF_ORIENTATION

    camus, pred = Path(a.camus), Path(a.pred)
    if a.selftest:
        pred.mkdir(parents=True, exist_ok=True)
        for pid in split_ids('test'):
            for v, p in FRAMES:
                case = f'{pid}_{v}_{p}'
                gt = np.asarray(load_nifti(find(camus / pid, f'{case}_gt'))).astype(np.int64)
                _write_like_nnunet(gt, find(camus / pid, case), pred / f'{case}.nii.gz')
    frames, masks, gt_ef = [], {}, {}
    for pid in split_ids('test'):
        patient = CAMUSPatient(camus / pid)
        for line in (camus / pid / 'Info_4CH.cfg').read_text().splitlines():
            if line.startswith('EF:'):
                gt_ef[pid] = float(line.split(':', 1)[1])
        for v, p in FRAMES:
            case = f'{pid}_{v}_{p}'
            gt = np.asarray(patient.load_segmentation(v, p)).astype(np.int64)
            pr = np.rint(np.asarray(load_nifti(pred / f'{case}.nii.gz'))).astype(np.int64)
            if pr.shape != gt.shape:
                raise ValueError(f'{case}: prediction {pr.shape} vs ground truth {gt.shape} -- orientation?')
            sp = patient.get_pixel_spacing(v, p)
            rec = {'patient': pid, 'view': v, 'phase': p, 'quality': patient.get_image_quality(v),
                   'spacing': list(sp), 'dice': {}, 'hd95': {}, 'assd': {}}
            for k, c in enumerate(CLASSES, start=1):
                A, B = pr == k, gt == k
                rec['dice'][c] = float((2.0 * np.logical_and(A, B).sum() + 1e-6) / (A.sum() + B.sum() + 1e-6))
                rec['hd95'][c] = hd95(A, B, sp)
                rec['assd'][c] = assd(A, B, sp)
            frames.append(rec)
            masks[(pid, v, p)] = ((pr == 1).astype(np.uint8), tuple(sp))
    ef = ef_for(masks, gt_ef, use_largest_cc=True)
    mean = lambda key: float(np.nanmean([[f[key][c] for c in CLASSES] for f in frames]))
    res = {'model': a.label,
           'n_frames': len(frames), 'dice_mean_native': mean('dice'), 'hd95_mean_mm': mean('hd95'),
           'assd_mean_mm': mean('assd'), 'ef': ef, '_ef_orientation': EF_ORIENTATION,
           'selftest': bool(a.selftest), 'per_frame': frames}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{len(frames)} frames: Dice {res['dice_mean_native']:.4f} (native), HD95 {res['hd95_mean_mm']:.2f} mm, "
          f"ASSD {res['assd_mean_mm']:.2f} mm, EF MAE {ef.get('ef_mae', float('nan')):.2f} "
          f"(skipped {ef['n_skipped']}) -> {a.out}")
    if a.selftest:
        assert abs(res['dice_mean_native'] - 1) < 1e-9 and res['hd95_mean_mm'] < 1e-4, 'self-test: GT != GT'
        assert abs(ef['ef_mae'] - 0.84) < 0.005, f"self-test: oracle EF MAE {ef['ef_mae']} != 0.84"
        print('SELFTEST PASS: ground truth written like nnU-Net scores Dice 1, HD95 0 and the oracle EF 0.84')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--camus', required=True)
    p.add_argument('--raw', required=True)
    p = sub.add_parser('splits')
    p.add_argument('--preprocessed', required=True)
    p = sub.add_parser('evaluate')
    p.add_argument('--camus', required=True)
    p.add_argument('--pred', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--label', default='nnU-Net v2 (nnUNetTrainer, 2d, fold 0 = Paper A train/val split)',
                   help='name stored in the output JSON, e.g. which nnU-Net trainer produced the predictions')
    a = ap.parse_args()
    {'prepare': prepare, 'splits': splits, 'evaluate': evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
