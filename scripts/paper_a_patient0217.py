"""Which of patient0217's released frames do its masks belong to? Paper A quotes the printed values.

Usage: python scripts/paper_a_patient0217.py
"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib, torch, torch.nn.functional as F
ROOT = Path('D:/Papers/Paper1')
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'scripts/yolo')]
from data import CAMUSDataset, get_transforms
from evaluate_all_models import _construct_and_load, find_model_checkpoints

D = ROOT / 'data/CAMUS'
def load(pid, name):
    return np.asarray(nib.load(str(D / pid / f'{pid}_{name}.nii.gz')).dataobj).squeeze()

for pid, view in (('patient0217', '2CH'), ('patient0217', '4CH'), ('patient0185', '2CH'), ('patient0185', '4CH')):
    info = dict(l.split(':', 1) for l in (D / pid / f'Info_{view}.cfg').read_text().splitlines() if ':' in l)
    img = {p: load(pid, f'{view}_{p}') for p in ('ED', 'ES')}
    gt = {p: load(pid, f'{view}_{p}_gt') for p in ('ED', 'ES')}
    seq = load(pid, f'{view}_half_sequence'); sgt = load(pid, f'{view}_half_sequence_gt')
    print(pid, view, 'cfg ED', info['ED'].strip(), 'ES', info['ES'].strip(), 'seq', seq.shape)
    for p in ('ED', 'ES'):
        i_match = [int(np.argmin([np.abs(img[p].astype(float) - seq[..., t].astype(float)).mean() for t in range(seq.shape[-1])])) + 1]
        g_match = [int(np.argmax([(gt[p] == sgt[..., t]).mean() for t in range(sgt.shape[-1])])) + 1]
        lv_seq = [(sgt[..., t] == 1).sum() for t in range(sgt.shape[-1])]
        print(f'  {p}: image is seq frame {i_match[0]}, mask is seq frame {g_match[0]}, LV px {int((gt[p] == 1).sum())}; seq LV px first {lv_seq[0]} last {lv_seq[-1]} max {max(lv_seq)} at {int(np.argmax(lv_seq)) + 1} min {min(lv_seq)} at {int(np.argmin(lv_seq)) + 1}')

ef = json.loads((ROOT / 'results_revision/r1_canonical/baseline_ef_native.json').read_text())
for m in ('nnunet', 'deeplab_v3', 'unet_v1', 'transunet', 'unet_resnet', 'unet_v2', 'fpn', 'dense_context_unet', 'swin_unet'):
    r = [x for x in ef[m]['per_patient'] if x['patient_id'] == 'patient0217'][0]
    print(m, r)

device = torch.device('cuda')
ds = CAMUSDataset(root_dir=str(D), split='test', transform=get_transforms(split='val', img_size=(256, 256)), include_info=True, include_native_mask=True)
idx = [i for i in range(len(ds)) if ds.samples[i].get('patient_id', '') == 'patient0217'] if hasattr(ds, 'samples') and isinstance(ds.samples[0], dict) else list(range(len(ds)))
cfgs = {c['name']: c for c in find_model_checkpoints(ROOT / 'results_revision/r1_canonical')}
model = _construct_and_load(cfgs['nnunet'], device).to(device).eval()
frames = {}
for i in idx:
    s = ds[i]
    if s['patient_id'] != 'patient0217':
        continue
    with torch.no_grad():
        out = model(s['image'].unsqueeze(0).to(device).float())
    out = out['out'] if isinstance(out, dict) else out
    pr = out.argmax(1)
    nm = np.asarray(s['native_mask'])
    pn = F.interpolate(pr.unsqueeze(1).float(), size=nm.shape[:2], mode='nearest')[0, 0].long().cpu().numpy()
    frames[(s['view'], s['phase'])] = (pn, nm)
for v in ('2CH', '4CH'):
    for p in ('ED', 'ES'):
        pn, nm = frames[(v, p)]
        other = frames[(v, 'ES' if p == 'ED' else 'ED')][1]
        d = lambda a, b: 2 * ((a == 1) & (b == 1)).sum() / max(1, (a == 1).sum() + (b == 1).sum())
        print(v, p, 'pred LV px', int((pn == 1).sum()), 'GT LV px', int((nm == 1).sum()), 'Dice vs own mask', round(float(d(pn, nm)), 3), 'Dice vs other-phase mask', round(float(d(pn, other)), 3))
