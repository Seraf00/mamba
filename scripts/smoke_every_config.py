"""Build every training configuration of Papers A and D and run one real training step on each.

Uses the training script's own config enumeration (get_models_to_train) and the fixed data pipeline, so a
configuration that fails here would fail on Colab. Each config: construct, one AMP (FP16) forward/backward
on two real training images, optimiser step, check that the loss and gradients are finite.

Usage (WSL, for the Mamba kernels):
    python scripts/smoke_every_config.py --data_dir data/CAMUS --groups A D_R3 D_R4 D_R5 --out smoke_report.json
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
AMP_DTYPE = torch.float16  # --amp bfloat16 for the configs the notebooks train in bfloat16

GROUPS = {
    'A': ['--base_only'],
    'D_R3': ['--base_only', '--param_matched', '--wide_only',
             '--param_config', str(ROOT / 'results_revision' / 'param_config_r3.json')],
    'D_R4': ['--mamba_only', '--mamba_variants', 'mamba', 'mamba2', 'vmamba'],
    'D_R5': ['--position_ablation', '--position_only', '--mamba_variants', 'mamba', 'vmamba'],
}


def configs_for(group, data_dir):
    import train_all_models as T
    sys.argv = ['train_all_models.py', '--data_dir', data_dir, *GROUPS[group]]
    args = T.parse_args()
    return T, args, T.get_models_to_train(args)


def one_step(T, cfg, ds_cache, data_dir, device):
    from data import CAMUSDataset, get_transforms
    from models import get_model
    from training.losses import CombinedLoss
    name = cfg['name']
    size = T.get_img_size_for_model(name, 256)
    if size not in ds_cache:
        ds_cache[size] = CAMUSDataset(root_dir=data_dir, split='train',
                                      transform=get_transforms(split='train', img_size=(size, size)))
    ds = ds_cache[size]
    imgs, masks = zip(*(ds[i] for i in (0, 1)))
    x = torch.stack(imgs).to(device)
    y = torch.stack([torch.as_tensor(m) for m in masks]).long().to(device)
    kwargs = {'in_channels': 1, 'num_classes': 4}
    if cfg.get('mamba_type'):
        kwargs['mamba_type'] = cfg['mamba_type']
    kwargs.update(cfg.get('extra_kwargs') or {})
    model = get_model(name, **kwargs).to(device).train()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    crit = CombinedLoss(dice_weight=1.0, ce_weight=1.0)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)
    # The scaler starts at 65536, so the first steps usually overflow and are skipped while it backs
    # off; that is normal FP16 training. A config passes once a step has a finite loss and finite
    # gradients within the first few tries, as real training would reach.
    ok = False
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            out = model(x)
            if isinstance(out, dict):
                loss = crit(out['out'], y) + sum(0.5 * crit(a, torch.nn.functional.interpolate(
                    y[:, None].float(), size=a.shape[2:], mode='nearest')[:, 0].long()) for a in out.get('aux', []))
            else:
                loss = crit(out[0] if isinstance(out, (tuple, list)) else out, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        scaler.step(opt)
        scaler.update()
        if bool(torch.isfinite(loss).item()) and grad_ok:
            ok = True
            break
    del model, opt, out, loss
    return ok, round(n, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=str(ROOT / 'data' / 'CAMUS'))
    ap.add_argument('--groups', nargs='+', default=list(GROUPS))
    ap.add_argument('--out', default='smoke_report.json')
    ap.add_argument('--amp', choices=['float16', 'bfloat16'], default='float16')
    ap.add_argument('--only', nargs='*', default=None, help='configs to test, by display name')
    a = ap.parse_args()
    global AMP_DTYPE
    AMP_DTYPE = getattr(torch, a.amp)
    device = torch.device('cuda')
    report, cache = [], {}
    for g in a.groups:
        T, args, cfgs = configs_for(g, a.data_dir)
        print(f'== {g}: {len(cfgs)} configurations', flush=True)
        for cfg in cfgs:
            if a.only and cfg.get('display_name', cfg['name']) not in a.only:
                continue
            label = f"{g} {cfg.get('display_name', cfg['name'])}"
            t0 = time.time()
            try:
                ok, n = one_step(T, cfg, cache, a.data_dir, device)
                status = 'ok' if ok else 'NON-FINITE'
                err = None
            except torch.cuda.OutOfMemoryError as e:
                status, n, err = 'OOM', None, str(e)[:120]
            except Exception as e:  # report and carry on, so one run lists every failure
                status, n, err = 'ERROR', None, f'{type(e).__name__}: {str(e)[:300]}'
            gc.collect()
            torch.cuda.empty_cache()
            report.append({'group': g, 'config': cfg.get('display_name', cfg['name']), 'name': cfg['name'],
                           'mamba_type': cfg.get('mamba_type'), 'status': status, 'params_M': n,
                           'seconds': round(time.time() - t0, 1), 'error': err})
            print(f'  {status:10s} {label} {n}M {err or ""}', flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    bad = [r for r in report if r['status'] != 'ok']
    print(f'\n{len(report) - len(bad)} of {len(report)} configurations ok; not ok:',
          [(r['group'], r['config'], r['status']) for r in bad])


if __name__ == '__main__':
    main()
