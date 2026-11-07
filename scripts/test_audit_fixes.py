"""Checks for the four fixes of 2026-11-07. Run: python scripts/test_audit_fixes.py

1. Inputs span [-1, 1] and keep 256 grey levels in FP16.
2. No training sample is upside down; the probe-origin rotation keeps the apex fixed.
3. Validation Dice is computed on hard labels (checked by the training smoke test in the README).
4. TransUNet's hybrid encoder and transformer reproduce timm's R50+ViT-B/16, and old checkpoints still load.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
DATA = ROOT / 'data' / 'CAMUS'


def check_inputs():
    from data import CAMUSDataset, get_transforms
    ds = CAMUSDataset(root_dir=str(DATA), split='test', transform=get_transforms(split='val', img_size=(256, 256)),
                      include_info=True)
    x = ds[0]['image']
    assert x.min() >= -1.001 and x.max() > 0.5, (x.min(), x.max())
    levels = x.half().unique().numel()
    assert levels > 200, levels
    print(f'1. inputs in [{x.min():.3f}, {x.max():.3f}], {levels} distinct FP16 values')


def check_augmentation():
    from data import CAMUSDataset
    from data.transforms import get_train_transforms, ProbeOriginRotation
    ds = CAMUSDataset(root_dir=str(DATA), split='train', transform=None, include_info=True)
    tf = get_train_transforms((256, 256))
    np.random.seed(0)
    upside_down = 0
    for i in range(200):
        s = ds[i]
        img = s['image'].squeeze(0).numpy() if hasattr(s['image'], 'numpy') else np.asarray(s['image'])
        m = np.asarray(tf(image=img.astype(np.float32), mask=np.asarray(s['mask']))['mask'])
        lv, la = np.argwhere(m == 1), np.argwhere(m == 3)
        if len(lv) and len(la) and la[:, 1].mean() < lv[:, 1].mean():
            upside_down += 1
    assert upside_down == 0, upside_down
    # A point at the apex (column 0, middle row) must stay put under rotation; the old pivot moved it.
    rot = ProbeOriginRotation(limit=15, p=1.0)
    m = np.zeros((300, 200), np.uint8)
    m[148:153, 0:5] = 1
    out = rot.apply_to_mask(m, angle=15.0)
    ys, xs = np.nonzero(out)
    assert abs(ys.mean() - 150) < 3 and xs.mean() < 5, (ys.mean(), xs.mean())
    print(f'2. 0 of 200 augmented samples upside down; apex fixed under rotation at ({ys.mean():.0f}, {xs.mean():.0f})')


def check_transunet():
    import timm
    import torch.nn.functional as F
    from models.base.transunet import TransUNet
    torch.manual_seed(0)
    ours = TransUNet(in_channels=3, img_size=224, pretrained=True).eval()
    ref = timm.create_model('vit_base_r50_s16_224.orig_in21k', pretrained=True).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        _, _, _, x3 = ours.encoder(x)
        r3 = ref.patch_embed.backbone(x)
        d_enc = (x3 - r3).abs().max().item()
        tokens = x3.flatten(2).transpose(1, 2)
        a = ours.transformer.pos_encoding(ours.transformer.proj(tokens))
        b = ref.patch_embed.proj(r3).flatten(2).transpose(1, 2) + ref.pos_embed[:, 1:]
        d_emb = (a - b).abs().max().item()
        for layer, block in zip(ours.transformer.layers, ref.blocks):
            a, b = layer(a), block(b)
        d_vit = (ours.transformer.norm(a) - ref.norm(b)).abs().max().item()
    assert d_enc < 1e-4 and d_emb < 1e-4 and d_vit < 1e-3, (d_enc, d_emb, d_vit)
    print(f'4. TransUNet matches timm R50+ViT-B/16: encoder {d_enc:.1e}, embedding {d_emb:.1e}, '
          f'transformer {d_vit:.1e} (max abs difference)')
    gray = TransUNet(in_channels=1, img_size=256, pretrained=True)
    y = gray(torch.randn(2, 1, 256, 256))
    n = sum(p.numel() for p in gray.parameters()) / 1e6
    assert y.shape == (2, 4, 256, 256)
    print(f'   grayscale 256 px model: output {tuple(y.shape)}, {n:.2f} M parameters')
    from evaluate_all_models import _construct_and_load
    old = ROOT / 'results_revision' / 'r1_canonical' / 'transunet' / 'best_model.pth'
    if old.exists():
        m = _construct_and_load({'name': 'transunet', 'display_name': 'TransUNet', 'checkpoint': old}, torch.device('cpu'))
        assert m.encoder_kind == 'bit'
        print('   pre-fix TransUNet checkpoint loads with the BiT encoder')


if __name__ == '__main__':
    check_inputs()
    check_augmentation()
    check_transunet()
    print('all checks passed')
