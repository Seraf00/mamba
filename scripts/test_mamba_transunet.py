"""Check the SSM TransUNet rebuilt on the base TransUNet (2026-12-12).

  1. all-off is the base TransUNet: same parameter names and shapes, and identical output once the base
     model's weights are loaded into it;
  2. pretrained: the all-on model carries the base model's pretrained encoder and ViT weights unchanged;
  3. every position combination builds, runs forward and backward, and each flag adds parameters;
  4. the token grid is 1/16 (16 x 16 at 256 px), not 1/32.

Run in WSL with the mamba-ssm kernels:  python scripts/test_mamba_transunet.py [mamba mamba2 vmamba]
"""
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import get_model  # noqa: E402

POS = ('encoder', 'skip', 'bottleneck')


def build(variant, on, pretrained=False):
    kw = {f'mamba_in_{p}': p in on for p in POS}
    return get_model('mamba_transunet', in_channels=1, num_classes=4, mamba_type=variant, pretrained=pretrained, **kw)


def main():
    variants = sys.argv[1:] or ['mamba', 'mamba2', 'vmamba']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)
    x = torch.randn(2, 1, 256, 256, device=dev)

    # 1. all-off == base TransUNet
    base = get_model('transunet', in_channels=1, num_classes=4, pretrained=False).to(dev).eval()
    off = build(variants[0], ()).to(dev).eval()
    bs, os_ = base.state_dict(), off.state_dict()
    assert bs.keys() == os_.keys(), set(bs) ^ set(os_)
    assert all(bs[k].shape == os_[k].shape for k in bs)
    off.load_state_dict(bs)
    with torch.no_grad():
        d = (base(x) - off(x)).abs().max().item()
    assert d == 0.0, d
    print(f'1. all-off == base TransUNet: {len(bs)} tensors, max |output diff| = {d}')

    # 2. pretrained weights reach the SSM model unchanged
    pb = get_model('transunet', in_channels=1, num_classes=4, pretrained=True).state_dict()
    pa = build(variants[0], POS, pretrained=True).state_dict()
    keys = [k for k in pb if k.startswith('encoder.') or (k.startswith('transformer.') and 'layers.' not in k)]
    for k in keys:
        assert torch.equal(pb[k], pa[k]), k
    layer_keys = [k for k in pb if k.startswith('transformer.layers.')]
    for k in layer_keys:
        k2 = k.replace('transformer.layers.', 'transformer.layers.', 1).split('.')
        k2 = '.'.join(k2[:3] + ['block'] + k2[3:])
        assert torch.equal(pb[k], pa[k2]), k
    print(f'2. pretrained: {len(keys)} encoder/ViT tensors and {len(layer_keys)} ViT block tensors identical to base')

    # 3. + 4. every combination, every variant
    n_base = sum(p.numel() for p in base.parameters())
    for v in variants:
        counts = {}
        for r in range(len(POS) + 1):
            for on in itertools.combinations(POS, r):
                m = build(v, on).to(dev).train()
                y = m(x)
                assert y.shape == (2, 4, 256, 256), y.shape
                y.float().mean().backward()
                assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad and
                           ('mamba' in n or 'gate' in n or 'norm3' in n)), f'{v} {on}: SSM params got no gradient'
                counts[on] = sum(p.numel() for p in m.parameters())
                del m, y
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()
        assert counts[()] == n_base
        for p in POS:
            assert counts[(p,)] > n_base, f'{v}: flag {p} adds no parameters'
        print(f'3. {v:7s}: 8 combinations run fwd+bwd; params base {n_base / 1e6:.2f} M, all-on '
              f'{counts[POS] / 1e6:.2f} M, +' + ', +'.join(f'{p} {(counts[(p,)] - n_base) / 1e6:.2f} M' for p in POS))

    with torch.no_grad():
        grid = tuple(build(variants[0], POS).to(dev).eval().encoder(x)[3].shape[2:])
    assert grid == (16, 16), grid
    print('4. token grid', grid, '(1/16)')
    print('PASS')


if __name__ == '__main__':
    main()
