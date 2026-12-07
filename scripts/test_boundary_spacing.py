"""Synthetic check of the boundary-metric spacing rule, with shapes whose distance is known exactly.

Two concentric circles drawn in millimetres, radii R and R + delta, are rasterised on a native grid with
the shape and spacing of real CAMUS frames (isotropic 0.308 mm, non-square, so resizing to 256 x 256 makes
the effective spacing anisotropic); one anisotropic native grid is included as a harder case. Every point of either circle lies exactly delta mm from the other, so HD95
must be delta up to the pixel size. The masks are then resized to the network grid (nearest neighbour)
and scored three ways:

  1. on the resized grid with the native spacing      -> under-reports by the resampling factor
  2. on the resized grid with the effective spacing   -> delta, to one resized pixel
     s'_x = s_x * W / W',  s'_y = s_y * H / H'
  3. upsampled back to the native grid, native spacing (the paper's protocol) -> delta, to one resized pixel

Usage: python scripts/test_boundary_spacing.py      (exits non-zero on failure; CPU only, a few seconds)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

sys.path.insert(0, str(Path(__file__).resolve().parent / 'yolo'))
from boundary_metrics import hd95  # noqa: E402  (numerically identical to the project's HausdorffDistance)


def disc(shape, spacing, centre_mm, radius_mm):
    """Boolean mask of a disc defined in millimetres on a grid of `shape` rows x cols with (row, col) spacing."""
    rows = (np.arange(shape[0]) + 0.5) * spacing[0]
    cols = (np.arange(shape[1]) + 0.5) * spacing[1]
    r, c = np.meshgrid(rows, cols, indexing='ij')
    return (r - centre_mm[0]) ** 2 + (c - centre_mm[1]) ** 2 <= radius_mm ** 2


def resize_nearest(mask, out_shape):
    f = (out_shape[0] / mask.shape[0], out_shape[1] / mask.shape[1])
    return zoom(mask.astype(np.uint8), f, order=0).astype(bool)


def check(native_shape, native_spacing, net=(256, 256), radius=30.0, delta=6.0):
    centre = (native_shape[0] * native_spacing[0] / 2, native_shape[1] * native_spacing[1] / 2)
    a = disc(native_shape, native_spacing, centre, radius)
    b = disc(native_shape, native_spacing, centre, radius + delta)
    eff = (native_spacing[0] * native_shape[0] / net[0], native_spacing[1] * native_shape[1] / net[1])
    ra, rb = resize_nearest(a, net), resize_nearest(b, net)
    ua, ub = resize_nearest(ra, native_shape), resize_nearest(rb, native_shape)
    out = {
        'native': hd95(a, b, native_spacing),
        'resized_native_spacing': hd95(ra, rb, native_spacing),
        'resized_effective_spacing': hd95(ra, rb, eff),
        'upsampled_to_native': hd95(ua, ub, native_spacing),
    }
    factors = (native_shape[0] / net[0], native_shape[1] / net[1])
    tol_native, tol_eff = max(native_spacing), max(eff)
    assert abs(out['native'] - delta) <= tol_native, out
    assert abs(out['resized_effective_spacing'] - delta) <= tol_eff, out
    assert abs(out['upsampled_to_native'] - delta) <= tol_eff, out
    ratio = delta / out['resized_native_spacing']
    # The wrong spacing shrinks every distance by the per-axis factor, so the ratio lies between the two
    # factors, give or take the quantisation of the resized grid.
    assert min(factors) * 0.85 <= ratio <= max(factors) * 1.15, (ratio, factors, out)
    return out, ratio, factors


def main():
    # Shapes and spacing of patients 0027, 0451 and 0500 (read from the NIfTI headers), then an anisotropic grid.
    cases = [((669, 551), (0.308, 0.308)), ((630, 519), (0.308, 0.308)), ((512, 422), (0.308, 0.308)),
             ((843, 583), (0.154, 0.308))]
    for shape, sp in cases:
        out, ratio, factors = check(shape, sp)
        print(f"native {shape} spacing {sp}: true 6.00 mm | native {out['native']:.2f} | resized+native spacing "
              f"{out['resized_native_spacing']:.2f} (x{ratio:.2f}, axis factors {factors[0]:.2f}/{factors[1]:.2f}) | "
              f"resized+effective {out['resized_effective_spacing']:.2f} | upsampled {out['upsampled_to_native']:.2f}")
    print('PASS')


if __name__ == '__main__':
    main()
