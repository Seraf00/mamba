"""The EF pipeline must reproduce the recorded EF from ground-truth masks.

CAMUS's recorded EF follows from its expert contours under the official Simpson
code, so that code on those contours has to land on it. With masks in the wrong
orientation the code still runs and gives plausible volumes and a correlated EF
(MAE 5.66, r 0.931 on the validation patients), so no plausibility check can
catch that; only this comparison does. Validation patients, so the test set is
not touched.

Usage:
    python scripts/test_ef_orientation.py [n_patients]
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import CAMUSEFCalculator

DATA = ROOT / "data" / "CAMUS"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    ids = (ROOT / "data" / "splits" / "val.txt").read_text().split()[:n]
    calc = CAMUSEFCalculator(lv_label=1, n_disks=20)
    for pid in ids:
        m, sp = {}, {}
        for v in ("2CH", "4CH"):
            for p in ("ED", "ES"):
                m[v, p] = np.asarray(nib.load(str(DATA / pid / f"{pid}_{v}_{p}_gt.nii")).dataobj)
            z = nib.load(str(DATA / pid / f"{pid}_{v}_ED.nii.gz")).header.get_zooms()
            sp[v] = (float(z[0]), float(z[1]))
        ef = next(float(l.split(":", 1)[1]) for l in
                  (DATA / pid / "Info_4CH.cfg").read_text().splitlines() if l.startswith("EF:"))
        calc.compute_ef(m["2CH", "ED"], m["2CH", "ES"], sp["2CH"],
                        m["4CH", "ED"], m["4CH", "ES"], sp["4CH"],
                        ef_ground_truth=ef, patient_id=pid)
    errors = np.array([abs(r.ef_error) for r in calc.results])
    print(f"{len(errors)} patients: MAE {errors.mean():.2f}, max {errors.max():.0f}, "
          f"exact {(errors == 0).sum()}")
    assert errors.mean() < 0.5, f"oracle EF MAE {errors.mean():.2f}: check mask orientation"
    assert errors.max() <= 3, f"oracle EF max error {errors.max():.0f}: check mask orientation"
    print("OK")


if __name__ == "__main__":
    main()
