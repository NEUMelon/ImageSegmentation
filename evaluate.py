"""Run the fixed comparisons; save one row per image, light and method.

The table contains sufficient statistics, not copies of any dataset.
Reruns default to a separate directory so archived records stay unchanged.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import scipy

from crackseg.controls import predictions
from crackseg.core import DEFAULT, trace
from crackseg.data import LIGHTS, cfd_samples, deep_samples, illuminate

FIELDS = "split id group shared extra light method tp fp fn seam_fp seam_neg".split()
LOG = "split id light t_otsu t_texture threshold candidates support output".split()
IDX = "split id group shared extra height width target image_sha256 label_sha256".split()


def overlap(pred, label):
    tp = int(np.count_nonzero(pred & label))
    return tp, int(np.count_nonzero(pred))-tp, int(np.count_nonzero(label))-tp


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate_one(sample):
    gray, truth, extra = sample.read()
    prefix = [sample.split, sample.image.stem, sample.group, int(sample.shared), int(extra)]
    index = prefix + [*gray.shape, int(truth.sum()), digest(sample.image), digest(sample.label)]
    lights = LIGHTS if sample.split in ("hold", "test") else LIGHTS[:2]
    rows, diagnostics = [], []
    mid = gray.shape[1]//2
    strip = np.s_[:, mid-30:mid+30]  # 60 columns around the imposed step
    seam_neg = int(np.count_nonzero(~truth[strip]))
    for light in lights:
        tr = trace(illuminate(gray, light))
        diagnostics.append(prefix[:2] + [light, tr["t_otsu"], tr["t_texture"], tr["threshold"]]
                           + [int(tr[key].sum()) for key in ("binary", "support", "mask")])
        for key, pred in predictions(tr, detailed=light in ("original", "step")):
            if pred.dtype != bool or pred.shape != truth.shape:
                raise ValueError("Bad output shape/dtype for " + key)
            tp, fp, fn = overlap(pred, truth)
            seam_fp = int(np.count_nonzero(pred[strip] & ~truth[strip]))
            rows.append(prefix + [light, key, tp, fp, fn, seam_fp, seam_neg])
    return index, rows, diagnostics


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deep", type=Path, default=Path("data/DeepCrack/dataset"))
    p.add_argument("--cfd", type=Path, default=Path("data/CrackForest-dataset"))
    p.add_argument("--splits", nargs="+", choices=["dev", "hold", "test", "cfd"],
                   default=["dev", "hold", "test", "cfd"])
    p.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    samples = []
    if set(args.splits)-{"cfd"}:
        samples.extend(s for s in deep_samples(args.deep) if s.split in args.splits)
    if "cfd" in args.splits:
        samples.extend(cfd_samples(args.cfd))
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    index, diagnostics = [], []
    # Stable output order even with workers > 1. mtime=0 makes gzip reproducible.
    count = 0
    with gzip.GzipFile(str(out/"counts.csv.gz"), "wb", mtime=0) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(FIELDS)
            with ThreadPoolExecutor(args.workers) as pool:
                for i, (item, rows, log) in enumerate(pool.map(evaluate_one, samples), 1):
                    index.append(item)
                    diagnostics.extend(log)
                    w.writerows(rows)
                    count += len(rows)
                    if i % 25 == 0 or i == len(samples):
                        print(f"{i}/{len(samples)} images  {count} comparisons  "
                              f"{time.perf_counter()-start:.1f} s", flush=True)
    write_csv(out/"manifest.csv", IDX, index)
    write_csv(out/"thresholds.csv", LOG, diagnostics)
    meta = {"splits": args.splits, "images": len(samples), "rows": count,
            "settings": asdict(DEFAULT), "python": platform.python_version(),
            "opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "workers": args.workers, "opencv_threads": 1, "opencl": False}
    (out/"environment.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print("Run python summarize.py --dir", out)


if __name__ == "__main__":
    main()
