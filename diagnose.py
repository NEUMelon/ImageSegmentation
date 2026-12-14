"""Post-hoc mechanism tests. No changes to either frozen predictor.

Separate early thresholds from late readout, also compare a conventional
two-threshold reconstruction (retain all weak pixels linked to a strong seed),
audit exact TP/FP increments and perform an exposure sweep.
"""
import argparse
import csv
import gzip
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from crackseg.core import long_regions, relative, otsu
from crackseg.data import deep_samples, cfd_samples, illuminate
from crackseg.staged import staged_trace
from extension import external, load
from evaluate import FIELDS, overlap, write_csv
from summarize import report


def reconstruct(path, strong, span=70):
    """Return all weak pixels in long components containing at least one seed."""
    n, ids, stats, _ = cv2.connectedComponentsWithStats(path.view(np.uint8), connectivity=8)
    seeds = np.bincount(ids[strong], minlength=n)
    ok = (seeds > 0) & (np.maximum(stats[:, 2], stats[:, 3]) >= span)
    ok[0] = False
    return ok[ids]


def alternatives(g, z):
    d = z["dark"]
    yield "staged", z["mask"]
    yield "gray_otsu", long_regions((255-z["smooth"]) > otsu(255-z["smooth"]), 70)
    b = cv2.blur(z["smooth"], (61, 61), borderType=cv2.BORDER_REPLICATE)
    mean = relative(z["smooth"], b)
    yield "mean_ratio", long_regions(mean > otsu(mean), 70)
    yield "median_ratio", long_regions(d > z["t_otsu"], 70)
    yield "strict_first", long_regions(z["strong"], 70) & z["local"]
    yield "weak_only", z["support"]
    yield "reconstruct", reconstruct(z["path"], z["strong"])
    yield "strong_only", long_regions(z["strong"], 70)
    yield "late_no_peak", z["support"] & z["strong"]
    yield "otsu_late_only", z["support"] & (d > z["t_otsu"])
    yield "short_span", long_regions(z["strong"], 35) & z["local"]
    yield "small_close", (long_regions(cv2.morphologyEx(z["strong"].view(np.uint8),
                           cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), 70) & z["local"])
    yield "medium_close", (long_regions(cv2.morphologyEx(z["strong"].view(np.uint8),
                           cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), 70) & z["local"])


def work(item):
    s, sweep = item
    gray, truth, extra = load(s)
    idx = [s.split, s.image.stem, s.group, int(s.shared), int(extra)]
    rows, add = [], []
    h, w = gray.shape
    strip = np.s_[:, w//2-30:w//2+30]
    n0 = int(np.count_nonzero(~truth[strip]))
    levels = (100, 80, 60, 40, 20) if sweep else (100, 40)
    for amount in levels:
        light = {100: "original", 40: "step"}.get(amount, "step"+str(amount))
        if amount in (40, 100):
            g = illuminate(gray, light)
        else:
            g = gray.copy()
            g[:, :w//2] = np.rint(g[:, :w//2]*(amount/100.0)).astype(np.uint8)
        z = staged_trace(g)
        a = dict(alternatives(g, z))
        assert not (a["strict_first"] & ~a["staged"]).any()
        assert not (a["staged"] & ~a["reconstruct"]).any()
        assert not (a["staged"] & ~z["strong"]).any()
        delta = a["staged"] & ~a["strict_first"]
        add.append(idx + [light, int((delta & truth).sum()), int((delta & ~truth).sum()),
                          int(z["t_otsu"]), int(z["t_texture"])])
        for method, m in a.items():
            rows.append(idx + [light, method, *overlap(m, truth),
                              int(np.count_nonzero(m[strip] & ~truth[strip])), n0])
    return rows, add


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs/diagnosis"))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    deep = list(deep_samples(a.root/"DeepCrack"/"dataset"))
    others = list(cfd_samples(a.root/"CrackForest-dataset")) + list(external(a.root))
    items = [(s, s.split in ("hold", "test")) for s in deep + others]
    start = perf_counter()
    n = 0
    increments = []
    a.out.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(a.out/"counts.csv.gz"), "wb", mtime=0) as f:
        with io.TextIOWrapper(f, encoding="utf-8", newline="") as wf:
            w = csv.writer(wf, lineterminator="\n")
            w.writerow(FIELDS)
            with ThreadPoolExecutor(a.workers) as pool:
                for i, (rows, new) in enumerate(pool.map(work, items), 1):
                    w.writerows(rows)
                    n += len(rows)
                    increments.extend(new)
                    if i % 300 == 0 or i == len(items):
                        print(i, n, round(perf_counter()-start, 2), flush=True)
    write_csv(a.out/"increments.csv", FIELDS[:6]+["added_tp","added_fp","t_otsu","q95"],
              increments)
    report(a.out, reference="staged")


if __name__ == "__main__":
    main()
