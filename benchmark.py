"""Wall time of single-image inference, without loading, plots or scoring."""
import argparse
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from crackseg.core import segment, long_regions, otsu, relative
from crackseg.staged import staged
from crackseg.data import deep_samples, read_gray
from evaluate import write_csv


def simple(g):
    smooth = cv2.GaussianBlur(g, (5, 5), 1)
    d = relative(smooth, cv2.medianBlur(smooth, 61))
    return long_regions(d > otsu(d), 70)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deep", type=Path, default=Path("data/DeepCrack/dataset"))
    p.add_argument("--out", type=Path, default=Path("outputs/timing"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    dev = [s for s in deep_samples(args.deep) if s.split == "dev"]
    samples = [(x.image.stem, read_gray(x.image)) for x in dev]
    alg = [("median_ratio", simple), ("full", segment), ("staged", staged)]
    for _, fun in alg:
        for _, g in samples[:5]:
            fun(g)
    rows = []
    for epoch in range(3):
        for j, (n, g) in enumerate(samples):
            k = (j+epoch)%3
            for method, fun in alg[k:]+alg[:k]:
                t = perf_counter_ns()
                fun(g)
                rows.append([method, n, epoch+1, (perf_counter_ns()-t)/1e6])
    write_csv(args.out/"timing.csv", ["method", "id", "pass", "milliseconds"], rows)
    for method, _ in alg:
        times = [r[3] for r in rows if r[0] == method]
        print(method, "ms p50/p90", *np.percentile(times,[50, 90]).round(3))


if __name__ == "__main__":
    main()
