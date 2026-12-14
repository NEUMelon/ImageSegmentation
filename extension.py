"""Second protocol. Read EXTENSION.md for the design and independence boundary."""
import argparse
import csv
import gzip
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from crackseg.controls import predictions
from crackseg.core import trace
from crackseg.data import Sample, deep_samples, cfd_samples, illuminate, read_gray
from crackseg.staged import staged_trace, controls_v2
from evaluate import FIELDS, IDX, overlap, digest, write_csv
from summarize import report


def external(root):
    for mag, n in [(4, 400), (8, 400), (16, 400)]:
        d = root/"UAV"/f"UAV-CrackX{mag}"
        paths = sorted((d/"gtFine").glob("*.png"))
        if len(paths) != n:
            raise ValueError("Expected 400 masks at "+str(d))
        for p in paths:
            yield Sample(f"uav{mag}", d/"leftImg8bit"/(p.stem+".jpg"), p,
                         p.stem.split(".JPG")[0])
    for idx, n in [(1, 344), (2, 227)]:
        d = root/f"bridge{idx}"
        paths = sorted((d/"test_labels").glob("*.png"))
        if len(paths) != n:
            raise ValueError("Unexpected bridge count at "+str(d))
        for p in paths:
            yield Sample(f"bridge{idx}", d/"test"/(p.stem+".jpg"), p,
                         p.stem.split("p")[0])


def load(s):
    if not s.split.startswith(("bridge", "uav")):
        return s.read()
    gray, raw = read_gray(s.image), read_gray(s.label)
    expected = 1 if s.split.startswith("uav") else 255
    if raw.shape != gray.shape or set(np.unique(raw)) != {0, expected}:
        raise ValueError("Unexpected image or labels for "+s.image.name)
    return gray, raw == expected, False


def one(s):
    gray, truth, extra = load(s)
    meta = [s.split, s.image.stem, s.group, int(s.shared), int(extra)]
    idx = meta + [*gray.shape, int(truth.sum()), digest(s.image), digest(s.label)]
    rows = []
    mid = gray.shape[1]//2
    strip = np.s_[:, mid-30:mid+30]
    count = int(np.count_nonzero(~truth[strip]))
    for light in ("original", "step"):
        g = illuminate(gray, light)
        first = trace(g)
        second = staged_trace(g)
        methods = dict(predictions(first, detailed=False))
        methods.update(dict(controls_v2(second)))
        for name, pred in methods.items():
            tp, fp, fn = overlap(pred, truth)
            rows.append(meta + [light, name, tp, fp, fn,
                                int(np.count_nonzero(pred[strip] & ~truth[strip])), count])
    return idx, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs/extension"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--external-only", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    started = time.perf_counter()
    if not a.summarize_only:
        items = list(external(a.root))
        if not a.external_only:
            items += list(deep_samples(a.root/"DeepCrack"/"dataset"))
            items += list(cfd_samples(a.root/"CrackForest-dataset"))
        a.out.mkdir(exist_ok=True, parents=True)
        idx, n = [], 0
        with gzip.GzipFile(str(a.out/"counts.csv.gz"), "wb", mtime=0) as f:
            with io.TextIOWrapper(f, encoding="utf-8", newline="") as g:
                w = csv.writer(g, lineterminator="\n")
                w.writerow(FIELDS)
                with ThreadPoolExecutor(a.workers) as pool:
                    for i, (r, rows) in enumerate(pool.map(one, items), 1):
                        idx.append(r)
                        w.writerows(rows)
                        n += len(rows)
                        if i % 100 == 0 or i == len(items):
                            print(f"{i}/{len(items)}  {n} predictions  {time.perf_counter()-started:.1f}s",
                                  flush=True)
        write_csv(a.out/"manifest.csv", IDX, idx)
        (a.out/"run.json").write_text(json.dumps({"workers": a.workers, "images": len(items),
            "rows": n, "lights": ["original", "step"], "reference": "staged"}, indent=2)
            +"\n", encoding="utf-8")
    report(a.out, reference="staged")


if __name__ == "__main__":
    main()
