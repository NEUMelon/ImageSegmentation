"""Regenerate all summary tables directly from per-image sufficient statistics."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate import write_csv

METRICS = ("iou", "dice", "precision", "recall", "seam_fpr")
SEED = 20261214
DRAWS = 10000


def ratio(num, den, empty=0.0):
    return num / den if den else empty


def metrics(r):
    tp, fp, fn, seam_fp, seam_neg = (int(r[k]) for k in
                                     ("tp", "fp", "fn", "seam_fp", "seam_neg"))
    return (ratio(tp, tp+fp+fn, 1), ratio(2*tp, 2*tp+fp+fn, 1),
            ratio(tp, tp+fp), ratio(tp, tp+fn), ratio(seam_fp, seam_neg))


def panels(row):
    name = row["split"]
    if name == "test":
        yield "test237"
        if row["shared"] == "0":
            yield "clean218"
    elif name == "cfd":
        yield "cfd118"
        if row["extra"] == "0":
            yield "cfd96"
    elif name.startswith(("uav", "bridge")):
        yield name
    else:
        yield {"dev": "dev60", "hold": "hold106"}[name]


def bootstrap(groups):
    """Count group multiplicities. The denominator is the resampled image count."""
    ids, codes = np.unique(groups, return_inverse=True)
    num = len(ids)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(num, np.full(num, 1/num), size=DRAWS)
    denom = counts @ np.bincount(codes, minlength=num)
    return codes, counts / denom[:, None]


def report(folder, reference="full"):
    tables = defaultdict(lambda: defaultdict(dict))
    with gzip.open(folder/"counts.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for panel in panels(row):
                items = tables[(panel, row["light"])][row["method"]]
                key = (row["group"], row["id"])
                if key in items:
                    raise ValueError("Duplicate observation: " + str(key))
                items[key] = metrics(row)
    summary, paired = [], []
    for (panel, light), methods in sorted(tables.items()):
        keys = sorted(methods[reference])
        groups = [k[0] for k in keys]
        codes, weights = bootstrap(groups)
        names = sorted(methods)
        if any(sorted(methods[name]) != keys for name in names):
            raise ValueError("Incomplete paired comparison")
        values = np.array([[methods[name][k] for k in keys] for name in names])*100
        agg = values.mean(axis=1)
        delta = values[names.index(reference), :, 0][None, :] - values[:, :, 0]
        grouped = np.stack([np.bincount(codes, weights=d) for d in delta], axis=1)
        lo, hi = np.percentile(weights @ grouped, [2.5, 97.5], axis=0)
        for j, name in enumerate(names):
            idx = [panel, light, name, len(keys), len(set(groups))]
            summary.append(idx + [round(x, 8) for x in agg[j]])
            d = delta[j]
            if name != reference:
                paired.append(idx + [round(x, 8) for x in (d.mean(), lo[j], hi[j])]
                              + [int(np.sum(d>0)), int(np.sum(d==0)), int(np.sum(d<0))])
        if light in ("original", "step"):
            print(panel, light, "  ".join(f"{k} {agg[names.index(k), 0]:.2f}"
                  for k in (reference, "median_ratio", "sauvola", "gray_otsu") if k in names))
    idx = ["panel", "light", "method", "n", "groups"]
    write_csv(folder/"summary.csv", idx + list(METRICS), summary)
    write_csv(folder/"paired.csv", idx + [reference+"_minus_method", "lo95", "hi95",
                                         "wins", "ties", "losses"], paired)
    (folder/"inference.json").write_text(json.dumps({
        "seed": SEED, "bootstrap_draws": DRAWS, "unit": "filename group",
        "interval": "paired percentile for mean per-image IoU difference, percentage points",
        "sign": reference+" minus method", "multiplicity_adjusted": False}, indent=2)+"\n",
        encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("outputs/evaluation"))
    report(p.parse_args().dir)
