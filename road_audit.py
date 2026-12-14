"""Post-hoc paired checks on unmodified CrackForest pictures.

Reads archived counts by default. --images also reruns the frozen algorithm,
checks all pixel counts and traces a labeled point through the span filter.
No threshold is fitted here. Coordinates are zero-based (x, y).
"""
import argparse
import csv
import gzip
from pathlib import Path

BASE = Path(__file__).resolve().parent
KEYS = ("strict_first", "no_weak", "staged", "no_span_v2", "fixed_35_v2")


def original_counts():
    records = {}
    with gzip.open(BASE / "results/stage2/counts.csv.gz", "rt", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if (row["split"], row["extra"], row["light"]) != ("cfd", "0", "original"):
                continue
            if row["method"] in KEYS:
                records.setdefault(row["id"], {})[row["method"]] = tuple(
                    int(row[k]) for k in ("tp", "fp", "fn"))
    assert len(records) == 96 and all(set(v) == set(KEYS) for v in records.values())
    return records


def iou(count):
    return 100 * count[0] / sum(count)


def check_pixels(records, root):
    import cv2
    import numpy as np
    from crackseg.core import DEFAULT
    from crackseg.staged import staged_trace, controls_v2
    from crackseg.data import cfd_samples
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    verified = 0
    for sample in cfd_samples(root):
        g, truth, extra = sample.read()
        if extra:
            continue
        key = sample.image.stem
        z = staged_trace(g)
        v = dict(controls_v2(z))
        for method in KEYS:
            pred = v[method]
            counts = (int((pred & truth).sum()), int((pred & ~truth).sum()),
                      int((~pred & truth).sum()))
            assert records[key][method] == counts, (key, method, counts)
        # With the last mask held fixed, relaxing the path can only add pixels.
        for narrow, wide in zip(KEYS[:3], KEYS[1:4]):
            assert not np.any(v[narrow] & ~v[wide]), (key, narrow, wide)
        verified += 1
        if key != "066":
            continue
        x, y = 386, 157
        print(f"066 at ({x}, {y})")
        for name in ("smooth", "background", "dark", "t_otsu", "t_texture", "threshold", "local"):
            value = z[name]
            print(name, value[y, x] if isinstance(value, np.ndarray) else value)
        assert truth[y, x] and z["local"][y, x]
        for name, binary in (("strict_first", z["strong"]), ("no_weak", z["dark"] > z["t_otsu"]),
                             ("staged", z["path"])):
            _, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary.astype(np.uint8), connectivity=8)
            label = labels[y, x]
            assert label != 0
            w, h = map(int, stats[label, 2:4])
            print(f"{name} component {w} x {h}, output {int(v[name][y, x])}")
            assert v[name][y, x] == (max(w, h) >= DEFAULT.span)
    assert verified == 96
    print(f"Reproduced {verified} originals x {len(KEYS)} rules.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Path to CrackForest-dataset")
    parser.add_argument("--out", type=Path, default=BASE / "outputs/road_pairs.csv")
    args = parser.parse_args()
    records = original_counts()
    rows = []
    for key, rec in sorted(records.items()):
        early, late = rec["strict_first"], rec["staged"]
        gain = iou(late) - iou(early)
        rows.append(dict(id=key, **{k: round(iou(rec[k]), 7) for k in KEYS},
                         delta_pp=round(gain, 7), added_tp=late[0]-early[0],
                         added_fp=late[1]-early[1]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in KEYS:
        print(key, f"{sum(r[key] for r in rows)/len(rows):.2f}%")
    gains = sorted(r["delta_pp"] for r in rows)
    print("wins / ties / losses", sum(g>0 for g in gains), gains.count(0), sum(g<0 for g in gains))
    print("delta mean and median, pp", sum(gains)/len(gains), (gains[47]+gains[48])/2)
    print("additional true and false positives", *(sum(r[k] for r in rows) for k in ("added_tp", "added_fp")))
    if args.images:
        check_pixels(records, args.images)


if __name__ == "__main__":
    main()