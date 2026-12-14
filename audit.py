"""Independent archive audit: no input photos, OpenCV or pandas are required."""
import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent / "results"


def verify(folder, ref):
    with open(folder/"summary.csv", newline="", encoding="utf-8") as f:
        summaries = list(csv.DictReader(f))
    values = defaultdict(list)
    seen = set()
    with gzip.open(folder/"counts.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = tuple(r[x] for x in ("split","id","light","method"))
            assert k not in seen, k
            seen.add(k)
            tp, fp, fn = [int(r[i]) for i in ("tp","fp","fn")]
            assert min(tp,fp,fn) >= 0 and tp+fn > 0
            group = dict(dev="dev60", hold="hold106", test="test237", cfd="cfd118")
            panels = [group.get(r["split"], r["split"])]
            if r["split"] == "test" and r["shared"] == "0":
                panels.append("clean218")
            if r["split"] == "cfd" and r["extra"] == "0":
                panels.append("cfd96")
            for s in panels:
                values[s, r["light"], r["method"]].append(100*tp/(tp+fp+fn))
    assert len(summaries) == len(values)
    for r in summaries:
        k = r["panel"], r["light"], r["method"]
        v = values[k]
        assert len(v) == int(r["n"])
        assert abs(math.fsum(v)/len(v) - float(r["iou"])) < 1e-7
    with (folder/"paired.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a = values[r["panel"], r["light"], ref]
            b = values[r["panel"], r["light"], r["method"]]
            diff = [x-y for x, y in zip(a,b)]
            assert abs(math.fsum(diff)/len(diff) - float(r[ref+"_minus_method"])) < 1e-7
            assert [sum(x>0 for x in diff),sum(x==0 for x in diff),sum(x<0 for x in diff)] == [
                int(r[t]) for t in ["wins","ties","losses"]]
    print(folder.name, len(seen), "predictions,", len(summaries), "means checked")
    return values


def main():
    a = verify(BASE, "full")
    b = verify(BASE/"stage2", "staged")
    c = verify(BASE/"diagnosis", "staged")
    for u,v in ((a,b),(a,c),(b,c)):
        for key in set(u).intersection(v):
            # Different passes use the same stable order within each panel.
            assert u[key] == v[key], key
    for file in (BASE/"manifest.csv", BASE/"stage2"/"manifest.csv"):
        with file.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(set(r["image_sha256"] for r in rows)) == len(rows)
        groups = {name: {r["group"] for r in rows if r["split"] == name}
                  for name in ("hold","dev","test")}
        assert not (groups["hold"] & (groups["dev"] | groups["test"]))
    print("Overlapping panels agree. Confirmation groups separated. No exact image duplicates.")


if __name__ == "__main__":
    main()
