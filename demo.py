"""Segment a photo, or run a fully synthetic smoke test if no photo is given."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from crackseg import Settings, trace
from crackseg.staged import staged_trace
from crackseg.data import LIGHTS, illuminate, read_gray, save_png


def phantom(seed=17, height=384, width=544):
    """Analytic, variable-width dark curves over a textured plane. Not research data."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width]
    surface = 167 + 12*np.sin(x/75) + rng.normal(0, 12, (height, width))
    surface += cv2.GaussianBlur(rng.normal(0, 45, surface.shape), (0, 0), 2.8)
    line = .43*height + 18*np.sin(x/42) + 6*np.sin(x/12) + .1*x
    branch = (x >= width//2) & (x < width*.86) & (
        np.abs(y-line+.65*(x-width//2)) <= 1.4)
    target = (np.abs(y-line) <= 1.2 + 4.8*(x/width)**2) | branch
    surface[target] *= .34
    return np.clip(surface, 0, 255).round().astype(np.uint8), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--light", choices=LIGHTS, default="original")
    parser.add_argument("--method", choices=["staged","first"], default="staged")
    parser.add_argument("--out", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--span", type=int, default=70, help="minimum bounding-box span in px")
    parser.add_argument("--window", type=int, default=61, help="odd median window in px")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cfg = Settings(background=args.window, span=args.span)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.image is None:
        gray, gt = phantom()
        save_png(args.out/"synthetic_label.png", gt)
    else:
        gray = read_gray(args.image)
    method = staged_trace if args.method == "staged" else trace
    tr = method(illuminate(gray, args.light), cfg)
    candidate = "path" if args.method == "staged" else "binary"
    if args.method == "staged":
        save_png(args.out/"strong.png", tr["strong"])
        save_png(args.out/"local.png", tr["local"])
    for i, name in enumerate(("gray", "smooth", "background", "dark", "bright", candidate,
                              "support", "density", "peak", "cutoff", "mask"), 1):
        arr = tr[name]
        if name in ("cutoff", "density"):
            arr = np.rint(arr*(255 if name == "density" else 1)).astype(np.uint8)
        save_png(args.out/f"{i:02d}_{name}.png", arr)
    vis = cv2.cvtColor(tr["gray"], cv2.COLOR_GRAY2BGR)
    m = tr["mask"]
    vis[m] = np.rint(.25*vis[m]+.75*np.array([180, 224, 0])).astype(np.uint8)
    save_png(args.out/"12_overlay.png", vis)
    meta = {"source": args.image.name if args.image else "synthetic",
            "method": args.method, "light": args.light, "settings": asdict(cfg),
            "otsu": tr["t_otsu"], "bright_quantile": tr["t_texture"],
            "threshold": tr["threshold"], "support_pixels": int(tr["support"].sum()),
            "crack_pixels": int(m.sum()), "area_fraction": float(m.mean())}
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    (args.out/"summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
