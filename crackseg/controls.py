"""Shared-preprocessing controls. No attempt to reproduce an entire external paper."""
from dataclasses import replace

import cv2
import numpy as np

from .core import DEFAULT, contour, long_regions, otsu, quantile8, relative


def sauvola(smooth, width=61, k=0.2):
    """Population standard deviation, 8-bit dynamic-range constant R=128."""
    f = smooth.astype(np.float32)
    mean = cv2.blur(f, (width, width))
    std = np.sqrt(np.maximum(cv2.blur(f*f, (width, width)) - mean*mean, 0))
    return f < mean * (1 + k * (std / 128.0 - 1))


def frangi(smooth, scales=(1, 2, 4, 8), beta=0.5):
    """2D Frangi-style dark ridges. Gaussian derivatives and shared contrast scale.

    Order by absolute eigenvalue. A dark ridge requires a positive large
    curvature. Shape term exp(-Rb²/2β²), strength term 1-exp(-S²/2c²).
    c is half the maximum Hessian norm across scales in this image.
    """
    f = smooth.astype(np.float32)
    observations = []
    for sigma in scales:
        p = np.arange(-3*sigma, 3*sigma+1, dtype=np.float64)
        g = np.exp(-0.5 * (p/sigma)**2)
        g /= g.sum()
        d = -p * g / (sigma*sigma)
        d2 = ((p/sigma)**2 - 1) * g / (sigma*sigma)
        d2 -= g * d2.sum()  # exactly cancel the DC component before casting
        def deriv(x, y):
            return sigma**2 * cv2.sepFilter2D(f, -1, x, y)
        xx, yy, xy = deriv(d2, g), deriv(g, d2), deriv(d, d)
        mid = (xx + yy) * 0.5
        rad = np.sqrt((xx-yy)**2 * 0.25 + xy*xy)
        large = mid + np.where(mid >= 0, rad, -rad)
        small = xx + yy - large
        norm2 = large*large + small*small
        ratio = np.abs(small) / np.maximum(np.abs(large), 1e-6)
        shape = np.exp(-ratio*ratio/(2*beta*beta)) * (large > 0)
        observations.append((shape, norm2))
    c2 = max(float(n.max()) for _, n in observations) / 4.0
    score = np.zeros_like(f)
    if c2 > 1e-6:
        for shape, norm2 in observations:
            score = cv2.max(score, shape*(1 - np.exp(-norm2/(2*c2))))
    return np.clip((255*score).round(), 0, 255).astype(np.uint8)


def predictions(tr, detailed=True):
    """Yield baselines and counterfactuals, all evaluated against the same label."""
    g, bg, d, h = (tr[k] for k in ("smooth", "background", "dark", "bright"))
    t0, t = tr["t_otsu"], tr["threshold"]
    support = tr["support"]
    span, win = DEFAULT.span, DEFAULT.background

    def otsu_cc(score):
        return long_regions(score > otsu(score), span)

    def refine(score, thresh, cfg=DEFAULT):
        return contour(score, long_regions(score > thresh, cfg.span), cfg)[0]

    avg = cv2.blur(g, (win, win), borderType=cv2.BORDER_REPLICATE)
    avg_d = relative(g, avg)
    med_only = long_regions(d > t0, span)
    yield "full", tr["mask"]
    yield "gray_otsu", otsu_cc(255-g)
    yield "mean_sub", otsu_cc(cv2.subtract(avg, g))
    yield "mean_ratio", otsu_cc(avg_d)
    yield "median_sub", otsu_cc(cv2.subtract(bg, g))
    yield "median_ratio", med_only
    yield "sauvola", long_regions(sauvola(g), span)
    for size in (21, 61):
        # A square structuring element allows a fast separable implementation.
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((size, size), np.uint8))
        yield "blackhat%d" % size, otsu_cc(bh)
    yield "frangi", otsu_cc(frangi(g))
    yield "no_guard", contour(d, med_only)[0]
    yield "no_trim", support
    yield "no_span", contour(d, tr["binary"])[0]
    yield "fixed_half", support & (d >= 0.5*tr["peak"])
    yield "mean_full", refine(avg_d, max(otsu(avg_d), quantile8(relative(avg, g), .95)))
    if not detailed:
        return
    yield "sauvola_k10", long_regions(sauvola(g, k=.1), span)
    yield "sauvola_k30", long_regions(sauvola(g, k=.3), span)
    yield "gray_raw", 255-g > otsu(255-g)
    yield "median_raw", d > t0
    yield "fixed_factor", refine(d, 1.1*t0)
    yield "dark_guard", refine(d, max(t0, quantile8(d, .95)))
    yield "trim_first", long_regions(contour(d, tr["binary"])[0], span)
    yield "no_ratio", refine(cv2.subtract(bg, g), max(
        otsu(cv2.subtract(bg, g)), quantile8(cv2.subtract(g, bg), .95)))
    for length in (35, 50, 90, 110):
        yield f"span_{length}", contour(d, long_regions(tr["binary"], length))[0]
    for width in (11, 31):
        yield f"local_{width}", contour(d, support, replace(DEFAULT, neighborhood=width))[0]
    for pct in (90, 98):
        yield f"guard_{pct}", refine(d, max(t0, quantile8(h, pct/100)))
    for percent in (40, 45, 55, 60):
        yield f"peak_{percent}", support & (d >= tr["cutoff"]*(percent/50.))
    for width in (41, 81):
        b = cv2.medianBlur(g, width)
        dd = relative(g, b)
        yield f"window_{width}", refine(dd, max(otsu(dd), quantile8(relative(b, g), .95)))
    for percent in (35, 40, 45):
        yield f"fixed_{percent}", support & (d >= (percent/100.)*tr["peak"])
    yield "erosion", cv2.erode(support.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
