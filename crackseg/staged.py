"""Follow-up design: measure extent on weak support, read out strong pixels.

All numbers fixed in EXTENSION.md. The two entry points in this file and core.py
are deliberately separate so the first comparison stays reproducible.
"""
import cv2
import numpy as np

from .core import DEFAULT, long_regions, otsu, quantile8, relative


def prepare(smooth, background, cfg=DEFAULT, normalized=True):
    op = relative if normalized else lambda a, b: cv2.subtract(b, a)
    d = op(smooth, background)
    bright = op(background, smooth)
    t = otsu(d)
    q = quantile8(bright, cfg.quantile)
    return dict(smooth=smooth, background=background, dark=d, bright=bright,
                t_otsu=t, t_texture=q)


def readout(features, cfg=DEFAULT, weak=0.8, guard=True, adapt=True):
    d, t = features["dark"], features["t_otsu"]
    q = features["t_texture"]
    u = max(t, q) if guard else t
    # A bridge pixel can support connectivity without appearing in the result.
    path = d > weak*t
    support = long_regions(path, cfg.span)
    strong = d > u
    size = (cfg.neighborhood,)*2
    density = cv2.blur(strong.astype(np.float32), size)
    peak = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size))
    texture = min(1.0, 2*q/max(t, 1)) if adapt else 1.0
    cutoff = cfg.half * peak * (1.0 - cfg.relaxation*density) * texture
    local = strong & (d >= cutoff)
    return dict(**features, path=path, support=support, strong=strong, local=local,
                peak=peak, density=density, cutoff=cutoff, threshold=u,
                texture=texture, mask=support & local)


def staged_trace(gray, cfg=DEFAULT):
    from .core import check_gray
    check_gray(gray)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    features = prepare(smooth, cv2.medianBlur(smooth, cfg.background), cfg)
    result = readout(features, cfg)
    result["gray"] = gray
    return result


def staged(gray, cfg=DEFAULT):
    return staged_trace(gray, cfg)["mask"]


def controls_v2(tr, cfg=DEFAULT):
    """Single-component contrasts around the follow-up predictor."""
    z = {k: tr[k] for k in ("smooth", "background", "dark", "bright", "t_otsu", "t_texture")}
    g, b, d = tr["smooth"], tr["background"], tr["dark"]
    late, filtered = tr["local"], tr["support"]
    yield "staged", tr["mask"]
    yield "strict_first", long_regions(tr["strong"], cfg.span) & late
    yield "trim_first_v2", long_regions(late, cfg.span)
    yield "no_weak", long_regions(d > tr["t_otsu"], cfg.span) & late
    yield "no_trim_v2", filtered & tr["strong"]
    yield "no_span_v2", late
    yield "no_guard_v2", readout(z, cfg, guard=False)["mask"]
    yield "no_adapt", readout(z, cfg, adapt=False)["mask"]
    yield "no_density", filtered & tr["strong"] & (d >= .5*tr["texture"]*tr["peak"])
    yield "fixed_35_v2", filtered & tr["strong"] & (d >= .35*tr["peak"])
    yield "mean_v2", readout(prepare(g, cv2.blur(g, (cfg.background,)*2,
                borderType=cv2.BORDER_REPLICATE), cfg), cfg)["mask"]
    yield "subtract_v2", readout(prepare(g, b, cfg, normalized=False), cfg)["mask"]
    adaptive_span = max(1, round(cfg.span * min(d.shape) / 384))
    yield "scaled_span", long_regions(tr["path"], adaptive_span) & late
    yield "loose_70", long_regions(d > .7*tr["t_otsu"], cfg.span) & late
    yield "loose_90", long_regions(d > .9*tr["t_otsu"], cfg.span) & late
