"""Run with python -m unittest -v. No benchmark data or network needed."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from crackseg.controls import predictions
from crackseg.core import Settings, long_regions, otsu, quantile8, relative, segment, trace
from crackseg.data import LIGHTS, illuminate, read_gray, save_png
from demo import phantom
from evaluate import overlap
from summarize import bootstrap, metrics


class TestSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)

    def test_otsu_matches_opencv_on_bimodal_and_random(self):
        rng = np.random.default_rng(7)
        samples = [np.hstack([np.zeros((32, 50), np.uint8),
                              np.full((32, 50), 212, np.uint8)])]
        samples += [rng.integers(0, 256, (93, 81), dtype=np.uint8) for _ in range(12)]
        for s in samples:
            self.assertEqual(otsu(s), int(cv2.threshold(s, 0, 255, cv2.THRESH_OTSU)[0]))

    def test_constant_and_black(self):
        for k in (0, 73, 255):
            self.assertFalse(segment(np.full((96, 160), k, np.uint8)).any())

    def test_quantile_includes_zero(self):
        a = np.zeros((10, 10), np.uint8)
        a[:1] = 18
        self.assertEqual(quantile8(a, .9), 0)
        self.assertEqual(quantile8(a, .95), 18)

    def test_relative_scale_and_polarity(self):
        i = np.array([[50, 100, 0]], np.uint8)
        b = np.array([[100, 50, 0]], np.uint8)
        np.testing.assert_array_equal(relative(i, b), relative(2*i, 2*b))
        self.assertFalse((relative(i, b) & relative(b, i)).any())

    def test_span_uses_eight_neighbours(self):
        m = np.eye(80, dtype=bool)
        m[0, -4:] = True
        self.assertEqual(int(long_regions(m, 80).sum()), 80)
        self.assertEqual(int(long_regions(m, 81).sum()), 0)

    def test_trace_and_variants(self):
        raw, target = phantom()
        tr = trace(illuminate(raw, "step"))
        self.assertFalse((tr["mask"] & ~tr["support"]).any())
        self.assertFalse((tr["support"] & ~tr["binary"]).any())
        self.assertGreaterEqual(tr["threshold"], tr["t_otsu"])
        tp, fp, fn = overlap(tr["mask"], target)
        self.assertGreater(tp/(tp+fp+fn), .65)
        seen = set()
        for name, pred in predictions(tr):
            self.assertNotIn(name, seen)
            seen.add(name)
            self.assertEqual(pred.dtype, np.bool_)
            self.assertEqual(pred.shape, target.shape)

    def test_readwrite_unicode(self):
        gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"子目录"/"样例.png"
            save_png(path, gray)
            np.testing.assert_array_equal(read_gray(path), gray)

    def test_lights(self):
        im = np.full((128, 256), 150, np.uint8)
        for light in LIGHTS:
            z = illuminate(im, light)
            self.assertEqual(z.shape, im.shape)
            self.assertEqual(z.dtype, im.dtype)
            self.assertTrue((z <= im).all())
        self.assertEqual(illuminate(im, "step")[10, 100], 60)

    def test_counts(self):
        d = metrics(dict(tp=12, fp=3, fn=5, seam_fp=1, seam_neg=10))
        self.assertEqual(d, (12/20, 24/32, .8, 12/17, .1))

    def test_group_bootstrap_preserves_constant(self):
        codes, weights = bootstrap(["a", "a", "b"])
        np.testing.assert_allclose(weights @ np.bincount(codes), 1)

    def test_weak_paths_do_not_become_final_pixels(self):
        from crackseg.staged import staged_trace, controls_v2
        from diagnose import reconstruct
        for light in LIGHTS:
            tr = staged_trace(illuminate(phantom()[0], light))
            a = dict(controls_v2(tr))
            self.assertFalse((a["strict_first"] & ~tr["mask"]).any())
            self.assertFalse((tr["mask"] & ~tr["strong"]).any())
            self.assertFalse((tr["mask"] & ~reconstruct(tr["path"], tr["strong"])).any())

    def test_bridge_is_evidence_only(self):
        from crackseg.staged import readout
        score = np.zeros((31, 120), np.uint8)
        score[15, 10:110] = 190
        score[15, 59:61] = 45
        f = dict(dark=score, t_otsu=50, t_texture=10)
        tr = readout(f)
        self.assertEqual(int(tr["support"].sum()), 100)
        self.assertEqual(int(tr["mask"].sum()), 98)
        self.assertFalse(tr["mask"][15,59])
        self.assertEqual(int(long_regions(tr["strong"],70).sum()), 0)

    def test_path_relaxation_is_monotone_for_fixed_output(self):
        from crackseg.staged import staged_trace, controls_v2
        for image in (phantom()[0], np.random.default_rng(13).integers(
                0, 256, size=(125, 250), dtype=np.uint8)):
            v = dict(controls_v2(staged_trace(image)))
            methods = ["strict_first", "no_weak", "staged", "no_span_v2"]
            for a, b in zip(methods, methods[1:]):
                self.assertFalse(np.any(v[a] & ~v[b]))

    def test_validation(self):
        with self.assertRaises(ValueError):
            segment(np.zeros((64,64,3), np.uint8))
        with self.assertRaises(ValueError):
            Settings(background=40)


if __name__ == "__main__":
    unittest.main()
