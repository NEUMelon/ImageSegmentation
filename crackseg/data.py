"""I/O, deterministic panels and controlled lighting changes. No resampling."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


def read_gray(path):
    path = Path(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Could not decode %s" % path)
    return image


def save_png(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    ok, data = cv2.imencode(".png", array)
    if not ok:
        raise ValueError("PNG encoding failed")
    data.tofile(path)


@dataclass(frozen=True)
class Sample:
    split: str
    image: Path
    label: Path
    group: str
    shared: bool = False

    def read(self):
        gray = read_gray(self.image)
        extra = False
        if self.split == "cfd":
            from scipy.io import loadmat
            raw = loadmat(self.label, simplify_cells=True)["groundTruth"]["Segmentation"]
            values = set(np.unique(raw))
            if not {1, 2}.issubset(values):
                raise ValueError("Check the region labels for " + self.image.name)
            extra = len(values) > 2
            mask = raw == 2
        else:
            raw = read_gray(self.label)
            if not set(np.unique(raw)).issubset({0, 255}):
                raise ValueError("Nonbinary DeepCrack label " + self.label.name)
            mask = raw > 127
        if gray.shape != mask.shape or not mask.any():
            raise ValueError("Unexpected target for " + self.image.name)
        return gray, mask, extra


def group_id(path):
    return path.stem.split("-")[0]


def deep_samples(root):
    root = Path(root)
    train = sorted((root/"train_img").glob("*.jpg"),
                   key=lambda p: sha256(p.name.encode("utf-8")).hexdigest())
    test = sorted((root/"test_img").glob("*.jpg"))
    if len(train) != 300 or len(test) != 237:
        raise ValueError("Expected DeepCrack dataset/ with 300 train and 237 test JPGs")
    dev = train[:60]
    excluded = {group_id(p) for p in dev + test}
    hold = sorted(p for p in train if group_id(p) not in excluded)
    train_groups = {group_id(p) for p in train}
    if len(hold) != 106 or len({group_id(p) for p in hold}) != 66:
        raise ValueError("The file naming differs from the recorded DeepCrack split")
    for split, paths in (("dev", dev), ("hold", hold), ("test", test)):
        for p in paths:
            lab = "test_lab" if split == "test" else "train_lab"
            yield Sample(split, p, root/lab/(p.stem+".png"), group_id(p),
                         split == "test" and group_id(p) in train_groups)


def cfd_samples(root):
    root = Path(root)
    paths = sorted((root/"groundTruth").glob("*.mat"))
    if len(paths) != 118:
        raise ValueError("Expected 118 CrackForest-dataset groundTruth/*.mat")
    for lab in paths:
        yield Sample("cfd", root/"image"/(lab.stem+".jpg"), lab, lab.stem)


LIGHTS = ("original", "step", "ramp", "diagonal", "soft")


def illuminate(gray, condition):
    """Photometric counterfactuals; masks and spatial sampling stay fixed."""
    if condition == "original":
        return gray
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    if condition == "step":
        gain = np.where(x < w//2, .4, 1.)
    elif condition == "ramp":
        gain = np.linspace(.4, 1., w)[None, :]
    elif condition == "diagonal":
        gain = np.where(x+y < (w+h)/2, .4, 1.)
    elif condition == "soft":
        # Curved dark band with a cosine penumbra, 30 to 100 percent gain.
        center = w * (.5 + .15*np.sin(2*np.pi*y/h))
        u = np.clip((np.abs(x-center)/w - .10)/.10, 0., 1.)
        gain = .30 + .35*(1-np.cos(np.pi*u))
    else:
        raise ValueError(condition)
    return np.rint(gray * gain).astype(np.uint8)
