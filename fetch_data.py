"""Download only the published archives. Never upload, execute, or train on them.

Check the original datasets' terms before use. Archive digests refer to the
particular public snapshots used for this course project. An unexpected change
fails closed; inspect upstream and the result manifest before updating a digest.
"""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
import time
from urllib.request import urlopen
from zipfile import ZipFile

DC = "8202a60701068645c883ed68b95fd3f30914d90c"
CF = "ed57c2d96754e6c7d105805cd29aeeb3a799f267"
UAV = "2d3e060884aeea84f3efe7fa9874eefc510cc28f"
BR = "3ec56427e15d60c8b7e769a672acae0791f46fcb"
ARCHIVES = {
    "deep": ("https://raw.githubusercontent.com/yhlleo/DeepCrack/"+DC+"/dataset/DeepCrack.zip",
             "ec3fc2bee3b71c2cc3c74739cbc51c97b77f78193d08ce3dda0e16d7d41bf585"),
    "cf": ("https://codeload.github.com/cuilimeng/CrackForest-dataset/zip/"+CF,
           "f0426d780b4abe72ab04adef26a0d6a66d292ca09ae9bd8b7b026b6609380b9c"),
    "uav": ("https://codeload.github.com/SHAN-JH/UAV-CrackX-Datasets/zip/"+UAV,
            "5980cf4e8a855308d1c84e8e28d02eac1abcd88f900a14d4e03f98d18f7b569e"),
    "bridge1": ("https://raw.githubusercontent.com/jedota/Crack_Database/"+BR
                +"/crack_images_v1_s1.zip",
                "b7951a7550459882611f168570df4d7009ab0fbf2399c19324e9c1d4f1aad7b5"),
    "bridge2": ("https://raw.githubusercontent.com/jedota/Crack_Database/"+BR
                +"/crack_images_v2_s1.zip",
                "89be637326dcbaeb797c1dd062422aa8757f24aa224aacb9c55cc1b94a50b7aa"),
}


def obtain(key, cache):
    url, expected = ARCHIVES[key]
    path = cache / (key+".zip")
    cache.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        part = path.with_suffix(".part")
        for i in range(3):
            try:
                print("Downloading", url, flush=True)
                with urlopen(url, timeout=90) as source, part.open("wb") as target:
                    copyfileobj(source, target)
                if hashlib.sha256(part.read_bytes()).hexdigest() != expected:
                    raise OSError("Unexpected archive digest, check the source")
                part.replace(path)
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(2**i)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Archive hash does not match the pinned snapshot: "+str(path))
    return path


def materialize(key, path, root):
    # Keep only the required files. Do not unpack arbitrary archive paths.
    count = 0
    root.mkdir(parents=True, exist_ok=True)
    base = root.resolve()
    with ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith("/") or n.startswith("__MACOSX/") or Path(n).name.startswith("."):
                continue
            pieces = n.split("/")
            name = pieces[-1]
            if key == "deep" and len(pieces) == 2 and pieces[0] in (
                    "train_img", "train_lab", "test_img", "test_lab"):
                out = root/"DeepCrack"/"dataset"/n
            elif key == "cf" and len(pieces) == 3 and pieces[1] in ("image", "groundTruth"):
                out = root/"CrackForest-dataset"/pieces[1]/name
            elif key == "uav" and len(pieces) == 6 and pieces[3] == "train":
                out = root/"UAV"/pieces[4]/pieces[2]/name
            elif key.startswith("bridge") and len(pieces) == 3 and pieces[1] in (
                    "test", "test_labels"):
                out = root/key/pieces[1]/name
            else:
                continue
            if out.suffix.lower() not in (".png", ".jpg", ".mat"):
                continue
            if base not in out.resolve().parents:
                raise ValueError(f"Invalid archive path: {out.resolve()} outside {base}")
            data = z.read(n)
            if out.exists():
                if out.read_bytes() != data:
                    raise FileExistsError("Refusing to overwrite different file: "+str(out))
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            count += 1
    print(key, count, "files verified")
    if count == 0:
        raise ValueError("No matching files extracted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, help="Directory with previously downloaded ZIPs")
    p.add_argument("--sets", nargs="+", choices=list(ARCHIVES), default=list(ARCHIVES))
    opts = p.parse_args()
    for key in opts.sets:
        materialize(key, obtain(key, opts.cache or opts.root/"archives"), opts.root)
