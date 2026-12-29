"""Build, verify and smoke-test the v0.58.0 estimator wheel offline."""
import argparse
from base64 import urlsafe_b64encode
import csv
from email.parser import BytesParser
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

from placement_study import wheel as previous
from tools.build_estimators import OUT, ROOT


RELEASE = "0.58.0"
NAME = f"gdm_estimators-{RELEASE}-py3-none-any.whl"
SOURCE = f"{previous.REPO}/tree/v{RELEASE}"
ORBIT = ("__init__", "estimator", "medoid", "vote", "ceiling")
CONFIG = f"""
[build-system]
requires = ["uv_build>=0.12.0,<0.13.0"]
build-backend = "uv_build"

[project]
name = "gdm-estimators"
version = "{RELEASE}"
description = "OrbitVote, OrbitMedoid and classifiers for anonymous sensor packets and calibrated scores"
requires-python = ">=3.13,<3.14"
dependencies = ["numpy==2.3.2", "scipy==1.15.2", "scikit-learn==1.8.0", "threadpoolctl==3.6.0"]

[project.urls]
Source = "{SOURCE}"
"""


def _files():
    # Keep the v0.57.0 packaging of repair.py and its vendored _profiles.py.
    files = previous._files()
    for module in ORBIT:
        path = ROOT / "shared_history" / f"{module}.py"
        files[f"orbit/{module}.py"] = path.read_bytes().replace(b"\r\n", b"\n")
    return {"gdm_estimators/" + name: data for name, data in files.items()}


def verify(wheel):
    """Check all shipped sources, metadata and RECORD against the intended release."""
    info = f"gdm_estimators-{RELEASE}.dist-info/"
    project = tomllib.loads(CONFIG)["project"]
    code = _files()
    expected = set(code) | {info + k for k in ("METADATA", "WHEEL", "RECORD")}
    with ZipFile(wheel) as archive:
        files = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        if sorted(files) != sorted(expected) or archive.testzip():
            raise RuntimeError("Unexpected wheel inventory or bad CRC")
        for path, data in code.items():
            if archive.read(path) != data:
                raise RuntimeError(f"Different source for {path}")
        meta = BytesParser().parsebytes(archive.read(info + "METADATA"))
        if (meta.get_all("Name") != [project["name"]]
                or meta.get_all("Version") != [RELEASE]
                or meta.get_all("Project-URL") != [f"Source, {SOURCE}"]
                or sorted(meta.get_all("Requires-Dist", [])) != sorted(project["dependencies"])
                or [p.replace(" ", "") for p in meta.get_all("Requires-Python", [])]
                != [project["requires-python"]]):
            raise RuntimeError("Unexpected wheel metadata")
        tags = BytesParser().parsebytes(archive.read(info + "WHEEL"))
        if (tags.get_all("Tag") != ["py3-none-any"] or tags["Root-Is-Purelib"] != "true"
                or tags["Wheel-Version"] != "1.0"):
            raise RuntimeError("Unexpected WHEEL tags")
        rows = list(csv.reader(archive.read(info + "RECORD").decode("utf-8").splitlines()))
        if any(len(r) != 3 for r in rows) or sorted(r[0] for r in rows) != sorted(files):
            raise RuntimeError("Unexpected RECORD inventory")
        for path, digest, size in rows:
            data = archive.read(path)
            encoded = urlsafe_b64encode(sha256(data).digest()).decode("ascii").rstrip("=")
            correct = ("", "") if path == info + "RECORD" else ("sha256=" + encoded, str(len(data)))
            if (digest, size) != correct:
                raise RuntimeError(f"Incorrect RECORD hash or size for {path}")


def build(out=OUT):
    """Stage only the approved sources, then copy out the verified wheel."""
    out = Path(out).resolve()
    with TemporaryDirectory() as work:
        staging = Path(work) / "project"
        staging.mkdir()
        (staging / "pyproject.toml").write_text(CONFIG, encoding="utf-8", newline="\n")
        for name, data in _files().items():
            path = staging / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        subprocess.run(["uv", "build", "--offline", "--wheel", "--no-create-gitignore"],
                       cwd=staging, check=True)
        wheel = staging / "dist" / NAME
        verify(wheel)
        out.mkdir(parents=True, exist_ok=True)
        return shutil.copyfile(wheel, out / NAME)


SMOKE = r"""
from fractions import Fraction
from importlib import import_module
from importlib.metadata import distribution
from itertools import permutations
import json
from pathlib import Path
import sys

target = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(target))
dist = distribution("gdm-estimators")
assert sys.flags.isolated and Path(dist.locate_file("")).resolve() == target
assert dist.version == sys.argv[2]
for path in dist.files:
    if path.suffix == ".py" and path.parts[0] == "gdm_estimators":
        parts = path.with_suffix("").parts
        module = import_module(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
        assert Path(module.__file__).resolve() == (target / path).resolve()
assert not any(k.split(".")[0].endswith("_study") or k == "shared_history" for k in sys.modules)

import numpy as np
from gdm_estimators.orbit.medoid import OrbitMedoidClassifier
from gdm_estimators.orbit.estimator import OrbitVoteClassifier

orders = list(permutations(range(3)))
triples = np.array(orders)
x = np.tile(triples, (2, 1))
subjects = np.repeat([3, 14], 6)
y = np.array([a > b for a, b, c in orders] +
             [sum((a > b, b > c, c > a)) >= 2 for a, b, c in orders], dtype=int)
anchors = np.array([[0, 1, 3], [0, 2, 3]])
models = []
for cls in (OrbitVoteClassifier, OrbitMedoidClassifier):
    exact = cls().fit(x, y, subjects=subjects)
    assert exact.hard_training_accuracy_ == Fraction(5, 6) and exact.training_accuracy_ == 1
    model = cls().fit(np.vstack([x, anchors]), np.r_[y, 2, 2], subjects=np.r_[subjects, 3, 14])
    for u, anchor in enumerate(anchors):
        history = anchor.reshape(1, 3)
        expected = y[6*u:6*u+6]
        for g in orders:
            pred = model.predict(triples[:, g], history=history[:, g])
            np.testing.assert_array_equal(pred, expected)
    models.append(cls.__name__)
print(json.dumps(dict(isolated=True, version=dist.version, models=models,
                      profiles=len(anchors), orders=len(orders))))
"""


def smoke(wheel):
    """Use a fresh install directory and the caller's existing numeric dependencies."""
    verify(wheel)
    with TemporaryDirectory() as work:
        target = Path(work) / "installed"
        subprocess.run(["uv", "pip", "install", "--offline", "--no-deps", "--target", str(target),
                        "--python", sys.executable, str(Path(wheel).resolve())], cwd=work, check=True)
        result = subprocess.run([sys.executable, "-I", "-B", "-c", SMOKE, str(target), RELEASE],
                                cwd=work, check=True, stdout=subprocess.PIPE, text=True)
        return json.loads(result.stdout)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Verify the existing wheel without rebuilding")
    cli.add_argument("--smoke", action="store_true", help="Install offline and exercise both classifiers")
    args = cli.parse_args()
    path = OUT / NAME if args.check else build()
    verify(path)
    print(path, sha256(path.read_bytes()).hexdigest())
    if args.smoke:
        print(json.dumps(smoke(path)))
