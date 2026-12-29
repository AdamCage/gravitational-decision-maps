"""Build and check a local Python 3.13 wheel for three-sensor packet models."""
import argparse
from base64 import urlsafe_b64encode
import csv
from email.parser import BytesParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

from tools.build_estimators import CONFIG, OUT, ROOT, VERSION


RELEASE = "0.57.0"
NAME = f"gdm_estimators-{RELEASE}-py3-none-any.whl"
REPO = "https://github.com/AdamCage/gravitational-decision-maps"
MODULES = ("__init__", "assignment", "repair", "adaptive", "switching", "structural",
           "utility", "regime", "gap", "packet", "roster", "portable")


def _config():
    config = CONFIG.replace(f'version = "{VERSION}"', f'version = "{RELEASE}"')
    config = config.replace(f"{REPO}/tree/v{VERSION}", REPO)
    config = config.replace('"scikit-learn==1.8.0"', '"scikit-learn==1.8.0", "threadpoolctl==3.6.0"')
    config = config.replace("Conditional classification with calibrated response profiles",
                            "Classification of anonymous sensor packets and calibrated scores")
    project = tomllib.loads(config)["project"]
    if (project["version"] != RELEASE or project["urls"] != {"Source": REPO}
            or "threadpoolctl==3.6.0" not in project["dependencies"]):
        raise RuntimeError("Review the build template")
    return config


def _files():
    def source(path):
        return path.read_bytes().replace(b"\r\n", b"\n")

    code = {f"{m}.py": source(ROOT/"gdm_estimators"/f"{m}.py") for m in MODULES}
    old = b"from paired_study.profiles import "
    if code["repair.py"].count(old) != 1:
        raise RuntimeError("Unexpected dependencies in repair.py")
    code["repair.py"] = code["repair.py"].replace(old, b"from ._profiles import ")
    code["_profiles.py"] = source(ROOT/"paired_study"/"profiles.py")
    return code


def verify(wheel):
    """Validate metadata, module sources, inventory and all wheel RECORD hashes."""
    project = tomllib.loads(_config())["project"]
    info = f"gdm_estimators-{RELEASE}.dist-info/"
    code = {"gdm_estimators/" + k: v for k, v in _files().items()}
    expected = set(code) | {info + k for k in ("METADATA", "WHEEL", "RECORD")}
    with ZipFile(wheel) as package:
        files = [entry.filename for entry in package.infolist() if not entry.is_dir()]
        if sorted(files) != sorted(expected) or package.testzip():
            raise RuntimeError("Invalid wheel layout or CRC")
        for path, data in code.items():
            if package.read(path) != data:
                raise RuntimeError(f"Different source for {path}")
        meta = BytesParser().parsebytes(package.read(info + "METADATA"))
        if (meta["Name"] != "gdm-estimators" or meta["Version"] != RELEASE
                or set(meta.get_all("Requires-Dist")) != set(project["dependencies"])
                or meta.get_all("Project-URL") != [f"Source, {REPO}"]
                or meta["Requires-Python"].replace(" ", "") != project["requires-python"]):
            raise RuntimeError(f"Unexpected wheel metadata: {meta}")
        rows = list(csv.reader(package.read(info + "RECORD").decode("utf-8").splitlines()))
        if sorted(r[0] for r in rows) != sorted(files):
            raise RuntimeError("Unexpected wheel RECORD entries")
        for path, digest, size in rows:
            data = package.read(path)
            value = urlsafe_b64encode(sha256(data).digest()).decode("ascii").rstrip("=")
            correct = ("", "") if path == info + "RECORD" else ("sha256=" + value, str(len(data)))
            if (digest, size) != correct:
                raise RuntimeError(f"Incorrect RECORD hash or size for {path}")


def build(out=OUT):
    out = Path(out).resolve()
    with TemporaryDirectory() as work:
        staging = Path(work)
        module = staging/"src"/"gdm_estimators"
        module.mkdir(parents=True)
        (staging/"pyproject.toml").write_text(_config(), encoding="utf-8", newline="\n")
        for filename, data in _files().items():
            (module/filename).write_bytes(data)
        subprocess.run(["uv", "build", "--offline", "--wheel", "--no-create-gitignore",
                        "--out-dir", str(out), str(staging)], check=True)
    wheel = out/NAME
    verify(wheel)
    return wheel


EXAMPLE = r"""
import numpy as np
from gdm_estimators.packet import PacketEncoder, features
from gdm_estimators.portable import PacketSnapshot

rng = np.random.default_rng(4113)
people = np.repeat([1, 2, 3], 40)
y = np.tile([0, 1, 2, 3], 30)
train = rng.normal(size=(3, 120, 32, 3))
train[:, :, :, 2] += y[None, :, None]
x = features(train)
encoder = PacketEncoder(leaves=8, starts=2, passes=2).fit(x, y, subjects=people)
receiver = encoder.receiver(x, y, subjects=people)
model = PacketSnapshot.from_fitted(encoder, receiver, samples=32)
model.save("snapshot.npz")
loaded = PacketSnapshot.load("snapshot.npz")

session = rng.normal(size=(3, 150, 32, 3))
packets = np.column_stack([loaded.encode(session[i]) for i in (1, 2, 0)])
history, queries = packets[:64], packets[64:]
labels = loaded.predict(queries, history=history)
assert packets.shape == (150, 3) and np.isin(packets, [0, 1, 2, 3]).all()
assert labels.shape == (86,)
"""

SMOKE = r"""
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
        import_module("gdm_estimators." + path.stem if path.stem != "__init__" else "gdm_estimators")
""" + EXAMPLE + r"""
from gdm_estimators.roster import RosterClassifier, STATES

assert isinstance(receiver, RosterClassifier)
with np.load("snapshot.npz", allow_pickle=False) as stored:
    assert all(stored[k].dtype.kind in "iuf" for k in stored.files)
canonical = encoder.transform(features(session))
np.testing.assert_array_equal(packets, canonical[:, (1, 2, 0)])
baseline = receiver.predict_proba(canonical[64:], history=canonical[:64])
for order in permutations(range(3)):
    reordered = canonical[:, order]
    prob = loaded.predict_proba(reordered[64:], history=reordered[:64])
    np.testing.assert_allclose(prob, baseline, atol=1e-13)
    np.testing.assert_array_equal(loaded.predict(reordered[64:], history=reordered[:64]), labels)
for h in (None, history):
    np.testing.assert_allclose(loaded.predict_proba(STATES, history=h),
                               receiver.predict_proba(STATES, history=h), atol=1e-13)
    np.testing.assert_array_equal(loaded.predict(STATES, history=h),
                                  receiver.predict(STATES, history=h))
for key, module in tuple(sys.modules.items()):
    if key == "gdm_estimators" or key.startswith("gdm_estimators."):
        assert Path(module.__file__).resolve().is_relative_to(target), key
    assert not key.split(".")[0].endswith("_study"), key
print(json.dumps(dict(version=dist.version, isolated=True, packets=packets.shape,
                      history=len(history), queries=len(labels), states=len(STATES),
                      orders=6, snapshot=type(loaded).__name__)))
"""


def smoke(wheel):
    """Install to an empty target and run isolated imports, training and NPZ inference."""
    verify(wheel)
    with TemporaryDirectory() as work:
        dest = Path(work)/"installed"
        subprocess.run(["uv", "pip", "install", "--offline", "--no-deps", "--target", str(dest),
                        "--python", sys.executable, str(Path(wheel).resolve())], cwd=work, check=True)
        result = subprocess.run([sys.executable, "-I", "-B", "-c", SMOKE, str(dest), RELEASE],
                                cwd=work, check=True, stdout=subprocess.PIPE, text=True)
        return json.loads(result.stdout)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--check", action="store_true", help="Use the existing wheel instead of building")
    args = cli.parse_args()
    path = OUT/NAME if args.check else build()
    verify(path)
    print(path, sha256(path.read_bytes()).hexdigest())
    if args.smoke:
        print(json.dumps(smoke(path)))
