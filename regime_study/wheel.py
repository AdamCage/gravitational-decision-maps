"""Build and smoke-test the independent score recovery wheel with Python 3.13."""
import argparse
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


RELEASE = "0.56.0"
NAME = f"gdm_estimators-{RELEASE}-py3-none-any.whl"
REPO = "https://github.com/AdamCage/gravitational-decision-maps"
MODULES = ("__init__", "assignment", "repair", "adaptive", "switching", "structural",
           "utility", "regime", "gap")


def _config():
    # This wheel is local. Do not invent a GitHub tag or a published release URL.
    config = CONFIG.replace(f'version = "{VERSION}"', f'version = "{RELEASE}"')
    config = config.replace(f"{REPO}/tree/v{VERSION}", REPO)
    config = config.replace('"scikit-learn==1.8.0"', '"scikit-learn==1.8.0", "threadpoolctl==3.6.0"')
    config = config.replace("Conditional classification with calibrated response profiles",
                            "Window classification with calibrated score recovery and top-two gap rules")
    project = tomllib.loads(config)["project"]
    if (project["version"] != RELEASE or project["urls"] != {"Source": REPO}
            or "threadpoolctl==3.6.0" not in project["dependencies"]):
        raise RuntimeError("Review the build template")
    return config


def _files():
    code = {f"{m}.py": (ROOT/"gdm_estimators"/f"{m}.py").read_bytes() for m in MODULES}
    prefix = b"from paired_study.profiles import "
    if code["repair.py"].count(prefix) != 1:
        raise RuntimeError("Unexpected dependencies in repair.py")
    code["repair.py"] = code["repair.py"].replace(prefix, b"from ._profiles import ")
    code["_profiles.py"] = (ROOT/"paired_study"/"profiles.py").read_bytes()
    return code


def verify(wheel):
    """Check all bundled modules and inspect distribution metadata."""
    project = tomllib.loads(_config())["project"]
    with ZipFile(wheel) as package:
        code = _files()
        names = {path for path in package.namelist() if path.endswith(".py")}
        if names != {"gdm_estimators/"+filename for filename in code} or package.testzip():
            raise RuntimeError("Invalid wheel layout or CRC")
        for filename, data in code.items():
            if package.read("gdm_estimators/"+filename) != data:
                raise RuntimeError(f"Different source for {filename}")
        meta = BytesParser().parsebytes(package.read(f"gdm_estimators-{RELEASE}.dist-info/METADATA"))
        if (meta["Name"] != "gdm-estimators" or meta["Version"] != RELEASE
                or set(meta.get_all("Requires-Dist")) != set(project["dependencies"])
                or meta["Project-URL"] != f"Source, {REPO}"
                or meta["Requires-Python"].replace(" ", "") != project["requires-python"]):
            raise RuntimeError(f"Unexpected wheel metadata: {meta}")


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


SMOKE = r"""
from importlib.metadata import distribution
import json
from pathlib import Path
import sys

target = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(target))
import numpy as np
from gdm_estimators import encode_scores
from gdm_estimators.regime import RegimeScoreRepair, WindowRiskRouter
from gdm_estimators.gap import GapDecision, IntervalGapClassifier
from gdm_estimators.utility import CostAwareRecovery
from gdm_estimators.structural import StructuralChannelSwitch

dist = distribution("gdm-estimators")
assert dist.version == sys.argv[2] and Path(dist.locate_file("")).resolve() == target
for key, module in tuple(sys.modules.items()):
    if key == "gdm_estimators" or key.startswith("gdm_estimators."):
        assert Path(module.__file__).resolve().is_relative_to(target), key
    assert key.split(".")[0] not in ("regime_study", "paired_study", "adaptive_study")

rng = np.random.default_rng(4113)
z = encode_scores(rng.normal(size=(704, 14)))
bank = np.eye(14) + .25*np.roll(np.eye(14), 1, axis=1)
idx = np.argsort(rng.random(z.shape), axis=1)[:, :2]
a = rng.uniform(1, 8, (len(z), 2)) * rng.choice([-1., 1.], (len(z), 2))
x = z + np.einsum("ni,nij->nj", a, bank[idx])
m = RegimeScoreRepair(random_state=541).fit(
    x[:512], z[:512], validation=(x[512:640], z[512:640]))
assert isinstance(m.router_, WindowRiskRouter)
q = x[640:]
pred = m.predict(q)
for dtype in (np.float16, np.float32, np.float64):
    out, route = m.restore(q, output_dtype=dtype)
    assert out.shape == q.shape and out.dtype == dtype and np.isfinite(out).all()
    np.testing.assert_array_equal(pred, out.argmax(1))
    np.testing.assert_array_equal(pred, m.decisions(q)[np.arange(64), route.action])
np.testing.assert_array_equal(m.restore(z[640:])[0], z[640:])
np.testing.assert_array_equal(m.restore(q[:1])[0], q[:1])
gap = IntervalGapClassifier().fit([[1, 0], [1, 0], [2, 0], [4, 0], [5, 0], [6, 0]],
                                 [1, 1, 0, 0, 0, 0], regime=[0, 0, 0, 1, 1, 1])
low = [[1, 0], [1, 0], [2, 0]]
high = [[1, 0], [5, 0], [6, 0]]
decision = gap.decide(high)
assert isinstance(decision, GapDecision)
np.testing.assert_array_equal(gap.predict(low), [1, 1, 0])
np.testing.assert_array_equal(decision.labels, [0, 0, 0])
np.testing.assert_array_equal(gap.predict(high[:1]), gap.predict_pooled(high[:1]))
print(json.dumps(dict(version=dist.version, shape=q.shape, actions=m.names, isolated=bool(sys.flags.isolated),
                      gap=type(gap).__name__)))
"""


def smoke(wheel):
    """Use only the staged package plus dependencies from the locked interpreter."""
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
