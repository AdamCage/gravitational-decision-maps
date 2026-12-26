"""Build a small installable wheel without altering the historical project lock."""
from pathlib import Path
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "wheels"
VERSION = "0.15.0"
CONFIG = f"""
[build-system]
requires = ["uv_build>=0.12.0,<0.13.0"]
build-backend = "uv_build"

[project]
name = "gdm-estimators"
version = "{VERSION}"
description = "Conditional classification with calibrated response profiles"
requires-python = ">=3.13,<3.14"
dependencies = ["numpy==2.3.2", "scipy==1.15.2", "scikit-learn==1.8.0"]

[project.urls]
Source = "https://github.com/AdamCage/gravitational-decision-maps/tree/v{VERSION}"
"""


def build():
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work)
        module = staging / "src" / "gdm_estimators"
        module.mkdir(parents=True)
        (staging / "pyproject.toml").write_text(CONFIG, encoding="utf-8")
        for file in ("__init__.py","assignment.py","repair.py"):
            code = (ROOT/"gdm_estimators"/file).read_bytes()
            # Vendor the unmodified registered estimator under a private import.
            if file=="repair.py":
                prefix=b"from paired_study.profiles import "
                if code.count(prefix)!=1:
                    raise RuntimeError("Review the estimator import before packaging")
                code=code.replace(prefix,b"from ._profiles import ")
            (module/file).write_bytes(code)
        source = (ROOT/"paired_study/profiles.py").read_bytes()
        (module/"_profiles.py").write_bytes(source)
        subprocess.run(["uv","build","--offline","--wheel","--no-create-gitignore",
                        "--out-dir",str(OUT),str(staging)],check=True)
        wheel = OUT/f"gdm_estimators-{VERSION}-py3-none-any.whl"
        with zipfile.ZipFile(wheel) as package:
            if package.read("gdm_estimators/_profiles.py")!=source or package.testzip():
                raise RuntimeError("Wheel consistency check failed")
        print(wheel)


if __name__=="__main__":
    build()
