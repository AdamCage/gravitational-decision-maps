"""Build the cost-aware switching wheel without modifying the historical package and lock."""
from pathlib import Path
import subprocess
import tempfile
import zipfile

from tools.build_estimators import CONFIG, VERSION, ROOT, OUT

RELEASE = "0.44.0"


def build():
    config = CONFIG.replace(VERSION, RELEASE).replace(
        '"scikit-learn==1.8.0"', '"scikit-learn==1.8.0", "threadpoolctl==3.6.0"')
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work)
        module = staging/"src"/"gdm_estimators"
        module.mkdir(parents=True)
        (staging/"pyproject.toml").write_text(config, encoding="utf-8")
        for file in ("__init__.py","assignment.py","repair.py","adaptive.py","switching.py","structural.py","utility.py"):
            code = (ROOT/"gdm_estimators"/file).read_bytes()
            if file=="repair.py":
                prefix = b"from paired_study.profiles import "
                if code.count(prefix)!=1:
                    raise RuntimeError("Unexpected dependencies")
                code = code.replace(prefix,b"from ._profiles import ")
            (module/file).write_bytes(code)
        (module/"_profiles.py").write_bytes((ROOT/"paired_study/profiles.py").read_bytes())
        subprocess.run(["uv","build","--offline","--wheel","--no-create-gitignore",
                        "--out-dir",str(OUT),str(staging)],check=True)
        wheel = OUT/f"gdm_estimators-{RELEASE}-py3-none-any.whl"
        with zipfile.ZipFile(wheel) as package:
            for path in module.glob("*.py"):
                if package.read("gdm_estimators/"+path.name)!=path.read_bytes():
                    raise RuntimeError("Different estimator code")
            if package.testzip():
                raise RuntimeError("Damaged wheel")
        return wheel


if __name__=="__main__":
    print(build())
