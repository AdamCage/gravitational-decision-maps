"""Build a local research archive and test it in a clean, offline environment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"output"/"GDM-window-study.zip"
MODULES = ("__init__", "assignment", "repair", "adaptive", "switching", "structural",
           "utility", "regime", "gap")
PATTERNS = ("pyproject.toml","uv.lock",*(f"gdm_estimators/{m}.py" for m in MODULES),"paired_study/profiles.py",
            "paired_study/__init__.py","drift_study/__init__.py","drift_study/controls.py",
            "regime_study/*.py","regime_study/*.md","regime_study/summary.csv",
            "regime_study/note.tex","regime_study/results/*.npz","regime_study/results/*.json",
            "tests/test_regime_*.py","tools/build_estimators.py",
            "output/wheels/gdm_estimators-0.56.0-py3-none-any.whl","output/pdf/interval-gap.pdf")


def inventory():
    files = {}
    for pattern in PATTERNS:
        paths = list(ROOT.glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for p in paths:
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    files["README.md"] = (
        "# Window correction study\n\n"
        "Start with [the research guide](regime_study/README.md) or "
        "[the English note](output/pdf/interval-gap.pdf). Run the study commands from this folder. "
        "Python 3.13, uv and the frozen dependencies are required. The core results and tests "
        "use no external data at verification time. The historical H2D and development drivers "
        "require the original full project and its recorded data. The separate SIMODS submission "
        "is outside this archive.\n"
    ).encode()
    return files


def make():
    data = inventory()
    manifest = {k:sha256(v).hexdigest() for k,v in data.items()}
    data["manifest.json"] = (json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode()
    OUT.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(OUT,"w") as archive:
        for name,content in sorted(data.items()):
            item = ZipInfo(name,(2000,1,1,0,0,0))
            item.create_system = 3
            item.external_attr = 0o100644<<16
            archive.writestr(item,content,compress_type=ZIP_DEFLATED)


def verify():
    files = inventory()
    with TemporaryDirectory() as work:
        with ZipFile(OUT) as archive:
            if set(archive.namelist())!=set(files)|{"manifest.json"} or archive.testzip():
                raise RuntimeError("Unexpected archive")
            manifest = json.loads(archive.read("manifest.json"))
            for k,v in files.items():
                if archive.read(k)!=v or manifest[k]!=sha256(v).hexdigest():
                    raise RuntimeError("Stale file "+k)
            archive.extractall(work)
        def run(*args):
            subprocess.run(args,cwd=work,check=True)
        run("uv","sync","--offline","--frozen")
        for args in (("regime_study.audit","verify"),("regime_study.report","--check"),
                     ("unittest","discover","-s","tests","-p","test_regime*.py","-q")):
            run("uv","run","--frozen","--offline","python","-E","-s","-B","-m",*args)
    print(OUT,sha256(OUT.read_bytes()).hexdigest())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    if not cli.parse_args().check:
        make()
    verify()
