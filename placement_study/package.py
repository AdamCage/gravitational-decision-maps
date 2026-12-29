"""Build and validate the local archive, including four numeric model snapshots."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"output"/"GDM-three-sensors.zip"
PATTERNS = ("pyproject.toml","uv.lock","gdm_estimators/*.py","paired_study/profiles.py",
            "paired_study/__init__.py","tools/build_estimators.py","tools/pamap2_pairs.py",
            "placement_study/*.py","placement_study/*.md","placement_study/note.tex",
            "placement_study/summary.csv","placement_study/results/*.npz",
            "placement_study/results/*.json","placement_study/models/*.npz",
            "placement_study/models/index.json","tests/test_placement_*.py",
            "output/wheels/gdm_estimators-0.57.0-py3-none-any.whl",
            "output/pdf/anonymous-sensors.pdf")


def inventory():
    files = {}
    for pattern in PATTERNS:
        paths = list(ROOT.glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for p in paths:
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    files["README.md"] = (
        "# Classification with three anonymous sensors\n\n"
        "[Research guide in Russian](placement_study/README.md) · "
        "[English note](output/pdf/anonymous-sensors.pdf) · "
        "[Installation](placement_study/INSTALL.md)\n\n"
        "Run the commands from this folder. Use CPython 3.13 and the locked dependencies. "
        "Models, prediction tables and mathematical certificates are included. "
        "Full acquisition and refits require the separate external data files. "
        "The archive includes modified code-level representations of the open "
        "[MHEALTH](placement_study/MHEALTH.md) and [DSADS](placement_study/DSADS.md) "
        "datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
        "See their source notes for attribution and details. "
        "This archive is limited to the three-sensor study. Earlier work cited via relative "
        "links is available in the full repository.\n"
    ).encode()
    return files


def build():
    files = inventory()
    manifest = {k:sha256(v).hexdigest() for k,v in files.items()}
    files["manifest.json"] = (json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode()
    OUT.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(OUT,"w") as a:
        for name,value in sorted(files.items()):
            item = ZipInfo(name,(2000,1,1,0,0,0))
            item.create_system = 3
            item.external_attr = 0o100644<<16
            a.writestr(item,value,compress_type=ZIP_DEFLATED)


def check():
    files = inventory()
    with TemporaryDirectory() as work:
        with ZipFile(OUT) as a:
            if set(a.namelist())!=set(files)|{"manifest.json"} or a.testzip():
                raise RuntimeError("Unexpected archive")
            manifest = json.loads(a.read("manifest.json"))
            for k,v in files.items():
                if a.read(k)!=v or manifest[k]!=sha256(v).hexdigest():
                    raise RuntimeError("Stale content "+k)
            a.extractall(work)
        def run(*args):
            subprocess.run(args,cwd=work,check=True)
        run("uv","sync","--offline","--frozen")
        for args in (("placement_study.risk","check"),("placement_study.independent",),
                     ("placement_study.stability",),("placement_study.models","verify"),
                     ("placement_study.report","--check"),("placement_study.demo",),
                     ("unittest","discover","-s","tests","-p","test_placement*.py","-q")):
            run("uv","run","--frozen","--offline","python","-E","-s","-B","-m",*args)
    print(OUT,sha256(OUT.read_bytes()).hexdigest())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    if not cli.parse_args().check:
        build()
    check()
