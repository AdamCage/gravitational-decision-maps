"""Portable experiment with a locked environment and byte-level integrity checks."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/GDM-shared-history.zip"
PATTERNS = ("pyproject.toml", "uv.lock", "gdm_estimators/__init__.py",
            "gdm_estimators/assignment.py", "gdm_estimators/repair.py",
            "gdm_estimators/packet.py", "gdm_estimators/roster.py",
            "paired_study/profiles.py", "paired_study/__init__.py",
            "placement_study/*.md", "placement_study/*.py",
            "placement_study/results/*.npz", "placement_study/results/*.json",
            "shared_history/*.py", "shared_history/*.md", "shared_history/*.tex",
            "shared_history/results/*.npz", "shared_history/results/*.json",
            "tests/test_shared_*.py", "output/pdf/orbit-vote.pdf")


def files():
    data = {}
    for pattern in PATTERNS:
        paths = list(ROOT.glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for p in paths:
            data[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    data["README.md"] = (
        "# Three votes from one table\n\n"
        "[Research guide in Russian](shared_history/README.md) · "
        "[English note](output/pdf/orbit-vote.pdf) · "
        "[Results](shared_history/RESULTS.md)\n\n"
        "Run the instructions in the research guide from this folder. "
        "The placement_study files document the provenance of the existing packet arrays. "
        "Its earlier release, figures and model files are separate. "
        "The archive includes modified code-level representations under CC BY 4.0 of "
        "[DSADS](placement_study/DSADS.md), [MHEALTH](placement_study/MHEALTH.md) and "
        "[REALDISP](shared_history/REALDISP.md). See the individual data notes for attribution.\n"
    ).encode()
    manifest = {k:sha256(v).hexdigest() for k,v in data.items()}
    data["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2)+"\n").encode()
    return data


def package(create, replay):
    data = files()
    if create:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        with ZipFile(OUT, "w") as a:
            for k,v in sorted(data.items()):
                item = ZipInfo(k,(2000,1,1,0,0,0))
                item.create_system = 3
                item.external_attr = 0o100644 << 16
                a.writestr(item,v,compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as work:
        with ZipFile(OUT) as a:
            if sorted(a.namelist()) != sorted(data) or a.testzip():
                raise RuntimeError("Archive contents differ")
            for k,v in data.items():
                if a.read(k) != v:
                    raise RuntimeError("Modified entry "+k)
            if replay:
                a.extractall(work)
        if replay:
            subprocess.run(["uv","sync","--offline","--frozen"],cwd=work,check=True)
            for args in (("unittest","discover","-s","tests","-p","test_shared*.py","-q"),
                         ("shared_history.certificate",), ("shared_history.check_medoid",),
                         ("shared_history.audit",), ("shared_history.study","replay")):
                subprocess.run(["uv","run","--frozen","--offline","python","-E","-s","-B","-m",
                                *args],cwd=work,check=True)
    print(OUT, len(data), sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    package(not args.check,args.replay)
