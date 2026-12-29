"""Build or check the two isolated SIMODS bundles. All writes stay in --output."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent
RAW = "crossing_results/verified_full_run.json"
REPLICATION = "simods-replication.zip"
LATEX = "simods-latex.zip"
MANIFEST = "SHA256SUMS.json"
INDEX = "SMindex.html"
AUTHOR = "Kishchak Bogdan"
TITLE = "Finite Facet Tests and Verified Decision Changes in Gaussian Prototype Flows"
EXTRA = (
    "crossing/__init__.py",
    "tools/flat_boundary_interval.py",  # import used by the recorded driver
    "tools/verified_full_table.py",
    "tools/switching_mass_validation.py",
    "tests/test_affine_certificate.py",
    "tests/test_affine_safe.py",
    "tests/test_verified_full_table.py",
    "paper/check_facet_witnesses.py",
    "paper/facet_witnesses.json",
    "paper/verified_full_table.tex",
    RAW,
    "crossing_results/verified_full_summary.json",
    "crossing_results/switching_mass_validation.json",
    "crossing_results/affine_score_comparison.json",
)
# The archived benchmark itself hashes this exact dependency closure.
PINNED = (
    "crossing/affine_safe.py", "crossing/affine_certificate.py",
    "crossing/affine_score_interval.py", "crossing/flow.py",
    "tools/affine_score_comparison.py", "tools/flat_boundary_transfer.py",
    "tools/verified_full_run.py", "pyproject.toml", "uv.lock",
)


def digest(content):
    return sha256(content).hexdigest()


def tex_files(folder=PAPER):
    """Trace the static, flat input graph used by this article, with no globbing."""
    files, active = {}, set()

    def add(name):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.tex)?", name):
            raise ValueError(f"Unexpected TeX input {name!r}")
        name = name if name.endswith(".tex") else name+".tex"
        if name in active:
            raise ValueError(f"Cyclic TeX input {name}")
        if name in files:
            return
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular TeX input {name}")
        files[name] = path.read_bytes()
        source = re.sub(r"(?<!\\)%[^\n]*", "", files[name].decode("utf-8"))
        if re.search(r"\\(?:includegraphics|bibliography|addbibresource|lstinputlisting)\b", source):
            raise ValueError("Check external resources before extending this archive")
        active.add(name)
        for match in re.finditer(r"\\(?:input|include)\b\s*(?:\{([^}]+)\}|(\S+))", source):
            add(match[1] or match[2])
        active.remove(name)

    add("article.tex")
    return files


def latex_payload():
    files = tex_files()
    main = files["article.tex"].decode("utf-8")
    if AUTHOR not in main or TITLE not in main:
        raise ValueError("Check article title and author against the supplementary index")
    for name in ("verified_full_table.tex", "article_references.tex", "article_rhombus.tex"):
        if name not in files:
            raise ValueError(f"Article no longer uses {name}")
    files["build_article.py"] = (PAPER / "build_article.py").read_bytes()
    files["README.md"] = (HERE / "LATEX.md").read_bytes()
    return files


def replication_payload():
    files = {name: (ROOT / name).read_bytes() for name in PINNED + EXTRA}
    if {key: digest(files[key]) for key in PINNED} != json.loads(files[RAW])["code_sha256"]:
        raise ValueError("Archived code or lock digest changed. Check line endings and version.")
    files["README.md"] = (HERE / "REPLICATION.md").read_bytes()
    files["replay.py"] = (HERE / "replay.py").read_bytes()
    roster = sorted([*files, "inputs.npz", "INDEX.txt", MANIFEST])
    files["INDEX.txt"] = ("See README.md for descriptions, data credit and commands.\n\n"
                          + "\n".join(roster)+"\n").encode()
    return files


def supplementary_index():
    # Field order and links follow https://epubs.siam.org/pb-assets/files/SMindex.html
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Index of Supplementary Materials</title></head>
<body>
<p><b>Index of Supplementary Materials</b></p>
<p>Title of paper: <i>{TITLE}</i></p>
<p>Authors: <i>{AUTHOR}</i></p>
<p>File: <a href="{REPLICATION}">{REPLICATION}</a></p>
<p>Type: ZIP archive of Python code, encoded data and numerical records</p>
<p>Contents: Scripts and fixed inputs reproduce the exact facet witnesses, switch-mass
quadrature and verified decisions. Row-level outcomes and timing records allow readers
to check the reported coverage, time aggregation and sensitivity to the workload.
INDEX.txt lists the files and README.md gives instructions and data credits.</p>
</body></html>
""".encode()


def encoded_inputs(cache):
    """Use the original, hash-checking data loader. Export only the fitted problem."""
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from threadpoolctl import threadpool_limits
    from tools.verified_full_run import cases

    raw = json.loads((ROOT / RAW).read_bytes())
    arrays = {}
    with threadpool_limits(limits=1):
        for (meta, model, queries), fold in zip(cases(cache), raw["folds"], strict=True):
            if meta != {k: v for k, v in fold.items() if k != "horizons"}:
                raise ValueError(f"Refit differs from archived inputs for {meta['source']} {meta['fold']}")
            key = f"{meta['source']}_{meta['fold']}"
            arrays[key+"_centers"] = np.ascontiguousarray(model.centers, dtype="<f8")
            arrays[key+"_queries"] = np.ascontiguousarray(queries, dtype="<f8")
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def write_zip(path, files):
    content = {**files, MANIFEST: (json.dumps({k: digest(v) for k, v in files.items()},
                                            indent=2, sort_keys=True)+"\n").encode()}
    with ZipFile(path, "w") as archive:
        for name, data in sorted(content.items()):
            item = ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(path, digest(path.read_bytes()), flush=True)


def extract_checked(path, target, expected, *, inputs=False):
    """Check exact names and local sources before writing any file."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        allowed = set(expected) | ({"inputs.npz"} if inputs else set())
        if len(set(names)) != len(names) or set(names) != allowed | {MANIFEST}:
            raise ValueError(f"Unexpected, duplicate or missing member in {path.name}")
        files = {name: archive.read(name) for name in allowed}
        if json.loads(archive.read(MANIFEST)) != {k: digest(v) for k, v in files.items()}:
            raise ValueError(f"Bad manifest in {path.name}")
        for key, data in expected.items():
            if files[key] != data:
                raise ValueError(f"Packaged file differs from working tree: {key}")
        for name in sorted(allowed | {MANIFEST}):
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(name))


def check(args):
    if (args.output/INDEX).read_bytes() != supplementary_index():
        raise ValueError("Supplementary index is out of date")
    with tempfile.TemporaryDirectory(prefix="simods-pack-") as work:
        rep, src = Path(work)/"replication", Path(work)/"latex"
        extract_checked(args.output / REPLICATION, rep, replication_payload(), inputs=True)
        extract_checked(args.output / LATEX, src, latex_payload())
        python = [sys.executable, "-E", "-s", "-B"]
        command = python + ["replay.py"]
        if args.replay:
            command.append("--full")
        subprocess.run(command, cwd=rep, check=True)
        subprocess.run(python+["-m", "unittest", "discover", "-s", "tests", "-q"],
                       cwd=rep, check=True)
        command = python + ["build_article.py", "--output", str(args.output/"article.pdf"),
                            "--log", str(args.output/"article.log")]
        if args.class_file:
            command.extend(("--class-file", str(args.class_file.resolve())))
        subprocess.run(command, cwd=src, check=True)
        print("Checked extracted packages. Run preflight.py separately on the final PDFs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "check"])
    parser.add_argument("--output", type=Path, default=ROOT/".research"/"simods-pack")
    parser.add_argument("--cache", type=Path, default=ROOT/".research"/"flat-boundary-data")
    parser.add_argument("--replay", action="store_true", help="Also rerun all solvers and quadrature")
    parser.add_argument("--class-file", type=Path, help="Local copy of the exact official SIAM class")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.action == "build":
        if args.replay or args.class_file:
            parser.error("--replay and --class-file are options for check")
        args.output.mkdir(parents=True, exist_ok=True)
        latex = latex_payload()
        rep = replication_payload()
        rep["inputs.npz"] = encoded_inputs(args.cache)
        write_zip(args.output/REPLICATION, rep)
        write_zip(args.output/LATEX, latex)
        (args.output/INDEX).write_bytes(supplementary_index())
    else:
        check(args)


if __name__ == "__main__":
    main()
