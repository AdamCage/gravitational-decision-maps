"""Build the focused article with the unmodified SIAM online review class.

Run from any directory with Python and Tectonic installed. The external
class is fetched from SIAM, checksum-verified and used in a temporary
directory. Supply --class-file to build from a local copy. No SIAM files
are redistributed. For a build without the class see SIMODS.md.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
from shutil import copyfile
from subprocess import run
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLASS = "siamonline250211.cls"
SOURCE = f"https://epubs.siam.org/pb-assets/macros/online/{CLASS}"
DIGEST = "1592e0ba520271156c7260b5f1424ad76d3cf591f2bf743d86eddcb4391a7e0c"


def get_class(local):
    if local is not None:
        data = local.read_bytes()
    else:
        agent = "GDM-article-builder/1.0 (+https://github.com/AdamCage/gravitational-decision-maps)"
        with urlopen(Request(SOURCE, headers={"User-Agent": agent}), timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected {CLASS} digest. Check the SIAM release before rebuilding.")
    return data


def build(args):
    with TemporaryDirectory(prefix="gdm-simods-") as dirname:
        folder = Path(dirname)
        (folder / CLASS).write_bytes(get_class(args.class_file))
        # Isolate all inputs, including the class, from local TeX overrides.
        sources = [*HERE.glob("article*.tex"), HERE / "flat_boundary.tex",
                   HERE / "rhombus_counterexample.tex", HERE / "heterogeneous_gaussians.tex",
                   HERE / "switching_mass.tex", HERE / "verified_full_table.tex"]
        for source in sources:
            copyfile(source, folder / source.name)
        run(["tectonic", "--keep-logs", "article.tex"], cwd=folder, check=True)
        log = (folder / "article.log").read_text(encoding="utf-8", errors="replace")
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            args.log.write_text(log, encoding="utf-8")
        for token in ("Overfull \\hbox", "undefined references", "undefined citations",
                      "multiply defined", "Missing character:", "There were undefined"):
            if token in log:
                raise RuntimeError(f"Review the TeX log before release: {token}")
        if "Document Class: siamonline250211" not in log:
            raise RuntimeError("The official online class was not used.")
        pages = re.search(r"Output written on .*?\((\d+) pages?,", log)
        if not pages or int(pages[1]) >= 30:
            raise RuntimeError("Check the total page count before release.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(folder / "article.pdf", args.output)
        print(f"{pages[1]} pages, {CLASS}, {args.output}")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--class-file", type=Path, help="Local copy of the exact official class")
    cli.add_argument("--output", type=Path, default=ROOT / "output" / "pdf" / "article.pdf")
    cli.add_argument("--log", type=Path, help="Optional copy of the final TeX log")
    build(cli.parse_args())
