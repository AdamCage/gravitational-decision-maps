"""Package and preflight tests. No network, external TeX installation, or PDF reader."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from paper.submission import package, preflight, replay


class SourcePackage(unittest.TestCase):
    def test_exact_inputs(self):
        latex = package.latex_payload()
        self.assertIn("verified_full_table.tex", latex)
        self.assertIn("article_references.tex", latex)
        self.assertIn("article_rhombus.tex", latex)
        self.assertNotIn("manuscript.tex", latex)
        self.assertNotIn("profile_recovery.tex", latex)
        self.assertFalse(any(k.endswith((".cls", ".pdf")) for k in latex))
        report = preflight.source_report(latex)
        self.assertLessEqual(report["abstract_words"], 250)
        self.assertLessEqual(report["short_title_characters"], 50)
        self.assertTrue(report["title"])

    def test_missing_cyclic_or_external_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            main = folder / "article.tex"
            main.write_text("% "+r"\input{old}"+'\n'+r"\input{current}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing"):
                package.tex_files(folder)
            other = folder / "current.tex"
            other.write_text(r"\input{article}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cyclic"):
                package.tex_files(folder)
            other.write_text(r"\input{../outside}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.tex_files(folder)
            other.write_text("test", encoding="utf-8")
            self.assertEqual(set(package.tex_files(folder)), {"article.tex", "current.tex"})

    def test_deterministic_zip_and_member_validation(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            target = Path(work)
            first, second = target/"one.zip", target/"two.zip"
            data = {"article.tex": b"snapshot", "folder/body.tex": b"content"}
            package.write_zip(first, data)
            package.write_zip(second, dict(reversed(list(data.items()))))
            self.assertEqual(first.read_bytes(), second.read_bytes())
            package.extract_checked(first, target/"extract", data)
            self.assertEqual((target/"extract/folder/body.tex").read_bytes(), b"content")
            with self.assertRaisesRegex(ValueError, "differs"):
                package.extract_checked(first, target, {**data, "article.tex": b"changed"})
            with ZipFile(second, "a") as archive:
                archive.writestr("../out-of-scope.txt", b"unwanted")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.extract_checked(second, target, data)

    def test_supplement_has_only_scoped_assets(self):
        files = package.replication_payload()
        keys = set(files)
        self.assertEqual(keys, set(package.PINNED + package.EXTRA) | {"README.md", "replay.py", "INDEX.txt"})
        self.assertEqual(set(files["INDEX.txt"].decode().splitlines()[2:]),
                         keys | {"inputs.npz", package.MANIFEST})
        index = package.supplementary_index().decode()
        self.assertIn(package.AUTHOR, index)
        self.assertIn(package.TITLE, index)
        self.assertEqual(index.count(package.REPLICATION), 2)
        self.assertFalse(any(name.endswith((".pdf", ".zip", ".whl", ".cls")) for name in files))
        self.assertEqual(package.latex_payload()["verified_full_table.tex"],
                         files["paper/verified_full_table.tex"])
        with patch.object(replay, "ROOT", package.ROOT):
            replay.historical_subset(json.loads(files[package.RAW]))

    def test_replay_detects_damaged_file(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            target = Path(work)
            data = {n: b"original" for n in ("replay.py", "inputs.npz", package.RAW,
                                            "paper/verified_full_table.tex")}
            package.write_zip(target/"test.zip", data)
            package.extract_checked(target/"test.zip", target, data)
            replay.verify_files(target)
            (target/"inputs.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "inputs.npz"):
                replay.verify_files(target)

    def test_quadrature_tolerance_and_hierarchy(self):
        replay.same_numeric({"x": [1.0]}, {"x": [1.+1e-12]})
        for altered in ([float("nan")], [1.001], [1., 2.]):
            with self.assertRaises(ValueError):
                replay.same_numeric({"x": altered}, {"x": [1.0]})

    def test_denominator_examples_in_article(self):
        import numpy as np
        from crossing.affine_certificate import VoronoiCertificate
        from crossing.affine_safe import VerifiedVoronoi
        q = np.array([[.1]])
        sites = np.array([[-1.], [1.]])
        for beta, time in ((.001, .15), (1., 1e-15)):
            with self.assertRaisesRegex(ArithmeticError, "denominator"):
                VoronoiCertificate(sites, beta).classify(q, time)
            method = VerifiedVoronoi(sites, beta, "facet")
            self.assertTrue(method.classify(q, time).stable[0])

    def test_recomputing_sensitivity_uses_recorded_times(self):
        raw = json.loads((package.ROOT/package.RAW).read_bytes())
        with contextlib.redirect_stdout(io.StringIO()):
            replay.workload_sensitivity(raw)
            for fold in raw["folds"]:
                for sample in fold["horizons"][0]["samples"]:
                    sample["methods"]["interval"]["total_ns"] *= 2
            with self.assertRaisesRegex(ValueError, "sensitivity"):
                replay.workload_sensitivity(raw)


class EditorialPreflight(unittest.TestCase):
    def test_ignore_commented_or_empty_authorship(self):
        tex = r"""
        \headers{Small title}{Research manuscript}
        \title{Title\thanks{Earlier technical report}}
        \author{\mbox{}}
        \begin{abstract}One sentence.\end{abstract}
        \begin{keywords}keywords\end{keywords}
        \begin{MSCcodes}34C45\end{MSCcodes}
        \section*{Disclosure on AI Use}OpenAI Codex
        \begin{thebibliography}{1}\end{thebibliography}
        """+"\n% "+preflight.RESPONSIBILITY
        report = preflight.source_report({"article.tex": tex.encode()})
        self.assertEqual(report["title"], "Title")
        self.assertIn("Missing human author names", report["blockers"])
        self.assertIn("Human responsibility confirmation is absent", report["blockers"])
        self.assertIn("Supply the running author header", report["blockers"])

    def test_length_options_and_total(self):
        self.assertFalse(preflight.lengths(21, 20, 750))
        self.assertFalse(preflight.lengths(25, 21, 699))
        self.assertTrue(preflight.lengths(25, 21, 700))
        self.assertTrue(preflight.lengths(30, 18, 660))
        self.assertTrue(preflight.lengths(21, None, None))

    def test_contact_note_does_not_establish_affiliation(self):
        note = r"\thanks{Correspondence: \href{mailto:person@example.org}{\texttt{person@example.org}}.}"
        tex = r"\author{"+package.AUTHOR+note+"}"
        blockers = preflight.source_report({"article.tex": tex.encode()})["blockers"]
        self.assertIn("Affiliation or independent status and complete address need human confirmation",
                      blockers)
        self.assertNotIn("Check corresponding author contact details", blockers)


if __name__ == "__main__":
    unittest.main()
