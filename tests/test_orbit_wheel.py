"""Check both the distributed v0.58.0 wheel and an offline rebuild."""
from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools import orbit_wheel as wheel


PACKAGE = wheel.OUT / "gdm_estimators-0.58.0-py3-none-any.whl"
PREVIOUS = wheel.OUT / "gdm_estimators-0.57.0-py3-none-any.whl"
INFO = "gdm_estimators-0.58.0.dist-info/"
SHA256 = "ec71f94fe95fc382a83328746a794cccef504c72239ef22b8169e036db7a2c93"


class TestOrbitWheel(unittest.TestCase):
    def test_artifact_and_pinned_metadata(self):
        self.assertEqual(wheel.NAME, PACKAGE.name)
        self.assertEqual(sha256(PACKAGE.read_bytes()).hexdigest(), SHA256)
        wheel.verify(PACKAGE)
        with ZipFile(PACKAGE) as archive:
            meta = BytesParser().parsebytes(archive.read(INFO + "METADATA"))
            self.assertEqual(meta["Version"], "0.58.0")
            self.assertEqual(meta.get_all("Project-URL"), [
                "Source, https://github.com/AdamCage/gravitational-decision-maps/tree/v0.58.0"])
            self.assertEqual(meta["Requires-Python"].replace(" ", ""), ">=3.13,<3.14")
            self.assertCountEqual(meta.get_all("Requires-Dist"), [
                "numpy==2.3.2", "scipy==1.15.2", "scikit-learn==1.8.0", "threadpoolctl==3.6.0"])

    def test_every_previous_module_and_only_five_new_sources(self):
        with ZipFile(PREVIOUS) as old, ZipFile(PACKAGE) as new:
            sources = {p: old.read(p) for p in old.namelist() if p.endswith(".py")}
            self.assertEqual(len(sources), 13)
            for module in ("__init__", "estimator", "medoid", "vote", "ceiling"):
                source = wheel.ROOT / "shared_history" / f"{module}.py"
                sources[f"gdm_estimators/orbit/{module}.py"] = source.read_bytes().replace(b"\r\n", b"\n")
            self.assertCountEqual([p for p in new.namelist() if not p.endswith("/")],
                                  [*sources, INFO + "METADATA", INFO + "WHEEL", INFO + "RECORD"])
            for p, expected in sources.items():
                self.assertEqual(new.read(p), expected, p)

    def test_reject_tampering(self):
        cases = [
            (INFO + "METADATA", b"/tree/v0.58.0", b"/tree/main", "metadata"),
            (INFO + "WHEEL", b"py3-none-any", b"py2-none-any", "WHEEL"),
            (INFO + "RECORD", b"sha256=", b"sha256=X", "RECORD"),
            ("gdm_estimators/orbit/medoid.py", b"Classifier", b"Change", "source"),
        ]
        with TemporaryDirectory() as work, ZipFile(PACKAGE) as original:
            changed = Path(work) / PACKAGE.name
            for name, old, new, reason in cases:
                with self.subTest(path=name):
                    with ZipFile(changed, "w") as archive:
                        for path in original.namelist():
                            data = original.read(path)
                            archive.writestr(path, data.replace(old, new, 1) if path == name else data)
                    with self.assertRaisesRegex(RuntimeError, reason):
                        wheel.verify(changed)

    @unittest.skipUnless(shutil.which("uv"), "Offline wheel build and install require uv")
    def test_isolated_rebuild_and_install(self):
        with TemporaryDirectory() as work:
            rebuilt = wheel.build(work)
            self.assertEqual(rebuilt, Path(work).resolve() / PACKAGE.name)
            summary = wheel.smoke(rebuilt)
            self.assertEqual(summary, dict(version="0.58.0", isolated=True, profiles=2, orders=6,
                                           models=["OrbitVoteClassifier", "OrbitMedoidClassifier"]))


if __name__ == "__main__":
    unittest.main()
