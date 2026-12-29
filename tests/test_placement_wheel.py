"""Verify the bundled local wheel and independently build one outside the project."""
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from placement_study import wheel


PACKAGE = wheel.OUT / wheel.NAME
SHA256 = "947b219c00803e786df7d9e1e1a3dda6dd3f6085741f7a5e3a4a2d211d3dd224"


class TestPlacementWheel(unittest.TestCase):
    def test_artifact_and_instructions(self):
        self.assertEqual(sha256(PACKAGE.read_bytes()).hexdigest(), SHA256)
        wheel.verify(PACKAGE)
        with ZipFile(PACKAGE) as archive:
            for name in ("packet", "roster", "portable", "regime", "gap"):
                self.assertIn(f"gdm_estimators/{name}.py", archive.namelist())
            self.assertIn(b"from ._profiles import", archive.read("gdm_estimators/repair.py"))
            self.assertFalse(any(name.endswith((".npz", ".csv", ".json", ".pkl"))
                                 for name in archive.namelist()))
            meta = archive.read("gdm_estimators-0.57.0.dist-info/METADATA").decode()
            self.assertIn("Project-URL: Source, " + wheel.REPO + "\n", meta)
            self.assertNotIn("/tree/v", meta)
        guide = (wheel.ROOT / "placement_study" / "INSTALL.md").read_text(encoding="utf-8")
        for token in (SHA256, wheel.NAME, wheel.EXAMPLE.strip()):
            self.assertIn(token, guide)

    def test_detect_changed_record(self):
        with TemporaryDirectory() as work:
            changed = Path(work) / wheel.NAME
            with ZipFile(PACKAGE) as source, ZipFile(changed, "w") as target:
                for path in source.namelist():
                    data = source.read(path)
                    if path.endswith("/RECORD"):
                        data = data.replace(b"sha256=", b"sha256=X", 1)
                    target.writestr(path, data)
            with self.assertRaisesRegex(RuntimeError, "RECORD"):
                wheel.verify(changed)

    @unittest.skipUnless(shutil.which("uv"), "Building and installing the offline wheel requires uv")
    def test_isolated_rebuild(self):
        with TemporaryDirectory() as work:
            rebuilt = wheel.build(Path(work))
            summary = wheel.smoke(rebuilt)
            self.assertEqual(summary, dict(version="0.57.0", isolated=True, packets=[150, 3],
                                           history=64, queries=86, states=64, orders=6,
                                           snapshot="PacketSnapshot"))


if __name__ == "__main__":
    unittest.main()
