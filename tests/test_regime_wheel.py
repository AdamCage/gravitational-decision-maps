"""Verify the bundled wheel and independently rebuild it away from the study."""
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from regime_study import wheel


class TestRegimeWheel(unittest.TestCase):
    def test_artifact(self):
        package = wheel.OUT/wheel.NAME
        self.assertEqual(sha256(package.read_bytes()).hexdigest(),
                         "a9a5261a2b03bca3eea8f88a1365fceaeb9b24c647f940467ec55aab24ffa582")
        wheel.verify(package)
        with ZipFile(package) as archive:
            self.assertIn("gdm_estimators/regime.py", archive.namelist())
            self.assertIn("gdm_estimators/gap.py", archive.namelist())
            self.assertIn(b"from ._profiles import", archive.read("gdm_estimators/repair.py"))
            self.assertFalse(any(k.endswith((".npz", ".csv", ".json")) for k in archive.namelist()))

    @unittest.skipUnless(shutil.which("uv"), "Installing the offline build requires uv")
    def test_isolated_rebuild(self):
        with TemporaryDirectory() as work:
            rebuilt = wheel.build(Path(work))
            summary = wheel.smoke(rebuilt)
            self.assertEqual(summary, dict(version="0.56.0", shape=[64, 14], isolated=True,
                                           gap="IntervalGapClassifier",
                                           actions=["raw", "inverse", "context", "remixed", "linear"]))


if __name__ == "__main__":
    unittest.main()
