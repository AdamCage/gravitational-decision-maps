import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree
from tempfile import TemporaryDirectory

from drift_study import lock
from utility_study import decomposition, extension_outcomes, headroom, plot, table, verify


class ReleasedStudy(unittest.TestCase):
    def test_hashes_and_wheel(self):
        manifest = lock.read(verify.BASE/"release.json")
        self.assertEqual(len(manifest["revisions"]),13)
        self.assertEqual(verify._files(manifest),174)
        verify._wheel(verify.ROOT/verify.WHEELS[1])
        with self.assertRaises(ValueError):
            verify._wheel(verify.ROOT/verify.WHEELS[0])
        entry = manifest["files"]["utility_study/headroom.json"]
        entry["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            verify._files({"files":{"utility_study/headroom.json":entry}})

    def test_published_tables_and_plot(self):
        self.assertEqual(table.verify(),dict(summary=130,comparisons=624))
        self.assertTrue(plot.verify())
        root = ElementTree.fromstring(plot.render())
        self.assertIn("Kuzushiji-49", "".join(root.itertext()))
        with TemporaryDirectory() as work:
            temp = Path(work)/"test.svg"
            temp.write_text("<svg/>")
            with patch.object(plot,"FILE",temp):
                self.assertFalse(plot.verify())

    def test_diagnostics(self):
        post = decomposition.verify()
        self.assertEqual((post["context_gain"],post["active_gain"]),(233,235))
        results = headroom.verify()
        self.assertEqual(len(results),7)
        self.assertTrue(all(0 <= row[3] < .25 for row in results.values()))
        self.assertAlmostEqual(results["followup"][1],.12675)

    def test_followup_bound_and_contrasts(self):
        dec = extension_outcomes.e.ROOT
        self.assertEqual(lock.checksum(dec/"lock.json"), extension_outcomes.BOUND)
        report = lock.read(extension_outcomes.OUTPUT/"report.json")
        self.assertEqual(report["frames"],30720)
        self.assertEqual(report["decisions"],extension_outcomes.BOUND)
        self.assertEqual(report["gates"],dict(positive_at_sixteenth=False,quarter_at_sixteenth=False,
                                              fixed_at_one=True,controls_at_one=False))
        cheap = report["prices"][1]["contrasts"]["b0"]
        self.assertEqual((cheap["wins"],cheap["losses"]),(28,36))
        self.assertEqual(cheap["utility_pp"],100*(-8-80/16)/30720)
        unit = report["prices"][3]["contrasts"]
        for name,value in (("full",380),("ridge",2),("direct",15),("stump",16)):
            self.assertEqual(unit[name]["wins"]-unit[name]["losses"],value)
        with patch.object(extension_outcomes,"BOUND","bad"):
            with self.assertRaisesRegex(ValueError,"v0.53.0 decisions"):
                extension_outcomes.evaluate()
