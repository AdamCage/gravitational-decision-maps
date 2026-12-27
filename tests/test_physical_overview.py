import unittest
from xml.etree import ElementTree as ET

from physical_study import plot, verify


class ReleasedEvidenceTest(unittest.TestCase):
    def test_hashes_and_plot(self):
        self.assertEqual(verify.verify_digests(),90)
        document = plot.make()
        self.assertEqual(document,(plot.BASE/"effects.svg").read_text(encoding="utf-8"))
        self.assertEqual(len(ET.fromstring(document).findall(".//{*}circle")),9)

    def test_scientific_outcome_is_not_an_integrity_error(self):
        result = verify.verify()
        self.assertTrue(result["integrity"])
        self.assertEqual(result["unique_test_images"],16864)
        self.assertEqual(result["verified_reports"],18)
        self.assertEqual(len(result["registered_criteria"]),8)
        self.assertFalse(any(result["registered_criteria"].values()))
        self.assertFalse(result["primary_duration_passed"])
        self.assertFalse(result["primary_arof_passed"])
