import hashlib
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np

from adaptive_study import plot, table, verify


class ReleasedEvidenceTests(unittest.TestCase):
    def test_digest_normalization_is_text_only(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work).resolve()
            expected = hashlib.sha256(b"a\nb").hexdigest()
            for name in ("code.py", "results.csv", "data.npz"):
                (folder/name).write_bytes(b"a\r\nb")
            verify._check_file(folder, "code.py", expected)
            verify._check_file(folder, "results.csv", expected)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify._check_file(folder, "data.npz", expected)
            with self.assertRaisesRegex(ValueError, "Missing"):
                verify._check_file(folder, "../code.py", expected)

    def test_no_reuse_across_measured_series(self):
        new = np.array([[1, 2], [4, 3]])
        older = [np.array([5, 6]), np.array([7])]
        verify._distinct(new, older)
        with self.assertRaisesRegex(ValueError, "Reused"):
            verify._distinct(new, older + [np.array([[2, 8]])])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            verify._distinct(np.array([1, 1]), older)

    def test_table_roles_and_plotted_intervals(self):
        rows = [table.summarise(row) for row in table.records().values()]
        self.assertEqual(len(rows), 41)
        self.assertEqual(sum(r["role"] == "primary" for r in rows), 3)
        self.assertEqual(sum(r["role"] == "direct" for r in rows), 2)
        self.assertEqual(sum(r["primary_pass"] != "" for r in rows), 5)
        svg = ElementTree.fromstring(plot.render())
        self.assertEqual(len(svg.findall(".//{*}circle")), 9)
        self.assertTrue(plot.verify())
        self.assertEqual(table.verify(), 41)
