import unittest
from xml.etree import ElementTree

from drift_study import lock, plot, retest_table, table, verify


class ReleasedStreams(unittest.TestCase):
    def test_decision_counts_and_figure(self):
        results = retest_table.records()
        self.assertEqual(plot.counts(results,"main","tp","v2"),(120,120))
        self.assertEqual(plot.counts(results,"rate","fp","switch"),(240,240))
        self.assertEqual(plot.counts(results,"rate","fp","v2"),(0,240))
        self.assertEqual(plot.counts(results,"partial","tp","v2"),(94,120))
        self.assertEqual(plot.counts(results,"meter","tp","v2"),(80,80))
        self.assertTrue(plot.verify())
        self.assertEqual(len(ElementTree.fromstring(plot.render()).findall(".//{*}circle")),6)

    def test_data_tables(self):
        self.assertEqual(table.verify(),20)
        self.assertEqual(retest_table.verify(),20)
        for tag in table.PRIMARY:
            panel = retest_table.records()[tag]
            self.assertTrue(panel["passed"]["detection"])
            self.assertEqual(panel["passed"]["fixed"],tag=="external_main")
            self.assertFalse(panel["passed"]["selectors"])

    def test_session_binding_and_corruption(self):
        evidence = lock.read(verify.BASE/"release.json")
        verify._sessions(None,evidence)
        evidence["archives"]["retest"] = "0"*64
        with self.assertRaises(ValueError):
            verify._sessions(None,evidence)

    def test_two_distributions(self):
        verify._check_package("0.33.0",("adaptive","switching"))
        verify._check_package("0.38.0",("adaptive","switching","structural"))
