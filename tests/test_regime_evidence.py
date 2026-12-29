"""Evidence checks use the frozen arrays only, never an external download."""
from fractions import Fraction as F
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from regime_study import audit, channels, experiment, learned, multiclass, witness


class MathematicalChecks(unittest.TestCase):
    def test_exact_witness(self):
        actual = witness.exact()
        self.assertEqual(actual["minimax_regret"],"37/350")
        self.assertEqual(actual["average_gap"],"1/12")
        self.assertEqual(actual["pooled_bayes"],"53/384")
        self.assertEqual(actual["informed_bayes"],"7/128")
        self.assertGreater(actual["improvement_lower_sharp"],.08084)
        report = json.loads((experiment.OUTPUT/"witness.json").read_text())
        self.assertEqual(actual,report["exact"])
        self.assertEqual(report["check"],witness.simulate())

    def test_margins_and_kuiper(self):
        rows = [witness.table(law) for law in witness.LAWS]
        total = F()
        trace = []
        margins = []
        for v in sorted({abs(k) for m in rows for k,_ in m}):
            prob = []
            for s,m in enumerate(rows):
                yes = sum((p for (k,y),p in m.items() if abs(k)==v and k*y>0),F())
                no = sum((p for (k,y),p in m.items() if abs(k)==v and k*y<0),F())
                prob.append(yes+no)
                if yes+no:
                    self.assertEqual(no>yes,s==0 and v<F(3,4))
                    margins.append(abs(yes-no)/(yes+no))
            total += prob[0]-prob[1]
            trace.append(total*384)
        self.assertEqual(trace,[-125,131,-22,3,0])
        self.assertEqual(min(margins),F(37,63))
        self.assertEqual((max(trace)-min(trace))/384,F(2,3))
        self.assertGreater(learned.bound()["improvement_lower"],.0806)
        self.assertGreater(learned.bound(2048,64,.038)["improvement_lower"],.0504)
        with self.assertRaises(ValueError):
            learned.bound(eps=.1)

    def test_energy_support_and_monte_carlo(self):
        for s in (0,1):
            x,t = witness.observations(s,2048,np.random.default_rng(s),True)
            self.assertTrue(((x*x).sum(1)>=32).all())
            self.assertTrue(((x*x).sum(1)<=34).all())
        data = json.loads((experiment.OUTPUT/"learned.json").read_text())
        self.assertEqual(learned.run(),data["experiment"])
        self.assertEqual(learned.run(913183,128),data["small_calibration"])
        self.assertEqual(data["bounds"],[learned.bound(),learned.bound(2048,64,.038)])

    def test_multiclass_exact(self):
        ideal = multiclass.risks(np.eye(2,dtype=int))
        self.assertEqual(ideal["best_single_risk"],"53/384")
        self.assertEqual(ideal["reference_risk"],"7/128")
        uninformative = multiclass.risks(np.ones((4,4),dtype=int))
        self.assertEqual(uninformative["best_single_risk"],"3/4")
        self.assertLess(uninformative["improvement_lower"],0.)
        adversarial = multiclass.risks(np.eye(4,dtype=int)[:,::-1])
        self.assertEqual(adversarial["reference_risk"],"1")
        self.assertLess(adversarial["improvement_lower"],0.)
        report = json.loads((experiment.OUTPUT/"multiclass.json").read_text())
        self.assertEqual(multiclass.evaluate(),report)
        for cell in report["cells"].values():
            self.assertGreater(cell["improvement_lower"],.0598)

    def test_noise_covariance(self):
        rng = np.random.default_rng(1081)
        n,d = 60000,8
        a,k = channels._spikes(rng,n,d)
        self.assertTrue(np.all(np.count_nonzero(a,axis=1)==k))
        b = channels.response(rng,d)
        for j in (1,2,3):
            block = a[k==j]@b
            expected = (73/3*j/d)*(b.T@b)
            np.testing.assert_allclose(block.T@block/len(block),expected,atol=.48)


class FrozenStudyChecks(unittest.TestCase):
    def test_offline_exact_report(self):
        with patch.object(audit.src,"labels",side_effect=AssertionError("online")):
            res = audit.analyze(experiment.OUTPUT)
        self.assertEqual(res,json.loads((experiment.OUTPUT/"metrics.json").read_text()))
        self.assertFalse(res["all_checks"])
        for c in res["cells"].values():
            self.assertTrue(c["checks"]["clean"])
            self.assertFalse(c["checks"]["window"])
            for p in c["metrics"].values():
                for v in p.values():
                    gap = abs(v["teacher_delta"]-v["contrast"]["mean"])
                    self.assertLessEqual(gap,200*v["wrong_teacher_and_different"]+1e-10)

    def test_tampering_blocks_unblinding(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for s,h in experiment.CELLS:
                src = experiment.OUTPUT/f"{s}_{h}.npz"
                shutil.copyfile(src,root/src.name)
            for k in ("lock.json","decisions.json"):
                shutil.copyfile(experiment.OUTPUT/k,root/k)
            self.assertEqual(experiment.seal(root),experiment.seal(experiment.OUTPUT))
            with (root/src.name).open("ab") as f:
                f.write(b"changed")
            with patch.object(audit.src,"labels",side_effect=AssertionError("early join")):
                with self.assertRaisesRegex(ValueError,"predictions changed"):
                    audit.labels(root,True)
            (root/"lock.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Specification"):
                experiment.seal(root)


if __name__=="__main__":
    unittest.main()
