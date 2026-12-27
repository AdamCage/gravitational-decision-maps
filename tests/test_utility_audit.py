from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utility_study import audit, outcomes, routing


class AuditBoundary(unittest.TestCase):
    def test_bad_lock_stops_before_labels(self):
        with patch.object(audit,"verify",side_effect=ValueError("not bound")), \
                patch.object(outcomes,"_targets",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"not bound"):
                outcomes.evaluate(write=True)

    def test_reference_pressed_into_live_answer(self):
        paid = np.zeros((16,4,7))
        paid[:,:,1]=np.log(1.01)
        a = dict(free=np.zeros((16,10)),values=np.zeros((16,5)),gains=np.zeros((16,5,3)),
                 mean_gain=np.zeros((16,3)),average=np.zeros(5),pred=np.zeros((16,3,64),dtype="u1"),
                 paid=paid,mae=np.zeros((16,2,3)),rms=np.ones((16,4)),hits=np.zeros((16,2,3),int),
                 coupled=np.array([False]),ids=np.arange(1024).reshape(16,-1),states=np.zeros(16,int),
                 live=np.zeros((16,64),dtype="u1"))
        a.update(routing.routes(a))
        audit.check_routes(a,64,3)
        a["cost/active3"][0]=1
        with self.assertRaisesRegex(ValueError,"cost"):
            audit.check_routes(a,64,3)
        a["cost/active3"][0]=0
        a["live"][0,0]=1
        with self.assertRaisesRegex(ValueError,"deployed"):
            audit.check_routes(a,64,3)

    def test_incomplete_files(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/"a.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"roster"):
                audit.files(folder,["a"])
