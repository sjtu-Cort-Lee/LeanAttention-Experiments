"""Small CPU tests. Inputs are synthetic and remain outside the experiment folders."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from decode_stats import match
from kernels import measurements, scan
from tables import read, write


class TestStats(unittest.TestCase):
    def test_partition_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            cfg=dict(methods=["lean","align","balanced"],first_seed=1,seeds=1,rounds=3,
                     lengths=[1024,1025,1152],actual_blocks=72)
            rows=[]
            for n in cfg["lengths"]:
                for m in cfg["methods"]:
                    for i in range(3):
                        t=[1,10,8][i] if m=="balanced" else [2,6,16][i]
                        rows.append(dict(corpus="random",layer=-1,length=n,seed=1,method=m,round=i,
                                         us=t,passed=1,max_abs=0,rel_l2=0,cosine=1,
                                         nblocks=72,partial_count=72,cross_count=0,max_tiles=2,
                                         max_fanin=16 if n==1024 and m!="balanced" else 9,
                                         plan_hash="same" if n==1152 else m))
            f=out/"sample.csv"
            write(f,rows)
            scan(out,cfg,[f],out)
            groups={r["group"]:r for r in read(out/"strata.csv")
                    if r["reference"]=="align" and r["method"]=="balanced"}
            for k in ("identical","opportunity","reordered"):
                self.assertEqual(groups[k]["n"],"1")
            self.assertAlmostEqual(float(groups["all"]["gmean"]),2)
            for bad in (rows[1:],rows+rows[:1],[dict(rows[0],passed=0)]+rows[1:]):
                write(f,bad)
                with self.assertRaises(ValueError):
                    list(measurements(f,cfg["methods"],3))

    def test_replay_and_free(self):
        ref=dict(method="reference",prompt_hash="a",input_hash="b",total_ms=8)
        test=dict(method="new",prompt_hash="a",input_hash="b",total_ms=4,mode="replay")
        a=(np.array([4,4]),np.array([[4,5],[5,6]]))
        b=(np.array([2,2]),np.array([[4,5],[5,9]]))
        result=match(ref,test,a,b)
        self.assertEqual(result["speedup"],2)
        self.assertEqual(result["first_difference"],2)
        test["input_hash"]="different"
        with self.assertRaises(ValueError):
            match(ref,test,a,b)
        test["mode"]="free"
        self.assertEqual(match(ref,test,a,b)["step_ratio_p50"],"")


if __name__=="__main__":
    unittest.main()
