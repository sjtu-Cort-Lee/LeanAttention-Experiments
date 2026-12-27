"""CPU tests for the Qwen paired-reduction experiment. No CUDA initialization."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation import orders
from kernel import localize
from variants import METHODS, PAIRS, checked_plans, make_variant


class VariantTests(unittest.TestCase):
    def test_fd9_rotation_and_equal_cuts(self):
        # Every logical row has nine segments. Balanced moves exactly one
        # shortest load from the end to the beginning, then recomputes cuts.
        identical = 0
        for t in range(16,1025):
            plans = checked_plans(t*64)
            fd, balanced = plans["fd9"], plans["balanced"]
            for plan in (fd, balanced):
                self.assertEqual(plan.blocks,72)
                self.assertTrue(np.array_equal(plan.head_offsets,np.arange(0,73,9)))
                self.assertTrue(np.array_equal(plan.cta_offsets,np.arange(73)))
            fd_load = (fd.tasks[:,2]-fd.tasks[:,1]).reshape(8,9)//64
            rotated = np.roll(fd_load,1,axis=1)
            self.assertTrue(np.all(rotated[:,0] == t//9))
            cuts = np.cumsum(rotated*64, axis=1) + np.arange(8)[:,None]*t*64
            self.assertTrue(np.array_equal(cuts.ravel(),balanced.tasks[:,2]), t)
            self.assertTrue(np.array_equal(np.r_[0,cuts.ravel()[:-1]],balanced.tasks[:,1]), t)
            same = np.array_equal(balanced.tasks,fd.tasks)
            self.assertEqual(same,t%9==0)
            identical += int(same)
        self.assertEqual(identical,112)

    def test_reuse_across_each_tile(self):
        for t in range(16,1025):
            low, high = 64*t-63, 64*t
            for m in METHODS:
                full = make_variant(m,high)
                first = make_variant(m,low)
                a,cta,h,lo,hi = localize(full)
                b,cta2,h2,lo2,hi2 = localize(first)
                self.assertEqual((lo,hi,lo2,hi2),(low,high,low,high))
                self.assertTrue(np.array_equal(a,b), (m,t))
                self.assertTrue(np.array_equal(cta,cta2))
                self.assertTrue(np.array_equal(h,h2))
                a[:,2] = np.minimum(a[:,2],low)
                a[:,1:3] += a[:,:1]*low
                self.assertTrue(np.array_equal(a,first.tasks), (m,t))

    def test_pair_order(self):
        self.assertEqual(len(set(METHODS)),11)
        for session in range(3):
            capture, schedule = orders(f"ablation:{session}:zh:1024:3",15)
            self.assertCountEqual(capture,METHODS)
            for seq in schedule:
                self.assertCountEqual(seq,METHODS)
                for a,b in PAIRS:
                    self.assertEqual(abs(seq.index(a)-seq.index(b)),1)
            for a,b in PAIRS:
                self.assertIn(sum(seq.index(a)<seq.index(b) for seq in schedule),(7,8))
        with self.assertRaises(ValueError):
            make_variant("fi_fused",1024)

    def test_cpu_attention(self):
        # Simulate schedule addresses, partial writes and merge in float64,
        # including a tail and an independently reordered FI work queue.
        rng=np.random.default_rng(7961)
        n=1135
        q=rng.standard_normal((8,256))
        k,v=rng.standard_normal((2,2,n,256))
        ref=[]
        for i in range(8):
            score=k[i//4]@q[i]/16
            w=np.exp(score-score.max())
            ref.append((w@v[i//4])/w.sum())
        for m,plan in checked_plans(n).items():
            tasks,cta,head,_,_=localize(plan)
            partials=[None]*len(tasks)
            for start,end in zip(cta,cta[1:]):
                for i,a,b,slot in tasks[start:end]:
                    b=min(b,n)
                    scores=k[i//4,a:b]@q[i]/16
                    weights=np.exp(scores-scores.max())
                    self.assertIsNone(partials[slot])
                    partials[slot]=(scores.max(),weights.sum(),weights@v[i//4,a:b])
            out=[]
            for first,last in zip(head,head[1:]):
                peak=max(x[0] for x in partials[first:last])
                total=0.
                numerator=np.zeros(256)
                for maximum,z,u in partials[first:last]:
                    scale=np.exp(maximum-peak)
                    total+=z*scale
                    numerator+=u*scale
                out.append(numerator/total)
            np.testing.assert_allclose(out,ref,rtol=1e-11,atol=1e-12,err_msg=m)


if __name__=="__main__":
    unittest.main()
