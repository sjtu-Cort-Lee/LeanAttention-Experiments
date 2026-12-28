"""Numerical checks for paired follow-up runs; no CUDA or model dependency."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from revision import bridge, clock_masks, plan_stats
from revision_replay import interruption_subsets
from revision_replay import compare, masks, method_order, pool, load, replay, retained, segment_stats, METHODS, LENGTHS, STEPS, CORPORA
from inference.protocol import digest
from variants import checked_plans


class RevisionTest(unittest.TestCase):
    def test_intact_trajectories(self):
        rows=[dict(corpus=c,prompt=p,steps=s) for c in CORPORA for p,s in zip(LENGTHS,STEPS)]
        cases=dict(interruption_subsets(rows))
        self.assertEqual(len(rows),18)
        self.assertEqual(len(cases["without_code_4k"]),17)
        self.assertEqual(len(cases["without_zh_4k"]),17)
        self.assertEqual(len(cases["without_code_8k"]),17)
        both=cases["without_both_4k"]
        self.assertEqual(len(both),16)
        self.assertEqual(sum(r["steps"] for r in both),108544)
        self.assertEqual([r["corpus"] for r in both if r["prompt"]==4096],["en"])
        uninterrupted=cases["without_resumed"]
        self.assertEqual(len(uninterrupted),15)
        self.assertEqual(sum(r["steps"] for r in uninterrupted),100352)
        self.assertEqual({(r["corpus"],r["prompt"]) for r in rows if r not in uninterrupted},
                         {("code",4096),("zh",4096),("code",8192)})

    def test_design(self):
        expected=("lean","balanced","align","fi","fd8","balanced_sep")
        self.assertEqual(METHODS,expected)
        for i,c in enumerate(CORPORA):
            for j,n in enumerate(LENGTHS):
                row=tuple(expected[(k+2*i+j)%6] for k in (0,1,5,2,4,3))
                self.assertEqual(method_order(c,n,0),row)
                self.assertEqual(method_order(c,n,1),row[::-1])
        for w,count in (("all",116736),("fanin",3072),("reorder",100416),("identical",13248)):
            self.assertEqual(sum(masks(p,s)[w].sum() for p,s in zip(LENGTHS,STEPS))*3,count)

    def test_ratio_and_difference(self):
        block=[]
        for i,x in enumerate((2,8)):
            order=("x","y") if i==0 else ("y","x")
            row=compare({"x":np.array([x,13]),"y":np.array([1,2])},order,
                        np.array([True,False]),"x","y")
            block.append(dict(**row,nsteps=1))
        stats=pool(block)
        self.assertAlmostEqual(stats["speedup"],4.)
        self.assertAlmostEqual(stats["saving_ms"],4.)
        self.assertEqual(stats["wins"],2)
        with self.assertRaises(ValueError):
            pool(block[:1])
        sample=[dict(reference=a,method=b,speedup=r) for a,b,r in (
            ("balanced","fi",6),("balanced","balanced_sep",2),("balanced_sep","fi",3))]
        self.assertAlmostEqual(bridge(sample,"",exact=True)[0]["relative_gap_pct"],0.)
        sample[0]["speedup"]=7
        with self.assertRaises(ValueError):
            bridge(sample,"",exact=True)

    def test_schedule_equivalence(self):
        for n in (1024,2048,4096,32768):
            plans=checked_plans(n)
            fi=plans["fi"]
            fd=plans["fd9" if n==32768 else "fd8"]
            self.assertTrue(np.array_equal(fi.tasks[fi.tasks[:,3].argsort()],fd.tasks))
            self.assertEqual(np.array_equal(fi.tasks,fd.tasks),n!=32768)
            self.assertEqual(plan_stats(n)["fi"]["idle_count"],0 if n==32768 else 8)
        self.assertEqual(clock_masks({0:(2685,),1:(2355,),2:(2400,)})["ge2400"],[0,2])

    def test_segment_flags(self):
        t=np.ones(64*10)
        t[69]=5
        t[3*64:4*64]=2
        rows=list(segment_stats(t,[2685]*20,[72]*20))
        self.assertEqual([r["segment"] for r in rows if r["flag"]],[1,3])
        self.assertEqual(rows[1]["peak_step"],70)
        self.assertEqual(rows[1]["long_segment"],0)
        self.assertEqual(rows[3]["long_step"],0)
        subsets=retained(len(t),rows+rows)
        self.assertEqual(subsets["skip8"].sum(),560)
        self.assertEqual(subsets["skip16"].sum(),480)
        self.assertEqual(subsets["drop_long_segments"].sum(),576)
        self.assertEqual(subsets["drop_long_steps"].sum(),639)

    def test_redacted_pair_and_missing_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"corrected"
            folder=root/"zh_512_64_replay_0_lean"
            folder.mkdir(parents=True)
            info=dict(tag="corrected",corpus="zh",prompt=512,steps=64,mode="replay",
                      repeat=0,method="lean",order_index=0)
            fixed=dict(prompt_hash="p",input_hash="i",trajectory_hash=digest([8]*64),ids=[8]*64)
            meta=dict(**info,methods=method_order("zh",512,0),success=True,graphs=True,
                      prefix_verified=True,blocks=72,diagnose=False,trajectory_origin="import",
                      trajectory_hash=fixed["trajectory_hash"],input_hash="i",prompt_hash="p",
                      source_steps=64,source_input_hash="i",source_summary_verified=True,
                      predicted_hash=digest([9]*64),event_tps=500,plan_ms=1,wall_s=.13,peak_bytes=128)
            (folder/"summary.json").write_text(json.dumps(meta))
            (folder/"logits.json").write_text(json.dumps([dict(step=64,values=[2,0],top5=[9,1])]))
            def make(raw,value):
                data=dict(token=8,prediction=9) if raw else dict(input_class=value,prediction_class=0)
                rows=[dict(**info,step=j,kv_length=512+j,segment=0,ms=2,attn_ms="",
                           clock_mhz=2670,clock_before_mhz=2670,temp_c=70,temp_before_c=70,
                           finite=1 if j==64 else "",**data) for j in range(1,65)]
                with (folder/"tokens.csv").open("w",newline="") as fp:
                    w=csv.DictWriter(fp,fieldnames=rows[0])
                    w.writeheader()
                    w.writerows(rows)
                return load(root,"zh",512,64,0,"lean",fixed,not raw)
            a=make(True,0)
            b=make(False,0)
            self.assertTrue(np.array_equal(a[0],b[0]))
            self.assertEqual(a[2],b[2])
            with self.assertRaises(ValueError):
                make(False,1)
            with self.assertRaises(ValueError):
                replay(root,root/"out",redacted=True)


if __name__=="__main__":
    unittest.main()
