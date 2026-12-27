"""CPU-only scheduler and CLI checks. Run python -m unittest scan.test_bench."""
import tempfile
import unittest
from pathlib import Path
from scan import bench,diag
from schedule import make_plan

class TestScan(unittest.TestCase):
    def test_full(self):
        chunks=bench.chunks(bench.parse(["scan","--name","tmp"]))
        self.assertEqual(len(chunks),1009)
        self.assertEqual([v for _,lens,_ in chunks for v in lens],list(range(1024,65537)))
        for _,lens,_ in chunks:
            self.assertEqual((lens[0]-1)//64,(lens[-1]-1)//64)
    def test_odd(self):
        a=bench.parse(["scan","--name","tmp","--lengths","3073,3072,3071,1024"])
        self.assertEqual([p for _,p,_ in bench.chunks(a)],[[1024],[3071,3072],[3073]])
    def test_real(self):
        with tempfile.TemporaryDirectory() as dirname:
            root=Path(dirname)
            for c in ("zh","en","code"):
                for n in (1024,2048):
                    folder=root/c/str(n)
                    folder.mkdir(parents=True)
                    for h in range(3,24,4):
                        (folder/f"{h}.pt").touch()
            p=bench.parse(["compare","--name","tmp","--qkv",dirname])
            self.assertEqual(len(bench.chunks(p)),38)
            p.layers=[3]
            p.corpora="zh"
            self.assertEqual(len(bench.chunks(p)),4)
    def test_owners(self):
        for p in (72,216):
            for n in (1024,1025,2048,3071,3072,3073,4096,65536):
                for m in ("lean","align","balanced"):
                    plan=make_plan([n],8,64,p,m)
                    labels=diag.owners(plan)
                    self.assertEqual(sorted(h for h,c in labels if h>=0),list(range(8)))
                    self.assertEqual(sum(c for h,c in labels),len(plan.tasks))
                    self.assertEqual(max(c for h,c in labels),plan.stats()["max_fanin"])

if __name__=="__main__":
    unittest.main()
