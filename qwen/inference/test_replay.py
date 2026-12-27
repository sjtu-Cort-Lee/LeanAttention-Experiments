"""Protocol and restoration regression tests. No GPU or model files needed."""
import csv
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import torch

from .protocol import CORPORA, LENGTHS, METHODS, digest, method_order, orders, validate
from .replay import StateCheck, get_trajectory, save
from .run import write


class ProtocolTests(unittest.TestCase):
    def test_order(self):
        self.assertEqual(method_order("zh",512,0),
                         ("lean","balanced","balanced_sep","align","fd8","fi"))
        for length in LENGTHS:
            for rnd in (0,2):
                rows = []
                for corpus in CORPORA:
                    a,b = [method_order(corpus,length,r) for r in (rnd,rnd+1)]
                    self.assertEqual(a,b[::-1])
                    self.assertCountEqual(a,METHODS)
                    rows.extend((a,b))
                for column in zip(*rows):
                    self.assertCountEqual(column,METHODS)
        self.assertEqual([r for r,_ in orders("en",8192,"2,3")],[2,3])
        for rounds in ("0,0","2,5","-1"):
            with self.assertRaises(ValueError):
                orders("en",8192,rounds)

    def test_trajectory(self):
        prompt = [12,4,5]
        ids = [9,5,6]
        obj = dict(ids=ids,prompt_hash=digest(prompt),backend="sdpa_grouped")
        summary = dict(corpus="zh",prompt=3,steps=3,success=True,mode="replay",
                       method="sdpa_grouped",prompt_hash=digest(prompt),input_hash=digest(prompt+ids))
        def check(src=obj, ref=summary, first=9):
            return validate(src,prompt,"zh",2,first,128,ref)[0]
        self.assertEqual(check(),ids[:2])
        for bad in ([9,5,7],[9],[9,5,-1],[9,5,128],[9,5,True]):
            with self.assertRaises(ValueError):
                check(dict(obj,ids=bad))
        for kwargs in ({"first":7},{"ref":None},{"ref":dict(summary,corpus="en")},
                       {"src":dict(obj,backend="lean")},{"src":dict(obj,prompt_hash="")},):
            with self.assertRaises(ValueError):
                check(**kwargs)

    def test_import_caches_verified_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"old_trajectory.json"
            prompt = [9]*512
            ids = [11,12,13,14,15]
            write(src,dict(ids=ids,prompt_hash=digest(prompt),backend="sdpa_grouped"))
            (root/"old_sdpa_grouped").mkdir()
            write(root/"old_sdpa_grouped"/"summary.json",dict(corpus="zh",prompt=512,steps=5,
                  success=True,mode="replay",method="sdpa_grouped",prompt_hash=digest(prompt),
                  input_hash=digest(prompt+ids)))
            before = src.read_bytes()
            args = SimpleNamespace(trajectory=src,reference_summary=None,corpus="zh",prompt=512,steps=2)
            d = SimpleNamespace(s=SimpleNamespace(cfg=SimpleNamespace(vocab_size=128),device="cpu"))
            targets, meta = get_trajectory(args,d,prompt,torch.tensor([11]),root)
            self.assertEqual(targets.tolist(),ids[:2])
            self.assertEqual(meta["input_hash"],digest(prompt+ids[:2]))
            self.assertTrue(meta["source_summary_verified"])
            self.assertEqual(src.read_bytes(),before)
            self.assertEqual(meta["source_input_hash"],digest(prompt+ids))

    def test_restore(self):
        from .engine import Session, Decoder, Qwen3_5TextConfig, hf
        from .run import reset
        torch.manual_seed(4)
        cfg = Qwen3_5TextConfig(vocab_size=128,hidden_size=64,head_dim=32,linear_key_head_dim=16,
            linear_value_head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,intermediate_size=96,
            rope_parameters=dict(rope_type="default",rope_theta=10000,partial_rotary_factor=1.,
                                 mrope_section=[5,5,6]))
        with torch.inference_mode():
            m = hf.Qwen3_5ForCausalLM(cfg).eval()
            for layer in m.model.layers:
                if hasattr(layer,"linear_attn"):
                    layer.linear_attn.A_log.zero_()
            s = Session(m,70)
            first = s.prefill(list(range(65)),64).argmax(-1)
            check = StateCheck(s)
            d = Decoder(s,first,False)
            def decode():
                reset(d,first)
                check.restore()
                self.assertTrue(all(not x[:,:,65:].any() for x in s.kv.values()))
                return torch.cat([d.step(None,forced=torch.tensor([[i]]))[1].clone()
                                  for i in [1,9,3,8,2]])
            ref = decode()
            s.kv[3][:,:,65:].fill_(float("nan"))
            s.cache.recurrent_states[0].fill_(float("nan"))
            s.cache.conv_states[0].fill_(float("nan"))
            torch.testing.assert_close(decode(),ref,rtol=0,atol=0)
            s.kv[3][:,:,:1].add_(1)
            with self.assertRaises(RuntimeError):
                check.check_prefix()

    def test_publish(self):
        result = ([7,8],[8,9],[1.,2.],["",""],[{},{}],[],.003)
        states = [dict(temp_c=50,clock_mhz=2300)]*2
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"published"
            with self.assertRaises(IndexError):
                save(out,dict(prompt=512),{},result,[])
            self.assertFalse(out.exists())
            save(out,dict(prompt=512),dict(success=True),result,states)
            with (out/"tokens.csv").open() as fp:
                rows=list(csv.DictReader(fp))
            self.assertEqual([r["kv_length"] for r in rows],["513","514"])
            self.assertEqual([r["finite"] for r in rows],["","1"])


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
