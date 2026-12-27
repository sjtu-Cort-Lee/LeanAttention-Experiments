"""Recreate bundled public excerpts. No GPU or model weights required."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import struct
import argparse
from transformers import AutoTokenizer
import transformers, tokenizers
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "model" / "Qwen3.5-0.8B"
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, default=MODEL)
parser.add_argument("--source-cache", type=Path)
args = parser.parse_args()
sha = lambda b: hashlib.sha256(b).hexdigest()
meta = dict(model="Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17",
            tokenizer_json_sha256=sha((args.model/"tokenizer.json").read_bytes()),
            transformers=transformers.__version__, tokenizers=tokenizers.__version__,
            sources={}, files={}, tokens={})
base = "https://raw.githubusercontent.com/python/cpython/v3.12.4/"
urls = {
    "zh": ["https://www.gutenberg.org/cache/epub/24264/pg24264.txt"],
    "en": [base+"Doc/library/"+x+".rst" for x in ["stdtypes","functions","os","pathlib","asyncio-task"]],
    "code": [base+"Objects/"+x+".c" for x in ["listobject","dictobject","setobject","tupleobject","abstract","longobject"]],
    "license": [base+"LICENSE"],
}
previous = ROOT/"manifest.json"
known = json.loads(previous.read_text(encoding="utf8")) if previous.exists() else {}
def read(url):
    if args.source_cache:
        raw = (args.source_cache/url.split("/")[-1]).read_bytes()
    else:
        with urlopen(url, timeout=120) as r:
            raw = r.read()
    meta["sources"][url] = sha(raw)
    if known and known["sources"][url] != sha(raw):
        raise ValueError("upstream source changed: "+url)
    return raw.decode("utf-8-sig").replace("\r\n","\n")

def write(name, raw):
    if known and known["files"][name] != sha(raw):
        raise ValueError("different data: "+name)
    meta["files"][name] = sha(raw)
    (ROOT / name).write_bytes(raw)

tk = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
rust = Tokenizer.from_file(str(args.model/"tokenizer.json"))
for kind, group in urls.items():
    text = "\n\n".join(read(url) for url in group)
    if kind == "license":
        write("LICENSE-CPython.txt",text.encode())
        continue
    if kind == "zh":
        text = text.split("*** START OF THE PROJECT GUTENBERG EBOOK",1)[1].split("\n",1)[1].lstrip()
        text = text[:120000].rsplit("\n",1)[0]+"\n"
    ids = tk.encode(text, add_special_tokens=False)
    assert len(ids) >= 81920, (kind,len(ids))
    assert rust.encode(text, add_special_tokens=False).ids == ids
    assert not set(tk.all_special_ids).intersection(ids)
    assert tk.decode(ids,clean_up_tokenization_spaces=False) == text
    write(kind+".txt",text.encode())
    write(kind+".u32",struct.pack(f"<{len(ids)}I",*ids))
    meta["tokens"][kind] = len(ids)
    print(kind, len(ids),flush=True)
if not known: previous.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
