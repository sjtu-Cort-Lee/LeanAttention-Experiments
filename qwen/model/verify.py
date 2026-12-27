"""Local CPU check of official Qwen files and weights. Usage: python verify.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['HF_HUB_OFFLINE'] = '1'
from download import OUT, manifest, valid, json, REV
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from math import prod

for item in manifest['siblings']:
    if not valid(item,OUT / item['rfilename']):
        raise IOError(item['rfilename'])
config = AutoConfig.from_pretrained(OUT,local_files_only=True).text_config
tokenizer = AutoTokenizer.from_pretrained(OUT,local_files_only=True)
ids = tokenizer.apply_chat_template([dict(role='user',content='Hello')], tokenize=True, add_generation_prompt=True,return_dict=False)
assert ids and len(ids) > 1
assert config.num_attention_heads == 8 and config.num_key_value_heads == 2 and config.head_dim == 256
index = json.loads((OUT/'model.safetensors.index.json').read_text(encoding='utf8'))
tensors = {}
for file in set(index['weight_map'].values()):
    with safe_open(str(OUT / file),framework='pt',device='cpu') as f:
        for name in f.keys():
            assert index['weight_map'][name] == file
            tensors[name] = prod(f.get_slice(name).get_shape())
assert set(tensors) == set(index['weight_map'])
payload = dict(model=manifest['id'], revision=REV, files=len(manifest['siblings']), tensors=len(tensors), elements=sum(tensors.values()), tokens=len(ids), layers=[i for i,t in enumerate(config.layer_types) if t=='full_attention'],weights=[s['lfs']['sha256'] for s in manifest['siblings'] if s['rfilename'].endswith('.safetensors')])
print(json.dumps(payload,indent=2))
