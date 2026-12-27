"""Query PyTorch and GPU resources inside the shared budget guard."""
import importlib.metadata as m
import torch, json, subprocess
if __name__=='__main__':
    print(json.dumps(dict(libraries={n:m.version(n) for n in ('torch','numpy','transformers','safetensors','huggingface_hub','tokenizers')},
        cuda=torch.version.cuda,gpu=str(torch.cuda.get_device_properties(0)),memory=torch.cuda.mem_get_info(),
        nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,temperature.gpu,power.draw','--format=csv,noheader'],text=True))))
