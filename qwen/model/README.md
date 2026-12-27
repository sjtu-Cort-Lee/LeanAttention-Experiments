# 准备 Qwen3.5-0.8B

使用官方 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 原始 checkpoint，固定版本为 `2fc06364715b967f1860aea9cf38778875588b17`。文件清单 `manifest.json` 来自该版本的 Hugging Face API。模型文件不随实验打包。

Windows 中进入 `qwen/model`，用实验的 Python 3.11 环境执行下列命令。需要系统的 curl.exe。校验使用 transformers 5.3.0、tokenizers 0.22.2、safetensors 0.7.0、torch 2.6.0+cu124，在 CPU 上完成。

```powershell
python download.py
python verify.py
```

脚本从 ModelScope 的 Qwen 官方仓库获取文件。未能通过校验时，回退到 Hugging Face 的指定版本。若单个大文件的下载经常中断，可改为执行以下三步，分片下载时请多预留约 2 GB 临时空间。

```powershell
python download.py --small
python chunks.py
python verify.py
```

校验通过的文件保存在 `Qwen3.5-0.8B/`。权重 1,746,942,600 字节，SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。脚本还检查所有其他文件的 Git blob ID 或 LFS SHA-256、完整权重索引、tokenizer 和模型配置。
