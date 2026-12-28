# LeanAttention 解码调度实验

本仓库研究单 token 解码时 GPU 线程块的任务划分与局部 softmax 归约。两组实验分别考察独立 KV 的多头注意力（MHA），以及 Qwen3.5-0.8B 的分组查询注意力（GQA）。所有命令均从仓库根目录启动，在 **Windows PowerShell** 下运行。

| 目标 | 从哪里开始 | 所需资源 |
| --- | --- | --- |
| 下载脱敏逐轮计时，在 CPU 上复算 | [GitHub Release v1.2.0](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/tag/v1.2.0) · [数据说明](PUBLIC_DATA.md) | Python 3.11、NumPy |
| 固定切点切换归约、六方法正反序回放 | [配对实验](#paired) | 同一模型与 GPU 环境 |
| 验证分配算法，复算哪些长度会产生负载不均 | [CPU 检查](#cpu) | Python 3.11、NumPy |
| 复现固定切分、连续分配和合并份数消融 | [MHA](#mha) | NVIDIA GPU、CUDA Toolkit、PyTorch |
| 逐 token 扫描 1K–64K，检查延迟周期 | [GQA 扫描](#scan) | 同上，无需模型权重 |
| 重放真实 QKV、比较官方内核、逐步解码 | [模型及基线](#model)、[完整队列](#queue) | 再下载模型、语料并编译两个 CUDA 库 |

## 目录与实现

- [mha/](mha/)：FP16 输入、FP32 累加与输出，头维度 128。[调度器](mha/schedule.py) 处理等长和变长请求，[CUDA 内核](mha/kernel/decode.cu) 提供融合与独立归约，[fanin.py](mha/fanin.py) 控制各头的合并份数。
- [qwen/](qwen/)：8 个查询头、2 个 KV 头、头维度 256，BF16 输入输出、FP32 累加。[切点生成](qwen/schedule.py) 与 [CUDA 内核](qwen/kernel/decode.cu) 共用 64 token 的调度粒度。四个查询头直接访问同一份 KV。
- 两个目录的 `analysis/` 从各自的 `runs/` 读取原始测量，生成 CSV 或 NPZ。Git 仓库只存代码、配置和实验说明。逐轮测量和逐步计时以 Release 附件发布，模型和第三方内核源码按版本下载。

| 方法名 | 分配与归约 |
| --- | --- |
| `lean` | 按 [LeanAttention](https://proceedings.mlsys.org/paper_files/paper/2025/file/16ec6494e9b5a4138de7238761d715b4-Paper-Conference.pdf) 连续均分，行首块在同一内核中合并 |
| `align` | 保留块长分布，尽量让切点落在行边界 |
| `balanced` | Qwen 等长输入下均分每行的片段数，优先让短块合并 |
| `fi` / `fd8` | 使用自写计算内核复现 [FlashInfer 论文](https://arxiv.org/abs/2501.01005) 的队列分配或每头固定八段，另起内核归约 |
| `flashinfer` / `flash_attn` | 从官方源码编译的 FlashInfer 0.2.5 和 FlashAttention 2.7.4.post1 单请求 CUDA 内核 |
| `sdpa_grouped` | 将共享 KV 的四个查询排成四行，调用 PyTorch SDPA |

<a id="cpu"></a>
## 1. 克隆与 CPU 检查

建议使用较短的本地路径。即使没有 CUDA 设备，也可以先完成下面的步骤。

```powershell
git clone --branch v1.2.0 --depth 1 https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments.git
Set-Location LeanAttention-Experiments
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.4.6

Push-Location mha
python -m unittest discover -s tests
python analysis/test_analysis.py
Pop-Location

Push-Location qwen
python checks/test_schedule.py
python checks/schedule_cpu.py
python -m unittest scan.test_bench
python analysis/test_analysis.py
python queue_runs.py --dry-run
Pop-Location
```

调度检查输出 `qwen/checks/schedule_p72.csv`。在 72 个块、每个 tile 64 个位置时，1,024 至 65,536 共对应 1,009 档。Balanced 在所有档位都应为每行 9 份，跨行块数为 0。完整队列的预览有 33 个任务，预览不启动 GPU。

如果 PowerShell 不允许激活脚本，可在当前终端执行 `$env:Path = "$PWD\.venv\Scripts;$env:Path"`，然后用 `python -c "import sys; print(sys.executable)"` 确认解释器。

### 不使用 GPU 复算已发布的结果

从 [v1.2.0](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/tag/v1.2.0) 下载五个 ZIP 和 `SHA256SUMS` 到仓库根目录下的 `downloads/`。在同版本代码下执行以下命令。只使用 NumPy，解压后的数据独立于本机新实验。

```powershell
Get-Content downloads/SHA256SUMS | ForEach-Object {
    $sum, $name = $_ -split '\s+', 2
    $file = Join-Path downloads $name
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $sum) { throw "Checksum mismatch: $name" }
    Expand-Archive -LiteralPath $file -DestinationPath .
}
python -B test_public_data.py
python -B public_data.py
```

只核对某一实验可按 [PUBLIC_DATA.md](PUBLIC_DATA.md) 的单包命令运行。公开包保留单步配对关系，不发布提示正文、词表 ID、权重、QKV 张量或环境日志。原始时间没有替换为归一化分数。

## 2. GPU 环境

实验在 Windows x64、RTX 4060 Laptop（8 GiB、24 SM、sm_89）、NVIDIA 驱动 621.01、CUDA Toolkit 12.6 和 Python 3.11.14 上运行。PyTorch 使用 cu124 wheel。外部基线需要 Visual Studio C++ Build Tools、Windows SDK 和 nvcc，自写内核通过 NVRTC 在线编译。

```powershell
nvidia-smi
nvcc --version
Test-Path "$env:CUDA_PATH\bin\nvrtc64_120_0.dll"
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python qwen/guard.py probe.py
```

确认 CUDA 设备 0 和 NVML 设备 0 指向同一张卡。融合内核依赖 cooperative launch。Qwen 扫描会检查驻留上限；复现原始 216 块消融需要至少 216 块可同时驻留。MHA 长测还检查预热时钟。换用其他架构前请核对 [外部基线的编译选项](qwen/baseline/README.md)、SM 数和预热条件，记录实际块数。

<a id="scan"></a>
## 3. 短测与连续扫描

下面的短测只运行自写内核。先检查动态尾段和 FP64 参考误差，再测 1,024 到 1,280 共 257 个位置。

```powershell
Push-Location qwen
python guard.py smoke_kernel.py cpu64
python guard.py -m scan.bench scan --name quick --lo 1024 --hi 1280 --blocks 72 --rounds 3 --repeat 4
python analysis/build.py quick
Get-Content analysis/quick/summary.csv
Pop-Location
```

`cpu64` 是检查目录名，这一步会运行 GPU。再次执行检查请使用新名字。只复现完整扫描和周期验证可执行：

```powershell
Push-Location qwen
python queue_runs.py --only continuous range72 short72 sparse216 diag72 period_control
python analysis/build.py continuous range72 short72 sparse216 diag72 period_control
Pop-Location
```

主扫描每个位置比较五种方法、三轮，每个计时值是四次图内调用的均值。完整时共有 64,513 个位置和 967,695 条计时。查看 `qwen/analysis/continuous/summary.csv`、`strata.csv` 和 `peaks.csv`。更多选项见 [扫描说明](qwen/scan/README.md)。

<a id="mha"></a>
## 4. MHA 基线与合并份数实验

MHA 与 Qwen 可独立执行。先生成主测的 FD 调优结果，再运行依赖该结果的对照批次。

```powershell
Push-Location mha
python budget.py main p216
python budget.py fanin fanin --seeds 5 --rounds 20 --seed-warmup 0.25 --preheat 4
python budget.py grid grid --cases p216_single.json --seed-warmup 0.25 --winners runs/p216/winner.json --preheat 4
python analysis/build.py p216 fanin grid
Pop-Location
```

`mha/analysis/fanin/main/absolute.csv` 中的 fan48、fan41、fan34 和 fan27 固定各合并块工作量，改变最大合并份数。fan27short 进一步缩短行首块。结果以微秒计，配对比值见 `paired.csv`。

如需运行全部 MHA 消融实验，首次执行 `main p216` 后，在 mha 目录依次运行 `.\warm.ps1`、`.\extras.ps1`、`python analysis/build.py`。extras 已包含 fanin 和 grid，请勿重复使用同一批次名。详见 [批次配置](mha/RUN.md) 和 [MHA 统计](mha/analysis/README.md)。

<a id="model"></a>
## 5. 准备 Qwen 模型和官方内核

完整实验需要下载约 1.75 GB 权重，提取的 QKV 约占 4.5 GiB，另需环境、编译和测量空间。建议为工作目录预留 15 GiB 以上。下载前请确认可访问 Hugging Face 或 ModelScope、GitHub 和 Project Gutenberg。

```powershell
Push-Location qwen
python model/download.py
python model/verify.py
python corpus/build.py
python -m inference.test_cpu

Push-Location baseline
python prepare.py
.\build.bat
python prepare_fa.py
.\build_fa.bat
Pop-Location

python guard.py -m baseline --cuda
python guard.py verify_reference.py
python guard.py -m inference smoke
Pop-Location
```

- [模型下载](qwen/model/README.md) 固定 Qwen3.5-0.8B 的版本 `2fc06364715b967f1860aea9cf38778875588b17`。校验应得到 488 个权重张量。大文件网络不稳定时，可使用分片下载。
- [语料生成](qwen/corpus/README.md) 从《红楼梦》、CPython 3.12.4 标准库文档和 C 源码生成三个 token 序列。期望长度 100563、153794、196103。脚本会校验源文件和分词结果的 SHA-256。如上游文件有变化，可用 `python corpus/build.py --source-cache 本地目录` 指向与清单一致的原始文件。
- [基线构建](qwen/baseline/README.md) 从固定版本的上游源码生成 `fi.dll` 和 `fa.dll`。在激活环境的 x64 开发终端运行，或由脚本通过 vswhere 定位 MSVC。若编译失败请先检查 `where.exe nvcc`、工具链版本和当前解释器。
- 预检逐个验证可用后端。请确认两种 DLL 都已加载。模型 smoke 测试比较分块预填充和原生输出，并核对 13 步解码的 logits。完整推理使用未经量化的文本权重，保留原始精度。

<a id="queue"></a>
## 6. 真实 QKV 与整模型解码

先跑一次短回放，确认数据和后端都能工作。

```powershell
Push-Location qwen
python guard.py -m inference run --tag pilot --corpus zh --prompt 512 --steps 128 --methods sdpa_grouped,lean,balanced,flashinfer,flash_attn
python analysis/build.py pilot
Get-Content analysis/inference/pilot/total.csv
Pop-Location
```

完整队列预计需要数小时。预览后执行，末尾的统计命令只用 CPU。已按第 3 节完成的正式扫描将自动跳过。

```powershell
Push-Location qwen
python queue_runs.py --dry-run
python queue_runs.py
python analysis/build.py
Pop-Location
```

也可只复现某一组。下面两条命令在 `qwen/` 目录运行，第二条只测中文 64K 提示下的解码。

```powershell
python queue_runs.py --only extract_zh extract_en extract_code real_qkv
python queue_runs.py --only main_zh_65536_8192
```

| 任务 | 要核对的规模 | 统计文件（相对 qwen/analysis） |
| --- | --- | --- |
| real_qkv | 3 种语料 × 7 种长度 × 6 层 + 7 个随机对照，10 种方法 | [统计说明](qwen/analysis/README.md) · `real_qkv/real_length.csv` |
| main | 18 条固定轨迹 × 5 种实现，每种实现 116736 步 | `inference/main/total.csv`、`pairs.csv` |
| free | 每种语料从 512 个位置开始贪心续写 512 步 | `inference/free/paired.csv` |
| diag | 中文提示 512 和 32K，各测 512 步 | `inference/diag/prompts.csv` |

[模型代码](qwen/inference/engine.py) 只替换第 4、8、12、16、20、24 层解码时的注意力计算。固定回放使用分组 SDPA 生成的同一输入轨迹；自由生成则把预测送回模型。部分运行后只汇总已完成的批次，例如 `python analysis/build.py real_qkv main`。汇总时请核对序列数，单条 64K 测试不能替代全部 18 条。详见 [推理协议](qwen/inference/README.md)。

<a id="paired"></a>
## 7. 固定切点消融与正反序回放

先完成第 5 节并按第 6 节生成 QKV 和五后端参考轨迹。若尚未提取 QKV，可在 `qwen/` 下运行 `python queue_runs.py --only extract_zh extract_en extract_code`。如果没有原始回放轨迹，程序会在本地用分组 SDPA 生成并缓存输入。脱敏数据只用于数值复算，不能直接作为模型提示。

```powershell
Push-Location qwen
python -B checks/test_variants.py
python -B checks/test_paired_queue.py
python -B -m inference.test_replay
python -B analysis/test_paired.py
python paired_queue.py --dry-run
python paired_queue.py --stage ablation
python analysis/paired_stats.py ablation
python paired_queue.py --stage pilot
python paired_queue.py --stage first --adaptive-cooling
python analysis/paired_stats.py paired
Pop-Location
```

- [片段和归约路径](qwen/variants.py) 与 [单层计时](qwen/ablation.py)：Lean、Align、Balanced、FD8、FD9 各有融合与独立归约两种执行方式。每一对都核对任务范围、CTA 偏移和结果槽，另加 FI，共 11 种方法。126 组真实张量遍历三次，各测 15 轮，每轮四次图内调用，共 62,370 条计时。每轮同切点的两种方式相邻测量，先后次序随机平衡。
- [固定轨迹回放](qwen/inference/README.md) 与 [顺序生成](qwen/inference/protocol.py)：`first` 含 18 条轨迹，每条运行 Lean、Balanced、Align、FI、FD8、Balanced 独立归约版（`balanced_sep`），第二轮严格逆转第一轮。每个提示长度合并三类语料后，每个方法在六个位置各出现一次。两个 pilot 单独存放，不参与正式汇总。
- 整段耗时包括每步前向和选词，不计预填充、准备计划及段间散热。对比按同轮的整段总耗时求比，先在每条轨迹内对两轮取几何平均，再对 18 条轨迹取几何平均。参考 `qwen/analysis/paired/all.csv` 的 `window=all`、`trajectories.csv` 和 `bridge.csv`。单层的统计先用每组 15 轮的中位比，再对三次遍历和输入取几何平均，见 `qwen/analysis/ablation/all.csv`。
- 在本地完成连续扫描、真实 QKV 重放和五后端解码后，另执行 `python analysis/paired_stats.py comparison`，可复核 1,009 档的 FD9 等价关系、去掉 1K 的结果及五后端的执行顺序。代码路径以 `qwen/` 为当前目录。

默认配对队列仅执行 `ablation pilot first`。上面的命令将两个短试跑和两轮正式回放分开。正式回放使用 `--adaptive-cooling`，每 64 步在计时段外检查温度。达到 78°C 时等待降至 75°C；峰值达到 83°C 或 85°C 时，分别等待降至 74°C 或 72°C。所有模式保留 87°C 终止阈值。单层消融按 79°C 起始、74°C 恢复运行；第 268 个分片后温度保护中止，剩余分片用 `$env:QWEN_COOL_LIMIT="77"` 续跑（恢复点 73°C）。

若运行中断，在保持代码、参数和输入不变的条件下重新调用命令，已完成的分片和回放自动跳过。可设置 `--deadline-utc` 限制队列的最晚结束时间。

### 中断和睡眠

配对队列在 Windows 下通过 `GetTickCount64` 和 `QueryUnbiasedInterruptTime` 的增量差识别挂起，不会阻止睡眠。若差值超过 0.5 秒，队列写入根目录的 `STOP`，将受影响的回放对移到 `qwen/runs/inference/excluded/`，再次运行时只重做相应轨迹。建议睡眠前主动创建 `STOP` 并确认进程退出。若程序被强制关闭，请先检查 `qwen/logs/paired/power/`、进程及账本，不要将未完成的配对计入正式统计。

## 8. 运行控制和故障排查

- 从同一工作树运行时，`mha/budget.py` 和 `qwen/guard.py` 共用根目录的 `.gpu.lock` 和 `gpu_budget.jsonl`，同一时刻只允许一个 GPU 任务。账本默认累计上限为 24 小时，包括预热与散热。配对队列可显式使用 `--budget-hours` 指定包含历史运行在内的累计上限。请通过上述入口运行，不要同时启动两个队列。
- 在另一个位于仓库根目录的 PowerShell 中执行 `New-Item -ItemType File STOP` 停止。确认进程已结束、温度恢复后，运行 `Remove-Item -LiteralPath .\STOP`，再执行原队列命令。Qwen 会跳过已完成的任务和分片。MHA 不覆盖同名目录，重跑需换批次名并同步更新依赖的 winner.json 路径。
- Qwen 启动前等待温度回落到 72°C，运行中按温度间歇冷却，达到 87°C 时中止。MHA 预热实验还要求时钟达到 2400 MHz。所有参数针对原实验设备。修改模型、内核、网格或计时参数后，请使用新批次名或新工作目录，避免混用旧结果。
- 原始文件位于两个实验目录各自的 `runs/`，Qwen 队列日志在 `qwen/logs/`。统计时先在同一输入和同一轮内计算基线延迟除以待测延迟，再取中位数和跨输入的几何平均。加速比大于 1 表示待测方法更快。频率、功耗模式、缓存和后台负载均会影响实际延迟，复核时优先检查样本数、数值误差、分配计划和输入哈希。
