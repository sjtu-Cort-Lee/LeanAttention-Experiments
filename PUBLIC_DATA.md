# 用公开数据复算实验结果

下载 [v1.2.0 的数据包](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/tag/v1.2.0)，解压到一份干净的仓库根目录。每个 ZIP 都自带 `data/` 前缀。复算需要 Python 3.11 和 NumPy，无需 GPU、模型权重或网络。

| 数据包 | 内容 | 单独复算参数 |
|---|---|---|
| [mha.zip](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/download/v1.2.0/mha.zip) | MHA 主实验和 13 个对照批次，含每轮计时、切分统计、数值检查和块内时钟 | `--only mha` |
| [qwen-operators.zip](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/download/v1.2.0/qwen-operators.zip) | Qwen 连续长度扫描、区间测量、周期对照、诊断与真实 QKV 的单层计时 | `--only operators` |
| [qwen-decode.zip](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/download/v1.2.0/qwen-decode.zip) | 18 条固定轨迹、3 条自由生成和 2 条诊断输入，每条 5 种方法 | `--only decode` |
| [qwen-ablation.zip](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/download/v1.2.0/qwen-ablation.zip) | 同切点归约对照，126 组输入、3 次测量、11 种方法、每次 15 轮 | `--only ablation` |
| [qwen-paired.zip](https://github.com/sjtu-Cort-Lee/LeanAttention-Experiments/releases/download/v1.2.0/qwen-paired.zip) | 18 条固定轨迹，每条 6 种方法、正反顺序各一轮 | `--only paired` |

## 运行

在仓库根目录执行以下命令。默认读取 `data/mha/runs` 和 `data/qwen/runs`，在新目录 `public-results` 生成全部统计表。命令不会写入本机的 `mha/runs` 或 `qwen/runs`。如果输出目录已存在，请用 `--out` 指定另一个新目录。

```powershell
python -m pip install numpy
python -B test_public_data.py
python -B public_data.py
```

也可以将数据包解压到任意空目录。下例只用算子与五后端两个 Qwen 包，生成单层、整段和按相同长度区间汇总的对照。将路径替换成实际的 `data` 目录。

```powershell
python -B public_data.py --data D:/measurements/data --only comparison --out check-comparison
```

## 读表

- `comparison/real.csv` 和 `comparison/replay.csv` 都以 Balanced 为待测方法。对照用时除以 Balanced 用时得到加速比，大于 1 表示 Balanced 更快。单层对 FI 为 0.8859 倍，126 组中胜出 0 组。五后端单轮对比中，整段对 Lean 为 1.0113 倍，18 条均胜出。六方法正反序配对的 `paired/all.csv` 中，对 Lean 为 0.9986 倍，18 条中胜出 12 条。两种整段统计的轮数和执行顺序不同。
- `ablation/all.csv` 和 `paired/all.csv` 按 reference 和 method 成对给出时间比。先看两列的顺序，再读 speedup。单层时间单位为微秒，整段解码每一步的时间单位为毫秒。MHA 的块内诊断保留了 NumPy 整数数组，计量单位为时钟周期。
- `paired/all.csv` 中的 `window=all` 使用每条轨迹的全部步骤。两轮时间比先按轨迹取几何平均，再对 18 条轨迹等权汇总。分组窗口 `fanin`、`reorder`、`identical` 对应 Balanced 相对 Align 的最大合并份数下降、仅行内顺序变化、切点完全相同。分组以 KV 长度推算，不以耗时分类。
- `paired/sensitivity.csv` 附上每 64 步共同去掉开头 8 步或 16 步的敏感性分析。主结果保留全部有效计时。`paired/recovery.csv` 汇总分段开始时的时钟与延迟。4K 提示下的代码和中文，以及 8K 提示下的代码共三条轨迹曾中途暂停。保留已完成的方法，未完成的方法从头测量。`without_code_4k.csv`、`without_zh_4k.csv`、`without_code_8k.csv` 各排除相应轨迹，`without_both_4k.csv` 同时排除两条 4K 轨迹，`without_resumed.csv` 仅汇总其余 15 条从未中断的轨迹。`leave_one_out.csv` 每次排除一条轨迹，覆盖全部 18 种选择。
- `fi` 表示按 FlashInfer 论文分配任务的自写版本，`flashinfer` 表示用 FlashInfer 上游源代码编译的单请求内核。

## 逐步记录怎样脱敏

`tokens.csv` 保留每步的长度、时间、测量顺序和设备状态。输入和预测各有一列等价类编号，分别为 `input_class` 和 `prediction_class`。每条轨迹的每一步独立编号，输入和预测也分开编号。遍历方法名及轮次时，第一次出现的值编为 0，下一个不同值编为 1，依此类推。固定输入重放时所有方法喂入相同的 token，因此输入列恒为 0。

在同一批次、同一轨迹、同一步、同一列内，编号相同就表示原值相同。正反两轮共用这一步的编号。由此可以复算逐步一致率、首个分歧位置和跨轮一致性。不同步骤之间的相同编号没有对应关系。汇总中的整段哈希来自实际输入和输出，可用于对照记录，无法从等价类重新计算明文哈希。公开数据不含原文、词表 ID、候选词列表、模型权重或 QKV 张量。
