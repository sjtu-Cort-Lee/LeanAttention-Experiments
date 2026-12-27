# Qwen3.5-0.8B 文本推理

## 六种调度的固定输入回放

在 `qwen` 目录执行。正式复测对每条轨迹运行两轮（`--rounds 0,1`）。第二轮的顺序与第一轮完全相反。每次调用只加载模型、预填充和构建分段图各一次。将 `corrected` 替换成未使用的标签，保留相同标签即可恢复已完成的测试。

~~~powershell
python -m inference.test_replay -v
python guard.py -m inference replay --tag corrected --corpus zh --prompt 512 --steps 2048 --blocks 72 --rounds 0,1
~~~

三类语料依次为 `zh`、`en` 和 `code`。每类各跑六条轨迹，提示长度和解码步数分别为 512/2048、4096/4096、8192/8192、16384/8192、32768/8192、65536/8192。每轮都包含 Lean、Balanced、Align、FI、FD8 和 Balanced 独立合并版。`protocol.method_order` 依据语料、提示长度和轮次确定顺序。第 1 轮逆转第 0 轮。同一长度下合看三类语料的一对正反轮，每个方法在六个位置各出现一次。仅在单独的小规模调试中使用 `--orders 'lean,fi;fi,lean'` 覆盖默认顺序。自行增加轮次或改变方法时请另选标签，正式分析要求恰好第 0、1 轮。原命令 `run --mode replay` 仍保留原有行为。

### 轨迹核验

- 有原始实验文件时，程序从 `runs/inference/main/` 查找 `zh_512_2048_replay_0_trajectory.json` 及对应的 `zh_512_2048_replay_0_sdpa_grouped/summary.json`。也可通过 `--trajectory` 和 `--reference-summary` 分别指定。核验语料、步数、分组 SDPA 标识、提示和输入哈希、首个预测以及全部 ID 范围后才可使用。短试跑先验证原始整条轨迹，再按 `--steps` 截短。
- 首次运行且无旧轨迹时，使用同一模型的分组 SDPA 按 argmax 逐步生成输入。可提供原始 `--reference-summary` 验证全长轨迹。没有原始指纹时，生成记录中的 `source_summary_verified` 为假。新标签下的 `*_fixed.json` 缓存本次输入，供后续轮次核对。
- 每轮都恢复预填充时的卷积状态和递推状态。计时前后逐层检查 KV 前缀，计时前清空后缀。所有方法喂入同一条 token 序列，保留各自预测，不根据预测改写下一步输入。每 64 步同步一次，记录段前、段后设备状态及末步 logits 前五项，检查末步 logits 全量有限性。最后一个不足 64 步的分段同样处理。每层计划以 64 个 KV 位置为单位预生成并跨层复用，`plan_ms` 单列。
- 每轮每方法完成后通过同一文件系统内目录重命名发布 `tokens.csv`、`logits.json` 和 `summary.json`。轮次 `repeat`、轮内位置 `order_index` 和计时段 `segment` 从 0 开始，`step` 从 1 开始。设备状态在同一个段中共用，`finite` 仅在已实测的段末步填 1。哈希均为无符号 32 位小端 token 数组的 SHA-256，`trajectory_hash` 仅含本次回放的 token，`input_hash` 另含提示前缀，`source_input_hash` 对应截取前的完整输入。

## 原始实验与预填充

在 qwen 目录运行。使用 Python 3.11、PyTorch 2.6.0+cu124、Transformers 5.3.0、safetensors 0.7.0。model/Qwen3.5-0.8B 需要官方配置和权重，语料使用 corpus 目录内经核验的 token 序列。先按总说明准备依赖和编译可用的外部基线。命令中的 Python 需替换为已配置的解释器。

~~~powershell
python -m inference.test_cpu
python guard.py -m inference smoke
python guard.py -m inference extract --corpus zh
python guard.py -m inference run --tag repeat --corpus zh --prompt 512 --steps 128 --methods sdpa_grouped,lean,balanced,flashinfer --blocks 72
python guard.py -m inference run --tag repeat_diag --corpus zh --prompt 512 --steps 128 --methods sdpa_grouped,lean,balanced,flashinfer --blocks 72 --diagnose
python guard.py -m inference run --tag repeat_free --corpus zh --prompt 512 --steps 128 --methods sdpa_grouped,lean,balanced,flashinfer --blocks 72 --mode free
~~~

- engine.py 直接把 checkpoint 的 model.language_model.* 加载进官方 Qwen3_5ForCausalLM。严格核对全部文本参数，lm_head 与输入词嵌入共享权重。保留文件中 BF16 和少量 FP32 的原始精度。无图像输入，不运行视觉编码器和多词预测头。
- 不填充的单请求，原文续写。默认 2048 个位置一段预填充。后续段将上一段的卷积状态和递推状态显式传给 Gated DeltaNet。下三角遮罩按当前段在整段上下文中的位置偏移。所有层共用同一位置编号。预分配 HND 布局的 K、V，逐步写入，模型端不会在 decode 时为每个 Q 复制一份 KV。
- 所有实现使用相同的 Q、K 归一化和 RoPE、门控、输出投影及其他模型组件。分七个 CUDA Graph 执行核心注意力以外的计算，六个完整注意力层分别调用指定后端。--eager 关闭分段图。smoke 先比较 132 个 token 的分段预填充和原生完整预填充，再逐步喂入同样 13 个 token 比较 logits 和 top1，额外比较逐步 eager 与分段图结果。
- extract 默认提取 1024、2048、4096、8192、16384、32768、65536 个位置。依次沿同一前缀继续，最后一个位置单独输入，提取第 4、8、12、16、20、24 层 QKV。文件 qkv/<语料>/<长度>/<层号>.pt 使用从 0 开始的层号。字段 q 为 [8,256]，k 和 v 为 [2,L,256]，另有 corpus、layer、length。中断后用同样参数重跑，保留原分段顺序。
- run 的 replay 先用分组 SDPA 产生 greedy 续写轨迹，再逐方法恢复预填充状态、重放相同输入。free 按模型实际 argmax 自回归。两种模式均测固定步数，遇 EOS 记录位置但继续运行。step 1 喂入预填充已生成的第一个 token，prediction 为下一 token。first_eos_step 从 0 开始，0 对应预填充输出。每 64 步保存末步 logits 的前五项。free 模式保留含特殊标记的解码文本。
- 每个方法先预热两轮、每轮至多 8 步，然后恢复预填充状态。计划按 KV 所在的 64-token 区间提前生成，六层复用。plan_ms 包含计划生成、工作空间准备和同步。ms 为单步 CUDA Events 时间，包含模型执行、argmax 和记录该 token，不含分词、预填充和计划准备。wall_s 汇总各 64 步计时段的墙钟时间，段间日志、散热和另一种方法的运行时间不在其中。--diagnose 额外记录六次核心注意力调用的合计时间，独立 tag 运行。诊断不含缓存写入和投影。peak_bytes 为 PyTorch 分配器统计的峰值。
- 输出位于 runs/inference/<tag>。成功标记为对应方法目录下的 summary.json。已完成方法跳过，未完成的方法从预填充重新执行。改变模型、块数、语料、计时设置、图模式等实验条件后应换用新 tag。--repeat 区分同一条件的独立重复。
