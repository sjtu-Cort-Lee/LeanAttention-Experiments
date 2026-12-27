# Qwen3.5-0.8B 文本推理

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
