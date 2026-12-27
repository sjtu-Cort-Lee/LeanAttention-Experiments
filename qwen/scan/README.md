# 扫描与单层重放

在 qwen 目录通过 guard.py 调用，使用与推理相同的 PyTorch 环境。计时以 CUDA Events 包围一次 CUDA Graph 重放。图内串行调用同一方法 repeat 次，报告用时为图内均值。所有方法都预热、每轮随机打乱顺序，带工作区的 kernel 预分配工作区。

## 连续扫描

```powershell
python guard.py -m scan.bench scan --name new_scan --lo 1024 --hi 65536 --blocks 72 --seeds 1 --rounds 3 --repeat 4
```

每个随机种子独立生成一个 Q[8,256] 和一份最大长度的 K、V[2,65536,256]，沿长度使用相同前缀。序列长度按 64 个位置一段分组，同段内保持调度计划和捕获图不变，向 GPU 标量写入当前实际长度。长度更新、正确性计算、CPU 造表与读取磁盘均在计时区之外。改用 --lengths 3071,3072,3073 可仅测指定点。--step 控制均匀区间的步长。

lean、align、balanced 使用同一个融合计算及归并内核。fi 采用 FlashInfer 论文式的任务队列和独立归并，代价以 64 个位置为单位向上取整。fd8 表示每个 query head 至多八个独立片段并单独归并。只有 flashinfer 这个名字指向实际 FlashInfer 源码构建的基线。

## 真实 QKV 和随机对照

```powershell
python guard.py -m scan.compare compare --name new_real --lengths 1024,2048,4096,8192,16384,32768,65536 --methods lean,align,balanced,fi,fd8,eager,sdpa,sdpa_grouped,flashinfer,flash_attn --rounds 15 --repeat 8
```

先编译两套官方内核并完成语料提取。脚本从 qkv/语料/长度/层号.pt 加载全部匹配样本。每个长度额外测量一组随机样本，所有真实层共享同长度的随机对照。单个样本只让 GPU 读取 Q、K、V，排除 RoPE、门控、回写 cache、线性层和其余模型计算。可用 --corpora zh 和 --layers 3 限制语料与层号。--random-only 仅生成随机输入。backends/ 记录官方基线的实际选择。

## 数据与正确性

每种方法每个样本都用最后一次重放的输出校验一次，误差字段在同样本各轮重复存储，统计时按样本和方法去重。参考结果为逐 query head 的两次 FP32 torch.mv，KV head 索引等于 query head 索引整除 4，缩放系数 1/16，禁用 TF32。max_abs 是输出的最大绝对误差，rel_l2 为欧氏误差范数与参考范数的比，cosine 为扁平化输出的余弦相似度。相对 L2 超过 0.03、余弦低于 0.999、出现非有限值或非正时长时脚本报错。

runs/名称/chunks/ 中每个 CSV 是一个随机种子下连续扫描的一组长度，或一次真实层/随机对照测量。temp_c、clock_mhz、power_w 是最近一个计时小批次结束后的采样，同批次内复用。us 为每次调用的微秒数。nblocks、cross_count、partial_count、max_tiles、max_fanin 表示计算块数、处理多行的块数、局部结果份数、单块最大 tile 数、单行最大合并份数。外部实现对应的调度字段留空。plan_hash 对该长度组复用的原始任务表计算哈希。

每个分片通过临时文件原子落盘。中断后用完全相同命令续跑，已完成分片跳过。meta.json 记录配置、输入相对路径及代码哈希，complete.json 仅在全部完成后写入。--stop-after 10 在新完成十个分片后主动返回。

## 独立的周期诊断

```powershell
python guard.py -m scan.diag scan --methods lean,align,balanced --name new_trace --lengths 2048,3071,3072,3073,4096,8192,16384,32768,65536 --blocks 72 --seeds 3 --rounds 7
```

traces/ 记录 CTA 内线程 0 的开始与结束时钟、等待和合并周期。head=-1 表示该计算块不是需要合并的行首。不同 SM 的时钟不直接相减。本阶段不提供常规延迟测量。
