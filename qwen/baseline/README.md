# 单请求 Attention 基线

所有入口的输入都是 RoPE 后的 Q[8, 256]、K[2, L, 256] 和 V[2, L, 256]，共享相同 KV 头的四个查询对应同一时间步。输入含当前 token，所有给定位置均可见。缩放系数为 1/16，输出保留输入浮点类型。用于单卡 sm_89、24 SM 的 RTX 4060 Laptop。

## 构建

基于 Windows、Python 3.11、torch 2.6.0+cu124、CUDA Toolkit 12.6、Visual Studio Build Tools 18.1.1。构建脚本从当前 x64 开发终端或 vswhere 获取 MSVC 工具，PyTorch 头文件来自当前 Python 环境。换机时需确认路径，也要按实际设备调整 sm_89、SM 数及工具链。此处 nvcc 和 MSVC 组合超出 CUDA 12.6 官方编译器范围，构建选项使用 -allow-unsupported-compiler 和 -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH。建议在可用支持版本组合上编译，并先通过同样的数值测试。

在 qwen 目录下用实验的 Python 环境运行以下 PowerShell 命令。prepare 脚本下载并核验 GitHub 原始源码的 SHA-256。运行时不需要另外安装这两个库的 Python wheel。

```powershell
Set-Location baseline
python prepare.py
.\build.bat
python prepare_fa.py
.\build_fa.bat
Set-Location ..
python guard.py -m baseline --cuda
```

如网络使用代理，可在浏览器下载 prepare.py / prepare_fa.py 中指明的三个同版本 ZIP，分别放入 baseline/vendor/flashinfer.zip、flashattn.zip、cutlass.zip 后重新运行脚本。各自原版 LICENSE 会解压到 vendor 中。对外分发源码时保留许可证。

## 比较对象

- eager 手写 PyTorch bmm、FP32 softmax 和第二次 bmm。每组的四个查询合为四行，K/V 不需要显式复制。
- sdpa 调用 [PyTorch SDPA](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html)，设置 enable_gqa=True。这里的 torch 构建选择 MATH，其中可能包含框架内部的 KV 复制。
- sdpa_grouped 对无掩码单 token 情况，将四个共享相同 KV 的查询视为四行独立请求。原始 Hq=8、Lq=1 变成 H=2、Lq=4，矩阵每行仍然独立取 softmax。这样可以直接使用 EFFICIENT_ATTENTION，省去显式复制。describe 通过相同参数的 aten._fused_sdp_choice 记录调度器选择。本机 PyTorch 未编译 SDPA Flash，sdpa_flash 强制选用时报告 unavailable。
- flashinfer 来自 [FlashInfer v0.2.5](https://github.com/flashinfer-ai/flashinfer/blob/v0.2.5/include/flashinfer/attention/decode.cuh)。fi.cu 调用 SingleDecodeWithKVCacheDispatched，包括官方按 SM 驻留数控制分段的逻辑和 MergeStates。准备脚本将 MSVC 不支持的关键字映射为等价写法，显式给定 std::max 的 size_t 类型。编译固定 D=256、GQA=4、两级共享内存流水。与自行实现的 fi 论文调度策略分开计量。
- flash_attn 由 [FlashAttention v2.7.4.post1](https://github.com/Dao-AILab/flash-attention/tree/v2.7.4.post1/csrc/flash_attn) 及其上游固定的 CUTLASS 提交 [c506e167](https://github.com/NVIDIA/cutlass/tree/c506e16788cb08416a4a57e11a9067beeee29420) 编译。prepare_fa.py 提取官方 num_splits_heuristic 和模板定义，使用更小的 ATen Philox 声明头。fa.cu 按官方单请求 GQA 路径折叠查询，设 2 头、4 行，按 24 个 SM 的 2 倍、KV tile 大小 64 运行原版拆分启发式，再直接发射 flash_fwd_splitkv_kernel 和需要时的 flash_fwd_splitkv_combine_kernel，禁用 dropout、局部窗口和追加 KV。即使只有一个片段也固定走 SplitKV 模板。

两个外部库使用 ctypes 调用专门为这个问题编译的 CUDA 入口和预分配的临时空间。单卡上同一个 CUDA 流顺序复用工作区。计时覆盖 GPU 前向与合并，省略原 Python API 启动成本。FlashAttention 优先使用本地 fa.dll，缺少 DLL 时才尝试直接导入已有 flash_attn 包。为了复现报告请确认 describe 返回的 actual 值。

## 检查

python guard.py -m baseline --cuda 测 BF16/FP16、L=17/257/4097/65536、具有额外容量的非紧凑 HND 缓存。用 FP64 参考计算检查相对 L2 与最大绝对误差，再比对 CUDA Graph 重放与普通调用输出。脚本同时记录不可用后端。CPU 路径可执行 python -m baseline，仅检查 eager 和两种 SDPA 的小规模结果。
