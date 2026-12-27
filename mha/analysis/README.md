# 从实验记录生成统计表

在上级目录运行。默认汇总全部正式批次，也可以在命令末尾指定批次名。

```powershell
python analysis/test_analysis.py
python analysis/build.py
```

## 如何读数字

- `audit.json` 记录形状、计划、正确性检查与计时的数量，以及最大误差。温度、时钟、功耗和批内重复次数依次给出最小值、中位数和最大值。
- `absolute.csv` 的 `us` 是代表延迟。每个输入形状和随机种子先取各轮延迟中位数，再对种子取几何平均。每轮原始延迟已除以批内调用次数。`raw_median_us` 直接合并所有记录取中位数。
- `paired.csv` 在同一形状、同一种子、同一轮内，计算 `reference` 耗时除以 `method` 耗时。先按种子取中位数，再对种子取几何平均，得到 `speedup`，大于 1 表示 method 更快。延迟降幅等于 1 减去加速比的倒数。先求比值再汇总，所以图中比值和两列代表延迟相除可能略有出入。`q25`、`q75` 是该形状各轮配对比值的四分位数。
- `aggregate.csv` 对各形状的加速比等权取几何平均。`family=single` 代表单请求，`batch` 包含多请求的等长和变长输入。`scope=all` 包含所有该类形状，`changed` 和 `same` 按实际计划哈希区分。最长块加长和不变的子集分别标为 `raised_tail` 和 `same_tail`。`faster` 统计加速比大于 1 的形状，`all_seeds_faster` 要求该形状每个种子都大于 1。
- `per_seed.csv` 展开每个种子的配对结果。`seeds.csv`、`lengths.csv` 分别按种子、上下文长度汇总。扫描组若多个 block 数共用同一长度，按长度汇总会包括这些不同的 block 数。
- 在有 `winner.json` 的批次中，`fd` 是独立预选的 Flash-Decoding 方案，`actual` 给出实际方法名。原方法的绝对延迟行仍保留，统计计时次数以原始 CSV 为准。调优、主测和热身复核分别汇总，复核不改写原始选择。
- `grid` 的 `grid.json` 给出选中的 block 数，`winner.json` 给出原主测选中的 Flash-Decoding 切分数。`fanin` 的 `fan48`、`fan41`、`fan34`、`fan27`、`fan27short` 按每个 head 的最大分段数命名。
- `cpu.csv` 单位为 μs。每个计划生成一次后再计时五次取中位数，再汇总不同形状的中位数。原主测 p216 只在单请求上汇总这一项。

## 分配和周期

`partial_count` 包括最终合并块自己负责的段。`cross_count` 统计涉及多个输出的 block。`max_tiles` 是单个 block 上的最大 tile 数。`mean_host_tiles` 是包含拆分输出首片的 block 的平均工作量。只有融合方案中，这些 block 负责合并。配对表所有 `d_` 字段均为 method 减去 reference。

诊断程序按原计划重新标记每个 block 的角色，并核对哈希。每个 block 只用自身的结束时钟减去开始时钟。每次采样对合并块取均值，再对所有采样的均值取中位数。`host_wait` 包含就绪标志等待和 warp 同步，`host_merge` 包含合并及输出，`host_other` 是剩余时间。分量分别取中位数，和与总时长中位数可能略有差别。`host_wait_fraction` 在每次采样中先计算等待周期总数占合并块总周期数的比例。分项数据见 `trace_rounds.csv`，汇总见 `cycles.csv`。算子延迟取自未插入周期计时的独立测量。

`heads.csv` 给出每个 head 的分段数、合并块编号以及对应 block 各项周期的中位数。跨 head 的 block 也会参与上一行的计算，计时覆盖整个 block。
