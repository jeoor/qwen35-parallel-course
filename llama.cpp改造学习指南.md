# llama.cpp 并行优化学习指南：一轮推理中，哪些工作可以同时做？

源码版本 `d525f61eb`，目标模型 Qwen3.5-9B Q4_K_M，单请求、贪心解码。

**先看两个问题。** 第一，GPU 每轮并行处理几个候选最划算？第二，知道哪些候选被拒绝以后，哪些计算和显存写入可以省掉？这就是计划改造的 A 和 B。下面把已有并行机制与我们要写的代码分开讲。

## 1. 先分清四种并行工作

| 工作 | 并行单位 | 用什么方法 | 我们改哪里 |
|---|---|---|---|
| 草稿模型猜词 | 同一请求中 K 个待猜位置 | DFlash 一次前向处理整块 | A 在组批前决定 K |
| 9B 验证候选 | 多个已知输入位置的矩阵计算 | CUDA 批量前向，保留位置间的因果约束 | 复用原计算图，A 改变送入的工作量 |
| 草稿 KV 缓存更新 | 多个输入位置的特征投影和写入 | B 在验证后筛出有效行，再批量投影 | 改服务端调用时机和 DFlash 注入范围 |
| 从词表选出最高分 | 同一位置的 248320 个分数 | CPU 用 OpenMP + SIMD，或 GPU 用多块归约 | 仅在测到采样瓶颈时实施 |

前两项沿着**位置**分工，最后一项沿着**词表**分工。B 则先消除无效工作，再让 GPU 并行处理剩下的行。

## 2. 用一个例子读懂数据依赖

设 L 是上一轮已确定的最后一个 token，称为锚点。一次猜 4 个位置。

~~~text
草稿模型输入        [L] [掩码] [掩码] [掩码] [掩码]
草稿给出的候选           a      b      c      d

9B 批量验证输入     [L]   [a]    [b]    [c]    [d]
每行预测的下一个词   a     b      x      …      …
与候选比较          对    对     错      停止接受

实际新增输出        a b x
应保留的输入特征    L a b
下一轮的锚点        x
~~~

普通解码必须先得到 a，才能把 a 输入模型预测 b。现在草稿提前给出了 a、b、c、d，9B 就能把这些已知输入放进同一批计算。第三位预测是 x，后面的结果基于错误前缀 L a b c，必须丢弃。

**能并行的是候选计算，必须按顺序确认的是正确前缀。** 这里计算了 4 个候选，接受 2 个，提交 3 个。A 用提交量判断速度，B 用接受量确定缓存范围。

## 3. 改造 A：控制 GPU 一轮并行处理多少个位置

### 读源码时跟踪 K 的传递

| 文件与函数 | 原版在做什么 | 计划怎么改 |
|---|---|---|
| [server-context.cpp · get_n_draft_max()](./llama.cpp/tools/server/server-context.cpp#L609) | 根据剩余上下文和输出长度算出本轮预算 | 保留预算限制 |
| [server-context.cpp · update_slots()](./llama.cpp/tools/server/server-context.cpp#L3918) | 将预算写入每个序列的 dp.n_max | 在新起草轮取预算与控制器建议值的较小者 |
| [common/speculative.cpp · DFlash 的 draft()](./llama.cpp/common/speculative.cpp#L1336) | 用固定 params.n_max 建立 K+1 行输入 | 在 batch.add() 之前读取本轮上限 |
| [server-context.cpp · 验证批次组装](./llama.cpp/tools/server/server-context.cpp#L665) | 将锚点和实际候选加入目标批次 | 保留原逻辑，记录真实送验行数 |
| [server-context.cpp · process_token() 调用处](./llama.cpp/tools/server/server-context.cpp#L5053) | 逐个处理输出，遇到停止条件可能提前返回 | 在正常和提前结束路径结算实际提交量与耗时 |

### 为什么必须在组批前改？

假设全局允许 12 个，本轮只想猜 4 个。[原版的结果截断](./llama.cpp/common/speculative.cpp#L3654)发生在草稿前向之后。

~~~text
算完再截断    草稿 GPU 算 13 行 → 留 4 个候选 → 9B 最多验 5 行
组批前选 K    草稿 GPU 算  5 行 → 留 4 个候选 → 9B 最多验 5 行
~~~

两条路径的目标模型工作量可以相同，草稿模型却相差 8 行。缩短输入块也可能改变草稿预测，所以还要测实际接受量。

核心改动示意，以下仅用于启用自适应的普通 DFlash 路径。

~~~cpp
// server-context.cpp：只在有预算的新起草轮执行
dp.n_max = std::min(n_draft_max, controller.choose());

// common/speculative.cpp：在 draft() 构造输入块之前
const int32_t n_draft = dp.n_max > 0
    ? std::min(params.n_max, dp.n_max)
    : params.n_max;
const int32_t n_block_tokens = n_draft + 1;
~~~

[dp.n_max](./llama.cpp/common/speculative.h#L65) 默认 -1 表示不覆盖。全局 params.n_max 仍受模型块长约束，并参与[循环状态快照容量计算](./llama.cpp/common/common.h#L423)。不能把全局容量当作每轮变量改写。

### 调度器学什么？

拟在 `common/spec-adaptive.h` 实现每请求独立的控制器。每档保留最近 8 个有效轮，比较 **1000 × 总提交 token 数 ÷ 总耗时毫秒**。

| K | 实际提交 | 整轮耗时 | 速度（示例） |
|---:|---:|---:|---:|
| 4 | 4 | 45 ms | 88.9 tk/s |
| 8 | 5 | 65 ms | 76.9 tk/s |

第二轮多提交了一个 token，但增加的计算时间更长，所以这里选 4。初始从 4 开始，在合法的 2、4、6、8、12、15 档中少量试探。新档连续两轮快至少 5% 才切换，避免一次波动触发变档。完整耗时包括草稿、验证、缓存更新和必要重放。

**第一次调试只验证一件事。** 让 K 交替取 4、8，在预算充足时检查草稿输入是否交替为 5、9 行。确认工作量真的改变后，再接自动调度。

## 4. 9B 哪部分在 GPU 上并行？

打开 [server-context.cpp 第 4696 行](./llama.cpp/tools/server/server-context.cpp#L4696) 看目标模型前向入口，再看 [src/models/qwen35.cpp 的计算图](./llama.cpp/src/models/qwen35.cpp#L179)。

把输入特征理解为矩阵 X，每行代表一个位置。以线性投影为例，多个位置共用权重 W，GPU 可以把多次向量计算组织成一次矩阵运算，沿位置和输出通道分工，并有机会复用权重数据。

~~~text
逐位置计算           批量计算
x₀ × W               ┌ x₀ ┐
x₁ × W               │ x₁ │ × W
x₂ × W               └ x₂ ┘
~~~

Qwen3.5 还包含注意力和循环状态更新，仍有因果依赖。不能给每个未来 token 开一个 CPU 线程独立生成。我们复用现有 CUDA 算子，用 A 改变矩阵包含的位置数。**K 是任务规模，和 CUDA 线程数没有一一对应关系。**

## 5. 改造 B：减少无效的 GPU 投影和显存写入

KV 缓存保存后续注意力计算要复用的键和值。读下面三处就能看出哪里可能浪费。

1. [server-context.cpp 第 4761 行](./llama.cpp/tools/server/server-context.cpp#L4761) 在确认候选之前，调用 common_speculative_process() 处理目标特征。
2. [common/speculative.cpp 第 1269 行](./llama.cpp/common/speculative.cpp#L1269) 将特征行号加入 batch_inject。[src/models/dflash.cpp 第 399–422 行](./llama.cpp/src/models/dflash.cpp#L399) 对这些行做 K、V 投影，并调用 store_inject_kv() 写缓存。
3. [server-context.cpp 第 4957 行](./llama.cpp/tools/server/server-context.cpp#L4957) 才确定接受前缀。此时错误后缀可能已做完投影并写入显存。

### 从先算后删改为先筛后算

~~~text
原版    9B 验证前向 → 给 L a b c d 做投影并写缓存 → 判定只保留 L a b
拟改    9B 验证前向 → 判定只保留 L a b → 给 L a b 做投影并写缓存
~~~

这个例子省掉了 c、d 两行的草稿侧工作。x 是刚预测出的纠正词，下一轮才会作为输入，不能把 c 的特征当作 x 的特征。9B 已完成的验证前向也不会因此减少。

**实现分两步。** 在原调用处为符合条件的验证批记录行索引、位置和批次编号，确认设备特征仍可读取后暂缓注入。接受长度确定后，在下次目标前向覆盖特征之前，把锚点和连续接受的行交给原注入逻辑。

| 场景 | 处理方式 |
|---|---|
| 提示词预填充 | 照常注入全部有效提示词特征 |
| 全拒 / 全收 | 只注入锚点 / 注入全部输入行 |
| [恢复检查点并重放](./llama.cpp/tools/server/server-context.cpp#L4977) | 丢弃旧特征记录，重放沿用原路径。A 的计时继续，最后只结算一次 |
| 跨微批、特征寿命不确定 | 在暂缓之前回退到原版，不跨批保存临时视图 |

先固定 K，比较下一轮草稿、缓存位置、完整输出 ID 和整轮耗时。延后注入可能增加等待，只有实际用时下降才说明改动有效。

## 6. 你的硬件决定哪些地方值得继续优化

**RTX 4060 Laptop，8 GB 显存。** 先用单槽、上下文 2048、逻辑批次 256、微批 64。重点看 [llama-context.cpp 第 1730 行](./llama.cpp/src/llama-context.cpp#L1730)。特征缓冲按逻辑批次分配，8 层 × 4096 维 × FP32 时，逻辑批次从 2048 降到 256，该项理论容量由 256 MiB 降为 32 MiB。减小 K 影响每轮实际计算量，减小逻辑批次影响这里的预分配容量，两者分开测。

**i7-13650HX，6P+8E，单条 16 GB 内存。** 若采样确实耗时，按数据所在位置选择下列一种方法。

| 分数在哪里 | 看哪个文件 | 具体并行什么 |
|---|---|---|
| CPU 已有完整词表 | [common/sampling.cpp · set_logits()](./llama.cpp/common/sampling.cpp#L134) 和 [逐位置验证循环](./llama.cpp/common/sampling.cpp#L698) | 同一行 248320 个分数按连续区间分给 OpenMP 线程，块内用 SIMD 找局部最大值，再合并分数和全局下标。复用并行区，按顺序检查每行，首错即停 |
| GPU 上仍是一整行长词表 | [ggml/src/ggml-cuda/argmax.cu](./llama.cpp/ggml/src/ggml-cuda/argmax.cu#L86) | 原版每行一个线程块。可试多个块各扫一段，再第二次归约得到整行最佳 ID。把两次启动开销都算进去 |

CPU 路径先测 1、2、4、6、8 线程。避免并发修改同一采样器。若后端已经返回 ID，或 top-k 已把词表缩成一个候选，就不要再搬回 CPU 做归约。只有能保持原采样语义时才启用快速路径。

**阅读顺序**　先读第 3 节理解怎样改变并行规模，再读第 5 节理解怎样减少无效工作。第 6 节的词表归约只在测到采样瓶颈后开展。
