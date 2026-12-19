# TASKS · 优化进度与课程交付计划

[优化方案](./优化方案.md) · [实验卡](./实验卡.md) · [源码改造说明](./代码改造说明.md) · [课程任务书](./《并行计算》课程期末大作业.md)

**当前目标**　在同一模型的对照中提高单请求解码速度，并保证输出质量不明显下降。正式结论以原始数据和完整请求为准，100 tk/s 仅作挑战参考。

**当前主线**　Qwen3.5-9B 单请求混合并行。Granite MoE 路由融合保留为独立对照和既有成果。

## 普通生成后续优化

普通生成以技术解释和中文、英文问答为主。三个配置均使用固定 K=8 的 MPI/OpenMP 搜索与 DFlash，同一 Qwen3.5-9B 权重，三次配对重复。下表为 Decode TPS 中位数。加速百分比按同轮吞吐比的中位数计算。

| 普通生成 | CPU 贪心 | 主模型 GPU 贪心 | 主模型与草稿均用 GPU 贪心 | 主模型 GPU 相对 CPU |
|---|---:|---:|---:|---:|
| 技术解释 | 99.24 | 104.16 | 104.95 | +4.6% |
| 中文并行实验说明 | 91.07 | 94.97 | 95.73 | +4.3% |
| 中文网络设备解释 | 58.63 | 60.62 | 61.10 | +3.4% |
| 英文 I/O 解释 | 79.04 | 82.30 | 83.19 | +3.9% |

在 Qwen 的普通局部回滚轮中，跳过采样器深拷贝。三轮对照中，只去掉拷贝使两题中位数从 100.91、92.09 提升至 103.40、94.61 tk/s。CPU 参考、自研 CPU 快路径的成对输出和停止原因一致。

CUDA 路径用线程块归约词表的不同区间，再归约各区间最大值。并列分数选最小索引。GPU 归约在 90 行边界测试中均与 CPU 一致。主模型 GPU 路径与同配置 CPU 贪心的 Token ID 和停止原因一致 12/12 次，双侧 GPU 路径为 12/12 次。CUDA 路径通过显式开关启用。

Nsight Systems 的独立中文生成采集中，设备到主机的总传输量为 539.00 MiB 和 63.47 MiB。采集包含启动过程及单次请求，性能比较使用无剖析器的配对结果。 [CUDA 时间线与传输统计](./build/qwen-verify-gpu-profile/transfer-summary.json)

Nsight Compute 返回 `ERR_NVGPUCTRPERM`。当前没有直接观测 DRAM 带宽或 SM 占用，普通生成仍随草稿接受率明显变化。

[配对结果](./build/qwen-greedy-confirmed/paired-quality.json) · [普通生成原始输出](./build/qwen-greedy-confirmed/results.json) · [采样器消融](./build/qwen-sampler-clone-paired/paired-quality.json) · [源码快照](./build/qwen-greedy-confirmed/source-overlay.zip)

### RTX 4060 Laptop 小批量 Q4_K CUDA 试验

K=8、模型与贪心验证配置固定。三阶段方案增加一个异步权重搬运阶段，L2 方案保持两阶段并提示预取 128 B。速度为三轮中位数，变化为同轮速度比的中位数。

| 内核 | 普通生成 | 对照 tk/s | 试验 tk/s | 配对变化 | Token 与停止原因一致 |
|---|---|---:|---:|---:|---:|
| 三阶段 | 技术解释 | 105.58 | 103.55 | -1.92% | 3/3 |
| 三阶段 | 中文实验说明 | 95.47 | 94.62 | -0.90% | 3/3 |
| 三阶段 | 中文网络设备 | 61.12 | 60.32 | -1.31% | 3/3 |
| 三阶段 | 英文 I/O | 83.20 | 82.24 | -0.84% | 3/3 |
| L2 预取 | 技术解释 | 105.51 | 104.94 | -0.54% | 3/3 |
| L2 预取 | 中文网络设备 | 61.00 | 61.06 | 约 0% | 3/3 |

Nsight 的同形状 Q4_K 主内核各执行 9,180 次。三阶段方案将每块动态共享内存从 36 KiB 增至 54 KiB，平均耗时从 90.66 微秒增至 94.43 微秒。资源用量和耗时来自剖析，端到端吞吐来自独立的无剖析器实验。两种试验均未带来稳定提速。默认保留两阶段流水线和原有 L2 读取策略。

[三阶段配对](./build/qwen-mmq-pipeline3-paired/paired-quality.json) · [三阶段内核](./build/qwen-mmq-pipeline3-profile/q4-kernel-summary.json) · [L2 配对](./build/qwen-mmq-l2-paired/paired-quality.json) [L2 实际内核](./build/qwen-mmq-l2-profile/q4-kernel-summary.json)

### 验证批次宽度初筛

固定其他参数，在普通生成上比较 K=4、6、8、10、12，每组单次。中文网络题 K=4 从 K=8 的 61.33 提到 69.78 tk/s，拒绝候选从 779 降至 280，输出 Token 有差异。技术解释在 K=4 从 105.61 降至 85.86 tk/s。短批次的收益取决于接受率和 GPU 验证成本。

K=4 与 K=8 的四道短题对照见质量记录。默认保留 K=8。继续验证自适应批次时同时检查完整答案，并使用同题的端到端耗时和实际提交 Token 数评价收益。

[宽度初筛](./build/qwen-verification-width-20261219-181239/width-summary.csv) · [K=4 与 K=8 质量复核](./build/qwen-verification-width-20261219-181239/quality-review.json)

### Q4_K 行分块、Q6_K 行分块与自适应宽度复核

继续在固定 K=8、GPU 贪心验证和同一构建下做配对测试。Q4_K 强制 16 行分块改变了多数题的输出序列，且不同题速度有增有减；四题逐 Token 一致为 0/3。Q6_K 32 行分块输出一致 12/12，但四题吞吐约低 0.1%～0.4%，没有稳定收益。两档 K=4/8 自适应以及增加预热/探索轮数的版本都未能超过固定 K=8。默认配置保持固定 K=8，不启用上述试验开关。

| 试验 | 设置 | 结果 |
|---|---|---|
| Q4_K 16 行分块（旧 2 级 K 分块） | `GGML_CUDA_COURSE_MMQ_NMT1`，3 轮 | 技术解释 109.2→98.3，中文网络 63.2→73.2，输出变化 |
| Q6_K 32 行分块 | `GGML_CUDA_COURSE_MMQ_Q6K_TALL`，3 轮 | 输出一致，吞吐约 -0.2%～-0.4% |
| 两档自适应 | K=4/8，探索 1 或 2 轮，带/不带预热 | 技术解释约 88～93，低于固定 K=8 的约 109；输出变化 |
| 搜索路径对照 | DFlash 单独 vs MPI/OpenMP 搜索+DFlash，2 轮 | 搜索路径四题快约 2.8%～4.3%，输出一致；普通任务搜索命中为 0 |

[NMT1 配对](./build/qwen-mmq-nmt1-paired/results.json) · [Q6_K 配对](./build/qwen-mmq-q6tall-paired/results.json) · [自适应 A48](./build/qwen-a48-paired/results.json) · [搜索路径对照](./build/qwen-search-overhead/results.json)

### Q4_K/Q5_K 16 行分块与 3 块驻留优化

进一步定位到上一轮 Q4_K 16 行分块输出变化的原因：NMT1 会让 `mmq_few_nunits_stage` 从 1 变成 2，改变 K 分块阶段。把 Q4_K 和 Q5_K 的 `ncg=2`、`nmt=1` 固定为 1 级后，输出恢复一致。随后给这两个内核设置每 SM 至少 3 块驻留的 `__launch_bounds__`，编译器把寄存器从 201 压到 163，且无栈或局部内存溢出。4 块版本寄存器降到 128 但出现 8 字节栈溢出，四题慢约 1.6%～3.0%，已回退到 3 块。Q5_K 也采用相同配置，两轮初筛四题约提升 0.64%～1.64%。

最终构建用固定 K=8、GPU 贪心和三轮配对测试，四题完整 Token ID 与停止原因一致 12/12；numeric、math、copy、rewrite 额外 8/8 一致。技术解释 109.51→110.48 tk/s，中文实验说明 99.38→99.79，中文网络设备 63.30→63.68，英文 I/O 85.82→86.30；同轮速度比中位数总体约 +0.63%。该优化已接入 `qwen-fast.ps1` 的非 `-Plain` 路径，通过 `GGML_CUDA_COURSE_MMQ_NMT1=1` 启用；`-Plain` 对照保持原样。

[最终 3 块配对](./build/qwen-q45k-lb3-final-paired/results.json) · [4 块回退对照](./build/qwen-q4k-lb4-paired/results.json) · [额外质量题配对](./build/qwen-q45k-lb3-extra-paired/results.json)

### 继续排查结构性与带宽受限优化

达到上述占用率优化后，继续尝试了五种结构改动，都没有超过固定 K=8 的默认配置。Q6_K 两阶段流水线把寄存器从 171 降到 159，输出一致，但四题同轮速度比中位数仅 +0.21%，且有正有负。把仓库已有的 gate/up/GLU 融合 MMQ 放开给 `mmq-few` 路径后，单轮目标计算约从 25.0 毫秒降到 24.8 毫秒，但改变了三题的输出序列，四题速度约从 -6.1% 到 +12.7%，不能作为稳定默认。把 `MMQ_FEW_NWARPS` 从 4 改成 2 后，技术解释从约 110 降到 75 tk/s。按行数阈值只对部分 Q4_K/Q5_K 矩阵启用 16 行分块，也不如全量启用。关闭 Q6_K 的 `mmq-few` 而改用常规 MMQ，技术解释从约 111 降到 95 tk/s。

这些试验均已从源码撤销，默认配置仍为固定 K=8、Q4_K/Q5_K 16 行分块加 3 块驻留、MPI/OpenMP 搜索和双侧 GPU 贪心。`course_profile` 单轮计时显示，目标模型约 24.7～25.9 毫秒，草稿约 7.6～8.1 毫秒，注入和提交约 1.4 毫秒；当前瓶颈主要是目标模型的权重读取带宽，而不是主机端空等。

[Q6_K 两阶段](./build/qwen-q6s2-paired/results.json) · [gate/up 融合](./build/qwen-fuse-mmq-few-paired/results.json) · [2 warp](./build/qwen-nwarps2-paired/results.json) · [按行数阈值](./build/qwen-nmt1-threshold-paired/results.json) · [常规 MMQ 对照](./build/qwen-noq6few-paired/results.json)

### 自研 Q4_K 小批量 gate/up + SwiGLU 融合内核

重新实现了一个专用的 `mmq-few` 融合内核，而不是启用已有的常规 MMQ 融合路径。Q4_K 的 up、gate 两路权重共享同一份激活片段，并使用双环加载，在核函数内直接计算 SwiGLU；省去 gate/up 中间张量的写回和一次内核启动。融合由 CUDA graph 阶段识别，默认只对小批量、Q4_K、8 列以上 16 列以内的路径生效，需要同时开启 `GGML_CUDA_COURSE_MMQ_NMT1=1` 和 `GGML_CUDA_COURSE_FUSE_GATE_UP=1`。`qwen-fast.ps1` 的非 `-Plain` 路径已默认开启。内核寄存器 226、无栈和局部内存溢出，共享内存从单路的 18 KiB 增至两路的 36 KiB。

融合后的充分预热配对测试中，技术解释 111.48→112.03，中文实验说明 100.13→101.84，中文网络设备 64.14→64.70，英文 I/O 86.97→87.85 tk/s，单轮提速中位数约 +1.1%，四题完整 Token ID 与停止原因 8/8 一致；numeric、math、copy、rewrite 额外 4/4 一致。源码在 [mmq-few.cu](./llama.cpp/ggml/src/ggml-cuda/mmq-few.cu) 和 [fusion.cu](./llama.cpp/ggml/src/ggml-cuda/fusion.cu)，分支提交 `2b9b205d5`。

后续 3 轮复测时笔记本切到电池供电，GPU 功率限制约 55 W 并触发降频，基线本身从约 110 降到约 85 tk/s，因此这轮数据不作为最终性能结论；需要接电源后再做一次三轮复测。已用开启融合的新 `qwen-fast.ps1` 做启动和简单聊天冒烟测试，服务就绪，`n_ctx=32768`，回复为 `OK`。

[融合初测配对](./build/qwen-gate-up-paired/results.json) · [融合额外质量题](./build/qwen-gate-up-extra-paired/results.json) · [电池状态复测](./build/qwen-gate-up-paired2/results.json)

## Qwen 混合并行验收进度

MPI 分片、OpenMP 局部归约、CPU 前瞻搜索、CUDA 目标验证和 Q4_K 激活寄存器复用已完成集成。4,512 个分支结果在各搜索模式下与单线程结果一致。服务端用同一 Qwen3.5-9B 权重、贪心采样、单槽和统一参数完成 100 次正式计时请求。

| 请求 | 普通 CUDA | 激活复用 | 固定 K=8 DFlash | 混合搜索与 GPU 验证 | 混合搜索与自适应 DFlash |
|---|---:|---:|---:|---:|---:|
| 技术解释 | 41.2 | 41.71 | 92.95 | 41.55 | 67.5 |
| 长文复制 | 41.35 | 40.87 | 191.22 | 173.21 | 174.72 |
| 代码改写 | 41.73 | 41.65 | 206.98 | 210.88 | 137.09 |
| 中文生成 | 41.97 | 41.77 | 85.47 | 41.29 | 70.67 |

表内为五次中位数，单位 tk/s。固定 DFlash 是上游对照。混合搜索使用 MPI 两个 CPU 工作进程，每进程两个 OpenMP 线程，另有 GPU 主进程。与普通 CUDA 的完整 Token 和停止原因一致次数分别为激活复用 20/20、固定 DFlash 5/20、混合搜索 15/20、混合搜索与自适应 DFlash 10/20。文本复制和改写比较目标原文，速度结论与文本质量分别记录。

同步全分支和重叠全分支的 K=4 短测具有相同输出。复制题总等待从 1.56 ms 降到 0.64 ms，吞吐差距小于 0.2%。目前按负载选配置，保留普通 CUDA 作为需要逐 Token 一致时的回退。CPU 搜索强命中的复制与改写分别报告。对低命中开放生成，新 CUDA 复用内核未表现出稳定的端到端提升。

[100 次结果](./build/qwen-course-final/summary.csv) · [逐 Token 首差与任务判定](./build/qwen-course-final/analysis.json) · [源码快照](./build/qwen-course-final/source-overlay.zip) · [模型和二进制哈希](./build/qwen-course-final/artifacts.json) · [GPU 采样](./build/qwen-final-gpu.csv)

仍需补齐自动等待预算与候选来源分别调度、更广的正确性回归、线程和进程扩展曲线，以及课程报告和答辩材料。

## 上一阶段 Granite 记录

### 1 当前成果

| 模块 | 实现位置 | 已验证结果 |
|---|---|---|
| A 自适应投机调度与回退 | [common/spec-adaptive.h](./llama.cpp/common/spec-adaptive.h)、[server-context.cpp](./llama.cpp/tools/server/server-context.cpp)、[speculative.cpp](./llama.cpp/common/speculative.cpp) | Qwen 数字续写中，连续全拒后暂停投机；恢复前只验证一个候选。无效候选从 104 降到 11，速度从 32.22 提到 40.93 tk/s；同版本普通 CUDA 为 42.36 tk/s。见 [回退对照](./build/backoff-20261218-221933/results.json) 和 [单候选复测](./build/probe-20261218-222411/results.json)。 |
| B MoE 专家路由 CUDA 融合 | [topk-moe.cu](./llama.cpp/ggml/src/ggml-cuda/topk-moe.cu)、[topk-moe.cuh](./llama.cpp/ggml/src/ggml-cuda/topk-moe.cuh)、[fusion.cu](./llama.cpp/ggml/src/ggml-cuda/fusion.cu) | Granite 40 专家选 8 的路由由单独 softmax/argsort 改为 warp 内融合。三道题单请求 Decode 提升约 5.9%～7.5%，完整 Token ID 一致。见 [融合结果](./build/moe/routing40-warp-checked-20261218-225036/results.json)。 |

### 已完成的实验

- [x] 核对硬件、版本、模型和构建环境。Qwen3.5-9B Q4_K_M 在 4060 Laptop 上使用 CUDA；Qwen 日志确认 33/33 层卸载 GPU。
- [x] 建立 Qwen 单槽基线：普通 CUDA 约 42.3～42.5 tk/s。历史四槽服务 25.77 tk/s 只作旧记录，不作为当前基线。
- [x] 采集 Qwen 和 Granite 的 Nsight 时间线，定位 Decode 中主要的量化矩阵向量乘法及 Granite 原始路由开销。
- [x] 实现 A 的吞吐收益选择、低接受回退、单候选恢复试探和请求级单测；单测通过。
- [x] 实现 B 的 40 专家 warp 内路由融合，保留原排序和平局规则；Nsight 确认新内核实际执行。
- [x] 在同一 Granite 权重上完成四组消融（共 72 次请求）：原版、仅投机、仅融合、两者同开。见 [四组消融](./build/moe/ablation-20261218-225904/results.json)。
- [x] 完成独立质量复核：同一输出设置下检查标准答案题、代码函数行为、长文提取和解释题。仅开融合的逐 Token 与停止原因一致性为 18/18 和 10/10。组合版为 12/18 和 7/10，独立题正确率仍为 10/10。见 [质量测试](./build/moe/quality-20261218-230112/results.json)。

### 正式验收结果

- [x] 完成 8 题 × 4 组 × 5 次，共 160 次请求。仅融合 40/40 逐 Token 与停止原因一致，八道题 Decode TPS 中位数提高约 6.1%～8.4%。仅投机与组合均为 15/40 逐 Token 一致。
- [x] 核查可判分输出。三道题每组共 15 个回答均正确。长文答对后顺带提及旧编号，已修正评分规则。组合版在高重复样本上达到 575.67 tk/s，在多个日常任务上慢于仅融合。
- [x] 完成两道 Qwen 稠密模型兼容性短测，CUDA DLL 切换前后文本、完整 Token ID 与停止原因一致。

[实验冻结清单](./build/moe/formal-20261219-125718/manifest.json) · [160 次原始数据](./build/moe/formal-20261219-125718/results.json) · [统计表](./build/moe/formal-20261219-125718/summary.csv) · [首差记录](./build/moe/formal-20261219-125718/differences.json) · [Qwen 回归](./build/moe/formal-20261219-125718/qwen-regression.json) · [复现 README](./README.md)

### 当前结论

- 主交付应优先采用 **仅 MoE 路由融合**：速度提升稳定，输出与普通 CUDA 的一致性最清楚。
- A 在高重复、草稿高命中负载有显著收益；低命中数字生成时暂时退出投机仍略慢于普通 CUDA，适合作为可选开关和有价值的边界实验。
- 不把 DFlash、前缀缓存注入、OpenMP/SIMD 或 MPI 写成已完成成果；这些内容没有完成当前主线的源码实现与同条件验收。

## 2 待完成工作

### P0　冻结交付配置

- [x] 确定主交付配置为 Granite 仅 MoE 融合，自适应投机为可选项。源码说明和实验卡已同步。
- [x] 冻结源码提交、工作区改动、两套二进制副本、模型 SHA256、运行参数与正式题集。见 [实验清单](./build/moe/formal-20261219-125718/manifest.json) 和 [源码快照](./build/moe/formal-20261219-125718/source-overlay.zip)。
- [ ] 在干净构建目录复跑源码构建，确认仅融合配置实际调用 `topk_moe_softmax_40`，普通 Qwen 路径不误触发 Granite 专用内核。

### P1　补齐正确性与质量边界

- [x] 冻结 8 道全新正式题，与开发请求分开。题集包含数列、中文、代码、数学、长上下文提取、重复文本和技术解释。
- [ ] 对每个可比样本保存完整 Token ID、停止原因、首差位置和输出文本；对开启 A 后的差异样本单独列出并人工判定，不能把差异直接视为质量不变。
- [ ] 补充 CPU 采样/后端采样、不同上下文长度、K 档位和短尾请求的回归；确认上下文、停止符、取消和槽复用的状态清理。
- [ ] 对 MoE 融合补充非 Granite/非 40 专家或不满足条件的回退测试，确认普通 Qwen 输出不受影响。

### P2　正式性能实验与性能归因

- [x] 按实验卡冻结正式题集和重复次数，保存 Decode TPS、首 Token 延迟、TPOT、采样峰值显存、GPU 时钟、温度及功耗。
- [x] 完成四组正式消融和逐题统计，分别展示重复文本与普通负载。
- [ ] 保存至少两组 Nsight 原始轨迹，量化优化前后路由内核、softmax、argsort、专家矩阵乘的耗时；不要只报告微内核时间。
- [ ] 记录适用范围和反例：低接受率下投机可能负收益，融合收益受专家数量、批次和硬件影响。若配置变化低于正常波动，结论写为“无稳定提升”。

### P3　课程交付与答辩

- [ ] 为自主改动添加清晰源码标记和注释，区分上游实现、团队调度器、融合内核和实验脚本。
- [x] 编写 [README](./README.md)，包含环境、构建、开关、复现实验和结果口径。干净构建验证另在 P0 追踪。
- [ ] 汇总原始 CSV/JSON、性能图表、质量差异表和消融表；报告包含瓶颈定位、并行设计、代码实现、负结果、局限和心得。
- [ ] 完成 Word/PDF 技术报告、答辩 PPT；明确四人实际分工和每个人对应的源码/实验证据。
- [ ] 按课程命名规范打包完整源码、报告、PPT、原始数据、许可证和复现说明。

## 3 四人分工

| 成员 | 负责内容 | 验收证据 |
|---|---|---|
| 1 | A 的自适应调度、回退/恢复和单测 | 轨迹单测、Qwen 对照结果、调度边界说明 |
| 2 | B 的 MoE CUDA 路由融合与数值一致性 | 内核源码、Nsight 对比、Granite 融合测试 |
| 3 | 框架集成、开关/回退、构建复现和回归 | 默认配置、兼容性测试、干净构建日志 |
| 4 | 基准、质量复核、Profiling、图表和报告 | 原始数据、质量差异表、性能图表、README |

## 4 证据索引

- Qwen 单槽基线：[bottleneck 结果](./build/bottleneck-20261218-220810/results.json)
- Qwen A 优化前后：[backoff 结果](./build/backoff-20261218-221933/results.json)、[probe 结果](./build/probe-20261218-222411/results.json)
- Granite 原版剖析：[granite-cuda-decode.nsys-rep](./build/moe/granite-cuda-decode.nsys-rep)
- Granite 融合剖析：[granite-routing40-warp-checked-decode.nsys-rep](./build/moe/granite-routing40-warp-checked-decode.nsys-rep)
- Granite 四组消融：[ablation 结果](./build/moe/ablation-20261218-225904/results.json)
- Granite 质量测试：[quality 结果](./build/moe/quality-20261218-230112/results.json)
- 正式实验图：[吞吐消融图](./build/moe/formal-20261219-125718/figure-throughput.svg) · [质量对照图](./build/moe/formal-20261219-125718/figure-quality.svg)
