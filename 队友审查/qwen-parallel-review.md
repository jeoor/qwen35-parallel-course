# Qwen3.5-9B 并行课程项目：独立实测与评审意见

评审日期：2026-12-20  
对象：<https://github.com/jeoor/qwen35-parallel-course>，项目提交 `caa1ffbfd36b`，子模块 `llama.cpp` 提交 `2b9b205d520`（基线 `d525f61eb8e`）。

## 1. 结论先行

**项目能干净编译、能运行，7 种搜索配置的 4512 个分支自测全部通过，默认 32K 上下文配置也能在这块 8 GB 显卡上启动。** 在本次同机实测中，推荐配置相对普通 CUDA 的 Decode TPS 提升为：技术解释 2.05×、中文 1.83×、数学 2.28×、复制 4.55×、改写 4.89×；改为整请求墙钟时间后为 2.01×、1.78×、2.06×、2.61×、3.06×。所以“大多数学术/重复型任务达到 2 倍以上”是真的，但中文题没到 2×，端到端加速也小于 Decode TPS 加速。

**但把 2 倍归功于团队的 MPI/OpenMP 方案是不准确的。** 只打开上游已有的 DFlash 投机解码（固定 K=8、贪心），本次改造版就已达 1.79×～3.73×；在独立构建的干净上游 `d525f61` 上，DFlash 单独也达 1.49×～3.23×。自主改动的真实增益是：GPU 贪心验证在 DFlash 基础上加约 1%～7%；Q4_K 行分块与 gate/up+SwiGLU 融合再加约 0～5%；CPU/GPU 重叠搜索叠加到同一套完整配置上，只对复制、改写分别再加约 21%、25%，对技术、中文、数学则约 -1%、-6%、-2%。

**总体评价：想法有价值、工程量大，但这更像“系统集成 + 高复用文本专项加速”，不是已经证明的通用 2× 自研并行算法。** 当前最需要改的是汇报口径、公平基线、统计强度和几处正确性风险；不建议把“启用成熟 DFlash 得到的 2×”放在第一卖点。

## 2. 我实际跑的环境与步骤

| 项目 | 本次环境 |
|---|---|
| CPU / 内存 | Intel Core i7-12800HX，24 逻辑处理器 / 15.7 GB；作者记录为 i7-13650HX、20 线程 |
| GPU / 驱动 | NVIDIA GeForce RTX 4060 Laptop 8 GB，驱动 616.92，CUDA Toolkit 13.4.92 |
| 工具链 | MSVC 19.44.35214，CMake 3.31.6，Visual Studio 17 2022 生成器，Intel oneAPI MPI |
| 模型 | Qwen3.5-9B-Q4_K_M.gguf，5,680,522,464 字节，SHA256 `03b747…b7e8`；DFlash，765,959,872 字节，SHA256 `56bf9d…35e7`；均与 HF 元数据核对 |
| 构建 | 优化版和上游版均成功；`-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_UI=OFF`；优化版另加 `-DLLAMA_COURSE_MPI=ON` |

**注意绝对值不可直接跨机器比较。** 本机 Decode 速度整体低于仓库记录（如 plain 技术题 38.67 对 41.2 tk/s；完整配置技术题 80.12 对作者融合配对约 112 tk/s）。我的 509 个 GPU 采样中，活动样本（功耗大于 30 W）的中位约为 42 W / 0.94 GHz，而作者保存的 `qwen-final-gpu.csv` 活动样本中位约为 91 W / 2.61 GHz；CPU 型号、电源模式/平台也不同。因此下面主要比较同一时段的配对比值和趋势，同时这也说明作者应记录并锁定功耗/频率状态。

执行的验证：

1. 下载并校验两个 GGUF；独立构建优化版 `build-base/bin/Release` 和干净上游 `build-upstream/bin/Release`。
2. 运行 `LLAMA_COURSE_SEARCH_SELF_TEST=1`：`serial / index / omp / mpi / hybrid / all-serial / overlap` 七种模式全部退出 0，均输出 `course_search 4512 branch results agree with serial reference`。
3. 交错正式复测：7 种配置 × 5 道题 × 3 轮，共 105 次正式请求；每配置每轮预热 3 次，固定 K=8、单槽、`-c 2048`、`-t 4`、贪心。
4. 干净上游二进制复测：`plain / dflash` × 5 题 × 3 轮；另有完整推荐配置 `-c 32768` 启动并生成一次（81.19 tk/s，正常结束）。
5. 单独编译运行 `tests/test-spec-adaptive.cpp`，输出 `spec-adaptive tests passed`；但它**没有注册进 CMake/CTest**，是手工编译才跑起来的。

原始数据：[主基准 results.json](runs/main-k8-20261220/results.json)、[汇总 CSV](runs/main-k8-20261220/live_summary.csv)、[逐轮差异](runs/main-k8-20261220/live_differences.json)、[上游基准](runs/upstream-k8-20261220/results.json)、[32K 验证](runs/context32k-20261220/results.json)、[构建与版本记录](provenance.json)。

## 3. 独立实测结果

下表是 `llama.cpp` 报告的 Decode TPS（`predicted_per_second`，不含 prefill），每格为 3 轮中位数，单位 tk/s。`@gpu-both` 表示主模型和 DFlash 草稿都用 GPU 贪心；`@gpu-nmt1-gateup` 是 `qwen-fast.ps1` 默认完整配置对应的开关组合（固定 K=8、MPI 两 worker、每 worker 两 OpenMP 线程、两阶段 Q4_K 行分块、新融合 gate/up+SwiGLU）。

| 模式（宽度固定 K=8） | 技术解释 | 中文生成 | 数学 | 复制 | 改写 |
|---|---:|---:|---:|---:|---:|
| plain（普通 CUDA） | 38.67 | 42.59 | 43.32 | 43.38 | 44.23 |
| dflash（原生投机，无团队开关） | 76.25 | 75.78 | 96.41 | 152.64 | 161.21 |
| overlap（仅 CPU/MPI 搜索，不加载 DFlash） | 36.95 | 39.55 | 32.60 | 140.48 | 167.27 |
| dflash@gpu-both | 79.15 | 77.26 | 101.18 | 175.65 | 169.56 |
| dflash@gpu-nmt1-gateup（无 CPU 搜索） | 81.25 | 78.01 | 101.39 | 185.20 | 183.86 |
| mpi-dflash-fixed@gpu-both（加 CPU 搜索） | 78.90 | 78.23 | 99.04 | 198.60 | 212.91 |
| **mpi-dflash-fixed@gpu-nmt1-gateup（完整推荐）** | **80.12** | **77.83** | **98.57** | **198.62** | **217.11** |

同轮配对后的变化（每轮相对同一轮对照的比值，再取 3 个比值的中位数）：

| 对比（后者 → 前者） | 技术解释 | 中文生成 | 数学 | 复制 | 改写 |
|---|---:|---:|---:|---:|---:|
| DFlash 相对 plain | +97.2% | +78.9% | +122.5% | +272.8% | +273.3% |
| GPU 贪心相对原生 DFlash | +3.4% | +1.4% | +7.2% | +6.7% | +6.2% |
| NMT1+融合相对仅 GPU 贪心 | +2.8% | +5.3% | -0.5% | +4.7% | +2.4% |
| CPU 搜索叠加到完整无搜索配置 | -1.3% | -5.7% | -2.0% | +21.3% | +25.1% |
| 仅 CPU 搜索相对 plain | -4.4% | -3.6% | -21.1% | +243.3% | +287.1% |
| **完整推荐配置相对 plain** | **+105.2%（2.05×）** | **+82.8%（1.83×）** | **+127.5%（2.28×）** | **+354.6%（4.55×）** | **+388.6%（4.89×）** |

补充结果：

- **干净上游基线**：plain 为 39.68 / 43.33 / 42.94 / 45.32 / 45.92 tk/s，原生 DFlash 为 68.60 / 64.38 / 135.30 / 146.48 / 88.91 tk/s。仅 DFlash 就分别为 1.73× / 1.49× / 3.19× / 3.23× / 1.95×。这与仓库自己 `qwen-course-final` 的 2.26× / 2.04× / 4.62× / 4.96×（其表还包括复制/改写对应的 math 不在表内）方向一致：**2× 以上首先来自上游投机解码，而非团队首创。**
- 改造版的 `dflash`（未开任何团队 env 开关）在我们这次运行中比干净上游 DFlash 又快约 8%～17%。源码显示贪心快路径 `fast_greedy` 默认生效，因此“原版基线”到底是上游提交还是改造版 plain 路径，必须说清楚；两者在 DFlash 场景并不完全等价。
- **端到端墙钟**（plain 中位耗时 ÷ 推荐配置中位耗时）为 2.01× / 1.78× / 2.06× / 2.61× / 3.06×，均低于 Decode TPS 的倍率；中文题两端都不到 2×。首 token 延迟从 plain 的 121 / 123 / 123 / 881 / 554 ms 变为推荐的 132 / 136 / 186 / 1296 / 891 ms（技术/中文/数学/复制/改写），投机和搜索初始化会增加 TTFT。
- 默认 `-c 32768` 的完整配置单独运行成功，技术题 81.19 tk/s（与 2048 的近 80～81 一致），说明当前 8 GB 配置可加载；但这只是一个短 prompt 冒烟。

## 4. 优化方案到底好不好

### 做得好的

1. **问题切口有真实价值**：在 GPU 验证候选/起草时，让空闲的 CPU 对当前请求做后缀匹配，重叠通信和计算，把长文本复制/改写变成候选复用问题。这是贴合“并行计算”的自主设计，不是单纯调 llama.cpp 参数。
2. **实验意识总体比普通课程作业强**：保留失败实验（三阶段流水线、L2 预取、更多 K、2 warp、Q4_K 16 行分块旧版导致输出变化等）；包含 `all-serial` 对照、同步/重叠、token ID/停止原因、副本对比、GPU 时间线、回退路径与自测；并主动写了“输出不逐 Token 一致”的限制。
3. **工程细节有亮点**：自适应 K 以实际提交 token/整轮墙钟计时而非只看接受率；无效/不完整轮不学习；checkpoint 回滚时清理预搜索结果；MPI 查询只传 Token ID，带 epoch/round 校验；不满足条件时回退原路径。
4. **CUDA 方向有真正自主实现**：Q4_K small-batch 行分块/发射界、gate/up+SwiGLU 融合、CUDA 批量 argmax、Granite 40 专家 warp 内路由融合。Granite 路由融合的 40/40 Token 与停止原因一致、约 +6%～8% 是仓库里最干净、最有说服力的自研成果之一。

### 不够好 / 容易被答辩问住

1. **主叙事归因错误（最重要）**：目前 README/TASKS 的“2 倍以上”主要是 DFlash 原生功能。课程明确写了“不得将启用已有并行功能或重复成熟方案作为主要研究成果”。应把主标题改为类似“高复用文本生成中 CPU 前瞻搜索与 GPU 投机验证的协同”，并把原生 DFlash 放在“强基线/背景能力”，而不是把系统总加速当作团队算法加速。
2. **搜索的收益边界没有被诚实呈现为默认策略**：正式仓库的 `mpi-dflash`（自适应）四题是 67.5 / 70.67 / 174.72 / 137.09，对原生 DFlash 92.95 / 85.47 / 191.22 / 206.98 是 20/20 轮都更慢。我的独立配对复测也表明：固定 K=8 下把搜索加到完整配置，低命中题反而 -1%～-6%，只有复制/改写 +21%～+25%。同时 `qwen-search-overhead` 声称无命中任务也能快 2.8%～4.3%，本次同条件交错没有复现（我测到持平略降），很难仅用“重叠搜索”解释，可能是时钟/功耗或 MPI 启动状态影响，不宜当作主要证据。
3. **并行计算课程最需要的“扩展性/效率”证据不足**：没有 MPI 进程数、每进程 OpenMP 线程数、K、提示词长度的系统扩展曲线；没有把通信字节、worker 最大耗时、暴露等待汇总成并行效率；`qwen-course-clean` 只是 K=4、每格 n=1。仓库里提到的 `omp / index / mpi / hybrid / all-serial / overlap` 多组只有一次短测或散落在日志里。
4. **统计强度偏弱**：很多结论 n=1、n=2、n=3；正式主表虽 n=5 且轮换顺序，但无置信区间/效应量分布；同方向 n=5 的符号检验也只有 p≈0.0625。存在电池供电下基线降频的记录（作者自己也说明那轮作废）。需要锁电源/性能模式、记录温度/频率/功耗、至少 7～9 轮交错或配对 bootstrap。
5. **输出质量验收不够**：仓库正式 100 次全部是固定长度截断（stop=limit），且完整 Token 与 plain 一致只有 DFlash 5/20、重叠搜索 15/20、混合 10/20；只有复制/改写做了规则检查，技术解释/中文没有评分。我的 3 轮复测中，所有投机/优化变体彼此 Token 完全一致，说明这些开关没改动 DFlash 的结果；但它们相对 plain 仍在技术、中文、改写上不同。另一方面样本里改写题 DFlash/完整版给出正确代码前缀 3/3，plain 反而跑题 0/3；复制题 plain 自己就把 Record 13 写成 `where=1`，所有模式相同，说明小样本规则检查很容易受模型自身波动影响。结论应是“本样本未见质量下降，甚至改写更好；但不能宣称逐 Token 等价或全面质量已验收”，需要更大题集、自然 EOS、人工/LLM 评分和标准答案核验。
6. **默认/可复现性不完整**：`qwen-fast.ps1` 写死 `D:\AI\Models\...`，target 来自 `smoke-9931.json` 的旧绝对路径；`build/qwen-course-final/source-overlay.zip`、状态记录中引用的源码快照不在提交中；README 的构建工具版本写成 VS 18 / CUDA 13.5，而仓库环境是 VS 2022 / CUDA 13.4；默认 CMake `LLAMA_COURSE_MPI=OFF`，搜索整套功能必须额外加开关并靠 10 余个环境变量启用；`-Plain` 也没有禁用默认 `fast_greedy`，不严格等于原版。

## 5. 静态代码审查发现（按优先级）

这些是独立代码评审的确定性问题，**不等同于本次运行已经复现**。本次测的是 sm89/RTX 4060，下列 Hopper PDL 项不会在它上面触发。

1. **[高 / 仅 Hopper+ PDL] 新融合 Q4_K gate/up 核缺 PDL 同步。** `llama.cpp/ggml/src/ggml-cuda/mmq-few.cu:976` 起的专用融合核没有通用核在 824/853/913 行使用的 `ggml_cuda_pdl_sync()/ggml_cuda_pdl_lc()`；而它在 1835/1844 行紧跟 quantize 核启动。CUDA≥12.3、PTX≥9.0（Hopper/Blackwell）且 PDL 默认开启时，后一个核可能提前读尚未写完的激活，产生非确定错误。当前 Ada 编译 `__CUDA_ARCH__=890 < HOPPER` 不启用，不影响本次结果；要覆盖更大显卡或答辩机器必须补同步与 PDL 开/关测试。
2. **[高 / API 语义] `fast_greedy` 只看参数，不验证采样器链末尾真是 greedy。** `llama.cpp/common/sampling.cpp:433-482` 的判断把 top_p/typical 等列为“兼容”，但请求若自定义 `samplers:["top_p"]`、同时 `temp=0, top_k=1`，上游实际会经过概率采样链，改造路径却直接取 raw argmax/backend argmax。并且并列最大 logit 的 tie-break 与 `std::sort` 链不保证相同。自定义 API 调用分布可能被静默改变；默认 `temp=0, top_k=1` 简单请求通常无影响。建议增加“实际采样链等价于纯 greedy”条件，或只在明确白名单请求上用快路径，并补随机 logits/并列/全排列表测试。
3. **[中] 融合谓词少了通用路径的保护条件。** `mmq-few.cu:1965-2015` 的新 `ggml_cuda_should_fuse_mul_mat_q_few` 未排除 gate/up 上存在 per-matrix scale、hint、不同 prec、bad-padding 等情况；通用 `mm.cu` 的 scale 核可能被绕过，特殊图会算错。建议复用通用 `should_fuse_mul_mat_q` 的全部公共约束，并加 scaled Q4_K、非常量权重、不同精度/行数的 backend 数值测试。
4. **[中] 分支上限与默认 NGRAM 宽度不一致。** `course-search.cpp:20-25,312` 硬编码 `branches=16`、`max_draft=15`，`draft.size() >= 16` 直接不启用重叠；而 ngram-simple `size_m` 默认 48，若不截断可一次返回 ≥16 个候选，多分支前瞻就静默失效，退回无状态 propose。默认 qwen-fast K=8 不会触发，但 K=15 以上的实验结论会失真，需要截断/参数化并单测宽度 0/8/15/16/48。
5. **[中] 测试与鲁棒性缺口。** `tests/test-spec-adaptive.cpp` 没注册进 CMake/CTest；`course_search::self_test` 的 expected 也调用同一份 `scan`，只是各模式互相对照、非独立暴力参考。MPI 只有 epoch/round 校验，没有超时/取消/重启恢复；`MPI_Waitall` 在异常 worker 上可能卡死。还需覆盖 EOS/提前停止、取消、窄 `n_ubatch` 切分、K 与实际 draft 长度不一致、checkpoint 恢复、跨 16 token 匹配、PDL 开关与多 rank 自测。
6. **[注意] `spec_adaptive` 的学习用计划宽度 k，而实际草稿可能被历史长度/DFlash 块截短。** 多槽时各槽共享批次等待也会污染以本轮墙钟算的分数；虽然只在可选自适应路径触发，当前默认固定 K=8 不受影响。

## 6. 给项目组的建议（按投入产出排序）

1. **重写摘要和答辩主线（立刻做）**：把“2×”拆成三层报告：①系统总加速：plain → DFlash，标为上游已有能力；②团队增量：在同为固定 K=8 的 DFlash 基线上，GPU greedy/CUDA 小核/重叠搜索各自贡献多少；③只在自研部分宣称创新。不要把系统总倍率写成“我们的 MPI/OpenMP 加速”。
2. **把“什么时候用搜索”做成真正的贡献**：题面数据已经说明它是高复用专项，不是普适加速。设计一个低开销的提示词/命中率自适应策略：前几轮或 prompt 结构判断命中低就只走 DFlash 或普通解码，命中高才启用 MPI/OpenMP overlap；最终默认应至少不慢于纯 DFlash。报告“适用边界、负收益、自动选择准确率/回退成本”，比硬开全部开关更有研究价值，也更贴合课程“适用范围与局限性”。
3. **补齐最小但可信的并行实验矩阵**：固定总搜索线程数，测 1（serial）、进程内 4 OpenMP、2 MPI×2 OpenMP、4 MPI×1，以及 2/3/4 ranks；K=4/8/12/16；短/中/长 prompt。报告搜索加速比 S、并行效率 E=S/线程数、每轮 bytes、worker_max、exposed_wait、端到端总时间，而不只是 TPS。再加自适应关闭/开启的严格同 K 分解，消除原先自适应与搜索的混淆。
4. **把测试做硬再外推**：修掉上面 PDL / fast_greedy / 融合谓词三项；把 spec-adaptive、course-search、CUDA 数值测试全部接入 CTest；在 Hopper/Blackwell 至少开 PDL 对比。题集扩到自然 EOS、多答案/代码单测/人工复核，保留原始输出；把“token 不一致但任务质量未降”逐例归因。至少 n≥9 轮配对并报告均值/中位数/CI，接电源、用性能模式、记录 clocks/power/temperature。
5. **交付整理**：让 `qwen-fast.ps1` 支持 `-Model/-Draft/-Server` 或相对路径，不再写死 `D:`；补入实际 `source-overlay.zip`/源码快照并去掉 `.gitignore` 导致的缺失；在 README 第一屏把“上游已有 DFlash”和“本题自研贡献”分表列出。若课程报告篇幅有限，Granite 40 专家路由融合可作为独立、干净的 CUDA 优化章节；Qwen 混合搜索则诚实呈现为“高复用文本场景的 MPI+OpenMP 协同，低命中负收益”的探索性案例。

**一句话建议：方案值得继续，但请把标题从“我们让推理快了 2 倍”改成“在强 DFlash 基线上，我们用 MPI+OpenMP 重叠搜索把高复用文本再提速多少，以及何时不该用”；同时修好正确性边角，补上扩展性和统计证据。**

## 7. 证据索引

- [原始仓库项目](https://github.com/jeoor/qwen35-parallel-course)、[优化方案](https://github.com/jeoor/qwen35-parallel-course/blob/main/%E4%BC%98%E5%8C%96%E6%96%B9%E6%A1%88.md)、[实验进度](https://github.com/jeoor/qwen35-parallel-course/blob/main/TASKS.md)、[bench-qwen.py](https://github.com/jeoor/qwen35-parallel-course/blob/main/bench-qwen.py)
- 我的基准原始数据：[主基准](runs/main-k8-20261220/results.json)、[主基准配对摘要](runs/main-k8-20261220/live_summary.csv)、[配对效应输出](runs/main-k8-effects.txt)、[上游基线](runs/upstream-k8-20261220/results.json)、[32K 冒烟](runs/context32k-20261220/results.json)、[GPU 采样 CSV](runs/gpu-during-main.csv)、[自测日志](selftest-logs/)、[版本与哈希](provenance.json)
- 仓库自带对照：[qwen-course-final/summary.csv](../qwen35-parallel-course/build/qwen-course-final/summary.csv)、[qwen-course-clean/summary.csv](../qwen35-parallel-course/build/qwen-course-clean/summary.csv)、[qwen-search-overhead/results.json](../qwen35-parallel-course/build/qwen-search-overhead/results.json)、[原始 qwen-final-gpu.csv 快照](runs/original-qwen-final-gpu.csv)
- 本次构建日志：[优化版](../audit/build-msbuild.log)、[上游版](../audit/build-upstream.log)；本地复现脚本：[bench_qwen_local.py](bench_qwen_local.py)、[summarize_live.py](summarize_live.py)、[compare_effects.py](compare_effects.py)
