# 单卡 LLM 推理解码优化

### 多请求扩展实验

从上游重建扩展版时，直接应用 [final-llama.patch](./final-llama.patch) 即可；它已包含最新多请求调度扩展。`pipeline-llama.patch` 是早期 v2 增量记录，已并入主线补丁，不再需要单独应用。已有本工作区修改时无需再应用。扩展策略任选其一启动，切换前先停止上一个服务。

```powershell
.\qwen-fast.cmd -Pipeline native
.\qwen-fast.cmd -Pipeline fixed
.\qwen-fast.cmd -Pipeline adaptive
.\qwen-fast.cmd -Pipeline adaptive-v2 -Ubatch 64
.\qwen-fast.cmd -Pipeline adaptive -Ubatch 256
```

扩展模式使用普通 CUDA、4 槽、总上下文 4096、逻辑批次 256；`-Ubatch` 可选 64、128、256（多请求模式默认 256，单请求默认 64）。`adaptive` 映射到 FIFO 连续块的 `adaptive-v3`，`adaptive-v2` 保留原自适应策略；`-Blocks 1..4` 可覆盖 v3 的块预算（对应环境变量 `LLAMA_COURSE_PREFILL_BLOCKS`）。扩展模式关闭投机解码和 MPI 搜索。省略 `-Pipeline` 保留原单槽启动方式。

实测资源档（单卡 RTX 4060 Laptop，4 并发，三轮交错最终复测；详见 [最终复测](./多请求实验-最终.md)）：

| 用途 | 启动命令 | 4 并发 Decode 吞吐 | 首请求最大间隔 | 最慢 TTFT | c4 逐 Token 一致 |
|---|---|---:|---:|---:|---:|
| 高吞吐（默认） | `-Pipeline adaptive`（即 `-Ubatch 256`） | 52.370 tk/s | 188.880 ms | 1.254 s | 12/12 |
| 低停顿 | `-Pipeline adaptive-v2 -Ubatch 64` | 46.355 tk/s | 149.173 ms | 1.739 s | 12/12 |
| 原生对照 | `-Pipeline native -Ubatch 64` | 48.363 tk/s | 239.857 ms | 1.536 s | 12/12（基准） |

高吞吐档把整个逻辑批次对齐到一个 256-row 微批，`c=4` 相对同档 native（51.622 tk/s、207.043 ms、1.294 s）吞吐 +1.45%、首请求最大间隔 −8.8%、最慢 TTFT −3.1%，三轮 12/12 逐 Token 一致；这是小幅真实改善，不是吞吐突破。低停顿档使用 64-row 微批并保留更小的输出间隔。完整的 Token、流事件时间和服务日志保存在 `build/pipeline-*`。独立运行 `python bench-pipeline.py` 仍使用旧的 64 微批接口；资源扫描使用 [bench-pipeline-sweep.py](./bench-pipeline-sweep.py)。见[多请求实验](./多请求实验.md)。

《并行计算》课程项目。当前主实验使用 Qwen3.5-9B Q4_K_M，研究单请求中的 MPI 分片、OpenMP 搜索、CPU/GPU 协同与 CUDA 验证。Granite 3.1 3B A800M Q4_K_M 的专家路由融合保留为独立实验。

[优化方案](./优化方案.md) · [技术报告](./技术报告.md) · [源码说明](./代码改造说明.md) · [实验卡](./实验卡.md) · [最终审查](./最终审查.md) · [最终验收](./最终验收.md) · [交付进度](./TASKS.md)

从干净上游 `d525f61eb8e29a431dcc4581c58bab40225d1fcb` 复现时，先用 `git -C llama.cpp apply --check ../final-llama.patch` 检查 [源码补丁](./final-llama.patch)，再应用补丁并按下文构建。VS 2026 是本机环境，队友用 VS 2022 和 CUDA 13.4 独立复测过审查前版本。 [独立评审](./队友审查/qwen-parallel-review.md)

## 本地启动

在项目根目录双击 `qwen-fast.cmd`，或在 PowerShell 执行：

~~~powershell
.\qwen-fast.ps1
~~~

服务加载完成后打开 <http://127.0.0.1:9981>。网页聊天和 OpenAI 兼容接口使用模型名 `qwen-fast`，接口地址为 `http://127.0.0.1:9981/v1`。当前终端按 Ctrl+C 停止服务。默认启动 Qwen3.5-9B、DFlash 草稿模型、MPI 两个搜索工作进程和 GPU 批量贪心验证；CPU 线程数 4。

常用选项：

~~~powershell
.\qwen-fast.ps1 -Port 9999    # 换端口
.\qwen-fast.ps1 -Context 32768 # 调整每槽上下文，默认 32768
.\qwen-fast.ps1 -Plain        # 不加载草稿模型，仅普通 CUDA 推理
.\qwen-fast.ps1 -GpuOnly      # 固定 K=8 DFlash 和 CUDA 优化，适合普通问答对照
~~~

在其他电脑上可先设置 `QWEN_COURSE_MODEL`、`QWEN_COURSE_DRAFT` 和 `QWEN_COURSE_MPI_BIN`，分别指向主模型文件、草稿模型文件和 Intel MPI 的 `bin` 目录。启动脚本与 `bench-qwen.py` 共用这些覆盖项。

Qwen3.5-9B 和 DFlash 的 GGUF 元数据都标称最大 262144 Token，但 8 GB 显存无法同时容纳 9B 主模型、DFlash 草稿模型和大上下文的 KV 缓存。实测带 DFlash 时 262144 会在加载阶段显存不足，因此默认使用 32768。脚本允许 `-Context` 设置到 262144，适合更大显存的机器或实验使用；显存不足时请减小该值。

默认 GPU 路径使用 Q4_K 和 Q5_K 小批量内核的 16 行分块与每 SM 3 块驻留优化。RTX 4060 对应的 Ada 路径在符合精度和权重布局条件时还启用 Q4_K gate/up + SwiGLU 小批量融合。课程性能分别记录同构建关闭投机、固定 DFlash、自研 CUDA、再加 MPI/OpenMP 的增量。逐 Token 一致性和负收益按实测题集列出。 [主实验](./TASKS.md#课程主线四组复测)

网页聊天的请求如果只返回空内容或消耗在思考部分，可在请求中加 `"chat_template_kwargs": {"enable_thinking": false}`。命令行测试示例：

~~~powershell
$body = @{ model = 'qwen-fast'; messages = @(@{ role = 'user'; content = 'Reply with exactly: OK' }); max_tokens = 64; temperature = 0; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 6 -Compress
Invoke-RestMethod -Uri 'http://127.0.0.1:9981/v1/chat/completions' -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) | ConvertTo-Json -Depth 6
~~~

也可以像使用已安装的 llama.cpp 那样直接运行本项目的服务器程序，但要先设置搜索和 GPU 采样环境变量。推荐用上面的脚本，它会自动完成这些设置并在退出时清理 MPI 子进程。详细开关见 [源码说明](./代码改造说明.md) 和 [进度清单](./TASKS.md)。

## Granite 正式实验结果

配置 00 为原版 CUDA，10 为仅自适应投机，01 为仅 MoE 融合，11 为两项同开。八道题每组重复 5 次，共 160 次正式请求。下表为 Decode TPS 中位数，单位 tk/s。

| 输入 | 00 | 10 | 01 | 11 | 01 相比 00 |
|---|---:|---:|---:|---:|---:|
| 数列 | 204.23 | 207.09 | 219.78 | 225.36 | +7.6% |
| 重复文本 | 202.82 | 553.21 | 216.75 | 575.67 | +6.9% |
| 中文生成 | 203.59 | 182.82 | 219.97 | 203.09 | +8.0% |
| Python 代码 | 205.76 | 176.00 | 218.39 | 191.91 | +6.1% |
| 算术一 | 205.79 | 153.08 | 220.07 | 164.97 | +6.9% |
| 算术二 | 205.05 | 167.68 | 222.29 | 186.36 | +8.4% |
| 长文提取 | 186.48 | 190.71 | 198.94 | 206.42 | +6.7% |
| 技术解释 | 205.18 | 199.06 | 221.46 | 220.10 | +7.9% |

01 的 40 次结果与配对 00 的完整 Token ID 和停止原因一致。10 和 11 各有 15/40 次逐 Token 一致。两道算术和一道长文题在每组各测五次，按标准答案均为 15/15。各组的代码输出均通过语法和函数名检查，代码功能测试仍需扩大。高重复用例为高命中压力样本，单独呈现。

- [统计表](./build/moe/formal-20261219-125718/summary.csv) · [全部原始响应](./build/moe/formal-20261219-125718/results.json) · [首差记录](./build/moe/formal-20261219-125718/differences.json)
- [版本、权重哈希、参数和题集](./build/moe/formal-20261219-125718/manifest.json) · [GPU 采样](./build/moe/formal-20261219-125718/gpu.json)
- [Qwen 稠密模型回归](./build/moe/formal-20261219-125718/qwen-regression.json)
- [原版 Nsight 轨迹](./build/moe/granite-cuda-decode.nsys-rep) · [融合 Nsight 轨迹](./build/moe/granite-routing40-warp-checked-decode.nsys-rep)

- [吞吐消融图](./build/moe/formal-20261219-125718/figure-throughput.svg) · [质量对照图](./build/moe/formal-20261219-125718/figure-quality.svg)

## 复现环境

Windows PowerShell、Visual Studio 18 x64、CUDA 13.5、Python 3.11 或更新版本、NVIDIA 驱动和 nvidia-smi。会话使用本机 HTTP 回环地址。显卡是 RTX 4060 Laptop，CUDA 架构设为 89。源码基线为 ggml-org/llama.cpp 的 d525f61eb8e29a431dcc4581c58bab40225d1fcb。

权重放到 build/moe/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf。文件名匹配后，再核对 SHA256 为 072357b06d0ac801e01232e0dbe31b948f325daa1efd27ede22e384b205aa08d。 [模型文件](https://huggingface.co/lmstudio-community/granite-3.1-3b-a800m-instruct-GGUF/blob/main/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf)

源码交付需包含 llama.cpp 及上游许可证。如果从上游提交重建，用 [源码覆盖包](./build/moe/formal-20261219-125718/source-overlay.zip) 将项目改动展开到该提交检出的 llama.cpp 目录。覆盖包包含新增控制器与单测文件。 [跟踪文件差异](./build/moe/formal-20261219-125718/tracked.patch)

## 编译与运行

在 VS 开发者 PowerShell 中使用 VS 自带或同版本 CMake。项目已构建目录中的正式快照包括 unfused 和 fused 两套运行文件，可用于复核。

~~~powershell
$cmake = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$flags = @('-G','Visual Studio 18 2026','-A','x64','-DGGML_CUDA=ON','-DGGML_CUDA_GRAPHS=ON','-DGGML_NATIVE=ON','-DBUILD_SHARED_LIBS=ON','-DCMAKE_CUDA_ARCHITECTURES=89','-DLLAMA_BUILD_UI=OFF')
& $cmake -S .\llama.cpp -B .\build-base @flags
& $cmake --build .\build-base --config Release --target llama-server --parallel 4
~~~

复建原版 CUDA 后端时，在独立的新目录检出同一上游提交，保持上述编译选项，构建 ggml-cuda 目标。将生成的原版 ggml-cuda.dll 放到 build/moe/unfused-bin。正式四组使用同一份改造版服务程序，脚本只替换对照组的 CUDA DLL。脚本检查其它运行文件的哈希一致。

本地启动主交付配置。

~~~powershell
.\build-base\bin\Release\llama-server.exe -m .\build\moe\granite-3.1-3b-a800m-instruct-Q4_K_M.gguf -ngl 99 -np 1 -c 2048 -b 256 -ub 64 -fa on -t 8 -tb 8 --spec-type none --host 127.0.0.1 --port 9931
~~~

四组消融会临时启动独立单槽服务。测试前让显卡处于空闲状态。从项目根目录给脚本一个新的输出目录，脚本会在该目录建立快照和原始记录。

~~~powershell
$source = '.\build\moe\formal-20261219-125718\run_formal.py'
$runDir = Join-Path '.\build\moe' ('repro-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $runDir | Out-Null
Copy-Item -LiteralPath $source -Destination $runDir
python -B -u (Join-Path $runDir 'run_formal.py')
~~~

## 结果口径

首 token 延迟以首段可见文本为准。CUDA 内核时间取独立 Nsight 运行。显存为设备全局用量的离散采样。低命中任务的组合速度可能低于仅融合，默认推进普通目标解码加 MoE 融合。当前一致性结论覆盖单槽贪心和已列正式题集。DFlash 有效前缀缓存属于后续研究。

## Qwen 混合并行实施与复现

本节对应《优化方案.md》的 Qwen 主线。已接入 MPI 分片、OpenMP 局部归约、CPU 预搜索和 CUDA 批量验证。Q4_K 激活复用保留为独立实验开关。

- 只有 MPI rank 0 加载模型。工作进程按匹配结束位置切分提示词，有左边界重叠，返回各接受前缀的最佳匹配。CPU 候选和 DFlash 候选均交给同一 Qwen 目标模型验证。
- 工作进程只接收 Token ID。所需提示词片段在请求开始时发送。每个验证轮带请求版本和轮次，恢复检查点时清除预搜索结果。
- 自测覆盖空分片、跨分片匹配、同长位置比较以及最多 16 个分支。每种模式对照 4,512 个分支，结果一致。

采用现有 Visual Studio CUDA 构建目录。另开终端时请把 Intel MPI 的 bin 加入 PATH。

~~~powershell
$mpiRoot = 'C:\Program Files (x86)\Intel\oneAPI\mpi\latest'
$env:I_MPI_ROOT = $mpiRoot
$env:PATH = "$mpiRoot\bin;$env:PATH"
$cmake = 'C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
& $cmake -S llama.cpp -B build-base '-DLLAMA_COURSE_MPI=ON' '-DMPI_CXX_LIB_NAMES=impi' "-DMPI_impi_LIBRARY=$mpiRoot\lib\impi.lib" "-DMPI_CXX_ADDITIONAL_INCLUDE_DIRS=$mpiRoot\include"
& $cmake --build build-base --config Release --target llama-server --parallel 4
~~~

自测和推理用同一个服务程序。运行正式推理前移除自测环境变量。

~~~powershell
$env:LLAMA_COURSE_SEARCH = 'overlap'
$env:LLAMA_COURSE_SEARCH_SELF_TEST = '1'
& "$mpiRoot\bin\mpiexec.exe" -localonly -n 3 .\build-base\bin\Release\llama-server.exe
Remove-Item Env:LLAMA_COURSE_SEARCH_SELF_TEST,Env:LLAMA_COURSE_SEARCH
python -B -u bench-qwen.py --modes plain plain-reuse dflash mpi-dflash overlap --width 8 --cases technical copy rewrite chinese --rounds 5 --warmups 3 --out build/qwen-repro
python -B summarize-qwen.py build/qwen-repro
~~~

| 模式 | 接入方式 |
|---|---|
| plain / plain-reuse | 普通解码，后者开启 Q4_K 激活复用 |
| serial / index / omp | 进程内串行搜索、末尾 Token 索引、4 线程搜索 |
| mpi / hybrid | 两个工作进程，各用 1 / 2 个线程，同步搜索 |
| all-serial / overlap | 两个工作进程各 2 线程，计算相同的接受分支，分别在验证后搜索和与验证重叠 |
| dflash / dflash-adaptive | 使用本机 DFlash 草稿，分别采用固定宽度与自适应宽度 |
| mpi-dflash / mpi-dflash-fixed | 混合搜索优先，DFlash 补充候选，分别使用自适应宽度与固定宽度 |

源码见 [搜索与 MPI 调度](./llama.cpp/tools/server/course-search.cpp)、[服务端验证](./llama.cpp/tools/server/server-context.cpp) 与 [CUDA 复用内核](./llama.cpp/ggml/src/ggml-cuda/mmvq.cu)。串行及并行短测数据见 [干净复测](./build/qwen-course-clean/summary.csv)，更宽候选见 [K=8](./build/qwen-course-k8/summary.csv) 和 [K=12](./build/qwen-course-k12/summary.csv)。

最终审查新增的两个 CTest 项目可按以下命令复现。测试配置沿用当前 CUDA/MPI 构建。

~~~powershell
cmake -S llama.cpp -B build-base -DLLAMA_BUILD_TESTS=ON
cmake --build build-base --config Release --target test-spec-adaptive test-course-greedy-tie
ctest --test-dir build-base -C Release -R 'test-(spec-adaptive|course-greedy-tie)' --output-on-failure
~~~

K=4 的短测中，CPU/GPU 重叠将复制题累计收尾和合并等待从 1.56 ms 降到 0.64 ms，Decode 由 122.13 变为 122.29 tk/s。两组 Token 与停止原因一致。整段吞吐需要结合重复测量解读。复制题的普通模型输出本身在部分字段有错误，逐 Token 一致只说明优化复现了基线行为。所有质量判断以输出文本与任务要求为准。

### 普通生成的贪心验证实验

普通开放生成以技术解释、中文问答等用例计时。复制、改写的结果用于观察候选复用。当前实验使用固定 K=8 的混合搜索与 DFlash 配置，各采样路径可在同一二进制上切换。

~~~powershell
python -B -u bench-qwen.py --modes mpi-dflash-fixed mpi-dflash-fixed@gpu --width 8 --rounds 3 --warmups 2 --cases technical chinese chinese_network english_io --out build/qwen-greedy-repro
python -B summarize-qwen.py build/qwen-greedy-repro
~~~

`@gpu` 为主模型验证启用 CUDA 批量 argmax。单槽、无依赖采样历史的贪心请求将各候选位置的 logits 在 GPU 上归约，CPU 读取短 Token ID 向量后照常验证接受前缀。其他采样设置继续使用已有采样器。恢复检查点时保留采样器副本，普通局部回滚省去这次复制。

CPU 参考对照可使用 `@clone` 保留每轮复制，或用 `@reference` 同时保留原词表采样。CUDA 大词表归约测试覆盖不同词表宽度、行数、并列最大值和全负无穷。 [CPU 配对测试](./build/qwen-sampler-clone-paired/summary.csv) · [GPU 归约测试](./build/qwen-gpu-argmax-test/result.log)

`@gpu-both` 进一步将普通 DFlash 草稿阶段的候选选择移到相同的 GPU 归约路径，启用条件包括关闭草稿概率阈值与概率采样。 [三组配对实验](./build/qwen-greedy-confirmed/paired-quality.json)
