# 多请求实验-v3c：FIFO 版 v3 与 3 块预算快速复测

> **历史记录说明（2026-12-22 23:00 后补注）**：本文是 v3c 的历史实验记录；其中 c2 慢轮原因当时写为“未定位”，后续已定位到 `kv_unified=false` 下非统一 KV 的 stream 跨度（活跃槽位非连续；`--kv-unified` 可消除但会改变 req0 输出，未启用默认），详见 `C2慢轮定位.md`。本文数字保持历史原貌，最终口径以 `多请求实验-最终.md`、`技术报告.md` 和 `C2慢轮定位.md` 为准。

2026-12-22 18:21–18:28（UTC+8）在 RTX 4060 Laptop 上运行 Qwen3.5-9B Q4_K_M，复测 FIFO 连续块版 `adaptive-v3`（`LLAMA_COURSE_PREFILL=adaptive-v3`，日志 id 4）以及 `--blocks 3`（`LLAMA_COURSE_PREFILL_BLOCKS=3`）预算的效果。修订内容（只读查源码）：待处理提示词按 **slot 自然顺序（FIFO）** 入队，预算优先连续分给第一个 pending 槽，覆盖其剩余提示词后余量再顺延到下一个；不再按 remaining 排序；`limit = blocks × ub`、默认 2 活跃槽 1 块 / 3+ 活跃槽 2 块、`n_batch=256` 封顶、`LLAMA_COURSE_PREFILL_BLOCKS` clamp 等规则不变。

三条命令严格串行、均一次完成（退出码均为 0）。本任务未修改源码、旧数据或旧报告，未提交 git；新增文件均在 `build/pipeline-v3c-*` 与本文件。三条命令的 `rounds` 不同（1 为 3 轮，2、3 为 2 轮），且为先后独立运行而非交错；跨命令比较均注明此限制，并同时给出每轮原始值。

## 结论摘要

- 三条命令均 exit 0，无启动失败、端口失败、CUDA OOM、策略日志不匹配、结果不完整或重试；共 17 次服务启动、51 个 trial、119 个计时请求。全部请求完整、Token IDs 齐全、停止原因全部 `limit`；独立审计 `AUDIT: PASS`（0 错误），`summary.csv`/`results.json` 的 medians、exact、日志哈希与 blocks 透传全部复算一致。
- **FIFO v3 默认 ub=64（命令 1，3 轮）**：c=4 为 44.601 tk/s / 先发最大间隔 151.557 ms / 最慢 TTFT 1869.999 ms，与 native 逐 Token 一致 9/12。相对 native（48.114 / 244.231 / 1547.099）：吞吐 −7.30%、间隔 −37.94%、TTFT +20.87%；相对 v2（45.925 / 151.752 / 1755.278，11/12）：吞吐 −2.88%、间隔 −0.13%、TTFT +6.54%。**ub=64 自适应折中仍推荐 adaptive-v2**；FIFO v3 与 v3b 短请求优先版在 ub=64 c4 的差异在约 1–2% 内（吞吐 +0.62%、间隔 +1.87%、TTFT +0.96%）。
- **v3 blocks=3（命令 2，ub=64，2 轮）**：c=4 为 47.041 tk/s / 188.789 ms / 1644.864 ms，一致 7/8；相对同命令 native（46.511 / 239.895 / 1616.053）：吞吐 +1.14%、间隔 −21.30%、TTFT +1.78%；相对默认 v3（命令 1）：吞吐 +5.47%、间隔 +24.57%、TTFT −12.04%。**blocks=3 把 ub=64 的 v3 从"低间隔模式"推向"native 级吞吐/TTFT + 仍保留约 21% 间隔下降"**；但代价是间隔由 151.6 ms 增至 188.8 ms，且 2 轮中 1 轮 c4 首请求在第 10 Token 失配（native r1 取不同变体）。
- **FIFO v3 默认 ub=256（命令 3，2 轮）**：c=4 为 51.321 tk/s / 200.048 ms / 1312.652 ms，**c=4 两个轮次 8/8 全部与 native 逐 Token 一致**；相对同命令 native（50.137 / 235.309 / 1381.736）：吞吐 +2.36%、间隔 −14.99%、TTFT −5.00%。但 native 第 2 轮整体偏慢（c4 48.645 / 268.058 / 1470.669，第 1 轮为 51.629 / 202.560 / 1292.804）；仅看第 1 轮，v3 对 native 为吞吐 −0.09%、间隔 −7.57%、TTFT −2.22%，v3 在第 2 轮也优于慢速 native。c=2 为 47.366 / 164.519 / 364.983，一致 3/4（r1 首请求第 21 Token 出现变体差异）。**c=4 下 v3 ub=256 达到 native 级吞吐且间隔更低，并在 c4 上达到 8/8 逐 Token 一致**；c=2 间隔略有上升（+4.82%）。
- 质量分叉全部位于请求 index 0：FIFO v3 默认 ub=64 的 3/3 轮 c4 均在第 21 Token（0-based 20，字符 50）省略 `, one per line`（候选 Token 25 vs native 11）；fixed 未在本轮出现；v2 仅 r2 同样省略（11/12）。blocks=3 的 v3 c4 r1 在第 10 Token（0-based 9，字符 16）为 `Here are the numbers...` 而 native r1 为 `Here is the list...`（7/8；r2 一致）。ub=256 c4 两轮均为 `list` 变体、8/8；c2 r1 在第 21 Token 为 `…, one per line:` 而 native r1 为省略版（3/4）。所有 follower、其余 c=1/2 请求与 native 逐 Token 一致，停止原因和长度完全相同。
- c=2 仍出现慢速轮次（17 个 c2 trial 中 4 个约 33.1–33.7 tk/s，签名 `predicted_per_second≈[22.5–22.9, 18.3–18.6]`）：命令 1 的 native r1/r2、命令 2 的 native r1 与 v3 r2；ub=256 的 4 个 c2 均正常。命令 1 的 native c2 中位数 33.658 因 2/3 慢轮被拉低，c2 策略比较需看快轮原始值；c4 未出现该慢速模式。

## 版本、环境与预检

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB，驱动 621.47，CUDA UMD 13.5，WDDM |
| 主机/系统 | Windows 11（10.0.22631-SP0），Kayros-PC，Python 3.14.10 |
| 模型 | `Qwen3.5-9B-Q4_K_M.gguf`，5,680,522,464 B，SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |
| 服务端二进制 | `llama-server.exe` 10,752 B，SHA-256 `c43c010d7f027016d9b3b6440b5e433c929cf09913c3812936236736f05aa5b2`（mtime 18:14:51）；`llama-server-impl.dll` 7,566,336 B，SHA-256 `cc913b18f6cbd479702e1c4ae555c62a0942a8001cbafc3491b13f63d6e83c8f`（mtime 18:14:50） |
| 调度器源码 | `llama.cpp/tools/server/server-context.cpp` 343,023 B，SHA-256 `0d8cdb99b9fcee2d59a937d1306c50ad9235e5f76783265686d2545d43fd16cf`（mtime 18:14:08）；llama.cpp HEAD `2b9b205d5200a3a38297807968fcd9107fae932b`（dirty） |
| 基准脚本 | `bench-pipeline-sweep.py` 65,612 B，SHA-256 `33b56979424e3abe9c84dd2f042c4355818890af9cabdd81b072a7405cb8f3c3`（含 `--blocks` 支持）；`bench-pipeline.py` 5,374 B `90530b4e…`；`bench-qwen.py` 17,476 B `94f3ef48…` |
| 电源方案 | 平衡（GUID `381b4222-f694-41f0-9685-ff5bb260df2e`），运行前后均确认 |
| 进程检查 | 运行前/后均无 `llama-server.exe` 或实验用 python 进程；GPU compute apps 仅桌面/explorer/chrome 等 |

运行前预检 18:20:24 与后检 18:30:15 的二进制/源码/脚本哈希一致，且与三条命令 manifest 记录一致（[预检](./build/pipeline-v3c-preflight.txt)、[后检](./build/pipeline-v3c-postflight.txt)）。

| 时点 | 显存已用 / 空闲 MiB | 功耗 W | P-state | 温度 °C | 利用率 % | 占用进程 |
|---|---:|---:|---|---:|---:|---|
| 运行前 18:20:24 | 999 / 6958 | 16.66 | P0 | 53.36 | 0 | 无 llama-server/实验进程 |
| 运行后 18:30:15 | 1482 / 6475 | 16.93 | P0 | 56.05 | 1 | 无 |

## 命令、执行与产物

命令 1（FIFO v3 默认，ub=64，3 轮）：

```powershell
python -B bench-pipeline-sweep.py --policies native adaptive-v2 adaptive-v3 --ubatches 64 --rounds 3 --port 0 --out build/pipeline-v3c-stage1
```

命令 2（v3 blocks=3，ub=64，2 轮）：

```powershell
python -B bench-pipeline-sweep.py --policies native adaptive-v3 --ubatches 64 --blocks 3 --rounds 2 --port 0 --out build/pipeline-v3c-blocks3
```

命令 3（FIFO v3 默认，ub=256，2 轮）：

```powershell
python -B bench-pipeline-sweep.py --policies native adaptive-v3 --ubatches 256 --rounds 2 --port 0 --out build/pipeline-v3c-ub256
```

| 命令 | 运行区间（本机时间） | 墙钟 | 退出码 | 状态 | 启动/trial/请求 | 清理 |
|---|---|---:|---:|---|---|---|
| 1 stage1 | 18:21:22–18:24:21（首 server 18:21:34，末个结束 18:24:19） | 168.8 s | 0 | complete，failures=[] | 9 / 27 / 63 | 启动 5.055–5.616 s；关闭 0.821–0.881 s；全部 ok、端口释放 |
| 2 blocks3 | 18:24:35–18:26:02（首 server 18:24:47，末个结束 18:26:00） | 76.0 s | 0 | complete，failures=[] | 4 / 12 / 28 | 启动 5.100–5.152 s；关闭 0.325–0.919 s；全部 ok、端口释放 |
| 3 ub256 | 18:26:21–18:27:45（首 server 18:26:34，末个结束 18:27:42） | 72.7 s | 0 | complete，failures=[] | 4 / 12 / 28 | 启动 5.052–5.162 s；关闭 0.832–0.877 s；全部 ok、端口释放 |

- 三条命令严格按 1→2→3 串行；无重试、无 `error.txt`。运行输出见 [命令 1 日志](./build/pipeline-v3c-stage1.log)、[命令 2 日志](./build/pipeline-v3c-blocks3.log)、[命令 3 日志](./build/pipeline-v3c-ub256.log)，末尾均为 `PYTHON_EXIT=0`。
- 命令 2 启动时脚本打印 `warning: --blocks 3 applies only to adaptive-v3; ignored for: native`；native 子进程环境不含 `LLAMA_COURSE_PREFILL_BLOCKS`，仅 v3 子进程收到 `=3`，与 manifest `blocks_override`（`requested=3, applied_to_policies=["adaptive-v3"], ignored_policies=["native"]`）一致。
- GPU 采样贯穿三条命令（约 5 s 间隔，106 个样本，18:21:11–18:30:07），17 个 run 均有样本，见 [pipeline-v3c-gpu.csv](./build/pipeline-v3c-gpu.csv)。其中 52 个样本落在 run 区间内，54 个为空闲/间隙样本（运行后采样延续至 18:30:07，故空闲样本较多）。
- 结果目录（互不覆盖，也不触碰旧的 v3/v3b 数据）：
  - `build/pipeline-v3c-stage1/`：[results.json](./build/pipeline-v3c-stage1/results.json)、[summary.csv](./build/pipeline-v3c-stage1/summary.csv)、`logs/` 9 个日志。
  - `build/pipeline-v3c-blocks3/`：[results.json](./build/pipeline-v3c-blocks3/results.json)、[summary.csv](./build/pipeline-v3c-blocks3/summary.csv)、`logs/` 4 个日志。
  - `build/pipeline-v3c-ub256/`：[results.json](./build/pipeline-v3c-ub256/results.json)、[summary.csv](./build/pipeline-v3c-ub256/summary.csv)、`logs/` 4 个日志。
  - 独立审计：[pipeline-v3c-audit.py](./build/pipeline-v3c-audit.py)、[pipeline-v3c-audit.json](./build/pipeline-v3c-audit.json)、[审计输出](./build/pipeline-v3c-audit-output.txt)。

## 负载、参数与校验口径

- 服务端、prompt 集合、stagger、指标定义与 [多请求实验-v3.md](./多请求实验-v3.md)/[多请求实验-v3b.md](./多请求实验-v3b.md) 相同：`-ngl 99 -np 4 -c 4096 -b 256 -ub <UB> -fa on -t 4 -tb 4 --spec-type none --host 127.0.0.1 --port <ephemeral>`；请求 index 0（55 字符 / 21 prompt Token / n_predict 64）先发，follower 1–3（1455/2181/2907 字符，379/566/753 prompt Token / n_predict 32）在 index 0 首个含 Token 流事件后同时派发；temperature 0、top_k 1、seed 42、cache_prompt false、return_tokens true、stream true；每次启动预热 c=4 一次，再测 c=1/2/4 各一轮，重复 `--rounds` 轮；`exact_vs_native` 按 `(ubatch, concurrency, round, request index)` 配对完整 Token ID 列表与 `stop_type`，native 自配对为基准。
- `--blocks 3` 只给 adaptive-v3 子进程设置 `LLAMA_COURSE_PREFILL_BLOCKS=3`；继承的 `LLAMA_COURSE_*` 已被清除。服务端把 3 clamp 到 `[min_blocks, max_blocks]`；ub=64 时 `max_blocks=4`、默认 1/2 块，实际生效 3 块、`limit=min(256, 3×64)=192`，日志已确认 `limit=192 blocks=3`。
- 命令 1：9 runs × 7 请求/轮 + 预热；63 个计时请求。命令 2、3：各 4 runs，28 个计时请求。合计 119 个计时请求，全部进入校验。

## 完整性、审计与调度证据

`python -B build/pipeline-v3c-audit.py`（直接重读 `results.json`、`summary.csv`、17 个日志、GPU CSV；不导入 sweep）返回 `AUDIT: PASS`，三命令 `errors=0`：

| 检查项 | 命令 1 stage1 | 命令 2 blocks3 | 命令 3 ub256 |
|---|---|---|---|
| `status` / `failures` | complete / `[]` | complete / `[]` | complete / `[]` |
| 预期/实测 trial | 27 / 27 | 12 / 12 | 12 / 12 |
| 服务启动/清理 | 9/9 ok | 4/4 ok | 4/4 ok |
| 计时请求 | 63（3 策略×21） | 28（native 14 + v3 14） | 28（native 14 + v3 14） |
| 缺失 Token IDs | 0 | 0 | 0 |
| 停止原因 | 全 `limit`（各策略 21） | 全 `limit`（各 14） | 全 `limit`（各 14） |
| 每 trial Token 数 | 全 64/96/160 | 全 64/96/160 | 全 64/96/160 |
| Token 事件数 = Token ID 数 | 63/63 请求 | 28/28 | 28/28 |
| 指标复算最大误差 | 吞吐 1.42e-14；间隔 0；TTFT 0 | 1.42e-14；0；0 | 7.11e-15；0；0 |
| summary / CSV / exact 复算 | 全一致 | 全一致 | 全一致 |
| 日志存在性/字节/SHA-256/策略 ID | 9/9 一致 | 4/4 一致 | 4/4 一致 |
| `--blocks` 环境与生效值 | 未设置（全部 run） | 仅 v3=3；native 未设置、ignored | 未设置（全部 run） |
| 日志预算 | v2：65/129–131；v3：64/128 | v3：全部 limit=192 blocks=3 | v3：全部 limit=256 blocks=1 |

策略日志与 `--blocks` 证据：

| 阶段/ub | 策略 | 日志 ID/行数 | `limit`（次数）/ `blocks` | `--blocks` 环境 |
|---|---|---|---:|---|
| stage1 / 64 | adaptive-v2 | id=3；37 行/次 | 65（7）、129（10–12）、130（6–12）、131（8–12）；blocks 1/2 | 未设置 |
| stage1 / 64 | adaptive-v3 | id=4；42 / 42 / 40 行 | 64（8）、128（32–34）；blocks 1/2 | 未设置 |
| blocks3 / 64 | adaptive-v3 | id=4；26 / 28 行 | 192（26/28）；blocks 恒 3 | `LLAMA_COURSE_PREFILL_BLOCKS=3`（仅 v3） |
| ub256 / 256 | adaptive-v3 | id=4；21 / 21 行 | 256（21/21）；blocks 恒 1 | 未设置 |
| 全部 | native | 无非零 policy 行 | — | 仅 blocks3 命令的 native 请求被忽略 |

FIFO v3 实际 `prefill` 行序列（每轮每 burst 的 c4 两 burst 相同；c2 的 total=379，c4 的 total=1698=379+566+753）：

| 命令 / ub | 并发 | limit/blocks | prefill 序列 | 步数 |
|---|---|---:|---|---:|
| stage1 / 64，r1/r2 | 4 | 128/2 | `127,127,59,123,127,126,126,62,122,126,125,125,125,125,5,64,4` | 17 |
| stage1 / 64，r3 | 4 | 128/2 | `127,127,59,123,127,126,126,126,123,122,126,125,125,68,64,4` | 16 |
| stage1 / 64 | 2 | 64/1 | `63,63,63,63,59,63,1,4` | 8 |
| blocks3 / 64，r1 | 4 | 192/3 | `191,123,187,191,185,186,190,189,188,64,4` | 11 |
| blocks3 / 64，r2 | 4 | 192/3 | `191,191,123,187,191,190,178,186,190,3,64,4` | 12 |
| blocks3 / 64 | 2 | 192/3 | `191,120,64,4` | 4 |
| ub256 / 256，r1 | 4 | 256/1 | `123,252,255,59,252,254,247,252,4` | 9 |
| ub256 / 256，r2 | 4 | 256/1 | `123,252,255,246,252,254,60,252,4` | 9 |
| ub256 / 256 | 2 | 256/1 | `123,252,4` | 3 |

- 对照：v2 在 ub=64 c4 的 prefill 为 `128×12,94,64,4`（15 步）、c2 为 `64×4,55,64,4`；FIFO v3 在 stage1 的 r1/r2 序列与 v3b 短请求优先版完全相同（`127,127,59,123,…`），r3 因槽到达/批次组合不同变为 16 步，但同属 FIFO 连续块分配。blocks=3 把每步预算提高到 192 行，c4 步数由 17 降到 11–12，单步约 185–191 行；ub=256 时 9 步、单步约 252–255 行。
- 日志只记录每步总 `prefill` 行数，不含各槽分配明细；FIFO 槽顺序和连续分配依据源码注释/实现（`server-context.cpp` 哈希 `0d8cdb99…`）与序列推断。

## 命令 1：FIFO v3 默认 ub=64（3 轮中位数）

| 并发 | 策略 | 总吞吐 tk/s | 先发最大间隔 ms | 最慢 TTFT ms | 与 native 逐 Token 一致 |
|---:|---|---:|---:|---:|---:|
| 1 | native | 36.276 | 28.220 | 190.424 | 3/3（基准） |
| 1 | adaptive-v2 | 36.675 | 27.675 | 183.074 | 3/3 |
| 1 | adaptive-v3 | 36.664 | 27.929 | 179.469 | 3/3 |
| 2 | native | 33.658 | 172.809 | 424.474 | 6/6（基准） |
| 2 | adaptive-v2 | 46.334 | 87.497 | 523.434 | 6/6 |
| 2 | adaptive-v3 | 45.634 | 85.827 | 566.608 | 6/6 |
| 4 | native | 48.114 | 244.231 | 1547.099 | 12/12（基准） |
| 4 | adaptive-v2 | 45.925 | 151.752 | 1755.278 | 11/12 |
| 4 | adaptive-v3 | 44.601 | 151.557 | 1869.999 | 9/12 |

- c=4：v3 相对 native 吞吐 −7.30%、间隔 −37.94%、TTFT +20.87%；v2 相对 native −4.55% / −37.87% / +13.46%；v3 相对 v2：吞吐 −2.88%、间隔 −0.13%、TTFT +6.54%，一致 9/12 对 11/12。v2 仍是 ub=64 最均衡；FIFO v3 的间隔已与 v2 持平，但吞吐、TTFT 与一致性略逊。
- c=2：native 仅 r3 正常（47.072 / 174.881 / 430.893），r1/r2 落入慢速模式（33.313、33.658）；v2 三轮全部正常（47.100 / 46.160 / 46.334），v3 三轮全部正常（45.748 / 45.164 / 45.634）。因此中位数上 v3 对 native 显示 +35.58% 吞吐、−50.33% 间隔、+33.48% TTFT 是被 native 慢轮放大的；用 native 唯一正常轮 r3 对照，v3 c2 为吞吐 −3.06%、间隔 −50.92%、TTFT +31.50%；v3 对 v2 为 −1.51% / −1.91% / +8.25%，均 6/6。
- c=1 为无共享路径，全部 3/3 一致，差异属噪声（native TTFT 190.4 ms、v3 179.5 ms 等）。

### 质量差异（命令 1）

c=4 请求 index 0 变体（`N+` = `Here are the numbers from 1 through 200, one per line:`；`N0` = 省略 `, one per line` 的 `Here are the numbers from 1 through 200:`；`L` = `Here is the list of numbers from 1 through 200:`）：

| 策略 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 与 native 一致 |
|---|---|---|---|---|
| native | N+ | N+ | N+ | 基准 |
| adaptive-v2 | N+ | N0 | N+ | 11/12（仅 r2 第 21 Token） |
| adaptive-v3 | N0 | N0 | N0 | 9/12（r1/r2/r3 第 21 Token） |

| 策略 | 轮次 | 请求 index | 分叉 Token（1-based / 0-based） | 首个分叉字符（0-based） | 候选 Token vs native | 文本差异 | 与 native 一致 |
|---|---|---:|---|---:|---|---|---:|
| adaptive-v2 | 2 | 0 | 21 / 20 | 50 | 25 vs 11 | 候选省略 `, one per line`；native 为 `…200, one per line:` | 11/12 |
| adaptive-v3 | 1,2,3 | 0 | 21 / 20 | 50 | 25 vs 11 | 候选省略 `, one per line`；native 为 `…200, one per line:` | 9/12 |

- 分叉只在 c=4 首请求 index 0；三个 follower、所有 c=1/2 请求的 Token ID 与停止原因均与 native 完全一致。全部 63 个请求 `limit`，首请求 64 Token、follower 32 Token。
- v2 自身也在 r2 切换为 N0（r1/r3 为 N+），说明该负载下轮次间文本变体不只出现在 v3；v3 三轮稳定为 N0。

## 命令 2：v3 blocks=3（ub=64，2 轮）

| 并发 | 策略 | 总吞吐 tk/s | 先发最大间隔 ms | 最慢 TTFT ms | 与 native 一致 |
|---:|---|---:|---:|---:|---:|
| 1 | native | 35.424 | 29.075 | 188.955 | 2/2（基准） |
| 1 | adaptive-v3 | 36.660 | 27.430 | 179.834 | 2/2 |
| 2 | native | 38.894 | 182.776 | 448.459 | 4/4（基准） |
| 2 | adaptive-v3 | 39.984 | 142.451 | 440.003 | 4/4 |
| 4 | native | 46.511 | 239.895 | 1616.053 | 8/8（基准） |
| 4 | adaptive-v3 | 47.041 | 188.789 | 1644.864 | 7/8 |

- c=4 同命令对照：v3 blocks=3 对 native 吞吐 +1.14%、间隔 −21.30%、TTFT +1.78%，一致 7/8 对 8/8。每轮：r1 v3 47.262 / 185.466 / 1603.554 vs native 46.699 / 224.045 / 1600.743；r2 v3 46.819 / 192.112 / 1686.175 vs native 46.323 / 255.745 / 1631.363；v3 两轮吞吐略高、间隔低 17–25%、TTFT 接近。
- 跨命令对照（非交错，且 native 基线有漂移）：blocks=3 的 native c4 中位数 46.511 比命令 1 native 48.114 低 3.33%，故跨命令比较需谨慎。相对默认 v3（命令 1 的 44.601 / 151.557 / 1869.999）：吞吐 +5.47%、间隔 +24.57%、TTFT −12.04%；相对 v2（45.925 / 151.752 / 1755.278）：吞吐 +2.43%、间隔 +24.41%、TTFT −6.29%；相对命令 1 native：吞吐 −2.23%、间隔 −22.70%、TTFT +6.32%。
- c=2 受慢轮影响：native r1 33.068（慢）、r2 44.719（正常）；v3 r1 46.612（正常）、r2 33.355（慢），中位数 v3 39.984 / 142.451 / 440.003 对 native 38.894 / 182.776 / 448.459。快轮对照：v3 r1 对 native r2 为吞吐 +4.23%、间隔 −23.43%、TTFT −6.92%。c=2 的 blocks=3 预算（192 行）使首请求间隔从默认的约 85.8 ms 升至约 142 ms，但 TTFT 从约 566.6 ms 降到约 440.0 ms。
- 质量（7/8）：v3 blocks=3 在 c4 两轮均输出 N+（r1、r2）；native r1 输出 L、r2 输出 N+。仅 r1 的请求 0 在第 10 Token（0-based 9，字符偏移 16）失配：候选 Token 513（`Here are the numbers...`）vs native 369（`Here is the list...`）；r2 的 4/4 完全一致，c1 2/2、c2 4/4 一致。所有停止原因 `limit`、长度相同。

## 命令 3：FIFO v3 默认 ub=256（2 轮）

| 并发 | 策略 | 总吞吐 tk/s | 先发最大间隔 ms | 最慢 TTFT ms | 与 native 一致 |
|---:|---|---:|---:|---:|---:|
| 1 | native | 35.691 | 27.166 | 227.663 | 2/2（基准） |
| 1 | adaptive-v3 | 36.104 | 28.203 | 196.674 | 2/2 |
| 2 | native | 47.066 | 156.952 | 371.219 | 4/4（基准） |
| 2 | adaptive-v3 | 47.366 | 164.519 | 364.983 | 3/4 |
| 4 | native | 50.137 | 235.309 | 1381.736 | 8/8（基准） |
| 4 | adaptive-v3 | 51.321 | 200.048 | 1312.652 | 8/8 |

- c=4 每轮：r1 v3 51.585 / 187.233 / 1264.083 vs native 51.629 / 202.560 / 1292.804（v3 吞吐 −0.09%、间隔 −7.57%、TTFT −2.22%）；r2 v3 51.057 / 212.863 / 1361.221 vs native 48.645 / 268.058 / 1470.669（v3 吞吐 +4.96%、间隔 −20.59%、TTFT −7.44%）。native r2 整体偏慢（c1 r2 亦为 34.714 tk/s / TTFT 256.3 ms），拉低了 native 中位数，故中位数 +2.36% / −14.99% / −5.00% 有环境波动成分；但 v3 在两轮均保持较低间隔，且 c4 两轮 8/8 与 native 逐 Token 一致（两轮均输出 L 变体）。
- c=2 每轮：r1 v3 47.792 / 157.712 / 352.333 vs native 48.790 / 153.044 / 365.715（−2.05% / +3.05% / −3.66%）；r2 v3 46.940 / 171.327 / 377.632 vs native 45.341 / 160.859 / 376.723（+3.53% / +6.51% / +0.24%）。两轮 v3 的间隔均略高（3–6.5%），吞吐互有胜负，TTFT 基本持平；一致 3/4：r1 请求 0 在第 21 Token（0-based 20，字符 50）为 N+（候选 Token 11），native r1 为 N0（Token 25），r2 一致。说明 ub=256 下 c=2 也存在一次变体差异，且 native 自身 c2 的 r1/r2 就在 N0/N+ 之间变化。
- 跨命令参考（非交错）：v3 ub=256 对 v3 ub=64：吞吐 +15.07%、间隔 +31.99%、TTFT −29.80%；对 native ub=64：吞吐 +6.67%、间隔 −18.09%、TTFT −15.15%；对 v2 ub=64：吞吐 +11.75%、间隔 +31.83%、TTFT −25.22%。native ub=256 对 native ub=64：吞吐 +4.21%、间隔 −3.65%、TTFT −10.69%（跨命令、且 ub=256 native r2 偏慢）。

## 重点汇总：FIFO v3 默认 / v3 blocks=3 / v2 ub64 / native ub64 / ub256

c=4（各命令内 medians；括号为轮数）：

| 配置（命令） | 吞吐 tk/s | 先发最大间隔 ms | 最慢 TTFT ms | 逐 Token 一致（c4） |
|---|---:|---:|---:|---:|
| native ub=64（命令 1，3 轮） | 48.114 | 244.231 | 1547.099 | 12/12（基准） |
| native ub=64（命令 2，2 轮） | 46.511 | 239.895 | 1616.053 | 8/8（基准） |
| native ub=256（命令 3，2 轮） | 50.137 | 235.309 | 1381.736 | 8/8（基准） |
| adaptive-v2 ub=64（命令 1，3 轮） | 45.925 | 151.752 | 1755.278 | 11/12 |
| adaptive-v3 默认 ub=64（命令 1，3 轮） | 44.601 | 151.557 | 1869.999 | 9/12 |
| adaptive-v3 blocks=3 ub=64（命令 2，2 轮） | 47.041 | 188.789 | 1644.864 | 7/8 |
| adaptive-v3 默认 ub=256（命令 3，2 轮） | 51.321 | 200.048 | 1312.652 | 8/8 |

c=2 摘要（慢轮见下）：命令 1 中 v2 46.334 / 87.497 / 523.434、v3 45.634 / 85.827 / 566.608、native 33.658 / 172.809 / 424.474（2/3 慢轮）；命令 2 快轮 v3 46.612 / 141.568 / 434.659 对 native 快轮 44.719 / 184.882 / 466.989；命令 3 v3 47.366 / 164.519 / 364.983 对 native 47.066 / 156.952 / 371.219，一致 3/4 对 4/4。

- **若目标 c=4 的吞吐 + 低 TTFT + 低间隔综合**：**FIFO v3 ub=256** 是本次最佳（51.321 tk/s、200.048 ms、1312.652 ms，c4 8/8 与 native 一致）；相对同命令 native 中位数 +2.36% / −14.99% / −5.00%，但受 native r2 慢速影响，单看 r1 为近等吞吐、−7.57% 间隔、−2.22% TTFT。native ub=256 仍是 2 轮中 TTFT 略低/间隔略高的备选，且 native 在命令 3 的 r2 出现整体偏慢。
- **若限制 ub=64**：
  - 默认（1/2 块）：**adaptive-v2 仍是最均衡**（45.925 / 151.752 / 1755.278，一致 11/12）；FIFO v3 默认间隔相当（151.557 ms）但吞吐 −2.88%、TTFT +6.54%、一致 9/12。
  - `--blocks 3`：**吞吐/TTFT 最好**（47.041 / 1644.864，对同命令 native +1.14% / +1.78%），间隔仍比 native 低 21.30%，但比默认 v3/v2 高约 24.5%（188.789 ms）；一致 7/8。若优先吞吐/TTFT 且能接受更高间隔与 1/8 变体差异，blocks=3 是 ub=64 下最佳 v3 配置；若优先最小间隔，默认 v3 或 v2（约 151.6–151.8 ms）更合适（本命令未包含 fixed）。
- **质量/一致的权衡**：ub=256 c4 的 8/8 是 FIFO v3 在 c4 上最好的质量表现；ub=64 默认 9/12 仍出现三轮省略 `, one per line`；v2 11/12；blocks=3 7/8（失配由 native r1 的 L 变体与 v3 的 N+ 引起）。由于 native 自身变体会随轮次/命令变化，不能把单次 exact 计数直接当作质量结论。

## 与 v3b（短请求优先）版本的参考对照（非交错，仅参考）

命令 1、3 与 [多请求实验-v3b.md](./多请求实验-v3b.md) 使用同一负载、同一机器，仅相隔约 15 分钟；旧目录未被覆盖。c=4 中位数：

| 配置 | v3b 短请求优先 | v3c FIFO | v3c 对 v3b |
|---|---|---|---|
| ub=64（3 轮） | 44.327 / 148.777 / 1852.135（10/12） | 44.601 / 151.557 / 1869.999（9/12） | 吞吐 +0.62%、间隔 +1.87%、TTFT +0.96% |
| ub=256（v3b 3 轮 / v3c 2 轮） | 51.428 / 187.322 / 1329.071（11/12） | 51.321 / 200.048 / 1312.652（8/8） | 吞吐 −0.21%、间隔 +6.79%、TTFT −1.23% |

FIFO 版在 ub=64 的两轮 prefill 序列与 v3b 短请求优先版完全相同（`127,127,59,123,…`），r3 才出现 16 步差异；对本负载（follower prompt 长度按 index 递增、FIFO 槽序通常也是 1→2→3），FIFO 与"最短优先"顺序大多重合，因此性能差异在约 1–2% 内。ub=256 的 2 轮 c4 一致 8/8；v3b 是 3 轮中 11/12（r2 首请求有变体差异），轮数不同且 native r2 偏慢，不能把差异归因于 FIFO/最短排序本身。

## 明确结论

1. **执行与完整性**：三条命令 exit 0、串行完成；17 次启动、51 trial、119 请求全部完整，停止原因全 `limit`，Token IDs 无缺失；独立审计 `AUDIT: PASS`（0 错误），summary/CSV/exact/日志哈希/blocks 环境与日志预算复算一致；无 OOM、无启动/端口/日志 ID 不匹配、无重试、无清理失败。
2. **`--blocks 3` 透传有效且只作用于 v3**：manifest 记录 requested=3、applied_to_policies=["adaptive-v3"]、ignored_policies=["native"]；v3 子进程 env 有 `LLAMA_COURSE_PREFILL_BLOCKS=3`，native 无；v3 日志全部 `limit=192 blocks=3`（26/28 行），默认/ub256 无该变量。
3. **FIFO v3 默认 ub=64**：c4 44.601 / 151.557 / 1869.999，一致 9/12；对 native −7.30% / −37.94% / +20.87%，对 v2 −2.88% / −0.13% / +6.54%（9/12 对 11/12）。ub=64 默认配置仍推荐 v2；v3 间隔已与 v2 持平，但吞吐/TTFT/一致性略逊。
4. **v3 blocks=3（ub=64）**：c4 47.041 / 188.789 / 1644.864，一致 7/8；对同命令 native +1.14% / −21.30% / +1.78%；对默认 v3 +5.47% / +24.57% / −12.04%。它用更高的先发间隔换取接近 native 的吞吐和 TTFT，仍保留约 21% 的间隔下降；是 ub=64 下 v3 的"吞吐/TTFT 优先"配置。
5. **FIFO v3 默认 ub=256**：c4 51.321 / 200.048 / 1312.652，c4 两轮 8/8 与 native 逐 Token 一致；对同命令 native +2.36% / −14.99% / −5.00%（native r2 整体偏慢，r1 单轮为 −0.09% / −7.57% / −2.22%）。c2 47.366 / 164.519 / 364.983，3/4 一致（r1 首请求第 21 Token 变体差异）。ub=256 c4 是本次 FIFO v3 最突出的配置。
6. **质量分叉位置**：全部为请求 index 0。命令 1：v3 默认 ub=64 三轮 c4 第 21 Token（0-based 20，字符 50，候选 25 vs 11）省略 `, one per line`；v2 r2 同样（11/12）。命令 2：blocks=3 v3 c4 r1 第 10 Token（0-based 9，字符 16，513 vs 369）N+ vs native L（r2 一致，7/8）。命令 3：ub=256 c4 8/8 一致；c2 r1 第 21 Token（0-based 20，字符 50，11 vs 25）N+ vs native N0（3/4）。follower 和其余 c=1/2 全部一致，停止原因/长度无差异。
7. **c=2 慢速模式**：17 个 c2 trial 中 4 个落入约 33.1–33.7 tk/s（命令 1 native r1/r2、命令 2 native r1 与 v3 r2），`pred_ps≈[22.5, 18.5]`；命令 3 的 4 个 c2 均正常。命令 1 的 native c2 中位数被 2/3 慢轮拉低，不能用它推断 v3/v2 c2 吞吐更快；快轮下 v3 c2 间隔约 −51%、TTFT 约 +31.5%、吞吐约 −3.1%。
8. **FIFO vs 短请求优先**：ub=64 c4 差异约 1–2%，ub=256 c4 质量达到两轮 8/8；本负载 FIFO 槽序通常与最短顺序一致，不能据此断言两者在所有 prompt 顺序下等价。

## 局限与未验证点

1. **样本量与统计**：命令 1 每组 3 轮；命令 2、3 每组仅 2 轮（中位数为两轮均值），无置信区间/显著性检验；单机单卡（RTX 4060 Laptop，WDDM）、单模型、单负载、3 并发档。
2. **跨命令非交错**：三条命令先后运行（18:21–18:28），不是同一 run 内交错；native 基线在不同命令间有漂移（例如 c4 native：命令 1 48.114、命令 2 46.511、命令 3 50.137），且命令 3 native r2 与命令 2 v3 r2 出现整体偏慢/慢速轮，故跨命令（默认 vs blocks=3、ub=64 vs ub=256、v3 vs v2 等）的绝对差值需结合各命令内 native 对照与原始轮次理解。
3. **c=2 慢速模式未定位**：4/17 个 c2 trial 落入约 33.1–33.7 tk/s（含 native 与 v3），`predicted_per_second≈[22.5, 18.5]`；未记录 GPU 时钟/降频原因/主机负载，5 s 采样无法定位；另有命令 3 native r2 的 c1/c4 也偏慢（可能为同一次机器状态波动）。c=2 中位数（尤其 native 命令 1 与 blocks3 对比）不可靠，需以快轮原始值或复测为准。
4. **质量评估与基线变体**：仅 32/64 Token 限长贪心补全、固定 prompt 集，全部 `limit` 停止；无人工/语义/下游评估。native 自身在轮次/命令间会切换 N0/N+/L 文本变体（命令 1 native c4 稳定 N+，但命令 2 native c4 r1=L、r2=N+；命令 3 native c2 r1=N0、r2=N+；v2 自身 r2 也切换 N0）；同一轮 prefill 序列相同仍可能出现变体差异。`exact_vs_native` 是严格样本级配对，不等于质量等价或回归；本报告未给出语义正确性判断。
5. **资源状态覆盖**：三条命令统一 5 s 采样；每轮 6–10 个样本（stage1 每 run 约 3–4 个，blocks3/ub256 每 run 2–3 个），只覆盖观测范围：显存峰值 6682 MiB（ub256 r1；最低空闲 1275 MiB）、功耗峰值 92.75 W（stage1 r3）/92.25 W（ub256 r2）、温度峰值 79.29 °C（blocks3 r2）、利用率峰值 98%（blocks3 r2）；瞬时峰值、逐 burst 曲线、降频原因未捕获；`nvidia-smi` power limit 查询为 `[N/A]`（表头显示 95 W 上限）。54/106 个样本为空闲/间隙样本（含运行后至 18:30:07 的采样）。
6. **调度行为推断**：日志只有每步总 prefill 行数、limit、blocks，无逐槽分配明细；FIFO 顺序与连续块分配由源码（`server-context.cpp` `0d8cdb99…`）和行序列推断。v3c 日志显示同一命令内每轮 c4 的 prefill 模式可在 r1/r2 与 r3 间轻微变化（17 步 vs 16 步；blocks3 11 步 vs 12 步），与槽到达/实际剩余量边界有关，未逐槽验证。
7. **平台与背景负载**：WDDM 笔记本 GPU 共享桌面（运行前后显存基线 999–1482 MiB 常驻，Chrome/explorer 等）；未切换独占模式；已确认前后无 llama-server/实验进程，但未隔离桌面后台负载；采样器与命令并行运行，开销未单独量化。
8. **版本与源码**：使用 18:14 编译的二进制、`server-context.cpp` 18:14:08 版与带 `--blocks` 的扫测脚本（哈希见上表）；本任务未修改/重编译/运行单元测试；预检、manifest、后检哈希一致，未见任务期间并发修订；未提交 git。若后续工作区继续修订，本报告数值仅对应上述运行时版本。

## 附：可审计材料与原始数据

- 结果与日志：[命令 1 results.json](./build/pipeline-v3c-stage1/results.json)、[summary.csv](./build/pipeline-v3c-stage1/summary.csv)、[运行日志](./build/pipeline-v3c-stage1.log)；[命令 2 results.json](./build/pipeline-v3c-blocks3/results.json)、[summary.csv](./build/pipeline-v3c-blocks3/summary.csv)、[运行日志](./build/pipeline-v3c-blocks3.log)；[命令 3 results.json](./build/pipeline-v3c-ub256/results.json)、[summary.csv](./build/pipeline-v3c-ub256/summary.csv)、[运行日志](./build/pipeline-v3c-ub256.log)；各 `logs/` 下 9/4/4 个服务端日志。
- 独立审计：[pipeline-v3c-audit.py](./build/pipeline-v3c-audit.py)、[pipeline-v3c-audit.json](./build/pipeline-v3c-audit.json)、[审计输出](./build/pipeline-v3c-audit-output.txt)；复算命令 `python -B build/pipeline-v3c-audit.py`，输出 `AUDIT: PASS`。
- 环境与资源：[运行前预检](./build/pipeline-v3c-preflight.txt)、[运行后后检](./build/pipeline-v3c-postflight.txt)、[GPU 采样 CSV](./build/pipeline-v3c-gpu.csv)。
- 旧数据（只读参考，未改动）：[多请求实验-v3.md](./多请求实验-v3.md)、[多请求实验-v3b.md](./多请求实验-v3b.md)、`build/pipeline-v3-stage1/2`、`build/pipeline-v3b-stage1/2`。

### 逐轮 GPU 采样汇总（映射到 run 的 `started_at..finished_at`）

| 轮次 | 样本数 | 显存已用范围 MiB | 最低空闲 MiB | 功耗范围 W | 温度范围 °C | 利用率范围 % |
|---|---:|---|---:|---|---|---|
| stage1:r1 | 9 | 1197–6525 | 1432 | 16.89–85.89 | 54.56–75.16 | 3–94 |
| stage1:r2 | 10 | 1099–6475 | 1482 | 16.40–91.41 | 63.29–77.80 | 1–92 |
| stage1:r3 | 9 | 5989–6410 | 1547 | 17.11–92.75 | 64.03–78.54 | 2–91 |
| blocks3:r1 | 6 | 5913–6539 | 1418 | 20.86–87.18 | 61.33–76.54 | 18–97 |
| blocks3:r2 | 6 | 1310–6663 | 1294 | 16.56–90.65 | 63.60–79.29 | 0–98 |
| ub256:r1 | 6 | 5267–6682 | 1275 | 16.68–89.39 | 60.67–74.16 | 4–92 |
| ub256:r2 | 6 | 6239–6681 | 1276 | 18.71–92.25 | 63.11–78.83 | 18–92 |

空闲/间隙样本 54 个：显存已用 1016–1440 MiB、功耗最高 84.39 W（含命令间与运行后读数）。所有 run 完成且无 OOM；运行后无残留 `llama-server.exe`/python 实验进程。

### 原始轮次数据（每格：吞吐 tk/s / 先发最大间隔 ms / 最慢 TTFT ms）

命令 1（stage1，ub=64，3 轮）：

| ubatch | 并发 | 策略 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---:|---:|---|---|---|---|
| 64 | 1 | native | 36.28/30.0/184.4 | 36.17/28.2/190.4 | 36.78/27.5/191.4 |
| 64 | 1 | adaptive-v2 | 36.30/27.0/196.6 | 36.67/27.7/174.3 | 36.94/27.7/183.1 |
| 64 | 1 | adaptive-v3 | 35.97/27.9/188.9 | 36.66/28.4/175.1 | 37.13/27.5/179.5 |
| 64 | 2 | native | 33.31/172.8/424.5 | 33.66/170.5/416.4 | 47.07/174.9/430.9 |
| 64 | 2 | adaptive-v2 | 47.10/83.0/505.7 | 46.16/87.5/524.0 | 46.33/89.3/523.4 |
| 64 | 2 | adaptive-v3 | 45.75/85.8/568.4 | 45.16/88.4/566.6 | 45.63/83.7/564.4 |
| 64 | 4 | native | 48.11/244.1/1546.7 | 47.48/248.2/1561.5 | 48.77/244.2/1547.1 |
| 64 | 4 | adaptive-v2 | 45.74/156.2/1762.7 | 46.00/151.8/1755.3 | 45.92/148.1/1737.5 |
| 64 | 4 | adaptive-v3 | 44.60/151.0/1870.0 | 44.23/151.6/1882.4 | 44.74/152.4/1836.3 |

命令 2（blocks3，ub=64，2 轮）：

| ubatch | 并发 | 策略 | 第 1 轮 | 第 2 轮 |
|---:|---:|---|---|---|
| 64 | 1 | native | 35.79/27.6/194.9 | 35.05/30.5/183.1 |
| 64 | 1 | adaptive-v3 | 36.45/27.4/185.3 | 36.87/27.4/174.4 |
| 64 | 2 | native | 33.07/180.7/429.9 | 44.72/184.9/467.0 |
| 64 | 2 | adaptive-v3 | 46.61/141.6/434.7 | 33.35/143.3/445.3 |
| 64 | 4 | native | 46.70/224.0/1600.7 | 46.32/255.7/1631.4 |
| 64 | 4 | adaptive-v3 | 47.26/185.5/1603.6 | 46.82/192.1/1686.2 |

命令 3（ub256，2 轮）：

| ubatch | 并发 | 策略 | 第 1 轮 | 第 2 轮 |
|---:|---:|---|---|---|
| 256 | 1 | native | 36.67/27.1/199.0 | 34.71/27.2/256.3 |
| 256 | 1 | adaptive-v3 | 36.22/27.5/198.9 | 35.98/28.9/194.5 |
| 256 | 2 | native | 48.79/153.0/365.7 | 45.34/160.9/376.7 |
| 256 | 2 | adaptive-v3 | 47.79/157.7/352.3 | 46.94/171.3/377.6 |
| 256 | 4 | native | 51.63/202.6/1292.8 | 48.64/268.1/1470.7 |
| 256 | 4 | adaptive-v3 | 51.58/187.2/1264.1 | 51.06/212.9/1361.2 |
