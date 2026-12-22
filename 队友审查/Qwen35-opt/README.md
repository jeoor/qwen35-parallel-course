# Qwen3.5-9B 优化代码交接

先看 [两次优化说明](两次优化说明.md)。本包提供源代码和补丁，需要小组原工程、已配置的 CUDA 和 MPI 编译环境，以及原来的主模型和草稿模型。

## 选一种接入方式

以小组 [qwen35-parallel-course](https://github.com/jeoor/qwen35-parallel-course) 的 `caa1ffb` 为参照，子模块 `llama.cpp` 版本为 `2b9b205d5200a3a38297807968fcd9107fae932b`。在工程副本或新分支上操作，先保存本地修改。

**方式一，应用补丁。** 将解压后的 `Qwen35-opt` 文件夹放在小组工程根目录，与 `llama.cpp` 文件夹并列。在工程根目录打开 PowerShell，先检查版本和补丁。

```powershell
git -C llama.cpp rev-parse HEAD
git -C llama.cpp status --short
git -C llama.cpp apply --check ../Qwen35-opt/patches/full.patch
```

确认两个目标文件没有未保存的改动、检查通过后再执行以下命令。若检查失败，请先比对差异。

```powershell
git -C llama.cpp apply ../Qwen35-opt/patches/full.patch
git -C llama.cpp diff --stat
```

`full.patch` 已包含两次修改。只想看分步变化时，可阅读 `patches/01-filter.patch` 和 `patches/02-prefill.patch`。如果已使用本次分享对应的第一版，只需检查和应用第二个补丁。

**方式二，直接替换源码。** 相同基线的干净副本可将 `src/tools/server/` 内两个 .cpp 文件复制到 `llama.cpp/tools/server/` 的同名位置。两种方式只用一种。

## 编译和启用

按小组原来的流程重新编译 llama-server，确认启动脚本指向新编译的程序。若使用小组已配置好的 build-base 目录，可在工程根目录执行以下命令。

```powershell
cmake --build build-base --config Release --target llama-server
```

检查小组启动脚本里的模型路径。在同一个 PowerShell 窗口中执行以下命令，保留原来的 MPI overlap 模式、固定 K = 8 和微批次 64。

```powershell
$env:OPT9_FILTER = "1"
$env:OPT9_PREFILL = "keep"
Remove-Item Env:OPT9_DYNAMIC -ErrorAction SilentlyContinue
.\qwen-fast.ps1 -Context 2048
```

源码本身需要显式启用这两个开关。测试第二版时，请求需指定 `cache_prompt=false`，其他触发条件见优化说明。若只启用第一版，把 `OPT9_PREFILL` 设为 `off`。关闭过滤需移除 `OPT9_FILTER` 环境变量，设为字符串 0 仍会启用。切换配置后重启服务。

## 文件对应关系

- `src/tools/server/course-search.cpp` 为位图筛选。搜索日志中的 `filtered` 表示跳过的查询数。
- `src/tools/server/server-context.cpp` 包含动态 K 和输入快照处理。动态 K 默认关闭。
- `data/v1.csv` 和 `data/ubatch.csv` 分别为第一次优化的两批对照，base 指小组版本。
- `data/v2.csv` 为第二次优化对照，v1 指开启过滤的第一版。count 为快照数，MiB 为各次快照大小之和。CSV 中 seconds、elapsed、ttft 的单位均为秒。

原小组源码的许可文件随包附于 LICENSE。
