[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int] $Port = 9981,

    [ValidateRange(512, 262144)]
    [int] $Context = 32768,

    [switch] $Plain,

    [switch] $GpuOnly,

    [ValidateSet('native','fixed','adaptive-v1','adaptive-v2','adaptive-v3','adaptive')]
    [string] $Pipeline,

    [ValidateSet(64,128,256)]
    [int] $Ubatch = 64,

    [ValidateRange(1,4)]
    [int] $Blocks = 0
)

$ErrorActionPreference = 'Stop'
if ($Pipeline) {
    if ($GpuOnly) { throw '多请求实验仅支持普通 CUDA。' }
    $Plain = $true
    if (-not $PSBoundParameters.ContainsKey('Context')) { $Context = 4096 }
    if (-not $PSBoundParameters.ContainsKey('Ubatch')) { $Ubatch = 256 }
}
$slots = if ($Pipeline) { 4 } else { 1 }
if ($Plain -and $GpuOnly) { throw '请选择 -Plain 或 -GpuOnly 中的一项。' }
$server = Join-Path $PSScriptRoot 'build-base\bin\Release\llama-server.exe'
$mpiFolder = if ($env:QWEN_COURSE_MPI_BIN) { $env:QWEN_COURSE_MPI_BIN } else { 'C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin' }
$mpi = Join-Path $mpiFolder 'mpiexec.exe'
$target = if ($env:QWEN_COURSE_MODEL) { $env:QWEN_COURSE_MODEL } else {
    (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'smoke-9931.json') -Raw | ConvertFrom-Json).model
}
$draft = if ($env:QWEN_COURSE_DRAFT) { $env:QWEN_COURSE_DRAFT } else { 'D:\AI\Models\Qwen3.5-9B-DFlash\qwen3.5-9b-dflash-Q4_K_M.gguf' }
$useMpi = -not ($Plain -or $GpuOnly)
$required = @($server, $target)
if (-not $Plain) { $required += $draft }
if ($useMpi) { $required += @($mpi, (Join-Path $mpiFolder 'impi.dll')) }
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "找不到所需文件 $path" }
}

$probe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
try {
    $probe.Start()
} catch [System.Net.Sockets.SocketException] {
    throw "本地端口 $Port 无法绑定，请用 -Port 指定其他端口。"
} finally {
    $probe.Stop()
}

$launchEnv = @{
    PATH = "$mpiFolder;$env:PATH"
    LLAMA_COURSE_PREFILL = $Pipeline
    LLAMA_COURSE_PREFILL_BLOCKS = $null
    I_MPI_PIN = '0'
    LLAMA_COURSE_SEARCH = $null
    LLAMA_COURSE_SEARCH_SELF_TEST = $null
    LLAMA_COURSE_ALWAYS_CLONE_SAMPLER = $null
    LLAMA_COURSE_DISABLE_FAST_GREEDY = $null
    LLAMA_COURSE_BATCH_GREEDY = $null
    LLAMA_COURSE_DFLASH_GPU_GREEDY = $null
    GGML_CUDA_COURSE_MMQ_PIPELINE3 = $null
    GGML_CUDA_COURSE_MMQ_L2_PREFETCH = $null
    GGML_CUDA_COURSE_MMQ_NMT1 = $null
    GGML_CUDA_COURSE_MMQ_Q6K_TALL = $null
    GGML_CUDA_COURSE_FUSE_GATE_UP = $null
    GGML_CUDA_Q4K_REUSE = $null
}
if (-not $Plain) {
    $launchEnv.LLAMA_COURSE_BATCH_GREEDY = '1'
    $launchEnv.LLAMA_COURSE_DFLASH_GPU_GREEDY = '1'
    $launchEnv.GGML_CUDA_COURSE_MMQ_NMT1 = '1'
    $launchEnv.GGML_CUDA_COURSE_FUSE_GATE_UP = '1'
}
if ($useMpi) { $launchEnv.LLAMA_COURSE_SEARCH = 'overlap' }
if ($Plain) { $launchEnv.LLAMA_COURSE_DISABLE_FAST_GREEDY = '1' }
if ($Blocks -gt 0) {
    if (-not $Pipeline) { throw '请同时指定 -Pipeline 才能使用 -Blocks。' }
    $launchEnv.LLAMA_COURSE_PREFILL_BLOCKS = "$Blocks"
}

$originalEnv = @{}
foreach ($key in $launchEnv.Keys) {
    $originalEnv[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
    [Environment]::SetEnvironmentVariable($key, $launchEnv[$key], 'Process')
}

$alias = 'qwen-fast'
$serverArgs = @(
    '-m', $target, '-ngl', '99', '-np', "$slots", '-c', "$Context", '-b', '256', '-ub', "$Ubatch",
    '-fa', 'on', '-t', '4', '-tb', '4', '--host', '127.0.0.1', '--port', "$Port",
    '--alias', $alias, '--temp', '0', '--top-k', '1'
)
try {
    Write-Host "服务就绪后打开 http://127.0.0.1:$Port"
    Write-Host "API 地址 http://127.0.0.1:$Port/v1"
    Write-Host "当前终端按 Ctrl+C 停止。"
    if ($Plain) {
        & $server @serverArgs --spec-type none
    } else {
        $serverArgs += @(
            '-md', $draft, '-ngld', '99', '--spec-draft-n-max', '8', '--spec-draft-n-ubatch', '64'
        )
        if ($useMpi) {
            & $mpi -localonly -n 3 $server @serverArgs --spec-type 'ngram-simple,draft-dflash' --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 8
        } else {
            & $server @serverArgs --spec-type draft-dflash
        }
    }
    if ($LASTEXITCODE -ne 0) {
        throw "推理服务退出，退出码为 $LASTEXITCODE。"
    }
} finally {
    foreach ($key in $originalEnv.Keys) {
        [Environment]::SetEnvironmentVariable($key, $originalEnv[$key], 'Process')
    }
    # Match the executable and the listener port before cleaning up detached ranks.
    $ranks = @(Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ExecutablePath -eq $server -and $_.CommandLine -match "--port\s+$Port(?:\s|$)" -and $_.CommandLine -match "--alias\s+$alias(?:\s|$)" })
    if ($ranks.Count -gt 0) {
        $proxies = @($ranks.ParentProcessId | Sort-Object -Unique)
        $ranks | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
        Get-Process -Id $proxies -ErrorAction SilentlyContinue |
            Where-Object ProcessName -eq 'hydra_pmi_proxy' | Stop-Process -ErrorAction SilentlyContinue
    }
}
