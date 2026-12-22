import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "build-base/bin/Release/llama-server.exe"
MODEL = Path(os.environ.get("QWEN_COURSE_MODEL") or json.loads((ROOT / "smoke-9931.json").read_text(encoding="utf-8-sig"))["model"])
DRAFT = Path(os.environ.get("QWEN_COURSE_DRAFT") or r"D:\AI\Models\Qwen3.5-9B-DFlash\qwen3.5-9b-dflash-Q4_K_M.gguf")
MPI = Path(os.environ.get("QWEN_COURSE_MPI_BIN") or r"C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin") / "mpiexec.exe"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ROWS = "\n".join(f"Record {i:02d} | valve={i % 7} | shelf={i:02d} | status=verified" for i in range(1, 41))
CODE = "\n".join(f'    total += values.get("field_{i:02d}", {i})' for i in range(1, 28))
REPEAT = "The gauge is steady, the valve is closed, and the meter is reset.\n"
CASES = {
    "numeric": ("Continue the positive integers in ascending order: 1, 2, 3, 4, 5,", 192),
    "technical": ("Explain how a CPU cache affects a sequential array scan. Explain spatial locality and give a concrete C example.\nAnswer:", 192),
    "copy": ("Copy the 40 records below verbatim. Keep the original order.\n" + ROWS +
             "\nCopy starts below:\n" + ROWS.splitlines()[0] + "\n", 256),
    "rewrite": ("Change only the function name in this Python function to sum_fields. Keep all other statements.\n"
                "def collect_fields(values):\n    total = 0\n" + CODE +
                "\n    return total\n\nRevised code:\ndef sum_fields(values):\n    total = 0\n", 256),
    "repeat": ("Repeat this line verbatim on every following line:\n" + REPEAT * 8, 256),
    "chinese": ("请用简洁的中文说明如何验证一道并行计算作业的加速比。举三个不同的对照实验。\n答：", 192),
    "math": ("A shop has 18 boxes of 12 parts and sells 79 parts. How many parts remain? Show the calculation.\nAnswer:", 128),
    "chinese_network": ("用中文说明家庭路由器、交换机和无线接入点分别做什么。按设备分段，并举一个实际组网的例子。\n答：", 256),
    "english_io": ("Explain blocking I/O, asynchronous I/O and polling to a systems programming student. Use examples from reading a file and serving an HTTP request.\nAnswer:", 256),
}


def request(port, endpoint, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{endpoint}", data=body,
                                 headers={"Content-Type": "application/json"})
    return HTTP.open(req, timeout=120)


def complete(port, prompt, limit):
    start = time.perf_counter()
    payload = dict(prompt=prompt, n_predict=limit, temperature=0, top_k=1, seed=42,
                   cache_prompt=False, return_tokens=True, stream=True)
    first = None
    ids = []
    chunks = []
    final = None
    with request(port, "completion", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            chunk = event.get("content", "")
            if chunk and first is None:
                first = time.perf_counter()
            chunks.append(chunk)
            ids.extend(event.get("tokens", []))
            if event.get("stop"):
                final = event
    elapsed = time.perf_counter() - start
    if final is None:
        raise RuntimeError("No final response")
    text = "".join(chunks)
    if len(ids) < final["timings"]["predicted_n"] - int(final.get("stop_type") == "eos"):
        payload["stream"] = False
        with request(port, "completion", payload) as response:
            other = json.load(response)
        if other["content"] != text or other["stop_type"] != final["stop_type"]:
            raise RuntimeError("Token trace retry changed the response")
        ids = other["tokens"]
    return dict(text=text, tokens=ids, stop_type=final["stop_type"], timings=final["timings"],
                elapsed_s=elapsed, ttft_s=None if first is None else first - start)


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def options(mode, width, draft_p_min=None, backend_sampling=False):
    flags = []
    if mode.startswith("dflash") or mode.startswith("mpi-dflash"):
        flags += ["--spec-type", "ngram-simple,draft-dflash" if mode.startswith("mpi-dflash") else "draft-dflash",
                  "-md", str(DRAFT), "-ngld", "99", "--spec-draft-n-max", str(width),
                  "--spec-draft-n-ubatch", "64"]
        if draft_p_min is not None:
            flags += ["--spec-draft-p-min", str(draft_p_min)]
    elif mode.startswith("plain"):
        flags += ["--spec-type", "none"]
    if mode in ("serial", "index", "omp", "mpi", "hybrid", "overlap", "all-serial",
                "mpi-dflash", "mpi-dflash-fixed", "mpi-dflash-nobackoff", "mpi-dflash-backoff",
                "mpi-dflash-a48", "mpi-dflash-a48x2", "mpi-dflash-a48w4"):
        flags += ([] if mode.startswith("mpi-dflash") else ["--spec-type", "ngram-simple"])
        flags += ["--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", str(width)]
    if mode in ("dflash-adaptive", "mpi-dflash-backoff"):
        flags += ["--spec-adaptive", "--spec-adaptive-backoff", "--spec-adaptive-k-max", str(width)]
    if mode in ("mpi-dflash", "mpi-dflash-nobackoff"):
        flags += ["--spec-adaptive", "--spec-adaptive-k-max", str(width)]
    if mode == "mpi-dflash-a48":
        flags += ["--spec-adaptive", "--spec-adaptive-k-min", "4", "--spec-adaptive-k-max", "8",
                  "--spec-adaptive-k-step", "4", "--spec-adaptive-initial", "8",
                  "--spec-adaptive-explore", "1", "--spec-adaptive-window", "4"]
    if mode == "mpi-dflash-a48x2":
        flags += ["--spec-adaptive", "--spec-adaptive-k-min", "4", "--spec-adaptive-k-max", "8",
                  "--spec-adaptive-k-step", "4", "--spec-adaptive-initial", "8",
                  "--spec-adaptive-explore", "2", "--spec-adaptive-window", "4"]
    if mode == "mpi-dflash-a48w4":
        flags += ["--spec-adaptive", "--spec-adaptive-k-min", "4", "--spec-adaptive-k-max", "8",
                  "--spec-adaptive-k-step", "4", "--spec-adaptive-initial", "8",
                  "--spec-adaptive-explore", "2", "--spec-adaptive-window", "4",
                  "--spec-adaptive-warmup", "4", "--spec-log", "build/spec-a48w4.csv"]
    if backend_sampling:
        flags += ["--backend-sampling"]
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["plain", "dflash"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--draft-p-min", type=float, default=None)
    parser.add_argument("--backend-sampling", action="store_true")
    parser.add_argument("--ranks", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=BIN)
    parser.add_argument("--profile", type=Path, help="Optional path to nsys.exe for separate kernel measurements")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(commit=subprocess.check_output(["git", "-C", str(ROOT / "llama.cpp"),
                                                     "rev-parse", "HEAD"], text=True).strip(),
                    model=str(MODEL), draft=str(DRAFT), args={k: str(v) for k, v in vars(args).items()},
                    cases={name: CASES[name] for name in args.cases}, commands=[])
    with MODEL.open("rb") as f:
        manifest["model_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    result = []
    failures = []
    for rep in range(args.rounds):
        modes = args.modes[rep % len(args.modes):] + args.modes[:rep % len(args.modes)]
        for variant in modes:
            mode, _, experiment = variant.partition("@")
            shard_filter = experiment.endswith("-shard-filter")
            experiment = experiment.removesuffix("-shard-filter")
            port = port_number()
            cmd = [str(args.exe.resolve()), "-m", str(MODEL), "-ngl", "99", "-np", "1", "-c", str(args.context),
                   "-b", "256", "-ub", "64", "-fa", "on", "-t", str(args.threads), "-tb",
                   str(args.threads), "--host", "127.0.0.1", "--port", str(port)] + options(mode, args.width, args.draft_p_min, args.backend_sampling)
            env = os.environ.copy()
            env["PATH"] = str(MPI.parent) + os.pathsep + env["PATH"]
            env.pop("LLAMA_COURSE_SEARCH", None)
            env.pop("LLAMA_COURSE_SEARCH_FILTER", None)
            env.pop("GGML_CUDA_Q4K_REUSE", None)
            env.pop("LLAMA_COURSE_ALWAYS_CLONE_SAMPLER", None)
            env.pop("LLAMA_COURSE_DISABLE_FAST_GREEDY", None)
            env.pop("LLAMA_COURSE_BATCH_GREEDY", None)
            env.pop("LLAMA_COURSE_DFLASH_GPU_GREEDY", None)
            env.pop("GGML_CUDA_COURSE_MMQ_PIPELINE3", None)
            env.pop("GGML_CUDA_COURSE_MMQ_L2_PREFETCH", None)
            env.pop("GGML_CUDA_COURSE_MMQ_NMT1", None)
            env.pop("GGML_CUDA_COURSE_FUSE_GATE_UP", None)
            env.pop("GGML_CUDA_COURSE_MMQ_Q6K_TALL", None)
            if experiment == "gpu-l2":
                env["GGML_CUDA_COURSE_MMQ_L2_PREFETCH"] = "1"
            if experiment == "gpu-pipeline3":
                env["GGML_CUDA_COURSE_MMQ_PIPELINE3"] = "1"
            if experiment == "gpu-nmt1":
                env["GGML_CUDA_COURSE_MMQ_NMT1"] = "1"
            if experiment == "gpu-nmt1-gateup":
                env["GGML_CUDA_COURSE_MMQ_NMT1"] = "1"
                env["GGML_CUDA_COURSE_FUSE_GATE_UP"] = "1"
            if experiment == "gpu-q6tall":
                env["GGML_CUDA_COURSE_MMQ_Q6K_TALL"] = "1"
            if experiment in ("gpu", "gpu-both", "gpu-pipeline3", "gpu-l2", "gpu-nmt1", "gpu-q6tall", "gpu-nmt1-gateup"):
                env["LLAMA_COURSE_BATCH_GREEDY"] = "1"
            if experiment in ("gpu-both", "gpu-pipeline3", "gpu-l2", "gpu-nmt1", "gpu-q6tall", "gpu-nmt1-gateup"):
                env["LLAMA_COURSE_DFLASH_GPU_GREEDY"] = "1"
            if experiment in ("clone", "reference"):
                env["LLAMA_COURSE_ALWAYS_CLONE_SAMPLER"] = "1"
            if experiment == "reference":
                env["LLAMA_COURSE_DISABLE_FAST_GREEDY"] = "1"
            if experiment not in ("", "clone", "reference", "gpu", "gpu-both", "gpu-pipeline3", "gpu-l2", "gpu-nmt1", "gpu-q6tall", "gpu-nmt1-gateup"):
                raise ValueError(f"Unknown sampler variant: {experiment}")
            if mode == "plain-reuse":
                env["GGML_CUDA_Q4K_REUSE"] = "1"
            if mode in ("mpi", "hybrid", "overlap", "all-serial", "mpi-dflash", "mpi-dflash-fixed", "mpi-dflash-nobackoff", "mpi-dflash-backoff", "mpi-dflash-a48", "mpi-dflash-a48x2", "mpi-dflash-a48w4"):
                env["I_MPI_PIN"] = "0"
                env["LLAMA_COURSE_SEARCH"] = "overlap" if mode.startswith("mpi-dflash") else mode
                if shard_filter:
                    env["LLAMA_COURSE_SEARCH_FILTER"] = "1"
                cmd = [str(MPI), "-localonly", "-n", str(args.ranks)] + cmd
            elif shard_filter:
                raise ValueError("Shard filtering requires an MPI search mode")
            elif mode in ("serial", "index", "omp"):
                env["LLAMA_COURSE_SEARCH"] = mode
            if args.profile:
                cmd = [str(args.profile), "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none",
                       "--force-overwrite=true", "--duration=21", "--kill=true",
                       "-o", str(args.out / f"{rep}-{variant}")] + cmd
            log = args.out / f"{rep}-{variant}.log"
            manifest["commands"].append([rep, variant, cmd])
            (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            with log.open("wb") as stream:
                proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                try:
                    deadline = time.monotonic() + 90
                    while True:
                        if proc.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(f"Server startup failed, see {log}")
                        try:
                            with request(port, "health") as response:
                                if json.load(response)["status"] == "ok":
                                    break
                        except (OSError, urllib.error.URLError):
                            time.sleep(0.2)
                    for _ in range(args.warmups):
                        complete(port, CASES[args.cases[0]][0], 32)
                    for case in args.cases:
                        entry = dict(mode=variant, rep=rep, case=case, **complete(port, *CASES[case]))
                        result.append(entry)
                        print(rep, variant, case, round(entry["timings"]["predicted_per_second"], 2), flush=True)
                        (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                except (RuntimeError, TimeoutError, OSError, urllib.error.URLError) as err:
                    failures.append(dict(rep=rep, mode=variant, error=str(err)))
                    (args.out / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
                    print(err, flush=True)
                finally:
                    if proc.poll() is None:
                        import signal
                        try:
                            if mode in ("mpi", "hybrid", "overlap", "all-serial", "mpi-dflash", "mpi-dflash-fixed", "mpi-dflash-nobackoff", "mpi-dflash-backoff", "mpi-dflash-a48", "mpi-dflash-a48x2", "mpi-dflash-a48w4"):
                                # Hydra can detach local workers from the launcher process tree.
                                # All server ranks inherit the private benchmark port in their argv.
                                ps = (
                                    "$ErrorActionPreference = 'Stop'; "
                                    "$ranks = @(Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
                                    f"Where-Object {{ $_.CommandLine -match '--port[ ]+{port}(?:[ ]|$)' }}); "
                                    "$proxies = $ranks.ParentProcessId | Sort-Object -Unique; "
                                    "$ranks | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }; "
                                    "if ($proxies) { Get-Process -Id $proxies -ErrorAction SilentlyContinue | "
                                    "Where-Object ProcessName -eq hydra_pmi_proxy | Stop-Process -ErrorAction SilentlyContinue }"
                                )
                                # Hydra frequently exits while its ranks are being stopped.
                                # A vanished proxy must not abort the remaining benchmark rounds.
                                cleanup = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                                                         check=False, capture_output=True, timeout=12)
                                if cleanup.returncode:
                                    error = cleanup.stderr.decode(errors="replace").strip()
                                    print(f"MPI cleanup returned {cleanup.returncode}: {error}", file=sys.stderr)
                                if proc.poll() is None:
                                    subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                                                   check=False, capture_output=True)
                            elif not args.profile:
                                proc.send_signal(signal.CTRL_BREAK_EVENT)
                            proc.wait(timeout=25 if args.profile else 10)
                        except subprocess.TimeoutExpired:
                            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                                           check=False, capture_output=True)
                            proc.wait(timeout=10)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
