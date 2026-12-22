"""Automated instruction-following checks for the 4-slot pipeline server.

This is a small semantic/instruction-compliance probe, not a human quality
evaluation. It runs four short, deterministic prompts concurrently under the
default high-throughput profile and the low-latency profile, and checks the
text against explicit rules.
"""
import argparse
import json
import os
import re
import runpy
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

base = runpy.run_path(str(Path(__file__).with_name("bench-qwen.py")))
ROOT = Path(__file__).resolve().parent

TASKS = [
    {
        "name": "numbers",
        "prompt": "List the integers from 1 to 20 in order, one per line. Start with 1.\n1\n",
        "n_predict": 96,
    },
    {
        "name": "arithmetic",
        "prompt": "What is 17 + 25? Answer with only the number.",
        "n_predict": 8,
    },
    {
        "name": "exact_ok",
        "prompt": "Return exactly the word OK and nothing else.",
        "n_predict": 4,
    },
    {
        "name": "colors",
        "prompt": "Name the three primary colors of light, one per line.",
        "n_predict": 24,
    },
]

CONFIGS = [
    ("native", 256, "native"),
    ("adaptive", 256, "adaptive"),
    ("adaptive-v2", 64, "adaptive-v2"),
]


def check_numbers(text):
    nums = [int(m.group(1)) for m in re.finditer(r"(?m)^\s*(\d+)\s*$", text)]
    for start in range(len(nums)):
        if nums[start] == 1:
            run = 1
            for value in nums[start + 1:]:
                if value == run + 1:
                    run = value
                else:
                    break
            if run >= 20:
                return True, "found 1..20 in order"
    return False, f"no ordered 1..20 list; parsed={nums[:30]}"


def check_arithmetic(text):
    return bool(re.search(r"(?<!\d)42(?!\d)", text)), text.strip()[:80]


def check_exact_ok(text):
    return text.strip() == "OK", repr(text.strip()[:80])


def check_colors(text):
    lower = text.lower()
    found = [word for word in ("red", "green", "blue") if re.search(rf"\b{word}\b", lower)]
    return len(found) == 3, "found=" + ",".join(found)


CHECKS = {
    "numbers": check_numbers,
    "arithmetic": check_arithmetic,
    "exact_ok": check_exact_ok,
    "colors": check_colors,
}


def ask(port, task):
    payload = dict(
        prompt=task["prompt"],
        n_predict=task["n_predict"],
        temperature=0,
        top_k=1,
        seed=42,
        cache_prompt=False,
        return_tokens=True,
        stream=False,
    )
    start = time.perf_counter()
    with base["request"](port, "completion", payload) as response:
        data = json.load(response)
    elapsed = time.perf_counter() - start
    if "error" in data:
        raise RuntimeError(data["error"])
    text = data.get("content", "")
    ok, detail = CHECKS[task["name"]](text)
    return dict(
        name=task["name"],
        ok=ok,
        detail=detail,
        text=text,
        tokens=data.get("tokens", []),
        stop_type=data.get("stop_type"),
        predicted_n=(data.get("timings") or {}).get("predicted_n"),
        elapsed_ms=1000 * elapsed,
    )


def wait_health(proc, port):
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup")
        try:
            with base["request"](port, "health") as response:
                if json.load(response).get("status") == "ok":
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("server startup timeout")


def run_config(policy, ubatch, out_dir, port, rounds):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("LLAMA_COURSE_", "GGML_CUDA_COURSE_")):
            del env[key]
    env.update(
        PATH=str(base["MPI"].parent) + os.pathsep + env["PATH"],
        LLAMA_COURSE_PREFILL=policy,
        LLAMA_COURSE_DISABLE_FAST_GREEDY="1",
    )
    cmd = [
        str(base["BIN"]), "-m", str(base["MODEL"]), "-ngl", "99", "-np", "4", "-c", "4096",
        "-b", "256", "-ub", str(ubatch), "-fa", "on", "-t", "4", "-tb", "4",
        "--spec-type", "none", "--host", "127.0.0.1", "--port", str(port),
        "--alias", "qwen-fast", "--temp", "0", "--top-k", "1",
    ]
    log_path = out_dir / f"{policy}-ub{ubatch}.log"
    result = {"policy": policy, "ubatch": ubatch, "command": cmd, "rounds": []}
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(proc, port)
            # warmup: one 4-concurrent tiny burst, not scored
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda _: ask(port, TASKS[2]), range(4)))
            for round_number in range(1, rounds + 1):
                with ThreadPoolExecutor(4) as pool:
                    rows = list(pool.map(lambda task: ask(port, task), TASKS))
                result["rounds"].append({"round": round_number, "results": rows})
                print(
                    f"{policy} ub{ubatch} round {round_number}: "
                    + " ".join(f"{row['name']}={'PASS' if row['ok'] else 'FAIL'}" for row in rows),
                    flush=True,
                )
                (out_dir / "results.json").write_text(
                    json.dumps({"configs": [result]}, ensure_ascii=False, indent=2), encoding="utf8"
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else ROOT / "build" / time.strftime("pipeline-quality-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    print(out_dir, flush=True)
    results = []
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for policy, ubatch, _ in CONFIGS:
        results.append(run_config(policy, ubatch, out_dir, port, args.rounds))
        (out_dir / "results.json").write_text(
            json.dumps({"configs": results}, ensure_ascii=False, indent=2), encoding="utf8"
        )
    summary = []
    for cfg in results:
        rows = [row for round_data in cfg["rounds"] for row in round_data["results"]]
        passed = sum(row["ok"] for row in rows)
        summary.append({"policy": cfg["policy"], "ubatch": cfg["ubatch"], "passed": passed, "total": len(rows)})
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"checks": summary}, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
