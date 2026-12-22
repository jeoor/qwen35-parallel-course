"""Force c2 warmup follower order to test slot-dependent decode slowdown."""
import argparse
import json
import os
import runpy
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parent
base = runpy.run_path(str(ROOT / "bench-qwen.py"))


def make_runner(port, ready):
    def generate(i):
        prompt = ("List all numbers from 1 through 200, one per line.\n1\n2\n" if not i else
                  f"Document {i}\n" + base["REPEAT"] * (10 + 11 * i) +
                  f"\nWrite a numbered list of 20 safety checks for gauge {i}.\n1.")
        payload = dict(prompt=prompt, n_predict=32 if i else 64, temperature=0, top_k=1,
                       seed=42, cache_prompt=False, return_tokens=True, stream=True)
        start = time.perf_counter()
        times, ids, parts = [], [], []
        event = None
        with base["request"](port, "completion", payload) as stream:
            for line in stream:
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                event = json.loads(line[5:])
                if "error" in event:
                    raise RuntimeError(event)
                parts.append(event.get("content", ""))
                if event.get("tokens"):
                    times.append(time.perf_counter() - start)
                    ids.extend(event["tokens"])
                    if not i:
                        ready.set()
                if event.get("stop"):
                    break
        if not times or not event or not event.get("stop"):
            raise RuntimeError(("incomplete", len(ids)))
        return dict(index=i, ids=ids, text="".join(parts), stop=event["stop_type"],
                    ttft=times[0], times=times, elapsed=time.perf_counter() - start,
                    pps=(event.get("timings") or {}).get("predicted_per_second"))

    return generate


def wait_health(proc, port):
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError("server exited")
        try:
            with base["request"](port, "health") as response:
                if json.load(response).get("status") == "ok":
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("startup")


def run_round(order, round_no, out_dir, measure, kv_unified=False, pair=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("LLAMA_COURSE_", "GGML_CUDA_COURSE_")):
            del env[key]
    env.update(PATH=str(base["MPI"].parent) + os.pathsep + env["PATH"],
               LLAMA_COURSE_PREFILL="native", LLAMA_COURSE_DISABLE_FAST_GREEDY="1")
    cmd = [str(base["BIN"]), "-m", str(base["MODEL"]), "-ngl", "99", "-np", "4", "-c", "4096",
           "-b", "256", "-ub", "64", "-fa", "on", "-t", "4", "-tb", "4", "--spec-type", "none",
           "--host", "127.0.0.1", "--port", str(port)]
    if kv_unified:
        cmd.append("--kv-unified")
    log_path = out_dir / f"order-{'-'.join(map(str, order))}-r{round_no}.log"
    result = {"order": order, "round": round_no, "command": cmd}
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(proc, port)
            ready = Event()
            with ThreadPoolExecutor(4) as pool:
                g = make_runner(port, ready)
                jobs = {0: pool.submit(g, 0)}
                if not ready.wait(10):
                    raise TimeoutError("first token")
                for idx in order:
                    jobs[idx] = pool.submit(g, idx)
                    time.sleep(0.12)
                warmup = {k: v.result() for k, v in jobs.items()}
            result["warmup"] = [{k: r[k] for k in ("index", "ttft", "pps", "elapsed")} for r in warmup.values()]
            # measured c2: request 0 then the selected follower (default follower 1, 379 tokens)
            if pair:
                with ThreadPoolExecutor(2) as pool:
                    g = make_runner(port, Event())
                    jobs = [pool.submit(g, i) for i in pair]
                    rows = [j.result() for j in jobs]
            else:
                ready = Event()
                with ThreadPoolExecutor(2) as pool:
                    g = make_runner(port, ready)
                    j0 = pool.submit(g, 0)
                    if not ready.wait(10):
                        raise TimeoutError("first token measured")
                    j1 = pool.submit(g, measure)
                    rows = [j0.result(), j1.result()]
            duration = max(r["elapsed"] for r in rows)
            result["measured"] = dict(
                tps=sum(len(r["ids"]) for r in rows) / duration,
                rows=[{k: r[k] for k in ("index", "ids", "stop", "ttft", "pps", "elapsed")} for r in rows],
            )
            # parse slot assignment from server log
            txt = log_path.read_text(encoding="utf8", errors="replace")
            result["slot_lines"] = [line for line in txt.splitlines() if "selected slot" in line or "launch_slot_" in line]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="build/c2-slot-probe")
    parser.add_argument("--measure", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--kv-unified", action="store_true")
    parser.add_argument("--pair", default="", help="two follower indices, e.g. 1,2 (no req0)")
    args = parser.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["powershell", "-NoProfile", "-Command",
                       "if (Get-Process llama-server -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"],
                      capture_output=True).returncode != 0:
        raise SystemExit("llama-server already running")
    all_results = []
    # A: 379-token follower first (slot1); B: 379-token follower last (slot3); C: 379 in slot2
    pair = tuple(int(x) for x in args.pair.split(",")) if args.pair else None
    orders = ([1, 2, 3],) if pair else ([1, 2, 3], [2, 3, 1], [2, 1, 3])
    for round_no, order in enumerate(orders, 1):
        print(f"round {round_no} order {order}", flush=True)
        r = run_round(order, round_no, out_dir, args.measure, args.kv_unified, pair)
        all_results.append(r)
        print(json.dumps({k: r["measured"][k] for k in ("tps",)}, ensure_ascii=False),
              [(x["index"], round(x["pps"] or 0, 1)) for x in r["measured"]["rows"]],
              flush=True)
        (out_dir / "results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
