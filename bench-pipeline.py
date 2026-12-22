"""Staggered concurrent requests on a single four-slot plain CUDA server."""
import json, os, runpy, socket, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Event

base = runpy.run_path(str(Path(__file__).with_name("bench-qwen.py")))
out = base["ROOT"] / "build" / os.environ.get("QWEN_PIPELINE_RUN", time.strftime("pipeline-%Y%m%d-%H%M%S"))
out.mkdir()
print(out, flush=True)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

def generate(i, ready):
    prompt = ("List all numbers from 1 through 200, one per line.\n1\n2\n" if not i else
              f"Document {i}\n" + base["REPEAT"] * (10 + 11*i) +
              f"\nWrite a numbered list of 20 safety checks for gauge {i}.\n1.")
    payload = dict(prompt=prompt, n_predict=32 if i else 64, temperature=0, top_k=1,
                   seed=42, cache_prompt=False, return_tokens=True, stream=True)
    start = time.perf_counter()
    times, ids, parts = [], [], []
    with base["request"](port, "completion", payload) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event)
            parts.append(event.get("content", ""))
            if event.get("tokens"):
                times.append(time.perf_counter()-start)
                ids.extend(event["tokens"])
                if not i:
                    ready.set()
            if event.get("stop"):
                break
    if not times or not event.get("stop") or len(ids) < event["timings"]["predicted_n"] - int(event["stop_type"]=="eos"):
        raise RuntimeError(("incomplete trace", len(ids), event))
    return dict(ids=ids, text="".join(parts), stop=event["stop_type"], ttft=times[0],
                elapsed=time.perf_counter()-start, times=times, timings=event["timings"])

def burst(n):
    ready = Event()
    with ThreadPoolExecutor(n) as pool:
        start = time.perf_counter()
        jobs = [pool.submit(generate, 0, ready)]
        if not ready.wait(10):
            jobs[0].result()
            raise TimeoutError()
        jobs.extend(pool.submit(generate, i, ready) for i in range(1,n))
        rows = [j.result() for j in jobs]
        duration = time.perf_counter()-start
    t = rows[0]["times"]
    return dict(rows=rows, tps=sum(len(r["ids"]) for r in rows)/duration,
                gap_ms=1000*max((b-a for a,b in zip(t,t[1:])), default=0),
                ttft_ms=1000*max(r["ttft"] for r in rows), duration=duration)

data = {policy: {n: [] for n in (1, 2, 4)} for policy in ("native", "fixed", "adaptive")}
orders = (
    ("native", "fixed", "adaptive"),
    ("fixed", "adaptive", "native"),
    ("adaptive", "native", "fixed"),
)
order = []
commands = {}

def save_results():
    (out/"results.json").write_text(
        json.dumps(dict(order=order, commands=commands, data=data)), encoding="utf8")

for round_number, policies in enumerate(orders, 1):
    for policy in policies:
        print(f"Round {round_number} / {policy} / warmup", flush=True)
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(("LLAMA_COURSE_", "GGML_CUDA_COURSE_")):
                del env[key]
        env.update(PATH=str(base["MPI"].parent)+os.pathsep+env["PATH"],
                   LLAMA_COURSE_PREFILL=policy, LLAMA_COURSE_DISABLE_FAST_GREEDY="1")
        cmd = [str(base["BIN"]), "-m",str(base["MODEL"]),"-ngl","99","-np","4","-c","4096",
               "-b","256","-ub","64","-fa","on","-t","4","-tb","4","--spec-type","none",
               "--host","127.0.0.1","--port",str(port)]
        commands[policy] = cmd
        order.append(policy)
        with (out/f"{policy}.log").open("ab") as log:
            proc = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(f"see {policy}.log")
                    try:
                        with base["request"](port,"health") as response:
                            if json.load(response)["status"]=="ok":
                                break
                    except OSError:
                        time.sleep(.5)
                else:
                    raise TimeoutError("startup")
                burst(4)
                save_results()
                for n in (1,2,4):
                    data[policy][n].append(burst(n))
                    trials = data[policy][n]
                    pairs = [(a,b) for trial,ref in zip(trials,data["native"][n])
                             for a,b in zip(trial["rows"],ref["rows"])]
                    exact = sum(a["ids"]==b["ids"] and a["stop"]==b["stop"] for a,b in pairs)
                    print(round_number,policy,n,{k:round(median(t[k] for t in trials),2)
                                                for k in ("tps","gap_ms","ttft_ms","duration")},
                          f"exact={exact}/{len(pairs)}",flush=True)
                    save_results()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=20)
