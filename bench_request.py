#!/usr/bin/env python3
"""Send one streaming text completion request to a local llama-server and record timings.

Usage: python bench_request.py --port 9931 --n-predict 128 --out result.json [--prompt "..."]
"""
import argparse
import json
import socket
import time
import urllib.request

DEFAULT_PROMPT = "List the first 100 positive integers in order, separated by commas. 1, 2,"


def wait_ready(port, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9931)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--out", default="")
    ap.add_argument("--wait", type=int, default=90)
    ap.add_argument("--backend-sampling", action="store_true")
    args = ap.parse_args()

    if not wait_ready(args.port, args.wait):
        raise SystemExit(f"server on port {args.port} not ready")

    req = {
        "prompt": args.prompt,
        "n_predict": args.n_predict,
        "temperature": 0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "stream": True,
        "return_tokens": True,
    }
    if args.backend_sampling:
        req["backend_sampling"] = True

    data = json.dumps(req).encode()
    r = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/completion", data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    events = []
    final = None
    with urllib.request.urlopen(r, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            t = time.perf_counter() - t0
            if obj.get("stop"):
                final = obj
            else:
                events.append({"t": t, "content": obj.get("content"), "tokens": obj.get("tokens")})

    elapsed = time.perf_counter() - t0
    out = {"port": args.port, "request": req, "elapsed_s": elapsed,
           "n_chunks": len(events), "events": events, "final": final}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({
        "elapsed_s": round(elapsed, 3),
        "chunks": len(events),
        "tokens_predicted": None if final is None else final.get("tokens_predicted"),
        "tokens_evaluated": None if final is None else final.get("tokens_evaluated"),
        "timings": None if final is None else final.get("timings"),
        "stop_type": None if final is None else final.get("stop_type"),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
