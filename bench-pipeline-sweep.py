"""Interleaved single-GPU scheduler / ubatch sweep for the patched llama-server.

Compares the prefill scheduling policies exposed through LLAMA_COURSE_PREFILL
together with several server micro-batch sizes (-ub), while reusing the
workload, stagger pattern and timing definitions of bench-pipeline.py and
bench-qwen.py. Workspace defaults are never edited: every flag and environment
override is applied only to the child llama-server process.

Usage (from the repository root):
    python bench-pipeline-sweep.py --out build/pipeline-sweep-20261222-180000
    python bench-pipeline-sweep.py --policies native fixed adaptive-v3 \
        --ubatches 64 128 --rounds 2 --port 9981 --out build/my-sweep
    python bench-pipeline-sweep.py --policies adaptive-v3 --blocks 2 \
        --ubatches 64 128 --out build/pipeline-sweep-blocks2
    python bench-pipeline-sweep.py --policies native --spec-type draft-dflash \
        --draft-model D:\\AI\\Models\\Qwen3.5-9B-DFlash\\qwen3.5-9b-dflash-Q4_K_M.gguf \
        --fast-greedy allow --extra-env LLAMA_COURSE_BATCH_GREEDY=1 \
        --extra-env LLAMA_COURSE_DFLASH_GPU_GREEDY=1 --n-batch 512 --ubatches 64 128 \
        --out build/pipeline-sweep-dflash
    python bench-pipeline-sweep.py --dry-run
    python bench-pipeline-sweep.py --help

Policy / environment contract (checked against the server log after each run):
    policy          LLAMA_COURSE_PREFILL   expected `course_prefill policy=` id
    native          native                 0 (no non-zero course_prefill lines)
    fixed           fixed                  1
    adaptive-v1     adaptive-v1            2
    adaptive-v2     adaptive-v2            3
    adaptive-v3     adaptive-v3            4

Adaptive-v3 block override (--blocks N):
    LLAMA_COURSE_PREFILL_BLOCKS=N is passed only to adaptive-v3 child
    processes, after all inherited LLAMA_COURSE_* variables have been cleared.
    --blocks requires adaptive-v3 in --policies. Other selected policies ignore
    it; the ignored list is recorded in manifest.blocks_override, warnings and
    each run's env record. When --blocks is omitted the variable is not set at
    all (even if present in the parent environment). The server clamps N to
    [min_blocks, max_blocks] and logs the effective blocks= value.

n_batch, DFlash and environment switches:
    --n-batch N (default 256) passes -b N to the server; every --ubatches value
    must be <= N.
    --spec-type none (default) keeps --spec-type none. --spec-type draft-dflash
    appends -md <draft> -ngld 99 --spec-draft-n-max 8 --spec-draft-n-ubatch 64
    --spec-type draft-dflash. The draft path comes from --draft-model, else
    QWEN_COURSE_DRAFT, else the Qwen3.5-9B-DFlash default from bench-qwen.py.
    draft-dflash disables the prefill scheduler: --policies must be native only,
    and any course_prefill policy= log line fails validation.
    --fast-greedy disable (default) sets LLAMA_COURSE_DISABLE_FAST_GREEDY=1;
    --fast-greedy allow leaves it unset for the DFlash deployment path.
    --extra-env KEY=VALUE (repeatable) accepts only LLAMA_COURSE_ or
    GGML_CUDA_COURSE_ keys other than the dedicated flag variables; entries are
    applied after inherited LLAMA_COURSE_*/GGML_CUDA_COURSE_* are cleared and
    are recorded in manifest and per-run commands/commands env.

A run with a non-native policy must log at least one line with the expected
policy id (and no line with a different id) when any burst uses concurrency > 1.
This fails closed if the binary or the environment mapping is stale.

Outputs (inside --out, which must be new or empty):
    results.json   manifest, execution order, server commands/environment,
                   every trial with full per-request token IDs and stop reasons,
                   and the final summary rows
    summary.csv    per policy x ubatch x concurrency medians and exact agreement
                   counts against native (native rows are self-paired baselines)
    logs/*.log     raw llama-server stdout/stderr for every server start
    error.txt      written only when the run fails

Protocol parity with bench-pipeline.py:
    * Request index 0: "List all numbers from 1 through 200, one per line.\\n1\\n2\\n",
      n_predict 64. Request i > 0: Document i + REPEAT * (10 + 11*i) + a numbered
      safety-check task, n_predict 32.
    * temperature 0, top_k 1, seed 42, cache_prompt false, return_tokens true,
      stream true; prompt generation comes from bench-qwen.py's REPEAT constant.
    * Request 0 starts first; followers are launched together once request 0
      emits its first token-bearing stream event (10 s timeout).
    * One warmup burst per server start (default concurrency 4), then one burst
      for each --concurrencies value, in the given order.
    * aggregate_tps = total returned token IDs / wall time from just before the
      first request is dispatched until all requests in the burst finish.
    * first_request_max_gap_ms = 1000 * largest adjacent gap between
      token-bearing stream event timestamps of request index 0.
    * slowest_ttft_ms = 1000 * largest dispatch-to-first-token-event time
      across the requests in the burst.

Exact agreement with native:
    Requests are paired by (ubatch, concurrency, round) and request index. A
    pair matches when the complete token ID list and stop_type are identical.
    Native rows are self-paired so exact_vs_native == requests, mirroring
    run-pipeline.py's convention.

Ordering:
    For round r (1-based), both the policy list and the ubatch list are rotated
    left by (r - 1); the nested loop is ubatch outer, policy inner. Every
    (round, ubatch, policy) combination runs exactly once on a freshly started
    server. No server is shared between policies, ubatches or rounds.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import runpy
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from threading import Event


ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = 1

POLICIES = ("native", "fixed", "adaptive-v1", "adaptive-v2", "adaptive-v3")
POLICY_ENV = {
    "native": "native",
    "fixed": "fixed",
    "adaptive-v1": "adaptive-v1",
    "adaptive-v2": "adaptive-v2",
    "adaptive-v3": "adaptive-v3",
}
POLICY_LOG_ID = {
    "native": 0,
    "fixed": 1,
    "adaptive-v1": 2,
    "adaptive-v2": 3,
    "adaptive-v3": 4,
}
POLICY_LOG_RE = re.compile(r"course_prefill policy=(\d+)")

SERVER_SLOTS = 4
SERVER_CONTEXT = 4096
DEFAULT_N_BATCH = 256
SERVER_THREADS = 4
DEFAULT_CONCURRENCIES = (1, 2, 4)
DEFAULT_WARMUP_CONCURRENCY = 4
DEFAULT_STARTUP_TIMEOUT_S = 180.0
STAGGER_READY_TIMEOUT_S = 10.0
SHUTDOWN_TIMEOUT_S = 20.0
PORT_RELEASE_TIMEOUT_S = 10.0
SPEC_TYPES = ("none", "draft-dflash")
FAST_GREEDY_MODES = ("disable", "allow")
DFLASH_DRAFT_N_MAX = 8
DFLASH_DRAFT_N_UBATCH = 64

CLEAR_ENV_PREFIXES = ("LLAMA_COURSE_", "GGML_CUDA_COURSE_")
EXTRA_ENV_PREFIXES = ("LLAMA_COURSE_", "GGML_CUDA_COURSE_")
RESERVED_ENV_KEYS = (
    "LLAMA_COURSE_PREFILL",
    "LLAMA_COURSE_PREFILL_BLOCKS",
    "LLAMA_COURSE_DISABLE_FAST_GREEDY",
)
INHERITED_ENV_PREFIXES = (
    "CUDA",
    "GGML_",
    "LLAMA_",
    "I_MPI",
    "OMP_",
    "QWEN_",
    "NVIDIA",
    "CUBLAS",
)
SECRET_KEY_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")

SUMMARY_FIELDS = [
    "policy",
    "ubatch",
    "concurrency",
    "rounds",
    "aggregate_tps",
    "first_request_max_gap_ms",
    "slowest_ttft_ms",
    "burst_seconds",
    "exact_vs_native",
    "requests",
    "is_native_baseline",
]

# Reuse bench-qwen.py's request helper and workload constants without executing
# its main(). bench-pipeline.py cannot be imported directly because it launches
# servers at module import time, so its generate()/burst() are reproduced below
# with only the port passed as a parameter.
try:
    BENCH_QWEN = runpy.run_path(str(ROOT / "bench-qwen.py"))
except FileNotFoundError as err:
    raise SystemExit(f"bench-pipeline-sweep.py: missing bench-qwen.py next to this script: {err}")

DEFAULT_BINARY = Path(BENCH_QWEN["BIN"])
DEFAULT_MODEL = Path(BENCH_QWEN["MODEL"])
DRAFT_DEFAULT = Path(BENCH_QWEN["DRAFT"])
MPI_DIR = Path(BENCH_QWEN["MPI"]).parent
REPEAT = BENCH_QWEN["REPEAT"]
http_request = BENCH_QWEN["request"]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def utc_from_timestamp(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rotated(values, shift):
    values = list(values)
    if not values:
        return []
    shift %= len(values)
    return values[shift:] + values[:shift]


def dedupe(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def format_command_line(argv):
    if os.name == "nt":
        return subprocess.list2cmdline(list(argv))
    return shlex.join(list(argv))


def write_json_atomic(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def log_tail(path, max_bytes=4000):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return "<no server log>"
    text = data[-max_bytes:].decode("utf-8", errors="replace").strip()
    return text[-2000:] if text else "<empty server log>"


def _matches_prefix(key, prefixes):
    upper = key.upper()
    return any(upper.startswith(prefix) for prefix in prefixes)


def _redact_env_value(key, value):
    upper = key.upper()
    if any(hint in upper for hint in SECRET_KEY_HINTS):
        return "<redacted>"
    return value


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def concurrency_value(text):
    value = positive_int(text)
    if value > SERVER_SLOTS:
        raise argparse.ArgumentTypeError(
            f"must be between 1 and {SERVER_SLOTS} (the server is started with -np {SERVER_SLOTS})"
        )
    return value


def ubatch_value(text):
    return positive_int(text)


def port_value(text):
    value = int(text)
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be 0 (ephemeral) or 1..65535")
    return value


def timeout_value(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def blocks_value(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer (e.g. 1, 2, 3, 4)")
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer (e.g. 1, 2, 3, 4)")
    return value


def parse_extra_env(items):
    entries = []
    seen = set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"expected KEY=VALUE, got {raw!r}")
        key, value = raw.split("=", 1)
        if not key:
            raise ValueError(f"empty key in {raw!r}")
        if not key.startswith(EXTRA_ENV_PREFIXES):
            raise ValueError(
                f"key {key!r} must start with one of {', '.join(EXTRA_ENV_PREFIXES)}"
            )
        if not re.fullmatch(r"[A-Z0-9_]+", key):
            raise ValueError(f"key {key!r} must contain only A-Z, 0-9 and _")
        if key in RESERVED_ENV_KEYS:
            raise ValueError(
                f"key {key!r} is controlled by a dedicated flag; "
                "use --policies/--blocks/--fast-greedy instead"
            )
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        if "\x00" in value:
            raise ValueError(f"value for {key!r} must not contain NUL")
        seen.add(key)
        entries.append({"key": key, "value": value})
    return entries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Interleaved single-GPU sweep over llama-server prefill scheduling policies "
            "and -ub micro-batch sizes. Uses bench-pipeline.py's request load and timing definitions."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=POLICIES,
        default=list(POLICIES),
        help="scheduling policies to compare, in rotation seed order",
    )
    parser.add_argument(
        "--ubatches",
        nargs="+",
        type=ubatch_value,
        default=[64, 128, 256],
        metavar="UB",
        help="server -ub values; each is passed as -ub <UB> and must be <= --n-batch",
    )
    parser.add_argument("--rounds", type=positive_int, default=3, help="interleaved rounds (trials per policy x ubatch)")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (must be new or empty); default: build/pipeline-sweep-<timestamp>",
    )
    parser.add_argument(
        "--port",
        type=port_value,
        default=9981,
        help="server port; 0 selects a fresh free ephemeral port before every server start",
    )
    parser.add_argument("--model", type=Path, default=None, help="model GGUF path (default: bench-qwen.py MODEL)")
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="llama-server executable (default: build-base/bin/Release/llama-server.exe from bench-qwen.py)",
    )
    parser.add_argument(
        "--draft-model",
        type=Path,
        default=None,
        help=(
            "draft GGUF for --spec-type draft-dflash (default: QWEN_COURSE_DRAFT or the "
            "Qwen3.5-9B-DFlash path from bench-qwen.py)"
        ),
    )
    parser.add_argument(
        "--n-batch",
        type=positive_int,
        default=DEFAULT_N_BATCH,
        metavar="N",
        help="server logical batch size (-b N); every --ubatches value must be <= N",
    )
    parser.add_argument(
        "--spec-type",
        choices=SPEC_TYPES,
        default="none",
        help=(
            "server --spec-type mode; draft-dflash adds the DFlash draft flags and disables "
            "the prefill scheduler (native policy only)"
        ),
    )
    parser.add_argument(
        "--fast-greedy",
        choices=FAST_GREEDY_MODES,
        default="disable",
        help=(
            "disable sets LLAMA_COURSE_DISABLE_FAST_GREEDY=1 (default); allow leaves it unset "
            "for the DFlash deployment path"
        ),
    )
    parser.add_argument(
        "--extra-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "repeatable child-only environment override; key must start with LLAMA_COURSE_ or "
            "GGML_CUDA_COURSE_ and must not be one of the dedicated flag variables"
        ),
    )
    parser.add_argument(
        "--concurrencies",
        nargs="+",
        type=concurrency_value,
        default=list(DEFAULT_CONCURRENCIES),
        metavar="N",
        help=f"burst sizes, 1..{SERVER_SLOTS}, measured in the given order after warmup",
    )
    parser.add_argument(
        "--warmup-concurrency",
        type=concurrency_value,
        default=DEFAULT_WARMUP_CONCURRENCY,
        help="concurrency of the single warmup burst per server start (not recorded as a trial)",
    )
    parser.add_argument(
        "--blocks",
        type=blocks_value,
        default=None,
        metavar="N",
        help=(
            "set LLAMA_COURSE_PREFILL_BLOCKS=N on adaptive-v3 child processes for block-budget "
            "experiments; requires adaptive-v3 in --policies; ignored (and recorded) for other "
            "selected policies; default: unset"
        ),
    )
    parser.add_argument(
        "--startup-timeout",
        type=timeout_value,
        default=DEFAULT_STARTUP_TIMEOUT_S,
        help="seconds to wait for llama-server /health status=ok",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="skip SHA-256 of the model and server binaries (source scripts are always hashed)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the deterministic plan and example commands without starting a server or writing files",
    )

    args = parser.parse_args(argv)
    args.policies = dedupe(args.policies)
    args.ubatches = dedupe(args.ubatches)
    args.concurrencies = dedupe(args.concurrencies)
    try:
        args.extra_env = parse_extra_env(args.extra_env)
    except ValueError as err:
        parser.error(f"--extra-env: {err}")
    if any(ubatch > args.n_batch for ubatch in args.ubatches):
        parser.error(
            f"every --ubatches value must be <= --n-batch ({args.n_batch}); got {args.ubatches}"
        )
    if args.draft_model is not None and args.spec_type != "draft-dflash":
        parser.error("--draft-model requires --spec-type draft-dflash")
    if args.spec_type == "draft-dflash" and any(policy != "native" for policy in args.policies):
        parser.error(
            "--spec-type draft-dflash disables the prefill scheduler (no course_prefill logs); "
            "use --policies native"
        )
    if args.blocks is not None and "adaptive-v3" not in args.policies:
        parser.error(
            "--blocks only applies to adaptive-v3; include adaptive-v3 in --policies or omit --blocks"
        )
    return args


# --------------------------------------------------------------------------- #
# Workload, plan and protocol
# --------------------------------------------------------------------------- #

def request_prompt(i):
    """Prompt formula copied from bench-pipeline.py generate()."""
    if not i:
        return "List all numbers from 1 through 200, one per line.\n1\n2\n"
    return (
        f"Document {i}\n"
        + REPEAT * (10 + 11 * i)
        + f"\nWrite a numbered list of 20 safety checks for gauge {i}.\n1."
    )


def request_n_predict(i):
    return 64 if not i else 32


def build_plan(policies, ubatches, rounds):
    plan = []
    for round_index in range(rounds):
        policy_order = rotated(policies, round_index)
        ubatch_order = rotated(ubatches, round_index)
        for ubatch in ubatch_order:
            for policy in policy_order:
                plan.append({
                    "run_id": f"r{round_index + 1:02d}-ub{ubatch}-{policy}",
                    "round": round_index + 1,
                    "ubatch": ubatch,
                    "policy": policy,
                })
    run_ids = [item["run_id"] for item in plan]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate planned run ids; policies and ubatches must be unique")
    return plan


def spec_flags(spec_type, draft=None):
    if spec_type == "draft-dflash":
        if draft is None:
            raise ValueError("spec-type draft-dflash requires a draft model path")
        return [
            "-md", str(draft),
            "-ngld", "99",
            "--spec-draft-n-max", str(DFLASH_DRAFT_N_MAX),
            "--spec-draft-n-ubatch", str(DFLASH_DRAFT_N_UBATCH),
            "--spec-type", "draft-dflash",
        ]
    return ["--spec-type", "none"]


def resolve_draft(args):
    return (
        args.draft_model if args.draft_model is not None else DRAFT_DEFAULT
    ).expanduser().resolve()


def server_command(binary, model, port, ubatch, n_batch=DEFAULT_N_BATCH, spec_type="none", draft=None):
    """Server argv based on bench-pipeline.py, with -ub from the sweep and optional DFlash flags."""
    return [
        str(binary),
        "-m", str(model),
        "-ngl", "99",
        "-np", str(SERVER_SLOTS),
        "-c", str(SERVER_CONTEXT),
        "-b", str(n_batch),
        "-ub", str(ubatch),
        "-fa", "on",
        "-t", str(SERVER_THREADS),
        "-tb", str(SERVER_THREADS),
    ] + spec_flags(spec_type, draft) + [
        "--host", "127.0.0.1",
        "--port", str(port),
    ]


def build_server_env(policy, blocks=None, fast_greedy="disable", extra_env=None):
    """Child-only environment: clearing, bench-pipeline overrides, blocks, fast-greedy and extra env."""
    if fast_greedy not in FAST_GREEDY_MODES:
        raise ValueError(f"unknown fast_greedy mode: {fast_greedy!r}")
    env = os.environ.copy()
    cleared = {}
    for key in list(env):
        if _matches_prefix(key, CLEAR_ENV_PREFIXES):
            cleared[key] = _redact_env_value(key, env.pop(key))

    inherited_selected = {}
    for key in sorted(env):
        if key == "PATH" or _matches_prefix(key, INHERITED_ENV_PREFIXES):
            inherited_selected[key] = _redact_env_value(key, env[key])

    path_prefix = str(MPI_DIR)
    env["PATH"] = path_prefix + os.pathsep + env.get("PATH", "")
    env["LLAMA_COURSE_PREFILL"] = POLICY_ENV[policy]
    set_env = {"LLAMA_COURSE_PREFILL": POLICY_ENV[policy]}
    disable_fast_greedy = fast_greedy == "disable"
    if disable_fast_greedy:
        env["LLAMA_COURSE_DISABLE_FAST_GREEDY"] = "1"
        set_env["LLAMA_COURSE_DISABLE_FAST_GREEDY"] = "1"
    else:
        env.pop("LLAMA_COURSE_DISABLE_FAST_GREEDY", None)

    blocks_override = {
        "variable": "LLAMA_COURSE_PREFILL_BLOCKS",
        "requested": blocks,
        "applied": False,
        "reason": "not requested" if blocks is None else "only adaptive-v3 receives this override",
    }
    if blocks is not None and policy == "adaptive-v3":
        env["LLAMA_COURSE_PREFILL_BLOCKS"] = str(blocks)
        set_env["LLAMA_COURSE_PREFILL_BLOCKS"] = str(blocks)
        blocks_override["applied"] = True
        blocks_override["reason"] = "passed to adaptive-v3 child process"

    extra_entries = []
    for entry in extra_env or []:
        key = entry["key"]
        value = entry["value"]
        if key == "PATH" or key in set_env or key in RESERVED_ENV_KEYS:
            raise ValueError(f"extra-env key {key!r} conflicts with a controlled environment variable")
        env[key] = value
        set_env[key] = value
        extra_entries.append({"key": key, "value": value})

    record = {
        "set": set_env,
        "fast_greedy": {
            "mode": fast_greedy,
            "variable": "LLAMA_COURSE_DISABLE_FAST_GREEDY",
            "set": disable_fast_greedy,
            "value": "1" if disable_fast_greedy else None,
            "note": (
                "disable sets LLAMA_COURSE_DISABLE_FAST_GREEDY=1 (bench-pipeline default); "
                "allow leaves it unset after inherited LLAMA_COURSE_* were cleared"
            ),
        },
        "extra_env": extra_entries,
        "path_prefix": path_prefix,
        "cleared_prefixes": list(CLEAR_ENV_PREFIXES),
        "cleared_inherited": cleared,
        "inherited_selected": inherited_selected,
        "blocks_override": blocks_override,
        "note": (
            "Only the overrides above and selected inference-relevant inherited variables are "
            "recorded. Unrelated inherited variables are passed through unchanged; values whose "
            "names look secret-bearing are redacted."
        ),
    }
    return env, record


def workload_manifest(concurrencies, warmup_concurrency):
    max_index = max(list(concurrencies) + [warmup_concurrency])
    requests = []
    for i in range(max_index):
        prompt = request_prompt(i)
        requests.append({
            "index": i,
            "role": "first" if i == 0 else "follower",
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "prompt_sha256": sha256_text(prompt),
            "n_predict": request_n_predict(i),
        })
    return {
        "source": (
            "bench-pipeline.py generate()/burst() (copied for parity); request()/REPEAT from "
            "bench-qwen.py via runpy"
        ),
        "stagger": (
            "request 0 launches first; requests 1..n-1 are submitted together after request 0 "
            "emits its first token-bearing stream event (10 s timeout waiting for that event)"
        ),
        "sampling": {
            "temperature": 0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": True,
        },
        "requests": requests,
        "concurrencies": list(concurrencies),
        "warmup_concurrency": warmup_concurrency,
    }


def blocks_manifest(args):
    ignored = (
        [policy for policy in args.policies if policy != "adaptive-v3"]
        if args.blocks is not None
        else []
    )
    applied = (
        ["adaptive-v3"]
        if args.blocks is not None and "adaptive-v3" in args.policies
        else []
    )
    return {
        "requested": args.blocks,
        "env_variable": "LLAMA_COURSE_PREFILL_BLOCKS",
        "applies_to": ["adaptive-v3"],
        "applied_to_policies": applied,
        "ignored_policies": ignored,
        "note": (
            "Inherited LLAMA_COURSE_* variables are cleared before launch. When --blocks is given, "
            "LLAMA_COURSE_PREFILL_BLOCKS=N is explicitly set only for adaptive-v3 child processes; "
            "other selected policies do not receive it. When --blocks is omitted the variable is not "
            "set at all. The server clamps N to [min_blocks, max_blocks] and logs the effective "
            "blocks= value in `course_prefill policy=... blocks=...`."
        ),
    }


def spec_manifest(args, draft, draft_identity=None):
    dflash = args.spec_type == "draft-dflash"
    return {
        "type": args.spec_type,
        "flags": spec_flags(args.spec_type, draft),
        "draft_model": {
            "path": str(draft) if dflash else None,
            "resolved_candidate": str(draft),
            "identity": draft_identity if dflash else None,
        },
        "scheduler_policies_active": not dflash,
        "allowed_policies": ["native"] if dflash else list(POLICIES),
        "policy_log_expectation": (
            "draft-dflash disables the prefill scheduler: no course_prefill policy= log lines are "
            "expected; only native is allowed and any observed course_prefill line fails validation"
            if dflash
            else "non-native policies must show the expected policy id at least once when "
            "max(concurrencies, warmup_concurrency) > 1, and must not show another non-zero "
            "policy id; native must not show a non-zero policy id"
        ),
        "note": (
            "draft-dflash appends the bench-qwen.py DFlash flags with "
            f"--spec-draft-n-max {DFLASH_DRAFT_N_MAX} and --spec-draft-n-ubatch {DFLASH_DRAFT_N_UBATCH}."
        ),
    }


def fast_greedy_manifest(args):
    return {
        "mode": args.fast_greedy,
        "env_variable": "LLAMA_COURSE_DISABLE_FAST_GREEDY",
        "value": "1" if args.fast_greedy == "disable" else None,
        "note": (
            "disable sets LLAMA_COURSE_DISABLE_FAST_GREEDY=1 on every child (default, "
            "bench-pipeline.py parity); allow leaves it unset (inherited value is cleared first) "
            "for the DFlash deployment path."
        ),
    }


def extra_env_manifest(args):
    return {
        "entries": [dict(entry) for entry in args.extra_env],
        "allowed_prefixes": list(EXTRA_ENV_PREFIXES),
        "reserved_keys": list(RESERVED_ENV_KEYS),
        "note": (
            "Inherited LLAMA_COURSE_* and GGML_CUDA_COURSE_* variables are cleared first; each "
            "entry is then set explicitly on every child server and recorded in commands[].env."
        ),
    }


# --------------------------------------------------------------------------- #
# Port / process hygiene and server lifecycle
# --------------------------------------------------------------------------- #

def port_is_available(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def wait_for_port_free(port, timeout):
    deadline = time.monotonic() + timeout
    while True:
        if port_is_available(port):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)


def list_llama_server_processes():
    """Return existing llama-server processes as [{pid, command_line}].

    Uses CIM on Windows; falls back to pgrep on other platforms. Failure to
    inspect processes is reported as an error so the benchmark fails closed.
    """
    if os.name == "nt":
        powershell = shutil.which("powershell.exe") or shutil.which("powershell")
        if not powershell:
            raise RuntimeError("PowerShell not found; cannot check for existing llama-server processes")
        script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "$ErrorActionPreference = 'SilentlyContinue'; "
            "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
            "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
        )
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8-sig",
            errors="replace",
            timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"cannot inspect existing llama-server processes (exit {result.returncode}): "
                f"{result.stderr.strip()}"
            )
        processes = []
        for raw_line in result.stdout.splitlines():
            line = raw_line.lstrip("\ufeff").strip()
            if not line:
                continue
            pid_text, _, command_line = line.partition("\t")
            pid_text = pid_text.strip()
            if pid_text.isdigit():
                processes.append({"pid": int(pid_text), "command_line": command_line.strip()})
        return processes

    pgrep = shutil.which("pgrep")
    if not pgrep:
        return []
    result = subprocess.run(
        [pgrep, "-a", "-f", "llama-server"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"cannot inspect existing llama-server processes (exit {result.returncode}): "
            f"{result.stderr.strip()}"
        )
    processes = []
    for line in result.stdout.splitlines():
        pid_text, _, command_line = line.strip().partition(" ")
        if pid_text.isdigit():
            processes.append({"pid": int(pid_text), "command_line": command_line.strip()})
    return processes


def preflight_clean_state(fixed_port):
    """Fail if another llama-server exists or the requested port is busy."""
    existing = list_llama_server_processes()
    if existing:
        details = "; ".join(
            f"pid {item['pid']}" + (f": {item['command_line'][:180]}" if item["command_line"] else "")
            for item in existing
        )
        raise RuntimeError(
            "existing llama-server process(es) detected; stop them before benchmarking "
            f"(concurrent GPU use invalidates timings): {details}"
        )
    if fixed_port is not None and not port_is_available(fixed_port):
        raise RuntimeError(
            f"port {fixed_port} is already in use; stop the listener or pass another --port"
        )


def wait_for_server(proc, port, timeout, log_path, started_monotonic):
    deadline = started_monotonic + timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited with code {proc.returncode} before becoming ready; "
                f"log path: {log_path}; tail: {log_tail(log_path)}"
            )
        try:
            with http_request(port, "health") as response:
                body = json.load(response)
            if isinstance(body, dict) and body.get("status") == "ok":
                return utc_now(), time.perf_counter() - started_monotonic
        except (OSError, ValueError, urllib.error.URLError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"server did not become ready within {timeout:.1f} s; "
                f"log path: {log_path}; tail: {log_tail(log_path)}"
            )
        time.sleep(0.5)


def stop_server(proc, port, timeout=SHUTDOWN_TIMEOUT_S):
    """Stop only the server process launched by this script; reports errors in the result."""
    result = {
        "ok": False,
        "pid": None if proc is None else proc.pid,
        "terminated": False,
        "killed": False,
        "returncode": None,
        "port_released": None,
        "errors": [],
    }
    if proc is None:
        result["errors"].append("no process was launched")
        result["ok"] = True
        return result

    if proc.poll() is None:
        try:
            proc.terminate()
            result["terminated"] = True
        except OSError as err:
            result["errors"].append(f"terminate failed: {err}")
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                result["killed"] = True
            except OSError as err:
                result["errors"].append(f"kill failed: {err}")
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                result["errors"].append(f"process {proc.pid} did not exit after kill")

    if proc.poll() is None and os.name == "nt":
        taskkill = shutil.which("taskkill.exe") or shutil.which("taskkill")
        if taskkill:
            try:
                subprocess.run(
                    [taskkill, "/PID", str(proc.pid), "/T", "/F"],
                    check=False,
                    capture_output=True,
                    timeout=15,
                )
            except (OSError, subprocess.TimeoutExpired) as err:
                result["errors"].append(f"taskkill failed: {err}")
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
    elif proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError as err:
            result["errors"].append(f"killpg failed: {err}")
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass

    result["returncode"] = proc.poll()
    result["port_released"] = wait_for_port_free(port, PORT_RELEASE_TIMEOUT_S) if port else None
    if result["returncode"] is None:
        result["errors"].append("process is still running after cleanup")
    if not result["port_released"]:
        result["errors"].append(f"port {port} was not released after stopping pid {proc.pid}")
    result["ok"] = result["returncode"] is not None and bool(result["port_released"])
    return result


def inspect_server_log(path):
    """Collect scheduler log evidence from a finished server log."""
    info = {
        "observed_policy_ids": {},
        "policy_log_lines": 0,
        "policy_log_examples": [],
        "log_sha256": None,
        "log_bytes": None,
    }
    try:
        data = Path(path).read_bytes()
    except OSError:
        return info
    info["log_bytes"] = len(data)
    info["log_sha256"] = hashlib.sha256(data).hexdigest()
    text = data.decode("utf-8", errors="replace")
    ids = [int(match) for match in POLICY_LOG_RE.findall(text)]
    counts = Counter(ids)
    info["observed_policy_ids"] = {str(key): value for key, value in sorted(counts.items())}
    info["policy_log_lines"] = len(ids)
    examples = []
    for line in text.splitlines():
        if "course_prefill policy=" in line:
            examples.append(line.strip()[:240])
            if len(examples) >= 2:
                break
    info["policy_log_examples"] = examples
    return info


def validate_policy_log(policy, observed, require_observed, spec_type="none"):
    """Fail closed when the server log does not prove the requested policy ran."""
    if spec_type != "none":
        if policy != "native":
            raise RuntimeError(
                f"spec-type {spec_type} disables the prefill scheduler; policy {policy} is not supported"
            )
        if any(count > 0 for count in observed.values()):
            raise RuntimeError(
                f"spec-type {spec_type}: expected no course_prefill policy= log lines, "
                f"observed {observed}"
            )
        return
    expected = POLICY_LOG_ID[policy]
    ids = {int(key): count for key, count in observed.items() if count > 0}
    if policy == "native":
        foreign = {key: count for key, count in ids.items() if key != 0}
        if foreign:
            raise RuntimeError(
                f"policy native: expected no non-zero course_prefill policy log line, "
                f"observed {observed}; check LLAMA_COURSE_PREFILL handling and the server build"
            )
        return
    if require_observed and ids.get(expected, 0) == 0:
        raise RuntimeError(
            f"policy {policy}: expected course_prefill policy={expected} log lines, "
            f"observed {observed or 'none'}; check LLAMA_COURSE_PREFILL mapping and the server build"
        )
    foreign = {key: count for key, count in ids.items() if key != expected}
    if foreign:
        raise RuntimeError(
            f"policy {policy}: expected only course_prefill policy={expected}, "
            f"observed {observed}; check LLAMA_COURSE_PREFILL mapping and the server build"
        )


# --------------------------------------------------------------------------- #
# Request generation and burst timing (bench-pipeline.py parity)
# --------------------------------------------------------------------------- #

def generate(i, ready, port):
    """One streamed completion; mirrors bench-pipeline.py generate()."""
    prompt = request_prompt(i)
    payload = dict(
        prompt=prompt,
        n_predict=request_n_predict(i),
        temperature=0,
        top_k=1,
        seed=42,
        cache_prompt=False,
        return_tokens=True,
        stream=True,
    )
    start = time.perf_counter()
    times, ids, parts = [], [], []
    event = None
    with http_request(port, "completion", payload) as stream:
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
    if (
        not event
        or not times
        or not event.get("stop")
        or len(ids) < event["timings"]["predicted_n"] - int(event["stop_type"] == "eos")
    ):
        raise RuntimeError(("incomplete trace", len(ids), event))
    elapsed = time.perf_counter() - start
    return {
        "index": i,
        "role": "first" if i == 0 else "follower",
        "n_predict": request_n_predict(i),
        "prompt_chars": len(prompt),
        "prompt_sha256": sha256_text(prompt),
        "ids": ids,
        "text": "".join(parts),
        "stop_type": event["stop_type"],
        "ttft_s": times[0],
        "elapsed_s": elapsed,
        "token_times_s": times,
        "timings": event["timings"],
    }


def burst(n, port):
    """Staggered burst with bench-pipeline.py's metric definitions."""
    ready = Event()
    pool = ThreadPoolExecutor(n)
    try:
        start = time.perf_counter()
        jobs = [pool.submit(generate, 0, ready, port)]
        if not ready.wait(STAGGER_READY_TIMEOUT_S):
            jobs[0].result()
            raise TimeoutError("first request produced no token event within 10 s")
        follower_dispatch_offset_s = time.perf_counter() - start
        jobs.extend(pool.submit(generate, i, ready, port) for i in range(1, n))
        rows = [job.result() for job in jobs]
        duration = time.perf_counter() - start
    except BaseException:
        # Do not block on sibling HTTP reads before the caller can stop the server.
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    first_times = rows[0]["token_times_s"]
    total_tokens = sum(len(row["ids"]) for row in rows)
    return {
        "rows": rows,
        "request_count": n,
        "total_tokens": total_tokens,
        "aggregate_tps": total_tokens / duration,
        "first_request_max_gap_ms": 1000.0 * max(
            (later - earlier for earlier, later in zip(first_times, first_times[1:])),
            default=0.0,
        ),
        "slowest_ttft_ms": 1000.0 * max(row["ttft_s"] for row in rows),
        "burst_seconds": duration,
        "follower_dispatch_offset_s": follower_dispatch_offset_s,
    }


def metrics_from_burst(result):
    return {
        "aggregate_tps": result["aggregate_tps"],
        "first_request_max_gap_ms": result["first_request_max_gap_ms"],
        "slowest_ttft_ms": result["slowest_ttft_ms"],
        "burst_seconds": result["burst_seconds"],
        "total_tokens": result["total_tokens"],
        "request_count": result["request_count"],
    }


def format_request_trace(row, dispatch_offset_ms):
    return {
        "index": row["index"],
        "role": row["role"],
        "n_predict": row["n_predict"],
        "prompt_chars": row["prompt_chars"],
        "prompt_sha256": row["prompt_sha256"],
        "dispatch_offset_ms": dispatch_offset_ms,
        "ids": row["ids"],
        "text": row["text"],
        "stop_type": row["stop_type"],
        "ttft_ms": 1000.0 * row["ttft_s"],
        "elapsed_ms": 1000.0 * row["elapsed_s"],
        "token_event_times_ms": [1000.0 * value for value in row["token_times_s"]],
        "timings": row["timings"],
    }


def make_trial(run_id, policy, ubatch, round_number, concurrency, result):
    follower_offset_ms = 1000.0 * result["follower_dispatch_offset_s"]
    trial = {
        "trial_id": f"{run_id}-c{concurrency}",
        "run_id": run_id,
        "policy": policy,
        "ubatch": ubatch,
        "round": round_number,
        "concurrency": concurrency,
        **metrics_from_burst(result),
        "requests": [
            format_request_trace(
                row,
                0.0 if row["index"] == 0 else follower_offset_ms,
            )
            for row in result["rows"]
        ],
    }
    return trial


# --------------------------------------------------------------------------- #
# Summary and output formatting
# --------------------------------------------------------------------------- #

def _pair_requests(trial, reference):
    trial_by_index = {request["index"]: request for request in trial["requests"]}
    reference_by_index = {request["index"]: request for request in reference["requests"]}
    if len(trial_by_index) != len(trial["requests"]) or len(reference_by_index) != len(reference["requests"]):
        raise ValueError(f"duplicate request index in {trial['trial_id']}")
    if set(trial_by_index) != set(reference_by_index):
        raise ValueError(f"request indices differ between {trial['trial_id']} and {reference['trial_id']}")
    return [(trial_by_index[i], reference_by_index[i]) for i in sorted(trial_by_index)]


def summarize_trials(trials, policies, ubatches, concurrencies, rounds):
    by_key = {}
    for trial in trials:
        key = (trial["policy"], trial["ubatch"], trial["concurrency"], trial["round"])
        if key in by_key:
            raise ValueError(f"duplicate trial for {key}")
        by_key[key] = trial

    summary_rows = []
    for policy in policies:
        for ubatch in ubatches:
            for concurrency in concurrencies:
                group = []
                for round_number in range(1, rounds + 1):
                    trial = by_key.get((policy, ubatch, concurrency, round_number))
                    if trial is None:
                        raise ValueError(
                            f"missing trial: policy={policy} ubatch={ubatch} "
                            f"concurrency={concurrency} round={round_number}"
                        )
                    if trial.get("request_count") != concurrency or len(trial.get("requests", [])) != concurrency:
                        raise ValueError(f"incomplete request set in {trial.get('trial_id')}")
                    group.append(trial)

                medians = {
                    key: median(trial[key] for trial in group)
                    for key in ("aggregate_tps", "first_request_max_gap_ms", "slowest_ttft_ms", "burst_seconds")
                }
                is_baseline = policy == "native"
                if is_baseline:
                    compared = sum(len(trial["requests"]) for trial in group)
                    exact = compared
                else:
                    pairs = []
                    for trial in group:
                        reference = by_key.get(("native", ubatch, concurrency, trial["round"]))
                        if reference is None:
                            pairs = None
                            break
                        if reference.get("request_count") != trial["request_count"]:
                            raise ValueError(
                                f"native reference request count differs for {trial['trial_id']}"
                            )
                        pairs.extend(_pair_requests(trial, reference))
                    if pairs is None:
                        compared = 0
                        exact = None
                    else:
                        compared = len(pairs)
                        exact = sum(
                            request["ids"] == reference["ids"]
                            and request["stop_type"] == reference["stop_type"]
                            for request, reference in pairs
                        )
                summary_rows.append({
                    "policy": policy,
                    "ubatch": ubatch,
                    "concurrency": concurrency,
                    "rounds": len(group),
                    "aggregate_tps": medians["aggregate_tps"],
                    "first_request_max_gap_ms": medians["first_request_max_gap_ms"],
                    "slowest_ttft_ms": medians["slowest_ttft_ms"],
                    "burst_seconds": medians["burst_seconds"],
                    "exact_vs_native": exact,
                    "requests": compared,
                    "is_native_baseline": is_baseline,
                })
    return summary_rows


def write_summary_csv(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "policy": row["policy"],
                "ubatch": row["ubatch"],
                "concurrency": row["concurrency"],
                "rounds": row["rounds"],
                "aggregate_tps": f"{row['aggregate_tps']:.3f}",
                "first_request_max_gap_ms": f"{row['first_request_max_gap_ms']:.3f}",
                "slowest_ttft_ms": f"{row['slowest_ttft_ms']:.3f}",
                "burst_seconds": f"{row['burst_seconds']:.3f}",
                "exact_vs_native": "" if row["exact_vs_native"] is None else row["exact_vs_native"],
                "requests": row["requests"],
                "is_native_baseline": "true" if row["is_native_baseline"] else "false",
            })
    os.replace(tmp, path)


def print_summary(rows):
    print("\nSummary (medians over rounds; CSV has 3-decimal rounding):", flush=True)
    header = f"{'policy':<16} {'ubatch':>6} {'conc':>5} {'tps':>9} {'gap_ms':>10} {'ttft_ms':>11} {'exact_vs_native':>16}"
    print(header, flush=True)
    for row in rows:
        if row["exact_vs_native"] is None:
            exact_text = "n/a"
        else:
            suffix = " (baseline)" if row["is_native_baseline"] else ""
            exact_text = f"{row['exact_vs_native']}/{row['requests']}{suffix}"
        print(
            f"{row['policy']:<16} {row['ubatch']:>6} {row['concurrency']:>5} "
            f"{row['aggregate_tps']:>9.3f} {row['first_request_max_gap_ms']:>10.3f} "
            f"{row['slowest_ttft_ms']:>11.3f} {exact_text:>16}",
            flush=True,
        )


# --------------------------------------------------------------------------- #
# Manifest (reproducibility / audit)
# --------------------------------------------------------------------------- #

def file_identity(path, hash_value):
    path = Path(path)
    stat = path.stat()
    info = {
        "path": str(path),
        "size": stat.st_size,
        "mtime_utc": utc_from_timestamp(stat.st_mtime),
        "sha256": None,
        "hashed": bool(hash_value),
    }
    if hash_value:
        print(f"Hashing {path.name} ({stat.st_size / (1024 * 1024):.1f} MiB)...", flush=True)
        info["sha256"] = sha256_file(path)
    return info


def binary_identity(binary, hash_files):
    binary = Path(binary)
    candidates = [binary]
    if binary.parent.is_dir():
        for pattern in ("*.dll", "*.so", "*.so.*", "*.dylib"):
            candidates.extend(sorted(binary.parent.glob(pattern)))
    entries = []
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        stat = resolved.stat()
        entry = {
            "name": resolved.name,
            "path": str(resolved),
            "size": stat.st_size,
            "mtime_utc": utc_from_timestamp(stat.st_mtime),
            "sha256": None,
        }
        if hash_files:
            entry["sha256"] = sha256_file(resolved)
        entries.append(entry)
    return {
        "path": str(binary.resolve()),
        "files": entries,
        "hashed": bool(hash_files),
        "note": (
            "Sibling shared libraries are included because the Windows llama-server executable is a "
            "small launcher and the scheduler lives in llama-server-impl.dll."
        ),
    }


def hash_source_scripts():
    scripts = {
        "bench-pipeline-sweep.py": Path(__file__).resolve(),
        "bench-pipeline.py": ROOT / "bench-pipeline.py",
        "bench-qwen.py": ROOT / "bench-qwen.py",
    }
    result = {}
    for name, path in scripts.items():
        if path.is_file():
            result[name] = {
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        else:
            result[name] = {"path": str(path), "missing": True}
    return result


def git_metadata(repo):
    repo = Path(repo)
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo), "-c", "core.quotepath=false", "status", "--porcelain"],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        lines = [line for line in status.splitlines() if line.strip()]
        return {
            "repository": str(repo),
            "head": head,
            "dirty": bool(lines),
            "status": lines,
        }
    except Exception as err:
        return {
            "repository": str(repo),
            "head": None,
            "dirty": None,
            "error": f"{type(err).__name__}: {err}",
        }


def llama_cpp_metadata():
    repo = ROOT / "llama.cpp"
    info = git_metadata(repo)
    source = repo / "tools" / "server" / "server-context.cpp"
    if source.is_file():
        info["server_context"] = {
            "path": str(source),
            "size": source.stat().st_size,
            "sha256": sha256_file(source),
        }
    else:
        info["server_context"] = {"path": str(source), "missing": True}
    return info


def build_manifest(args, binary, model, out, plan, warnings, draft=None):
    draft = resolve_draft(args) if draft is None else Path(draft).expanduser().resolve()
    dflash = args.spec_type == "draft-dflash"
    print("Collecting manifest (source hashes, git state, binary/model identity)...", flush=True)
    draft_identity = file_identity(draft, not args.skip_hashes) if dflash else None
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "argv": list(sys.argv),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version,
            "python_executable": sys.executable,
            "cpu_count": os.cpu_count(),
        },
        "args": {
            "policies": list(args.policies),
            "ubatches": list(args.ubatches),
            "rounds": args.rounds,
            "concurrencies": list(args.concurrencies),
            "warmup_concurrency": args.warmup_concurrency,
            "blocks": args.blocks,
            "n_batch": args.n_batch,
            "spec_type": args.spec_type,
            "draft_model": str(draft) if dflash else None,
            "fast_greedy": args.fast_greedy,
            "extra_env": [dict(entry) for entry in args.extra_env],
            "port": args.port,
            "model": str(model),
            "binary": str(binary),
            "out": str(out),
            "startup_timeout_seconds": args.startup_timeout,
            "skip_hashes": args.skip_hashes,
        },
        "blocks_override": blocks_manifest(args),
        "spec": spec_manifest(args, draft, draft_identity),
        "fast_greedy": fast_greedy_manifest(args),
        "extra_env": extra_env_manifest(args),
        "warnings": list(warnings),
        "script": file_identity(Path(__file__).resolve(), True),
        "source_scripts": hash_source_scripts(),
        "project": git_metadata(ROOT),
        "llama_cpp": llama_cpp_metadata(),
        "binary": binary_identity(binary, not args.skip_hashes),
        "model": file_identity(model, not args.skip_hashes),
        "mpi_directory": {
            "path": str(MPI_DIR),
            "exists": MPI_DIR.is_dir(),
            "note": "Prepended to PATH for the child server process, matching bench-pipeline.py.",
        },
        "hashing": {
            "large_artifacts": not args.skip_hashes,
            "source_scripts": True,
        },
        "server": {
            "executable": str(binary),
            "model": str(model),
            "slots": SERVER_SLOTS,
            "context": SERVER_CONTEXT,
            "logical_batch": args.n_batch,
            "n_batch": args.n_batch,
            "ubatches": list(args.ubatches),
            "threads": SERVER_THREADS,
            "spec_type": args.spec_type,
            "fast_greedy": args.fast_greedy,
            "draft_model": str(draft) if dflash else None,
            "host": "127.0.0.1",
            "port": args.port,
            "base_args": ["-ngl", "99", "-np", str(SERVER_SLOTS), "-c", str(SERVER_CONTEXT),
                          "-b", str(args.n_batch), "-fa", "on", "-t", str(SERVER_THREADS),
                          "-tb", str(SERVER_THREADS)] + spec_flags(args.spec_type, draft) + ["--host", "127.0.0.1"],
            "ubatch_flag": "-ub <ubatch from --ubatches>",
            "blocks_flag": "--blocks <N> -> LLAMA_COURSE_PREFILL_BLOCKS=<N> for adaptive-v3 only",
            "cwd": str(ROOT),
        },
        "policy_mapping": {
            "environment_variable": "LLAMA_COURSE_PREFILL",
            "env_value_by_policy": dict(POLICY_ENV),
            "expected_log_policy_id": dict(POLICY_LOG_ID),
            "log_pattern": "course_prefill policy=<id>",
            "validation": (
                "non-native policies must show the expected policy id at least once when max(concurrencies, "
                "warmup_concurrency) > 1, and must not show another non-zero policy id; native must not show "
                "a non-zero policy id"
            ),
        },
        "environment_policy": {
            "cleared_prefixes": list(CLEAR_ENV_PREFIXES),
            "inherited_prefixes_recorded": list(INHERITED_ENV_PREFIXES),
            "fixed_overrides": {
                "LLAMA_COURSE_DISABLE_FAST_GREEDY": "1 only with --fast-greedy disable (default); unset with allow",
                "PATH": f"prefix with {MPI_DIR}",
                "LLAMA_COURSE_PREFILL_BLOCKS": "only when --blocks is given, adaptive-v3 only",
            },
            "schedule_override": "LLAMA_COURSE_PREFILL = policy name",
            "extra_env": "entries from --extra-env are set after clearing the prefixes above",
            "note": (
                "The full inherited environment is not dumped (secrets); per-run command records hold the "
                "exact overrides, cleared inherited variables, and selected inference-relevant variables."
            ),
        },
        "workload": workload_manifest(args.concurrencies, args.warmup_concurrency),
        "protocol": {
            "server_start": (
                "fresh llama-server per (round, ubatch, policy); /health must report status=ok within "
                "startup_timeout_seconds; no other llama-server may exist and the port must be free before each start"
            ),
            "measurement": (
                "one warmup burst at warmup_concurrency, then one burst per --concurrencies value in the "
                "given order; warmup is excluded from trials and summary"
            ),
            "aggregate_tps": (
                "sum of returned token IDs in the burst divided by wall time from just before the first "
                "request is dispatched until all requests in the burst have completed"
            ),
            "first_request_max_gap_ms": (
                "1000 * maximum adjacent gap between timestamps of token-bearing stream events of request index 0"
            ),
            "slowest_ttft_ms": (
                "1000 * maximum time from dispatch of a request to its first token-bearing stream event "
                "across all requests in the burst"
            ),
            "exact_vs_native": (
                "requests are paired by (ubatch, concurrency, round, request index); a pair matches when the "
                "complete token ID list and stop_type are identical; native rows self-pair"
            ),
            "cleanup": (
                "the server process started by this script is terminated, waited on, killed/taskkilled on "
                "timeout, and the port release is verified after every run"
            ),
            "policy_log_validation": (
                "see manifest.policy_mapping and manifest.spec.policy_log_expectation; draft-dflash "
                "forbids any course_prefill log line and allows only native"
            ),
        },
        "order_rule": (
            "round r (1-based): policy order rotated left by r-1 and ubatch order rotated left by r-1; "
            "loop order ubatch outer, policy inner"
        ),
        "order_plan": list(plan),
    }


# --------------------------------------------------------------------------- #
# Experiment driver
# --------------------------------------------------------------------------- #

class Sweep:
    def __init__(self, out, args, binary, model, plan, manifest, draft=None):
        self.out = Path(out)
        self.args = args
        self.binary = Path(binary)
        self.model = Path(model)
        self.draft = resolve_draft(args) if draft is None else Path(draft).expanduser().resolve()
        self.plan = plan
        self.manifest = manifest
        self.order = []
        self.commands = []
        self.trials = []
        self.summary = []
        self.failures = []
        self.status = "running"
        self.t0 = time.perf_counter()

    def save(self):
        payload = {
            "schema_version": SCHEMA_VERSION,
            "status": self.status,
            "generated_at": utc_now(),
            "elapsed_seconds": time.perf_counter() - self.t0,
            "manifest": self.manifest,
            "order": self.order,
            "commands": self.commands,
            "trials": self.trials,
            "summary": self.summary,
            "failures": self.failures,
        }
        write_json_atomic(self.out / "results.json", payload)

    def mark_failed(self, err, tb_text):
        self.status = "failed"
        self.failures.append({
            "at": utc_now(),
            "type": type(err).__name__,
            "message": str(err),
        })
        try:
            self.save()
        except Exception:
            pass
        try:
            (self.out / "error.txt").write_text(tb_text, encoding="utf-8")
        except OSError:
            pass

    def run_one(self, spec):
        round_number = spec["round"]
        ubatch = spec["ubatch"]
        policy = spec["policy"]
        run_id = spec["run_id"]
        port = self.args.port if self.args.port != 0 else int(BENCH_QWEN["port_number"]())
        preflight_clean_state(port)

        argv = server_command(
            self.binary, self.model, port, ubatch,
            self.args.n_batch, self.args.spec_type, self.draft,
        )
        env, env_record = build_server_env(
            policy, self.args.blocks, self.args.fast_greedy, self.args.extra_env,
        )
        blocks_applied = self.args.blocks if policy == "adaptive-v3" else None
        log_rel = Path("logs") / f"{run_id}.log"
        log_path = self.out / log_rel
        log_path.parent.mkdir(parents=True, exist_ok=True)

        run = {
            "run_id": run_id,
            "round": round_number,
            "ubatch": ubatch,
            "policy": policy,
            "port": port,
            "n_batch": self.args.n_batch,
            "spec_type": self.args.spec_type,
            "draft_model": str(self.draft) if self.args.spec_type == "draft-dflash" else None,
            "fast_greedy": self.args.fast_greedy,
            "extra_env": [dict(entry) for entry in self.args.extra_env],
            "blocks_requested": self.args.blocks,
            "blocks_applied": blocks_applied,
            "cwd": str(ROOT),
            "argv": argv,
            "command_line": format_command_line(argv),
            "env": env_record,
            "log": log_rel.as_posix(),
            "pid": None,
            "started_at": utc_now(),
            "ready_at": None,
            "finished_at": None,
            "startup_seconds": None,
            "shutdown_seconds": None,
            "warmup": None,
            "observed_policy_ids": {},
            "policy_log_lines": 0,
            "policy_log_examples": [],
            "log_sha256": None,
            "log_bytes": None,
            "cleanup": None,
            "status": "starting",
        }
        self.order.append({
            "run_id": run_id,
            "round": round_number,
            "ubatch": ubatch,
            "policy": policy,
            "port": port,
        })
        self.commands.append(run)
        self.save()
        blocks_text = f" | blocks {blocks_applied}" if blocks_applied is not None else ""
        print(
            f"\n=== round {round_number}/{self.args.rounds} | ubatch {ubatch} | policy {policy} | "
            f"port {port} | {run_id}{blocks_text} ===",
            flush=True,
        )

        proc = None
        try:
            with open(log_path, "wb") as log_stream:
                popen_kwargs = {}
                if os.name == "nt":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    popen_kwargs["start_new_session"] = True
                launch_t0 = time.perf_counter()
                proc = subprocess.Popen(
                    argv,
                    env=env,
                    cwd=str(ROOT),
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    **popen_kwargs,
                )
                run["pid"] = proc.pid
                self.save()
                ready_at, startup_seconds = wait_for_server(
                    proc, port, self.args.startup_timeout, log_path, launch_t0
                )
                run["ready_at"] = ready_at
                run["startup_seconds"] = startup_seconds
                run["status"] = "measuring"
                print(f"[{run_id}] server ready in {startup_seconds:.2f} s (pid {proc.pid})", flush=True)
                self.save()

                warm = burst(self.args.warmup_concurrency, port)
                run["warmup"] = metrics_from_burst(warm)
                print(
                    f"[{run_id}] warmup c={self.args.warmup_concurrency}: "
                    f"tps={run['warmup']['aggregate_tps']:.3f} "
                    f"gap_ms={run['warmup']['first_request_max_gap_ms']:.3f} "
                    f"ttft_ms={run['warmup']['slowest_ttft_ms']:.3f}",
                    flush=True,
                )
                self.save()

                for concurrency in self.args.concurrencies:
                    result = burst(concurrency, port)
                    trial = make_trial(run_id, policy, ubatch, round_number, concurrency, result)
                    self.trials.append(trial)
                    self.save()
                    print(
                        f"[{run_id}] c={concurrency}: tps={trial['aggregate_tps']:.3f} "
                        f"gap_ms={trial['first_request_max_gap_ms']:.3f} "
                        f"ttft_ms={trial['slowest_ttft_ms']:.3f} "
                        f"tokens={trial['total_tokens']}",
                        flush=True,
                    )
                run["status"] = "measured"
                self.save()
        except BaseException as err:
            run["status"] = "failed"
            run["error"] = f"{type(err).__name__}: {err}"
            raise
        finally:
            run["finished_at"] = utc_now()
            t_stop = time.perf_counter()
            cleanup = stop_server(proc, port)
            run["shutdown_seconds"] = time.perf_counter() - t_stop
            run["cleanup"] = cleanup
            run.update(inspect_server_log(log_path))
            self.save()

        if not run["cleanup"]["ok"]:
            run["status"] = "failed"
            run["error"] = "server cleanup failed: " + "; ".join(run["cleanup"]["errors"])
            self.save()
            raise RuntimeError(run["error"])
        try:
            require_observed = max(list(self.args.concurrencies) + [self.args.warmup_concurrency]) > 1
            validate_policy_log(
                policy, run["observed_policy_ids"], require_observed, self.args.spec_type
            )
        except Exception as err:
            run["status"] = "failed"
            run["error"] = f"{type(err).__name__}: {err}"
            self.save()
            raise
        run["status"] = "ok"
        self.save()
        print(
            f"[{run_id}] cleanup ok; observed course_prefill policy ids: "
            f"{run['observed_policy_ids'] or 'none'} ({run['policy_log_lines']} lines)",
            flush=True,
        )

    def run(self):
        self.save()
        for spec in self.plan:
            self.run_one(spec)

        leftovers = list_llama_server_processes()
        if leftovers:
            details = "; ".join(
                f"pid {item['pid']}" + (f": {item['command_line'][:180]}" if item["command_line"] else "")
                for item in leftovers
            )
            raise RuntimeError(
                f"llama-server process(es) still present after the experiment: {details}"
            )

        summary_rows = summarize_trials(
            self.trials,
            self.args.policies,
            self.args.ubatches,
            self.args.concurrencies,
            self.args.rounds,
        )
        write_summary_csv(self.out / "summary.csv", summary_rows)
        self.summary = summary_rows
        self.status = "complete"
        self.save()
        print_summary(summary_rows)
        print(f"\nresults: {self.out / 'results.json'}")
        print(f"summary: {self.out / 'summary.csv'}")


# --------------------------------------------------------------------------- #
# File checks and dry run
# --------------------------------------------------------------------------- #

def validate_paths(binary, model, draft=None):
    if not binary.is_file():
        raise RuntimeError(f"server binary not found: {binary} (use --binary to override)")
    if not model.is_file():
        raise RuntimeError(f"model file not found: {model} (use --model to override)")
    if draft is not None and not draft.is_file():
        raise RuntimeError(
            f"draft model file not found: {draft} (use --draft-model or set QWEN_COURSE_DRAFT)"
        )


def check_output_dir(out):
    if out.exists():
        if not out.is_dir():
            raise RuntimeError(f"output path exists and is not a directory: {out}")
        if any(out.iterdir()):
            raise RuntimeError(
                f"output directory is not empty; refusing to overwrite existing results: {out}"
            )


def prepare_output_dir(out):
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"output directory became non-empty before the run: {out}")
    out.mkdir(parents=True, exist_ok=True)


def print_dry_run(args, binary, model, draft, out, plan):
    print("DRY RUN: no server will be started and no files will be written.", flush=True)
    print(f"binary: {binary} ({'exists' if binary.is_file() else 'missing'})")
    print(f"model:  {model} ({'exists' if model.is_file() else 'missing'})")
    print(f"out:    {out}")
    print(f"n_batch: {args.n_batch} (-b); ubatches must be <= n_batch")
    if args.spec_type == "draft-dflash":
        print(f"spec: draft-dflash; draft: {draft} ({'exists' if draft.is_file() else 'missing'})")
    else:
        print("spec: none")
    fast_greedy_value = "=1" if args.fast_greedy == "disable" else " unset"
    print(f"fast_greedy: {args.fast_greedy} (LLAMA_COURSE_DISABLE_FAST_GREEDY{fast_greedy_value})")
    if args.extra_env:
        print(
            "extra_env: "
            + " ".join(f"{entry['key']}={entry['value']}" for entry in args.extra_env)
        )
    else:
        print("extra_env: none")
    print(f"policies: {', '.join(args.policies)}")
    print(f"ubatches: {', '.join(str(value) for value in args.ubatches)}")
    print(
        f"rounds: {args.rounds}; concurrencies: {', '.join(str(value) for value in args.concurrencies)}; "
        f"warmup: {args.warmup_concurrency}; rounds x policies x ubatches = {len(plan)} server starts"
    )
    print(f"port: {'fresh ephemeral port per server start' if args.port == 0 else args.port}")
    if args.blocks is None:
        print("blocks: not overridden (LLAMA_COURSE_PREFILL_BLOCKS unset)")
    else:
        ignored = [policy for policy in args.policies if policy != "adaptive-v3"]
        ignored_text = ", ".join(ignored) if ignored else "none"
        print(
            f"blocks: LLAMA_COURSE_PREFILL_BLOCKS={args.blocks} for adaptive-v3 only "
            f"(ignored for: {ignored_text})"
        )
    if "native" not in args.policies:
        print("warning: native is not selected; exact_vs_native will be unavailable in summary")
    if not MPI_DIR.is_dir():
        print(f"warning: MPI bin directory not found: {MPI_DIR} (PATH will still be prefixed)")
    print("execution order (round, ubatch, policy):")
    for item in plan:
        print(f"  r{item['round']:02d} ub{item['ubatch']:>3} {item['policy']}")
    print("server command examples for round 1 (one per policy x ubatch):")
    display_port = args.port if args.port != 0 else int(BENCH_QWEN["port_number"]())
    seen = set()
    for item in plan:
        if item["round"] != 1:
            continue
        key = (item["policy"], item["ubatch"])
        if key in seen:
            continue
        seen.add(key)
        argv = server_command(
            binary, model, display_port, item["ubatch"],
            args.n_batch, args.spec_type, draft,
        )
        _, env_record = build_server_env(
            item["policy"], args.blocks, args.fast_greedy, args.extra_env,
        )
        set_text = " ".join(f"{key}={value}" for key, value in env_record["set"].items())
        print(f"  [{item['policy']} ub={item['ubatch']}] {format_command_line(argv)}")
        print(
            f"      {set_text} "
            f"(PATH prefixed with {MPI_DIR}; {env_record['cleared_prefixes']} cleared)"
        )
    for policy in args.policies:
        if args.spec_type == "draft-dflash":
            print(f"  policy {policy}: spec-type draft-dflash -> expects no course_prefill policy= log lines")
            continue
        expected = POLICY_LOG_ID[policy]
        blocks_note = (
            f" with LLAMA_COURSE_PREFILL_BLOCKS={args.blocks}"
            if policy == "adaptive-v3" and args.blocks is not None
            else ""
        )
        print(
            f"  policy {policy}: expects course_prefill policy={expected}"
            + (" (no non-zero lines)" if expected == 0 else "")
            + blocks_note
        )


def main(argv=None):
    args = parse_args(argv)
    binary = (args.binary if args.binary is not None else DEFAULT_BINARY).expanduser().resolve()
    model = (args.model if args.model is not None else DEFAULT_MODEL).expanduser().resolve()
    draft = resolve_draft(args)
    out = (
        args.out.expanduser().resolve()
        if args.out is not None
        else (ROOT / "build" / time.strftime("pipeline-sweep-%Y%m%d-%H%M%S")).resolve()
    )
    plan = build_plan(args.policies, args.ubatches, args.rounds)

    if args.dry_run:
        print_dry_run(args, binary, model, draft, out, plan)
        return 0

    warnings = []
    if "native" not in args.policies:
        warnings.append("native policy not selected; exact_vs_native cannot be computed")
    if args.blocks is not None:
        ignored = [policy for policy in args.policies if policy != "adaptive-v3"]
        if ignored:
            warnings.append(
                f"--blocks {args.blocks} applies only to adaptive-v3; ignored for: {', '.join(ignored)}"
            )
    if not MPI_DIR.is_dir():
        warnings.append(f"MPI bin directory not found: {MPI_DIR}")
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr, flush=True)

    try:
        validate_paths(binary, model, draft if args.spec_type == "draft-dflash" else None)
        preflight_clean_state(args.port if args.port != 0 else None)
        check_output_dir(out)
    except (RuntimeError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    try:
        manifest = build_manifest(args, binary, model, out, plan, warnings, draft=draft)
        prepare_output_dir(out)
    except (RuntimeError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    print(f"output: {out}", flush=True)
    print(
        f"policies: {', '.join(args.policies)}; ubatches: {', '.join(map(str, args.ubatches))}; "
        f"rounds: {args.rounds}; concurrencies: {', '.join(map(str, args.concurrencies))}; "
        f"warmup: {args.warmup_concurrency}",
        flush=True,
    )
    print(f"model: {model}", flush=True)
    print(f"binary: {binary}", flush=True)
    print(
        f"n_batch: {args.n_batch}; spec_type: {args.spec_type}; fast_greedy: {args.fast_greedy}",
        flush=True,
    )
    if args.spec_type == "draft-dflash":
        print(f"draft: {draft}", flush=True)
    if args.extra_env:
        print(
            "extra-env: "
            + " ".join(f"{entry['key']}={entry['value']}" for entry in args.extra_env),
            flush=True,
        )
    if args.blocks is not None:
        print(f"blocks: LLAMA_COURSE_PREFILL_BLOCKS={args.blocks} (adaptive-v3 only)", flush=True)

    sweep = Sweep(
        out=out, args=args, binary=binary, model=model, plan=plan, manifest=manifest, draft=draft
    )
    try:
        sweep.run()
    except BaseException as err:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        if sweep.status != "complete":
            sweep.mark_failed(err, tb)
        return 130 if isinstance(err, KeyboardInterrupt) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
