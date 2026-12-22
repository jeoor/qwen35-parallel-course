"""Run the local pipeline benchmark and bundle only this run's results."""
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent


def summarize(folder):
    data = json.loads((folder / "results.json").read_text(encoding="utf8"))["data"]
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["policy","concurrency","rounds","aggregate_tps","first_request_max_gap_ms",
                         "slowest_ttft_ms","burst_seconds","exact_vs_native","requests"])
        for mode in ("native","fixed","adaptive"):
            log = (folder / (mode+".log")).read_text(errors="replace")
            if mode != "native" and "course_prefill policy=" not in log:
                raise RuntimeError(f"{mode} scheduler not observed, check server build")
            for n in ("1","2","4"):
                trials = data[mode][n]
                if len(trials) != 3 or any(len(t["rows"]) != int(n) for t in trials):
                    raise ValueError("Incomplete benchmark")
                pairs = [(x,y) for t,r in zip(trials,data["native"][n])
                         for x,y in zip(t["rows"],r["rows"])]
                same = sum(x["ids"] == y["ids"] and x["stop"] == y["stop"] for x,y in pairs)
                stats = [round(median(t[k] for t in trials),3)
                         for k in ("tps","gap_ms","ttft_ms","duration")]
                writer.writerow([mode,n,len(trials),*stats,same,len(pairs)])


def main():
    folder = root / "build" / time.strftime("pipeline-%Y%m%d-%H%M%S")
    if folder.exists():
        raise FileExistsError(folder)
    env = dict(os.environ, QWEN_PIPELINE_RUN=folder.name, PYTHONIOENCODING="utf-8")
    failed = False
    try:
        subprocess.run([sys.executable,"-u","bench-pipeline.py"],cwd=root,env=env,check=True)
        summarize(folder)
    except Exception:
        failed = True
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        traceback.print_exc()
    dest = root / (folder.name + ("-failed.zip" if failed else ".zip"))
    with ZipFile(dest,"x",ZIP_DEFLATED) as archive:
        for name in ("summary.csv","results.json","native.log","fixed.log","adaptive.log","error.txt"):
            if (folder/name).is_file():
                archive.write(folder/name,name)
    print("ZIP:", dest)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
