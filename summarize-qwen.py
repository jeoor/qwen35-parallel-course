import argparse
import csv
import itertools
import json
from pathlib import Path
import re
import statistics

from importlib import util

spec = util.spec_from_file_location("bench_qwen", Path(__file__).with_name("bench-qwen.py"))
bench = util.module_from_spec(spec)
spec.loader.exec_module(bench)


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(itertools.zip_longest(a, b)) if x != y), None)


def quality(result):
    text = result["text"]
    if result["case"] == "copy":
        expected = "\n".join(bench.ROWS.splitlines()[1:]) + "\n"
        return expected.startswith(text) or text.startswith(expected)
    if result["case"] == "rewrite":
        expected = bench.CODE + "\n    return total\n"
        return expected.startswith(text) or text.startswith(expected)
    if result["case"] == "math":
        numbers = re.findall(r"\b\d+\b", text)
        return bool(numbers and numbers[-1] == "137")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    results = json.loads((args.run / "results.json").read_text(encoding="utf-8"))
    pairs = {(r["rep"], r["case"]): r for r in results if r["mode"] == "plain"}
    search_pairs = {(r["rep"], r["case"]): r for r in results if r["mode"] == "serial"}
    out = []
    for mode, case in dict.fromkeys((r["mode"], r["case"]) for r in results):
        rows = [r for r in results if r["mode"] == mode and r["case"] == case]
        checks = []
        equivalent = []
        for row in rows:
            key = (row["rep"], case)
            base = pairs.get(key)
            if base:
                diff = first_difference(row["tokens"], base["tokens"])
                stop_equal = row["stop_type"] == base["stop_type"]
                checks.append(dict(rep=row["rep"], mode=mode, case=case, first_difference=diff,
                                   stop_equal=stop_equal, same_text=row["text"] == base["text"],
                                   task_check=quality(row)))
            if key in search_pairs:
                other = search_pairs[key]
                equivalent.append(row["tokens"] == other["tokens"] and row["stop_type"] == other["stop_type"])
        tps = [r["timings"]["predicted_per_second"] for r in rows]
        baseline = [pairs[(r["rep"], case)]["timings"]["predicted_per_second"]
                    for r in rows if (r["rep"], case) in pairs]
        out.append(dict(mode=mode, case=case, repeats=len(rows),
                        decode_median=round(statistics.median(tps), 2), decode_min=round(min(tps), 2),
                        decode_max=round(max(tps), 2),
                        ratio_to_plain=round(statistics.median(tps) / statistics.median(baseline), 3) if baseline else "",
                        total_ms=round(statistics.median(r["elapsed_s"] for r in rows) * 1000, 2),
                        ttft_ms=round(statistics.median(r["ttft_s"] or 0 for r in rows) * 1000, 2),
                        exact_plain=sum(c["first_difference"] is None and c["stop_equal"] for c in checks),
                        exact_serial_search=sum(equivalent), exact_plain_trials=len(checks),
                        exact_serial_trials=len(equivalent),
                        text_checks=sum(quality(r) is True for r in rows),
                        task_checks=sum(quality(r) is not None for r in rows),
                        differences=checks))
    (args.run / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.run / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in out[0] if k != "differences"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out)
    for r in out:
        print(r["mode"], r["case"], r["decode_median"], r["ratio_to_plain"],
              f'{r["exact_plain"]}/{r["exact_plain_trials"]}')


if __name__ == "__main__":
    main()

