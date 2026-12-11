import argparse
import csv
from statistics import median

from common import run, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roll")
    parser.add_argument("log", nargs="?", default="log.txt")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    modes = [("data_parallel", [1, 2, 4, 8]), ("pipeline", [3]), ("threaded", [1, 2, 4, 8])]
    fields = ["mode", "workers", "trial", "elapsed_seconds", "lines_per_second"]
    baseline = None
    with open("results.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for mode, worker_counts in modes:
            for workers in worker_counts:
                summaries = []
                for trial in range(1, args.trials + 1):
                    summary, by_ip = run(mode, args.log, args.roll, workers)
                    expected = (summary["status_counts"], by_ip)
                    if baseline is None:
                        baseline = expected
                    if expected != baseline:
                        raise AssertionError(f"{mode} with {workers} workers produced different counts")
                    elapsed = summary["elapsed_seconds"]
                    writer.writerow(dict(zip(fields, (mode, workers, trial, elapsed, round(summary["total_lines"] / elapsed)))))
                    file.flush()
                    summaries.append(summary)
                    print(mode, workers, trial, f"{elapsed:.6f} s", flush=True)
                if workers in (3, 4):
                    middle = median(s["elapsed_seconds"] for s in summaries)
                    summary = min(summaries, key=lambda s: abs(s["elapsed_seconds"] - middle))
                    write_json(f"summary_{mode}.json", summary)
                    write_json(f"per_ip_{mode}.json", by_ip)


if __name__ == "__main__":
    main()
