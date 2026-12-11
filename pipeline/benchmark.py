import argparse
import csv
from statistics import median

from common import run, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roll")
    parser.add_argument("log", nargs="?", default="log.txt")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    worker_counts = (1, 2, 4, 8)
    cases = [("sequential", 1)]
    cases += [("data_parallel", n) for n in worker_counts]
    cases += [("pipeline", 3)]
    cases += [("threaded", n) for n in worker_counts]
    samples = {case: [] for case in cases}
    fields = ["mode", "workers", "trial", "elapsed_seconds", "lines_per_second"]
    baseline = None
    with open("results.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for trial in range(1, args.trials + 1):
            # Rotate the cases so time-dependent CPU load affects multiple modes.
            shift = (trial - 1) * 3 % len(cases)
            for mode, workers in cases[shift:] + cases[:shift]:
                summary, by_ip = run(mode, args.log, args.roll, workers)
                actual = (summary["status_counts"], by_ip)
                if baseline is None:
                    baseline = actual
                if actual != baseline:
                    raise AssertionError(f"{mode} with {workers} workers produced different counts")
                elapsed = summary["elapsed_seconds"]
                writer.writerow(dict(zip(fields, (mode, workers, trial, elapsed, round(summary["total_lines"] / elapsed)))))
                file.flush()
                samples[mode, workers].append(summary)
                print(mode, workers, trial, f"{elapsed:.6f} s", flush=True)
    for mode, workers in (("sequential", 1), ("data_parallel", 4), ("pipeline", 3), ("threaded", 4)):
        summaries = samples[mode, workers]
        middle = median(s["elapsed_seconds"] for s in summaries)
        summary = dict(summaries[0], elapsed_seconds=round(middle, 6))
        write_json(f"summary_{mode}.json", summary)
        write_json(f"per_ip_{mode}.json", baseline[1])


if __name__ == "__main__":
    main()
