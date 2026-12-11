import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import re
from time import perf_counter

LOG = re.compile(r'^(\S+) \S+ \S+ \[[^\]]+\] "[^"]*" (\d{3}) (\d+|-)\s*$')
BUCKETS = ("2xx", "3xx", "4xx", "5xx")
CONTEXT = get_context("spawn")


def parse(line):
    match = LOG.fullmatch(line)
    if match:
        ip, status, size = match.groups()
        return ip, int(status), 0 if size == "-" else int(size)


def filter_record(record):
    if record and 200 <= record[1] < 600:
        ip, status, size = record
        return ip, BUCKETS[status // 100 - 2], size


def empty_result():
    return Counter(), Counter(), Counter()


def accumulate(result, records):
    requests, byte_totals, statuses = result
    for record in records:
        if record:
            ip, bucket, size = record
            requests[ip] += 1
            byte_totals[ip] += size
            statuses[bucket] += 1


def aggregate_chunk(lines):
    result = empty_result()
    accumulate(result, (filter_record(parse(line)) for line in lines))
    return result


def merge(results):
    totals = empty_result()
    for result in results:
        for total, partial in zip(totals, result):
            total.update(partial)
    return totals


def equal_chunks(lines, workers):
    size, remainder = divmod(len(lines), workers)
    start = 0
    for worker in range(workers):
        stop = start + size + (worker < remainder)
        yield lines[start:stop]
        start = stop


def run(mode, path, roll, workers):
    start = perf_counter()
    with Path(path).open(encoding="ascii") as log:
        lines = log.readlines()
    if mode == "sequential":
        result = aggregate_chunk(lines)
        workers = 1
    elif mode == "pipeline":
        from pipeline import run_pipeline

        result = run_pipeline(lines)
        workers = 3
    else:
        chunks = equal_chunks(lines, workers)
        if mode == "threaded":
            with ThreadPoolExecutor(max_workers=workers) as executor:
                result = merge(executor.map(aggregate_chunk, chunks))
        else:
            with CONTEXT.Pool(workers) as pool:
                result = merge(pool.map(aggregate_chunk, chunks))
    elapsed = perf_counter() - start
    requests, byte_totals, statuses = result
    top = min(requests, key=lambda ip: (-requests[ip], ip), default=None)
    return {
        "roll": roll,
        "mode": mode,
        "num_workers": workers,
        "elapsed_seconds": round(elapsed, 6),
        "total_lines": len(lines),
        "status_counts": {bucket: statuses[bucket] for bucket in BUCKETS},
        "top_ip": top,
        "top_ip_requests": requests[top],
    }, {ip: {"requests": requests[ip], "bytes": byte_totals[ip]} for ip in sorted(requests)}


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(mode):
    parser = argparse.ArgumentParser(description=f"Run the {mode} log pipeline")
    parser.add_argument("roll")
    parser.add_argument("log", nargs="?", default="log.txt")
    if mode in ("data_parallel", "threaded"):
        parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    args = parser.parse_args()
    summary, by_ip = run(mode, args.log, args.roll, getattr(args, "workers", 1))
    write_json(f"summary_{mode}.json", summary)
    write_json(f"per_ip_{mode}.json", by_ip)
    print(json.dumps(summary, indent=2))
