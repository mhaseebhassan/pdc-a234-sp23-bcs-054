import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from subprocess import check_output
from time import perf_counter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cloud_edge/edge_metrics.json"))
    args = parser.parse_args()
    durations = []
    checksums = set()
    for _ in range(5):
        start = perf_counter()
        checksums.add(check_output([str(args.executable.resolve()), str(args.input.resolve())], text=True).strip())
        durations.append(round(perf_counter() - start, 6))
    if len(checksums) != 1:
        raise RuntimeError("Checksum changed between trials")
    result = {
        "platform": platform.system(),
        "input_bytes": args.input.stat().st_size,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "edge_wall_seconds": median(durations),
        "edge_trials_seconds": durations,
        "blur_output": checksums.pop(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
