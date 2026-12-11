import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys


def run(command, log=None):
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(completed.stdout, end="", flush=True)
    if log:
        log.write_text(completed.stdout, encoding="utf-8")
    completed.check_returncode()


def profile(binary, roll, image, work):
    nsys = shutil.which("nsys")
    if not nsys:
        print("Nsight Systems CLI is unavailable. Compiler diagnostics are in nvcc_diagnostics.txt.")
        return
    trace = work / "blur_trace"
    try:
        run([nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
             "--force-overwrite=true", "-o", str(trace),
             str(binary), roll, str(image), str(work / "profile_only")],
            work / "nsys_profile.txt")
        output = work / "blur_trace.sqlite"
        run([nsys, "export", "--type=sqlite", "--force-overwrite=true",
             "--output", str(output), str(trace.with_suffix(".nsys-rep"))])
        with sqlite3.connect(output) as database:
            overlap, duration = database.execute("""
                SELECT COUNT(*), COALESCE(SUM(MIN(k.end, m.end)-MAX(k.start, m.start)), 0)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN CUPTI_ACTIVITY_KIND_MEMCPY m
                  ON k.start < m.end AND m.start < k.end
                 AND k.streamId <> m.streamId
                 AND k.deviceId = m.deviceId
            """).fetchone()
        report = {"cross_stream_copy_kernel_intersections": overlap,
                  "summed_intersection_ms": duration / 1_000_000}
        (work / "overlap.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Nsight CUDA trace overlap:", json.dumps(report), flush=True)
    except (OSError, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"Nsight trace unavailable: {error}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roll")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/pdc_gpu"))
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=True)
    gpu = Path(__file__).resolve().parent
    binary = work / "blur"
    image = work / "image.raw"
    run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
        work / "device.txt")
    run([sys.executable, str(gpu.parent / "gen_image.py"), args.roll, str(image)])
    run(["nvcc", "-std=c++17", "-O3", "-arch=sm_75", "-Xptxas=-v", "-o", str(binary),
         *(str(gpu / name) for name in ("benchmark.cu", "naive.cu", "optimized.cu", "async.cu"))],
        work / "nvcc_diagnostics.txt")
    run([str(binary), args.roll, str(image), str(work)], work / "benchmark.txt")
    if not args.skip_profile:
        profile(binary, args.roll, image, work)
    for version in ("naive", "optimized", "async"):
        print((work / version / "kernel_metrics.json").read_text(), end="")


if __name__ == "__main__":
    main()
