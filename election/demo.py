import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from node import append_log, peer


def wait_for_leader(ids, leader, base, deadline):
    while monotonic() < deadline:
        try:
            states = {}
            for node_id in ids:
                with peer(base, node_id) as proxy:
                    states[node_id] = proxy.state()
            if all(state == leader for state in states.values()):
                return states
        except OSError:
            pass
        sleep(0.04)
    raise RuntimeError(f"Nodes {list(ids)} did not converge on leader {leader}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=int, default=9000)
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    parser.add_argument("--pipeline-log", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log = (args.output / "election_log.txt").resolve()
    log.write_text("", encoding="utf-8")
    command = [sys.executable, str(Path(__file__).with_name("node.py"))]
    common = ["--log", str(log), "--base", str(args.base)]
    if args.pipeline_log:
        common += ["--pipeline-log", str(args.pipeline_log.resolve())]
    processes = []
    try:
        for node_id in range(5):
            processes.append(subprocess.Popen(command + common + ["--id", str(node_id)]))
        before = wait_for_leader(range(5), 4, args.base, monotonic() + 15)
        append_log(log, f"HARNESS initial agreement {before}")
        (args.output / "election_before.txt").write_text(log.read_text(encoding="utf-8"), encoding="utf-8")
        start = monotonic()
        processes[4].kill()
        processes[4].wait(timeout=2)
        append_log(log, "HARNESS killed incumbent node 4")
        after = wait_for_leader(range(4), 3, args.base, start + 10)
        elapsed = monotonic() - start
        append_log(log, f"HARNESS survivor agreement {after} in {elapsed:.3f} s")
        result = {"initial_leader": 4, "replacement_leader": 3,
                  "convergence_seconds": round(elapsed, 3),
                  "survivor_pids": [process.pid for process in processes[:4]],
                  "survivor_states": after}
        if args.pipeline_log:
            deadline = monotonic() + 12
            while monotonic() < deadline and "node 3 END Part I pipeline exit=0" not in log.read_text(encoding="utf-8"):
                sleep(0.1)
            if "node 3 END Part I pipeline exit=0" not in log.read_text(encoding="utf-8"):
                raise RuntimeError("The replacement leader's pipeline job did not complete")
        (args.output / "election_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait(timeout=5)


if __name__ == "__main__":
    main()
