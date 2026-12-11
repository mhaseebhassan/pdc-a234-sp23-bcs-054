import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

MASTER_WEB = "http://127.0.0.1:8080"
APP_WEB = "http://127.0.0.1:4040"
MASTER = "spark://127.0.0.1:7077"


def fetch(url):
    with urlopen(url, timeout=1) as response:
        return response.read()


def wait_for_workers(count):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        try:
            workers = json.loads(fetch(MASTER_WEB + "/json/"))["workers"]
            if sum(worker["state"] == "ALIVE" for worker in workers) == count:
                return
        except (OSError, URLError):
            pass
        sleep(0.2)
    raise RuntimeError(f"Spark did not register {count} workers on port 8080")


def capture(output, latest_tasks):
    try:
        apps = json.loads(fetch(APP_WEB + "/api/v1/applications"))
        executors = json.loads(fetch(f"{APP_WEB}/api/v1/applications/{apps[0]['id']}/executors"))
        workers = [row for row in executors if row["id"] != "driver"]
        if len(workers) < 2:
            return latest_tasks
        simultaneous = sum(row["activeTasks"] > 0 for row in workers)
        completed = sum(row["completedTasks"] for row in workers)
        score = (simultaneous, sum(row["completedTasks"] > 0 for row in workers), completed)
        if score <= latest_tasks:
            return latest_tasks
        master_page = fetch(MASTER_WEB + "/")
        executor_page = fetch(APP_WEB + "/executors/")
        (output / "spark_master.html").write_bytes(master_page)
        (output / "spark_executors.html").write_bytes(executor_page)
        (output / "spark_executors.json").write_text(json.dumps(workers, indent=2) + "\n")
        return score
    except (OSError, URLError, IndexError, KeyError, ValueError):
        return latest_tasks


def launch(command, logfile, stack):
    env = os.environ | {"SPARK_LOCAL_IP": "127.0.0.1", "PYSPARK_PYTHON": sys.executable}
    log = stack.enter_context(logfile.open("wb"))
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    def stop():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    stack.callback(stop)
    return process


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roll")
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("PDC_SPARK_WORK", "/tmp/pdc-tools/work"))
    work.mkdir(parents=True, exist_ok=True)
    spark_bin = Path(os.environ["SPARK_HOME"]) / "bin"
    job = Path(__file__).resolve().with_name("job.py")
    with ExitStack() as cluster:
        launch([spark_bin / "spark-class", "org.apache.spark.deploy.master.Master",
                "--host", "127.0.0.1", "--port", "7077", "--webui-port", "8080"],
               work / "master.log", cluster)
        for workers in (1, 2):
            worker_dir = work / f"worker-{workers}"
            worker_dir.mkdir(exist_ok=True)
            launch([spark_bin / "spark-class", "org.apache.spark.deploy.worker.Worker",
                    "--host", "127.0.0.1", "--webui-port", str(8080 + workers),
                    "--cores", "1", "--memory", "1024m", "--work-dir", worker_dir, MASTER],
                   work / f"worker-{workers}.log", cluster)
            wait_for_workers(workers)
            print(f"Spark standalone registered {workers} worker(s)", flush=True)
            with ExitStack() as application:
                process = launch([spark_bin / "spark-submit", "--master", MASTER,
                                  "--conf", "spark.driver.host=127.0.0.1",
                                  "--conf", "spark.executor.cores=1",
                                  "--conf", "spark.executor.memory=512m",
                                  "--conf", f"spark.cores.max={workers}",
                                  "--py-files", f"{job.with_name('mapper.py')},{job.with_name('reducer.py')}",
                                  job, args.roll, args.log.resolve(), str(workers), output],
                                 work / f"job-{workers}.log", application)
                best = (0, 0, 0)
                while process.poll() is None:
                    if workers == 2:
                        best = capture(output, best)
                    sleep(0.12)
                if process.returncode:
                    raise RuntimeError((work / f"job-{workers}.log").read_text()[-9000:])
                print((output / f"mapreduce_metrics_{workers}.json").read_text(), flush=True)
    if (output / "top_paths_1.tsv").read_bytes() != (output / "top_paths_2.tsv").read_bytes():
        raise AssertionError("Worker configurations produced different rankings")
    combined = [json.loads((output / f"mapreduce_metrics_{workers}.json").read_text())
                for workers in (1, 2)]
    Path("mapreduce_metrics.json").write_text(json.dumps(combined, indent=2) + "\n")


if __name__ == "__main__":
    main()
