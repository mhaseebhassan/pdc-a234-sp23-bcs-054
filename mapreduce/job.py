import argparse
import json
from pathlib import Path
from time import perf_counter

from pyspark import SparkConf, SparkContext

from mapper import map_line
from reducer import rank, sum_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roll")
    parser.add_argument("log", type=Path)
    parser.add_argument("workers", type=int, choices=(1, 2))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    config = SparkConf().setAppName(f"PDC path counts ({args.workers} workers)")
    with SparkContext(conf=config) as context:
        context.setLogLevel("WARN")
        paths = (
            context.textFile(args.log.resolve().as_uri(), minPartitions=12)
            .flatMap(map_line)
            .reduceByKey(sum_counts, numPartitions=4)
            .takeOrdered(20, key=rank)
        )
        elapsed = round(perf_counter() - started, 6)
        top = {"roll": args.roll, "workers": args.workers, "elapsed_seconds": elapsed,
               "top_path": paths[0][0], "top_count": paths[0][1]}
        (args.output / f"mapreduce_metrics_{args.workers}.json").write_text(
            json.dumps(top, indent=2) + "\n", encoding="utf-8"
        )
        (args.output / f"top_paths_{args.workers}.tsv").write_text(
            "".join(f"{path}\t{count}\n" for path, count in paths), encoding="utf-8"
        )
        print(json.dumps(top, indent=2), flush=True)


if __name__ == "__main__":
    main()
