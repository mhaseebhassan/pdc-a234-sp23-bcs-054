from queue import Empty
from time import monotonic

from common import CONTEXT, accumulate, empty_result, filter_record, main, parse

BATCH = 4096


def forward(source, destination, transform):
    while (chunk := source.get()) is not None:
        destination.put([transform(item) for item in chunk])
    destination.put(None)


def aggregate(source, destination):
    result = empty_result()
    while (chunk := source.get()) is not None:
        accumulate(result, chunk)
    destination.put(result)


def run_pipeline(lines):
    raw, parsed, filtered = (CONTEXT.Queue(4) for _ in range(3))
    output = CONTEXT.Queue(1)
    stages = [
        CONTEXT.Process(target=forward, args=(raw, parsed, parse)),
        CONTEXT.Process(target=forward, args=(parsed, filtered, filter_record)),
        CONTEXT.Process(target=aggregate, args=(filtered, output)),
    ]
    for process in stages:
        process.start()
    try:
        for start in range(0, len(lines), BATCH):
            raw.put(lines[start:start + BATCH], timeout=30)
        raw.put(None, timeout=30)
        deadline = monotonic() + 30
        while True:
            try:
                result = output.get(timeout=0.25)
                break
            except Empty:
                if any(p.exitcode not in (0, None) for p in stages) or monotonic() > deadline:
                    raise RuntimeError("The pipeline stopped before returning its aggregate")
        for process in stages:
            process.join(timeout=10)
            if process.exitcode != 0:
                raise RuntimeError("A pipeline stage failed to exit normally")
        return result
    finally:
        for process in stages:
            if process.is_alive():
                process.terminate()
                process.join()
        for queue in (raw, parsed, filtered, output):
            queue.cancel_join_thread()
            queue.close()


if __name__ == "__main__":
    main("pipeline")
