from collections import Counter
import sys


def sum_counts(left, right):
    return left + right


def rank(pair):
    path, count = pair
    return -count, path


if __name__ == "__main__":
    counts = Counter()
    for line in sys.stdin:
        path, count = line.rstrip("\n").split("\t")
        counts[path] += int(count)
    for path, count in sorted(counts.items(), key=rank)[:20]:
        print(f"{path}\t{count}")
