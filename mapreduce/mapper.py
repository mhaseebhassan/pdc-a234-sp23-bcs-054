import re
import sys

PATTERN = re.compile(r'"\S+ (\S+) HTTP/[^"]+"')


def map_line(line):
    match = PATTERN.search(line)
    if match:
        yield match.group(1), 1


if __name__ == "__main__":
    for line in sys.stdin:
        for path, count in map_line(line):
            print(f"{path}\t{count}")
