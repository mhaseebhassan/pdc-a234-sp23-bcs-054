import argparse
from datetime import datetime, timezone
from errno import EACCES, EAGAIN, EDEADLK
from http.client import HTTPConnection
from pathlib import Path
import subprocess
import sys
import threading
import time
from xmlrpc.client import ServerProxy, Transport
from xmlrpc.server import SimpleXMLRPCServer

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class TimeoutTransport(Transport):
    def make_connection(self, host):
        return HTTPConnection(host, timeout=0.35)


def peer(base, node_id):
    return ServerProxy(f"http://127.0.0.1:{base + node_id}", transport=TimeoutTransport())


def append_log(path, message):
    # Serialize the append across all node processes and the test harness.
    with open(f"{path}.lock", "a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (EACCES, EAGAIN, EDEADLK):
                        raise
                    time.sleep(0.002)
        else:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            with open(path, "a", encoding="utf-8") as file:
                file.write(f"{stamp} {message}\n")
        finally:
            if sys.platform == "win32":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return stamp


class Node:
    def __init__(self, node_id, base, log, pipeline_log):
        self.node_id = node_id
        self.base = base
        self.log = log
        self.pipeline_log = pipeline_log
        self.leader = None
        self.failures = 0
        self.electing = False
        self.lock = threading.RLock()

    def send(self, target, message, method):
        self.record(f"SEND {message} to node {target}")
        try:
            with peer(self.base, target) as proxy:
                reply = getattr(proxy, method)(self.node_id)
            self.record(f"RECV {reply} from node {target}")
            return reply
        except OSError:
            self.record(f"TIMEOUT {message} to node {target}")
            return None

    def record(self, message):
        append_log(self.log, f"node {self.node_id} {message}")

    def reply(self, message, target):
        self.record(f"SEND {message} to node {target}")
        return message

    def state(self):
        with self.lock:
            return -1 if self.leader is None else self.leader

    def heartbeat(self, sender):
        self.record(f"RECV HEARTBEAT from node {sender}")
        response = "HEARTBEAT_ACK" if self.state() == self.node_id else "HEARTBEAT_NACK"
        return self.reply(response, sender)

    def election(self, sender):
        self.record(f"RECV ELECTION from node {sender}")
        if sender >= self.node_id:
            return self.reply("REJECTED", sender)
        self.start_election()
        return self.reply("OK", sender)

    def coordinator(self, sender):
        self.record(f"RECV COORDINATOR from node {sender}")
        if sender < self.node_id:
            self.start_election()
            return self.reply("REJECTED", sender)
        with self.lock:
            self.leader = sender
            self.failures = 0
        self.record(f"LEADER {sender}")
        return self.reply("ACK", sender)

    def start_election(self):
        with self.lock:
            if self.electing:
                return
            self.electing = True
        threading.Thread(target=self.elect, daemon=True).start()

    def elect(self):
        try:
            self.record("BEGIN election")
            replies = [
                self.send(target, "ELECTION", "election")
                for target in range(self.node_id + 1, 5)
            ]
            if "OK" in replies:
                return
            with self.lock:
                previous = self.leader
                self.leader = self.node_id
                self.failures = 0
            self.record(f"LEADER {self.node_id} declared")
            for target in range(5):
                if target != self.node_id:
                    self.send(target, "COORDINATOR", "coordinator")
            if previous != self.node_id and self.pipeline_log:
                threading.Thread(target=self.launch_pipeline, daemon=True).start()
        finally:
            with self.lock:
                self.electing = False

    def launch_pipeline(self):
        script = Path(__file__).resolve().parents[1] / "pipeline" / "pipeline.py"
        self.record("START Part I pipeline")
        completed = subprocess.run(
            [sys.executable, str(script), "SP23-BCS-054", str(self.pipeline_log)],
            cwd=Path(self.log).resolve().parent,
            capture_output=True,
            text=True,
        )
        self.record(f"END Part I pipeline exit={completed.returncode}")

    def monitor(self):
        while True:
            time.sleep(1)
            with self.lock:
                leader = self.leader
            if leader == self.node_id:
                continue
            alive = False
            if leader is not None:
                alive = self.send(leader, "HEARTBEAT", "heartbeat") == "HEARTBEAT_ACK"
            with self.lock:
                if leader != self.leader:
                    continue
                self.failures = 0 if alive else self.failures + 1
                missed = self.failures
            if leader is not None and not alive:
                self.record(f"MISS heartbeat {missed}/3 to node {leader}")
            if leader is None or missed >= 3:
                self.start_election()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, choices=range(5), required=True)
    parser.add_argument("--base", type=int, default=9000)
    parser.add_argument("--log", default="election_log.txt")
    parser.add_argument("--pipeline-log", type=Path)
    args = parser.parse_args()
    node = Node(args.id, args.base, args.log, args.pipeline_log)
    with SimpleXMLRPCServer(("127.0.0.1", args.base + args.id), logRequests=False) as server:
        for method in (node.state, node.heartbeat, node.election, node.coordinator):
            server.register_function(method)
        threading.Thread(target=node.monitor, daemon=True).start()
        node.record("LISTENING")
        server.serve_forever()


if __name__ == "__main__":
    main()
