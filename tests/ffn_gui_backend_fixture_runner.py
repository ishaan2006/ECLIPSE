"""Test-only child process for the GUI backend tests (stdlib only, so it runs from any fake repository root).

Each mode is one behaviour the job runner must handle: printing, failing, sleeping, ignoring SIGTERM, long lines,
writing result files, and echoing argv exactly as received.
"""

from __future__ import annotations

import csv
import json
import signal
import sys
import time


def _print_lines(count: int, stream_name: str) -> None:
    destination = sys.stderr if stream_name == "stderr" else sys.stdout
    for line_index in range(count):
        print(f"line {line_index}", file=destination, flush=True)


def _argument_value(arguments: list[str], flag_name: str, default: str) -> str:
    if flag_name in arguments:
        return arguments[arguments.index(flag_name) + 1]
    for argument in arguments:
        if argument.startswith(flag_name + "="):
            return argument.split("=", 1)[1]
    return default


def main(arguments: list[str]) -> int:
    mode, rest = arguments[0], arguments[1:]
    if mode == "print-lines":
        _print_lines(int(_argument_value(rest, "--count", "3")), _argument_value(rest, "--stream", "stdout"))
        return 0
    if mode == "echo-argv":
        print(json.dumps(rest), flush=True)
        return 0
    if mode == "fail":
        print("about to fail", flush=True)
        print("boom: deliberate test failure", file=sys.stderr, flush=True)
        return int(_argument_value(rest, "--exit-code", "3"))
    if mode == "sleep":
        print("sleeping", flush=True)
        time.sleep(float(_argument_value(rest, "--seconds", "30")))
        return 0
    if mode == "ignore-term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print("ignoring SIGTERM", flush=True)
        time.sleep(float(_argument_value(rest, "--seconds", "60")))
        return 0
    if mode == "long-line":
        print("x" * int(_argument_value(rest, "--bytes", "10000")), flush=True)
        return 0
    if mode == "json-stdout":
        print(json.dumps({"answer": 42, "labels": ["[host]"]}), flush=True)
        return 0
    if mode == "write-json-file":
        output_path = _argument_value(rest, "--output", "")
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump({"written": True}, handle)
        return 0
    if mode == "write-csv-file":
        output_path = _argument_value(rest, "--output", "")
        with open(output_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", "value"])
            writer.writerow(["alpha", "1"])
        return 0
    print(f"unknown fixture mode {mode!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
