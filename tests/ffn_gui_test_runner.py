"""Harmless test-only job runner for the GUI security tests (lane G).

It prints a fixed number of lines, optionally sleeps, and exits 0. The security tests register it as a test-only
action (``python -m tests.ffn_gui_test_runner``) so that job-flood and concurrency checks never run a real CLI.
"""

from __future__ import annotations

import argparse
import time


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="harmless job used by the GUI security tests")
    parser.add_argument("--lines", type=int, default=3, help="number of lines to print")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="seconds to sleep before exiting")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    for line_number in range(1, arguments.lines + 1):
        print(f"test runner line {line_number}", flush=True)
    time.sleep(arguments.sleep_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
