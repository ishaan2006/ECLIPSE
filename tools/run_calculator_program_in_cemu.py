"""Run a calculator program in headless CEmu and return its ECLIPSE result block (P1-T02).

The emulator is `cemu-headless` built by tools/eclipse_cemu_runner/build_cemu_headless.sh. It reads one command
per line on stdin and answers each with one `OK ...` or `ERR ...` line on stdout. Only the commands used here
are described in tools/eclipse_cemu_runner/patches (headless_protocol.md in CEmu, plus the dump-ram patch).

Labels: every result carries `rom_label`. Results from the stand-in ROM must use the label "CEmu-standin-rom".
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from tools.eclipse_result_block_decoder import decode_result_block_from_ram_dump

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CEMU_HEADLESS_PATH = REPOSITORY_ROOT / "third_party/CEmu/tests/autotester/cemu-headless"
DEFAULT_WORK_DIRECTORY = REPOSITORY_ROOT / "build/cemu_runs"
CALCULATOR_RAM_DUMP_LENGTH_BYTES = 0x65800  # RAM 0xD00000-0xD657FF, the range dump-ram writes
EXIT_CODE_COMPLETE = 0
EXIT_CODE_FATAL_ERROR = 3
EXIT_CODE_CYCLE_BUDGET_EXCEEDED = 4


class CemuRunError(RuntimeError):
    pass


class CycleBudgetExceededError(CemuRunError):
    pass


class HeadlessCemuSession:
    """One cemu-headless process. Commands are sent one at a time; each must answer OK."""

    def __init__(self, rom_path, cemu_headless_path, stderr_log_path, state_path=None):
        if not Path(cemu_headless_path).is_file():
            raise FileNotFoundError(f"cemu-headless not found at {cemu_headless_path}; run tools/eclipse_cemu_runner/build_cemu_headless.sh")
        if not Path(rom_path).is_file():
            raise FileNotFoundError(f"ROM not found at {rom_path}")
        if state_path is None:
            boot_arguments = ["--rom", str(rom_path)]
        else:
            if not Path(state_path).is_file():
                raise FileNotFoundError(f"saved state not found at {state_path}")
            boot_arguments = ["--image", str(state_path)]
        self._stderr_log_file = open(stderr_log_path, "w", encoding="utf-8")  # noqa: SIM115 (closed in close())
        self._process = subprocess.Popen(
            [str(cemu_headless_path), *boot_arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_log_file,
            text=True,
        )
        ready_line = self._process.stdout.readline()
        if not ready_line.startswith("CEMU_HEADLESS_READY"):
            self.close()
            raise CemuRunError(f"cemu-headless did not report ready, got {ready_line!r}")

    def command(self, command_text):
        if "\n" in command_text:
            raise ValueError(f"command must be one line: {command_text!r}")
        self._process.stdin.write(command_text + "\n")
        self._process.stdin.flush()
        response_line = self._process.stdout.readline()
        if not response_line:
            raise CemuRunError(f"cemu-headless exited while running {command_text!r}")
        if not response_line.startswith("OK"):
            raise CemuRunError(f"{command_text!r} failed: {response_line.strip()}")
        return response_line.strip()

    def close(self):
        if self._process.poll() is None:
            try:
                self._process.stdin.write("quit\n")
                self._process.stdin.flush()
                self._process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self._process.kill()
                self._process.wait()
        self._stderr_log_file.close()


def compute_sha256_of_file(file_path):
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_calculator_program_in_cemu(
    rom_path,
    files_to_send,
    launch_key_sequence,
    *,
    work_directory,
    rom_label="CEmu",
    cemu_headless_path=DEFAULT_CEMU_HEADLESS_PATH,
    boot_milliseconds=3000,
    slice_milliseconds=1000,
    max_emulated_milliseconds=120_000,
    archive_files_to_send=(),
    state_path=None,
):
    """Boot the ROM (or a saved CEmu state when state_path is given), send the files to RAM, press the launch keys,
    and poll RAM until the result block finishes.

    Returns a dict with run_status, entries and (on fatal error) fatal fields, plus provenance fields.
    Raises CemuRunError when the cycle budget is exceeded; a screenshot of the LCD is saved in work_directory.
    """
    if not launch_key_sequence.strip():
        raise ValueError("launch_key_sequence is empty")
    if boot_milliseconds <= 0 or slice_milliseconds <= 0:
        raise ValueError(f"boot and slice durations must be positive, got {boot_milliseconds} and {slice_milliseconds}")
    if max_emulated_milliseconds <= boot_milliseconds:
        raise ValueError(f"max_emulated_milliseconds {max_emulated_milliseconds} must exceed boot {boot_milliseconds}")
    absolute_file_sends = []  # (location, path): archive sends go first, then RAM sends
    for location, file_paths in (("archive", archive_files_to_send), ("ram", files_to_send)):
        for file_path in file_paths:
            resolved_path = Path(file_path).resolve()
            if not resolved_path.is_file():
                raise FileNotFoundError(f"file to send not found: {resolved_path}")
            if any(character.isspace() for character in str(resolved_path)):
                raise ValueError(f"path with whitespace cannot be sent through the headless protocol: {resolved_path}")
            absolute_file_sends.append((location, resolved_path))

    work_directory = Path(work_directory)
    work_directory.mkdir(parents=True, exist_ok=True)
    ram_dump_path = work_directory / "ram_latest.bin"
    session = HeadlessCemuSession(rom_path, cemu_headless_path, work_directory / "cemu_stderr.log", state_path)
    try:
        status_line = session.command("status")
        session.command(f"run {boot_milliseconds}")
        emulated_milliseconds = boot_milliseconds
        if state_path is not None:
            # A saved state can stop inside the arTIfiCE shell, which blocks transfers ("calculator is busy").
            # MODE quits the shell and CLEAR returns to the home screen.
            session.command("keys mode,delay:500,clear,delay:500")
            session.command("run 1000")
            emulated_milliseconds += 1500
        for location, file_path in absolute_file_sends:
            session.command(f"send-file {location} {file_path}")
            session.command(f"run {slice_milliseconds}")
            emulated_milliseconds += slice_milliseconds
        session.command(f"keys {launch_key_sequence}")
        emulated_milliseconds_at_launch = emulated_milliseconds

        decoded_result_block = None
        while emulated_milliseconds < max_emulated_milliseconds:
            session.command(f"run {slice_milliseconds}")
            emulated_milliseconds += slice_milliseconds
            session.command(f"dump-ram {ram_dump_path}")
            decoded_result_block = decode_result_block_from_ram_dump(ram_dump_path.read_bytes())
            if decoded_result_block is not None and decoded_result_block["run_status"] != "RUNNING":
                break
        else:
            screenshot_path = work_directory / "timeout_screen.bmp"
            session.command(f"screenshot {screenshot_path}")
            raise CycleBudgetExceededError(
                f"program did not finish within cycle budget ({max_emulated_milliseconds} emulated ms); "
                f"screenshot at {screenshot_path}"
            )
    finally:
        session.close()

    return {
        **decoded_result_block,
        "rom_label": rom_label,
        "rom_sha256": compute_sha256_of_file(rom_path),
        "boot_source": "rom" if state_path is None else "saved_state",
        "state_sha256": None if state_path is None else compute_sha256_of_file(state_path),
        "cemu_status_line": status_line,
        "emulated_milliseconds_at_launch": emulated_milliseconds_at_launch,
        "emulated_milliseconds_at_finish": emulated_milliseconds,
        "measurement_source": rom_label,
    }


def build_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rom", required=True, type=Path)
    parser.add_argument("--state", type=Path, default=None, help="boot a saved CEmu state (.ce) instead of the ROM cold start")
    parser.add_argument("--send", action="append", default=[], type=Path, help="file to send to RAM (repeatable)")
    parser.add_argument("--send-archive", action="append", default=[], type=Path, help="AppVar to send to flash archive (repeatable)")
    parser.add_argument("--launch-keys", required=True, help="CEmu key sequence that starts the program")
    parser.add_argument("--rom-label", default="CEmu")
    parser.add_argument("--max-emulated-ms", type=int, default=120_000)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIRECTORY)
    parser.add_argument("--json-out", type=Path)
    return parser


def main(argument_list=None):
    arguments = build_argument_parser().parse_args(argument_list)
    try:
        result = run_calculator_program_in_cemu(
            arguments.rom,
            arguments.send,
            arguments.launch_keys,
            work_directory=arguments.work_dir,
            rom_label=arguments.rom_label,
            max_emulated_milliseconds=arguments.max_emulated_ms,
            archive_files_to_send=arguments.send_archive,
            state_path=arguments.state,
        )
    except CycleBudgetExceededError as error:
        print(f"[error] {error}", file=sys.stderr)
        return EXIT_CODE_CYCLE_BUDGET_EXCEEDED
    except CemuRunError as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1
    result_text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.json_out:
        arguments.json_out.write_text(result_text + "\n", encoding="utf-8")
    print(result_text)
    return EXIT_CODE_FATAL_ERROR if result["run_status"] == "FATAL_ERROR" else EXIT_CODE_COMPLETE


if __name__ == "__main__":
    sys.exit(main())
