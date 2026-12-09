"""The ECLCHAT mini snprintf must match the host libc for every format shape the program uses."""
import subprocess
from pathlib import Path

import pytest

TEST_DIR = Path(__file__).resolve().parent


def test_mini_snprintf_matches_libc_including_truncation(tmp_path: Path) -> None:
    executable = tmp_path / "mini_printf_fuzz"
    compile_result = subprocess.run(
        ["cc", "-O1", "-U_FORTIFY_SOURCE", "-D_FORTIFY_SOURCE=0", "-o", str(executable),
         str(TEST_DIR / "stage3_mini_printf_fuzz_host.c")],
        check=False, capture_output=True,
    )
    if compile_result.returncode != 0:
        pytest.fail(compile_result.stderr.decode())
    run_result = subprocess.run([str(executable)], check=False, capture_output=True)
    assert run_result.returncode == 0, run_result.stdout.decode()
    assert run_result.stdout.decode().strip().endswith("mismatches=0")
