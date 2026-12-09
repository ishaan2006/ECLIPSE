"""Build isolated candidate source bundles and score them in CEmu."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from openevolve.evaluation_result import EvaluationResult

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = ROOT if (ROOT / "CEdev/bin").is_dir() else ROOT.parent
RUN = ROOT / "build/S3_kernel_oe"
SOURCE = ROOT / "calc/infer_stage3_chat/src"
FILES = ("stage3_kernels.c", "stage3_archive_loader.c")
TARGETS = ("_s3_dot_u8u8", "_s3_decode_group", "_stage3_dot_row_impl")
SEPARATOR = "\n/* ===== stage3_archive_loader.c ===== */\n"
sys.path[:0] = [str(ROOT), str(HERE)]

from fixtures import make_fixtures

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu


def seed():
    revision = json.loads((HERE / "configuration.json").read_text())["seed_commit"]
    return SEPARATOR.join(subprocess.check_output(
        ["git", "show", f"{revision}:{(SOURCE / name).relative_to(ROOT)}"],
        cwd=ROOT, text=True,
    ) for name in FILES)


def measure(source, target, fixture_bundle=None):
    key = hashlib.sha256(source.encode()).hexdigest()[:16]
    work = RUN / TARGETS[target] / "candidates" / key
    work.mkdir(parents=True, exist_ok=True)
    bundle = fixture_bundle or HOST / "build/stage3_device_bundle"
    common = work / "calc/eclipse_common"
    shutil.copytree(ROOT / "calc/eclipse_common", common, dirs_exist_ok=True)
    program = work / "calc/kbench"
    src = program / "src"
    src.mkdir(parents=True, exist_ok=True)
    for header in SOURCE.glob("*.h"):
        shutil.copyfile(header, src / header.name)
    candidate_sources = source.split(SEPARATOR)
    if len(candidate_sources) != len(FILES):
        raise ValueError("Preserve the separator between the two source files")
    for name, content in zip(FILES, candidate_sources):
        (src / name).write_text(content)
    # The harness includes the loader to access its normal archive pointer table.
    (src / "stage3_archive_loader.c").rename(src / "stage3_archive_loader.inc")
    (src / "main.c").write_text((HERE / "bench.c").read_text().replace(
        '"stage3_archive_loader.c"', '"stage3_archive_loader.inc"'))
    (src / "fixtures.h").write_text(make_fixtures(bundle, (src / "stage3_weight_layout.h").read_text()))
    (program / "Makefile").write_text(f"""NAME = S3OEB
DESCRIPTION = "Stage 3 kernel microbenchmark"
COMPRESSED = NO
ARCHIVED = NO
EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c
CFLAGS = -Oz -DTARGET={target}
include ../eclipse_common/eclipse_build_variant.mk
include $(shell cedev-config --makefile)
""")
    env = dict(os.environ, PATH=f"{HOST / 'CEdev/bin'}:{os.environ['PATH']}")
    binary = program / "bin/S3OEB.8xp"
    binary.unlink(missing_ok=True)
    build = subprocess.run(["make", "-C", str(program)], env=env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90, check=False)
    (work / "build.log").write_text(build.stdout)
    if build.returncode:
        raise RuntimeError(build.stdout[-3500:])
    result = run_calculator_program_in_cemu(
        HOST / "eclipse_private/old_roms/standin_os53_NOT_IN_USE.rom", [binary],
        "prgm,delay:300,down,delay:300,enter,delay:300,enter",
        work_directory=work / "cemu",
        rom_label="CEmu-standin-rom",
        cemu_headless_path=HOST / "third_party/CEmu/tests/autotester/cemu-headless",
        archive_files_to_send=[bundle / f"S3W{i:02}.8xv" for i in range(2)] if target == 2 else [],
        max_emulated_milliseconds=20000,
    )
    (work / "measurement.json").write_text(json.dumps(result, indent=2))
    if result["run_status"] != "COMPLETE":
        raise RuntimeError(f"CEmu benchmark failed: {result}")
    return result["entries"]


def evaluate(program_path):
    target = int(os.environ["S3_OE_TARGET"])
    try:
        result = measure(Path(program_path).read_text(), target)
        baseline = json.loads((RUN / TARGETS[target] / "baseline.json").read_text())
        exact = result["mismatches"] == 0 and result["median"] > 0
        return EvaluationResult(metrics={
            "combined_score": baseline["median"] / result["median"] if exact else 0,
            "cycles": result["median"], "mismatches": result["mismatches"],
        }, artifacts={"measurement": json.dumps(result)})
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return EvaluationResult(metrics={"combined_score": 0}, artifacts={"error": str(error)[-3500:]})
