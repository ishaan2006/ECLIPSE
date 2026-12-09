"""Export each run's candidate scores, winner patch and cross-kernel checks."""
import csv
import difflib
import hashlib
import json
import os
import shutil
import subprocess

from evaluator import FILES, HERE, HOST, ROOT, RUN, SEPARATOR, SOURCE, TARGETS, measure, seed


def build_chat(sources, name):
    work = RUN / name / "full-build"
    for relative in ("calc/infer_stage3_chat", "calc/eclipse_common", "calc/numeric_services"):
        shutil.copytree(ROOT / relative, work / relative, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("bin", "bin_device", "obj*", "__pycache__"))
    chat = work / "calc/infer_stage3_chat"
    for filename, content in zip(FILES, sources):
        (chat / "src" / filename).write_text(content)
    binary = chat / "bin/ECLCHAT.8xp"
    binary.unlink(missing_ok=True)
    env = dict(os.environ, PATH=f"{HOST / 'CEdev/bin'}:{os.environ['PATH']}")
    build = subprocess.run(["make", "-C", str(chat)], env=env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False, timeout=90)
    (work / "build.log").write_text(build.stdout)
    return binary.stat().st_size if build.returncode == 0 and binary.exists() else None


def main():
    summary = {}
    with (HERE / "results.csv").open("w", newline="") as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(["target", "iteration", "source", "median_cycles", "minimum", "maximum",
                         "iqr", "mismatches", "status"])
        for name in TARGETS:
            directory = RUN / name
            report = directory / "openevolve"
            info_path = report / "best/best_program_info.json"
            if not info_path.exists():
                continue
            baseline = json.loads((directory / "baseline.json").read_text())
            info = json.loads(info_path.read_text())
            best = (report / "best/best_program.c").read_text()
            final = report / "checkpoints/checkpoint_5/programs"
            programs = {item["iteration_found"]: item for file in final.glob("*.json")
                        if (item := json.loads(file.read_text()))}
            for iteration in range(6):
                item = programs.get(iteration)
                metrics = item["metrics"] if item else {}
                timing = {}
                if "cycles" in metrics:
                    key = hashlib.sha256(item["code"].encode()).hexdigest()[:16]
                    path = directory / "candidates" / key / "measurement.json"
                    timing = json.loads(path.read_text())["entries"]
                status = "bit-exact" if timing.get("mismatches") == 0 else "rejected"
                writer.writerow([name, iteration, "CEmu-standin-rom", timing.get("median"),
                                 timing.get("minimum"), timing.get("maximum"), timing.get("iqr"),
                                 timing.get("mismatches"), status])
            summary[name] = {"seed": baseline, "winner": info["metrics"],
                             "winner_iteration": info["iteration"]}
            if info["metrics"]["combined_score"] <= 1:
                continue
            sources = best.split(SEPARATOR)
            patch = []
            for filename, baseline_source, content in zip(FILES, seed().split(SEPARATOR), sources):
                relative = (SOURCE / filename).relative_to(ROOT)
                patch.extend(difflib.unified_diff(
                    baseline_source.splitlines(keepends=True),
                    content.splitlines(keepends=True), fromfile=f"a/{relative}", tofile=f"b/{relative}"))
            (HERE / f"{name}.patch").write_text("".join(patch))
            summary[name]["cross_kernel"] = {test: measure(best, index) for index, test in enumerate(TARGETS)}
            summary[name]["full_build_bytes"] = build_chat(sources, name)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
