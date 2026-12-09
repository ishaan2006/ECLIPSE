"""F51 probe split: overlap-check script and generator acceptance tests (written before the implementation).

The eval overlap script is run by the owner. It loads the eval prompts internally, compares normalized hashes, and prints
only the number of overlapping probes and their probe indices. It never prints or writes eval text and writes no files.
These tests use a fake eval file; they never touch the real 150-row eval.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tools.ffn_observatory.research.probe_split import (
    NORMALIZATION_VERSION,
    evaluator_verified_row,
    generate_probe_rows,
    normalize_prompt,
    prompt_hash,
    user_prompt_text,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EVAL_MARKER = "EVAL_SECRET_MARKER_QX9"


def _probe_row(text: str, index: int) -> dict:
    return {"style": "ste", "category": "probe", "turns": [
        {"role": "user", "text": text}, {"role": "bot", "text": "<calc>1+1</calc>2."}], "probe_index": index}


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _run_check(probes: Path, eval_path: Path) -> subprocess.CompletedProcess:
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    return subprocess.run(
        [sys.executable, "tools/probe_eval_overlap_check.py", "--probes", str(probes), "--eval-path", str(eval_path)],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )


def test_normalization_ignores_case_spacing_and_trailing_punctuation() -> None:
    assert normalize_prompt("What is 48 + 78?") == normalize_prompt("  what is   48 + 78 ")
    assert normalize_prompt("48+78") != normalize_prompt("48 + 79")
    assert NORMALIZATION_VERSION == "probe-normalize-v1"
    assert prompt_hash("What is 48 + 78?") == prompt_hash("what is 48 + 78")


def test_overlap_script_reports_only_count_and_indices_and_writes_nothing(tmp_path) -> None:
    probes = _write_jsonl(tmp_path / "probes.jsonl", [
        _probe_row("what is 12 + 7?", 0),
        _probe_row("what is 9 * 8?", 1),       # will also be in the fake eval
        _probe_row("what is 100 / 4?", 2),
        _probe_row("compute 3 - 11", 3),       # will also be in the fake eval (different case and spacing)
    ])
    eval_path = _write_jsonl(tmp_path / "fake_eval.jsonl", [
        {"style": "ste", "category": "arithmetic", "turns": [
            {"role": "user", "text": "what is 9 * 8"},
            {"role": "bot", "text": f"<calc>9*8</calc>72. {EVAL_MARKER}"}]},
        {"style": "normal", "category": "arithmetic", "turns": [
            {"role": "user", "text": "COMPUTE 3   -  11."}, {"role": "bot", "text": "<calc>3-11</calc>-8."}]},
        {"style": "ste", "category": "arithmetic", "turns": [
            {"role": "user", "text": "something unrelated"}, {"role": "bot", "text": "x"}]},
    ])
    before = sorted(p.name for p in tmp_path.iterdir())
    result = _run_check(probes, eval_path)
    after = sorted(p.name for p in tmp_path.iterdir())
    assert before == after, "the script must not write files"
    assert result.returncode == 1  # overlap found: nonzero so the owner notices
    assert "overlapping_probes=2" in result.stdout
    assert "probe_indices=1,3" in result.stdout
    combined = result.stdout + result.stderr
    assert EVAL_MARKER not in combined and "what is 9" not in combined and "COMPUTE" not in combined
    assert "unrelated" not in combined


def test_zero_overlap_exits_zero(tmp_path) -> None:
    probes = _write_jsonl(tmp_path / "probes.jsonl", [_probe_row("what is 12 + 7?", 0)])
    eval_path = _write_jsonl(tmp_path / "fake_eval.jsonl", [
        {"style": "ste", "category": "arithmetic", "turns": [{"role": "user", "text": "what is 2 * 2"},
                                                            {"role": "bot", "text": "x"}]}])
    result = _run_check(probes, eval_path)
    assert result.returncode == 0
    assert "overlapping_probes=0" in result.stdout and "probe_indices=" in result.stdout


def test_unreadable_eval_is_an_error_with_no_content_in_the_message(tmp_path) -> None:
    probes = _write_jsonl(tmp_path / "probes.jsonl", [_probe_row("what is 12 + 7?", 0)])
    broken = tmp_path / "broken.jsonl"
    broken.write_text(f'{{"turns": [{EVAL_MARKER}', encoding="utf-8")
    result = _run_check(probes, broken)
    assert result.returncode == 2
    assert EVAL_MARKER not in result.stdout + result.stderr


def test_generated_rows_are_evaluator_verified_and_cover_digit_lengths() -> None:
    rows = generate_probe_rows(count=60, seed=11, excluded_hashes=set())
    assert len(rows) == 60
    lengths = {row["probe_meta"]["digit_length"] for row in rows}
    assert lengths == {1, 2, 3, 4, 5, 6}
    for row in rows:
        assert evaluator_verified_row(row) is True
    assert len({row["probe_meta"]["normalized_hash"] for row in rows}) == 60  # no duplicates


def test_generation_is_reproducible_and_excludes_given_hashes() -> None:
    first = generate_probe_rows(count=20, seed=5, excluded_hashes=set())
    second = generate_probe_rows(count=20, seed=5, excluded_hashes=set())
    assert first == second
    excluded = {first[0]["probe_meta"]["normalized_hash"]}
    third = generate_probe_rows(count=20, seed=5, excluded_hashes=excluded)
    assert all(row["probe_meta"]["normalized_hash"] not in excluded for row in third)


def test_user_prompt_text_reads_the_first_user_turn() -> None:
    assert user_prompt_text(_probe_row("hello there", 0)) == "hello there"


def test_replacements_keep_untouched_probes_and_never_duplicate_them() -> None:
    from tools.ffn_observatory.research.probe_split import (
        generate_probe_rows,
        prompt_hash,
        replace_probes,
        user_prompt_text,
    )

    original = generate_probe_rows(count=12, seed=3, excluded_hashes=set())
    kept_before = {index: row for index, row in enumerate(original) if index not in {2, 7}}
    replaced = replace_probes(original, drop_indices={2, 7}, seed=99, excluded_hashes=set())
    assert len(replaced) == 12
    assert [row["probe_index"] for row in replaced] == list(range(12))
    for index, row in kept_before.items():
        assert replaced[index] == row  # untouched rows are byte-identical in content
    hashes = [row["probe_meta"]["normalized_hash"] for row in replaced]
    assert len(set(hashes)) == 12
    assert prompt_hash(user_prompt_text(replaced[2])) not in {prompt_hash(user_prompt_text(original[2]))}


def test_candidate_build_excludes_training_and_selection_prompts(tmp_path) -> None:
    from tools.ffn_observatory.research.probe_split import build_candidate

    training = tmp_path / "train.jsonl"
    rows = [{"style": "ste", "category": "arithmetic", "turns": [
        {"role": "user", "text": f"what is {a} + {b}"}, {"role": "bot", "text": f"<calc>{a}+{b}</calc>{a + b}."}]}
        for a in range(1, 25) for b in (2, 3)]
    training.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    manifest = build_candidate(out_directory=tmp_path / "out", seed=7, count=20,
                               training_paths=[training], selection_prompts=["what is 1 + 2"], selection_rows=1)
    assert manifest["probe_count"] == 20
    assert manifest["overlap_with_training_or_selection"] == 0
    assert manifest["frozen"] is False
    assert manifest["eval_overlap_status"] == "pending owner run of tools/probe_eval_overlap_check.py"
    written = [json.loads(line) for line in (tmp_path / "out" / "candidate_probes.jsonl").read_text().splitlines()]
    assert len(written) == 20
    training_hashes = {prompt_hash(user_prompt_text(r)) for r in rows}
    assert all(row["probe_meta"]["normalized_hash"] not in training_hashes for row in written)
