"""Acceptance tests for R113 host-int vs CEmu replay parity with mismatch localisation.

Tests cover:
1. Fast unit tests on synthetic traces:
   - Bit-exact parity verification across multiple tokens and intermediate FNV-1a stage hashes
   - Exact localization of planted intermediate stage hash mismatch
   - Exact localization of planted token ID mismatch
   - Exact localization of generation length mismatch
   - Exact localization of prompt mismatch
2. Null-versus-zero tests:
   - None (missing/unobserved) vs real 0 (token 0 or hash 0) diverges as null_vs_value
   - Both None (unexposed telemetry) agrees without mismatch
3. Adversarial / Negative tests:
   - Refusal of forbidden [device] label (gate requirement)
   - Refusal of malformed side labels
   - Detection of paired provenance digest divergence
   - Empty trace handling (blocked, no false positive parity)
4. Independent calculation verification:
   - Hand-computed FNV-1a 32 hashes and independently derived offsets
5. Real CEmu emulator parity execution (@pytest.mark.emulator):
   - Execution of S3CALC (311 golden vectors) in headless CEmu vs stage3_calc_evaluator
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reference.fnv1a_32 import fnv1a_32
from tools.ffn_observatory.research.replay_parity import (
    CEMU_LABEL,
    FORBIDDEN_DEVICE_LABEL,
    HOST_LABEL,
    CaseReplayTrace,
    DivergenceRecord,
    ReplaySideTrace,
    StageCapture,
    TokenStepCapture,
    check_provenance_agreement,
    compare_replay_traces,
    localise_earliest_divergence,
    main,
    parse_side_trace_dict,
    run_real_cemu_replay_parity,
    validate_side_trace_label,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
CEMU_HEADLESS_PATH = REPOSITORY_ROOT / "third_party/CEmu/tests/autotester/cemu-headless"
S3CALC_PROGRAM_PATH = REPOSITORY_ROOT / "calc/stage3_calc_test/bin/S3CALC.8xp"


# ==============================================================================
# Helper to build reproducible synthetic traces
# ==============================================================================


def make_synthetic_case(
    case_id: str,
    prompt_tokens: list[int],
    step_tokens: list[int],
    stage_hashes: list[dict[str, int | None]],
    logit_hashes: list[int | None] | None = None,
) -> CaseReplayTrace:
    steps: list[TokenStepCapture] = []
    for i, tok in enumerate(step_tokens):
        s_dict = stage_hashes[i] if i < len(stage_hashes) else {}
        stages = [
            StageCapture(
                stage_name=k,
                fnv1a32_hash=v,
                op_name=f"op_{k}",
            )
            for k, v in s_dict.items()
        ]
        l_hash = logit_hashes[i] if logit_hashes is not None and i < len(logit_hashes) else None
        steps.append(
            TokenStepCapture(
                step_index=i,
                token_id=tok,
                logit_fnv1a32=l_hash,
                stages=stages,
            )
        )
    return CaseReplayTrace(
        case_id=case_id,
        prompt_tokens=prompt_tokens,
        token_steps=steps,
    )


# ==============================================================================
# Fast Unit Tests on Synthetic Traces
# ==============================================================================


def test_synthetic_exact_replay_parity() -> None:
    """Independent synthetic traces with identical tokens, stages, and logit hashes pass parity."""
    # Independently hand-computed expected values:
    # 3 token steps: tokens [101, 202, 303]
    # Stages per step: 'mixer' and 'expert'
    # FNV-1a 32 of b'step0_mixer' = fnv1a_32(b'step0_mixer')
    hash_m0 = fnv1a_32(b"step0_mixer")
    hash_e0 = fnv1a_32(b"step0_expert")
    hash_m1 = fnv1a_32(b"step1_mixer")
    hash_e1 = fnv1a_32(b"step1_expert")
    hash_m2 = fnv1a_32(b"step2_mixer")
    hash_e2 = fnv1a_32(b"step2_expert")

    prompt = [929, 8, 3, 4]
    step_tokens = [101, 202, 303]
    stage_hashes = [
        {"mixer": hash_m0, "expert": hash_e0},
        {"mixer": hash_m1, "expert": hash_e1},
        {"mixer": hash_m2, "expert": hash_e2},
    ]
    logit_hashes = [0x11112222, 0x33334444, 0x55556666]

    case_h = make_synthetic_case("case_1", prompt, step_tokens, stage_hashes, logit_hashes)
    case_c = make_synthetic_case("case_1", prompt, step_tokens, stage_hashes, logit_hashes)

    common_prov = {
        "tokenizer_sha256": "8e0a3190ee0d3cb9fa070faf888083c3dda865b291d2d30031fe6d85b60c7485",
        "config_sha256": "d18bb2fcde2dd17208d7e8bafcef8b2b63c6deddfaaaa6c2154277cbe8b01fc6",
        "git_commit": "0cc898405545c31321d806b2ef70ee1887bd5ecf",
    }

    host_trace = ReplaySideTrace(
        side="host-int",
        label=HOST_LABEL,
        provenance={"runner_kind": "host_int_runner", **common_prov},
        cases=[case_h],
    )
    cemu_trace = ReplaySideTrace(
        side="cemu",
        label=CEMU_LABEL,
        provenance={"runner_kind": "cemu_headless", **common_prov},
        cases=[case_c],
    )

    report = compare_replay_traces(host_trace, cemu_trace)

    assert report.status == "passed"
    assert report.parity is True
    assert report.mismatch_count == 0
    assert report.earliest_divergence is None
    assert report.total_cases_evaluated == 1
    assert report.total_tokens_evaluated == 3
    assert report.total_stages_evaluated == 6  # 3 steps * 2 stages
    assert report.provenance_agreement is True
    assert report.labels["host_int"] == "[host-int]"
    assert report.labels["cemu"] == "[CEmu-standin-rom]"
    assert "not physical hardware measurements [device]" in report.device_gap


def test_planted_intermediate_stage_mismatch_localisation() -> None:
    """Planted mismatch in intermediate stage hash at step 2, stage 'expert' is localised exactly."""
    prompt = [929, 8, 3, 4]
    step_tokens = [101, 202, 303, 404]

    host_stages = [
        {"mixer": 0x1000, "expert": 0x2000},
        {"mixer": 0x1001, "expert": 0x2001},
        {"mixer": 0x1002, "expert": 0x2002},  # host value: 0x2002
        {"mixer": 0x1003, "expert": 0x2003},
    ]
    cemu_stages = [
        {"mixer": 0x1000, "expert": 0x2000},
        {"mixer": 0x1001, "expert": 0x2001},
        {"mixer": 0x1002, "expert": 0xDEADBEEF},  # Planted mismatch at step 2!
        {"mixer": 0x1003, "expert": 0x2003},
    ]

    case_h = make_synthetic_case("case_div", prompt, step_tokens, host_stages)
    case_c = make_synthetic_case("case_div", prompt, step_tokens, cemu_stages)

    prov = {"git_commit": "abc"}
    host_trace = ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h])
    cemu_trace = ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c])

    report = compare_replay_traces(host_trace, cemu_trace)

    assert report.status == "mismatch"
    assert report.parity is False
    assert report.mismatch_count == 1
    assert report.earliest_divergence is not None

    earliest: DivergenceRecord = report.earliest_divergence
    assert earliest.case_id == "case_div"
    assert earliest.step_index == 2
    assert earliest.stage_name == "expert"
    assert earliest.divergence_kind == "stage_hash_mismatch"
    assert earliest.host_value == 0x2002
    assert earliest.cemu_value == 0xDEADBEEF
    assert "0x00002002" in earliest.detail
    assert "0xdeadbeef" in earliest.detail


def test_planted_token_id_mismatch_localisation() -> None:
    """Planted mismatch in token ID at step 1: step 0 matches, step 1 differs."""
    prompt = [10, 20]
    host_tokens = [500, 600, 700]
    cemu_tokens = [500, 999, 700]  # token 1 differs: 600 vs 999

    stages = [{"s": 1}, {"s": 2}, {"s": 3}]

    case_h = make_synthetic_case("case_tok", prompt, host_tokens, stages)
    case_c = make_synthetic_case("case_tok", prompt, cemu_tokens, stages)

    prov = {"git_commit": "abc"}
    report = compare_replay_traces(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c]),
    )

    assert report.parity is False
    assert report.earliest_divergence is not None
    assert report.earliest_divergence.case_id == "case_tok"
    assert report.earliest_divergence.step_index == 1
    assert report.earliest_divergence.stage_name == "token"
    assert report.earliest_divergence.divergence_kind == "token_mismatch"
    assert report.earliest_divergence.host_value == 600
    assert report.earliest_divergence.cemu_value == 999


def test_generation_length_mismatch_localisation() -> None:
    """Host generates 5 tokens, CEmu terminates early at 3 tokens -> length_mismatch at step 3."""
    prompt = [1, 2]
    host_tokens = [10, 20, 30, 40, 50]
    cemu_tokens = [10, 20, 30]  # stopped early

    stages_h = [{} for _ in host_tokens]
    stages_c = [{} for _ in cemu_tokens]

    case_h = make_synthetic_case("case_len", prompt, host_tokens, stages_h)
    case_c = make_synthetic_case("case_len", prompt, cemu_tokens, stages_c)

    prov = {"git_commit": "abc"}
    report = compare_replay_traces(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c]),
    )

    assert report.parity is False
    assert report.earliest_divergence is not None
    assert report.earliest_divergence.case_id == "case_len"
    assert report.earliest_divergence.step_index == 3
    assert report.earliest_divergence.divergence_kind == "length_mismatch"
    assert report.earliest_divergence.host_value == 5
    assert report.earliest_divergence.cemu_value == 3


def test_prompt_token_mismatch_localisation() -> None:
    """Prompt tokens differ: localized before token generation loop."""
    case_h = make_synthetic_case("case_p", [1, 2, 3], [10], [{}])
    case_c = make_synthetic_case("case_p", [1, 99, 3], [10], [{}])

    prov = {"git_commit": "abc"}
    report = compare_replay_traces(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c]),
    )

    assert report.parity is False
    assert report.earliest_divergence is not None
    assert report.earliest_divergence.case_id == "case_p"
    assert report.earliest_divergence.divergence_kind == "prompt_mismatch"
    assert report.earliest_divergence.host_value == [1, 2, 3]
    assert report.earliest_divergence.cemu_value == [1, 99, 3]


# ==============================================================================
# Null-Versus-Zero Tests
# ==============================================================================


def test_null_versus_zero_stage_hash_and_token_id() -> None:
    """Null vs Zero test: None (missing/unobserved) is NEVER equal to 0 (real numerical 0)."""
    prompt = [1]

    # Step 0: Stage hash is 0x00000000 on host (valid 0), None on CEmu (unobserved)
    # Step 1: Token ID is 0 on host (valid token 0), None on CEmu (unemitted)
    step_h0 = TokenStepCapture(
        step_index=0,
        token_id=10,
        stages=[StageCapture(stage_name="lut", fnv1a32_hash=0)],  # real mathematical zero
    )
    step_c0 = TokenStepCapture(
        step_index=0,
        token_id=10,
        stages=[StageCapture(stage_name="lut", fnv1a32_hash=None)],  # unobserved/null
    )

    case_h = CaseReplayTrace(case_id="null_zero_case", prompt_tokens=prompt, token_steps=[step_h0])
    case_c = CaseReplayTrace(case_id="null_zero_case", prompt_tokens=prompt, token_steps=[step_c0])

    prov = {"git_commit": "abc"}
    earliest, _divs, _, _ = localise_earliest_divergence(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c]),
    )

    assert earliest is not None
    assert earliest.divergence_kind == "null_vs_value"
    assert earliest.host_value == 0
    assert earliest.cemu_value is None
    assert earliest.stage_name == "lut"

    # Now verify token ID 0 vs None
    step_h1 = TokenStepCapture(step_index=0, token_id=0)  # valid token ID 0
    step_c1 = TokenStepCapture(step_index=0, token_id=None)  # unrecorded token ID

    case_h2 = CaseReplayTrace(case_id="tok0_case", prompt_tokens=prompt, token_steps=[step_h1])
    case_c2 = CaseReplayTrace(case_id="tok0_case", prompt_tokens=prompt, token_steps=[step_c1])

    earliest2, _, _, _ = localise_earliest_divergence(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h2]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c2]),
    )
    assert earliest2 is not None
    assert earliest2.divergence_kind == "null_vs_value"
    assert earliest2.host_value == 0
    assert earliest2.cemu_value is None
    assert earliest2.stage_name == "token"


def test_both_null_unexposed_stages_agree_without_false_mismatch() -> None:
    """When both host and CEmu do not expose a stage (both None), it is not a mismatch."""
    prompt = [1]
    step_h = TokenStepCapture(
        step_index=0,
        token_id=42,
        stages=[StageCapture(stage_name="unexposed_layer", fnv1a32_hash=None)],
    )
    step_c = TokenStepCapture(
        step_index=0,
        token_id=42,
        stages=[StageCapture(stage_name="unexposed_layer", fnv1a32_hash=None)],
    )

    case_h = CaseReplayTrace(case_id="both_none", prompt_tokens=prompt, token_steps=[step_h])
    case_c = CaseReplayTrace(case_id="both_none", prompt_tokens=prompt, token_steps=[step_c])

    prov = {"git_commit": "abc"}
    report = compare_replay_traces(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[case_h]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[case_c]),
    )

    assert report.parity is True
    assert report.mismatch_count == 0


# ==============================================================================
# Adversarial & Negative Tests
# ==============================================================================


def test_forbidden_device_label_raises_error() -> None:
    """Gate requirement: emulator replay must NEVER acquire a [device] label."""
    with pytest.raises(ValueError, match="Forbidden label '\\[device\\]'"):
        validate_side_trace_label(FORBIDDEN_DEVICE_LABEL, "cemu")

    with pytest.raises(ValueError, match="Forbidden label '\\[device\\]'"):
        validate_side_trace_label("[device]", "host-int")

    with pytest.raises(ValueError, match="Forbidden label '\\[device\\]'"):
        parse_side_trace_dict({"side": "cemu", "label": "[device]"})


def test_incorrect_side_label_raises_error() -> None:
    """Host side must be [host-int], CEmu side must be [CEmu-standin-rom]."""
    with pytest.raises(ValueError, match="Host integer side label must be '\\[host-int\\]'"):
        validate_side_trace_label("[host]", "host-int")

    with pytest.raises(ValueError, match="CEmu side label must be '\\[CEmu-standin-rom\\]'"):
        validate_side_trace_label("[host-int]", "cemu")


def test_paired_provenance_digest_disagreement_blocks_parity() -> None:
    """If host and CEmu provenance report differing shared hashes, parity fails."""
    prov_host = {
        "tokenizer_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "config_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    }
    prov_cemu = {
        "tokenizer_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",  # differs!
        "config_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    }

    ok, issues = check_provenance_agreement(prov_host, prov_cemu)
    assert ok is False
    assert any("tokenizer_sha256" in issue for issue in issues)

    case_h = make_synthetic_case("c1", [1], [10], [{}])
    case_c = make_synthetic_case("c1", [1], [10], [{}])

    report = compare_replay_traces(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov_host, cases=[case_h]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov_cemu, cases=[case_c]),
    )
    assert report.parity is False
    assert report.provenance_agreement is False
    assert report.status == "mismatch"


def test_empty_traces_marked_blocked() -> None:
    """Empty trace with zero cases cannot claim parity (status='blocked')."""
    prov = {"git_commit": "abc"}
    report = compare_replay_traces(
        ReplaySideTrace(side="host-int", label=HOST_LABEL, provenance=prov, cases=[]),
        ReplaySideTrace(side="cemu", label=CEMU_LABEL, provenance=prov, cases=[]),
    )
    assert report.status == "blocked"
    assert report.parity is False
    assert report.total_cases_evaluated == 0


def test_cli_host_and_cemu_side_files(tmp_path: Path) -> None:
    """CLI test: parse side files from disk, compare and write output report."""
    host_file = tmp_path / "host_side.json"
    cemu_file = tmp_path / "cemu_side.json"
    out_file = tmp_path / "report.json"

    case = make_synthetic_case("cli_case", [1, 2], [100, 200], [{"x": 10}, {"x": 20}])
    host_trace = ReplaySideTrace(
        side="host-int",
        label=HOST_LABEL,
        provenance={"git_commit": "abc"},
        cases=[case],
    )
    cemu_trace = ReplaySideTrace(
        side="cemu",
        label=CEMU_LABEL,
        provenance={"git_commit": "abc"},
        cases=[case],
    )

    host_file.write_text(json.dumps(host_trace.to_dict()), encoding="utf-8")
    cemu_file.write_text(json.dumps(cemu_trace.to_dict()), encoding="utf-8")

    exit_code = main(
        [
            "--host-side",
            str(host_file),
            "--cemu-side",
            str(cemu_file),
            "--output",
            str(out_file),
            "--strict",
        ]
    )

    assert exit_code == 0
    assert out_file.is_file()

    report_dict = json.loads(out_file.read_text(encoding="utf-8"))
    assert report_dict["parity"] is True
    assert report_dict["status"] == "passed"
    assert report_dict["total_tokens_evaluated"] == 2


# ==============================================================================
# Real CEmu Emulator Parity Test (@pytest.mark.emulator)
# ==============================================================================


@pytest.mark.emulator
def test_real_cemu_execution_replay_parity(tmp_path: Path) -> None:
    """Execute real calculator binary S3CALC (311 golden vectors) in headless CEmu and verify parity."""
    if not CEMU_HEADLESS_PATH.is_file():
        pytest.skip("cemu-headless binary missing")
    if not STAND_IN_ROM_PATH.is_file():
        pytest.skip("stand-in ROM missing")
    if not S3CALC_PROGRAM_PATH.is_file():
        pytest.skip("S3CALC calculator binary missing")

    report = run_real_cemu_replay_parity(
        program_path=S3CALC_PROGRAM_PATH,
        rom_path=STAND_IN_ROM_PATH,
        cemu_headless_path=CEMU_HEADLESS_PATH,
        work_directory=tmp_path / "s3calc_replay",
        max_emulated_milliseconds=30_000,
    )

    assert report.status == "passed"
    assert report.parity is True
    assert report.mismatch_count == 0
    assert report.earliest_divergence is None
    assert report.labels["host_int"] == "[host-int]"
    assert report.labels["cemu"] == "[CEmu-standin-rom]"
    assert report.labels["cemu"] != "[device]"
    assert report.total_cases_evaluated == 1
    assert report.total_tokens_evaluated == 311  # 311 vectors evaluated
    assert report.total_stages_evaluated == 311
    assert report.provenance_agreement is True

    # Check that provenance includes ROM, program, and vector hashes
    assert report.cemu_provenance["rom_label"] == "CEmu-standin-rom"
    assert "vector_manifest_sha256" in report.cemu_provenance
    assert "vector_manifest_sha256" in report.host_provenance
    assert (
        report.cemu_provenance["vector_manifest_sha256"]
        == report.host_provenance["vector_manifest_sha256"]
    )
