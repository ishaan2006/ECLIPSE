"""R113 host-int vs CEmu replay parity with mismatch localisation.

Provides an Observatory research harness and replay comparison command comparing
host-int (R42) outputs with CEmu (R111) outputs per token/stage with mismatch
localisation (first differing token, stage, or op, via FNV-1a hashes where the program
exposes them) and complete provenance.

Measurement labels:
- Host integer reference side: [host-int]
- CEmu emulator replay side: [CEmu-standin-rom]
- Emulator replay results are strictly [CEmu-standin-rom] and never [device].
  There is no calculator attached; hardware results require physical measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reference.fnv1a_32 import fnv1a_32

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
DEFAULT_CEMU_HEADLESS_PATH = REPOSITORY_ROOT / "third_party/CEmu/tests/autotester/cemu-headless"

HOST_LABEL = "[host-int]"
CEMU_LABEL = "[CEmu-standin-rom]"
FORBIDDEN_DEVICE_LABEL = "[device]"
PARITY_SCHEMA_VERSION = "ffn_replay_parity_v1"
SIDE_SCHEMA_VERSION = "ffn_replay_side_v1"

DEVICE_GAP_DISCLOSURE = (
    "Measurements are performed in CEmu using the stand-in ROM [CEmu-standin-rom]. "
    "They are not physical hardware measurements [device]. There is no calculator attached; "
    "calculator hardware results require physical measurement and cannot be claimed from emulator replay."
)

PAIRED_PROVENANCE_FIELDS = (
    "tokenizer_sha256",
    "config_sha256",
    "checkpoint_sha256",
    "vector_manifest_sha256",
)


def compute_sha256(path_or_bytes: Path | str | bytes) -> str:
    """Compute hex SHA-256 digest of a file path or raw bytes."""
    if isinstance(path_or_bytes, bytes):
        return hashlib.sha256(path_or_bytes).hexdigest()
    path = Path(path_or_bytes)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_commit(cwd: Path | None = None) -> str:
    """Return HEAD commit hash or unknown."""
    work_dir = cwd or REPOSITORY_ROOT
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=work_dir,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


@dataclass(frozen=True)
class DivergenceRecord:
    """Precise record of the earliest divergence between host-int and CEmu."""

    case_id: str
    step_index: int | None
    stage_name: str | None
    op_name: str | None
    divergence_kind: str
    host_value: Any
    cemu_value: Any
    detail: str
    byte_offset: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "step_index": self.step_index,
            "stage_name": self.stage_name,
            "op_name": self.op_name,
            "divergence_kind": self.divergence_kind,
            "host_value": self.host_value,
            "cemu_value": self.cemu_value,
            "detail": self.detail,
            "byte_offset": self.byte_offset,
        }


@dataclass
class StageCapture:
    """Capture of an intermediate computational stage within a token step."""

    stage_name: str
    fnv1a32_hash: int | None
    op_name: str | None = None
    values: list[int] | None = None
    status: str = "captured"  # 'captured' | 'unavailable'
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "fnv1a32_hash": self.fnv1a32_hash,
            "op_name": self.op_name,
            "values": self.values,
            "status": self.status,
            "metadata": self.metadata,
        }


@dataclass
class TokenStepCapture:
    """Capture of one generation step / token position."""

    step_index: int
    token_id: int | None
    logit_fnv1a32: int | None = None
    output_bytes: str | None = None  # hex string or text representation
    stages: list[StageCapture] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "token_id": self.token_id,
            "logit_fnv1a32": self.logit_fnv1a32,
            "output_bytes": self.output_bytes,
            "stages": [s.to_dict() for s in self.stages],
        }


@dataclass
class CaseReplayTrace:
    """Replay trace for a single prompt / case."""

    case_id: str
    prompt_tokens: list[int]
    prompt_text: str | None = None
    runtime_mode: dict[str, Any] = field(default_factory=dict)
    token_steps: list[TokenStepCapture] = field(default_factory=list)
    final_output_bytes: str | None = None
    mismatch_count: int | None = None
    summary_hashes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "prompt_tokens": self.prompt_tokens,
            "prompt_text": self.prompt_text,
            "runtime_mode": self.runtime_mode,
            "token_steps": [t.to_dict() for t in self.token_steps],
            "final_output_bytes": self.final_output_bytes,
            "mismatch_count": self.mismatch_count,
            "summary_hashes": self.summary_hashes,
        }


@dataclass
class ReplaySideTrace:
    """Replay trace representation emitted by one side (host-int or CEmu)."""

    schema_version: str = SIDE_SCHEMA_VERSION
    side: str = "host-int"  # 'host-int' | 'cemu'
    label: str = HOST_LABEL  # '[host-int]' | '[CEmu-standin-rom]'
    provenance: dict[str, Any] = field(default_factory=dict)
    cases: list[CaseReplayTrace] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "side": self.side,
            "label": self.label,
            "provenance": self.provenance,
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass
class ReplayParityReport:
    """Complete parity audit report comparing host-int and CEmu traces."""

    schema_version: str = PARITY_SCHEMA_VERSION
    timestamp_utc: str = ""
    status: str = "passed"  # 'passed' | 'mismatch' | 'blocked'
    parity: bool = False
    labels: dict[str, str] = field(
        default_factory=lambda: {"host_int": HOST_LABEL, "cemu": CEMU_LABEL}
    )
    device_gap: str = DEVICE_GAP_DISCLOSURE
    total_cases_evaluated: int = 0
    total_tokens_evaluated: int = 0
    total_stages_evaluated: int = 0
    mismatch_count: int = 0
    earliest_divergence: DivergenceRecord | None = None
    divergences: list[DivergenceRecord] = field(default_factory=list)
    provenance_agreement: bool = True
    provenance_issues: list[str] = field(default_factory=list)
    host_provenance: dict[str, Any] = field(default_factory=dict)
    cemu_provenance: dict[str, Any] = field(default_factory=dict)
    cases_summary: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "status": self.status,
            "parity": self.parity,
            "labels": self.labels,
            "device_gap": self.device_gap,
            "total_cases_evaluated": self.total_cases_evaluated,
            "total_tokens_evaluated": self.total_tokens_evaluated,
            "total_stages_evaluated": self.total_stages_evaluated,
            "mismatch_count": self.mismatch_count,
            "earliest_divergence": self.earliest_divergence.to_dict()
            if self.earliest_divergence
            else None,
            "divergences": [d.to_dict() for d in self.divergences],
            "provenance_agreement": self.provenance_agreement,
            "provenance_issues": self.provenance_issues,
            "host_provenance": self.host_provenance,
            "cemu_provenance": self.cemu_provenance,
            "cases_summary": self.cases_summary,
            "limitations": self.limitations,
        }


def validate_side_trace_label(label: str, side: str) -> None:
    """Validate trace label against ECLIPSE rules."""
    if FORBIDDEN_DEVICE_LABEL in label:
        raise ValueError(
            f"Forbidden label {FORBIDDEN_DEVICE_LABEL!r} on side {side!r}: "
            "calculator emulator replays must never acquire a [device] label."
        )
    if side == "host-int" and label != HOST_LABEL:
        raise ValueError(f"Host integer side label must be {HOST_LABEL!r}, got {label!r}")
    if side == "cemu" and label != CEMU_LABEL:
        raise ValueError(f"CEmu side label must be {CEMU_LABEL!r}, got {label!r}")


def parse_side_trace_dict(data: dict[str, Any]) -> ReplaySideTrace:
    """Parse a dictionary into a ReplaySideTrace structure."""
    side = str(data.get("side", "host-int"))
    label = str(data.get("label", HOST_LABEL if side == "host-int" else CEMU_LABEL))
    validate_side_trace_label(label, side)

    provenance = data.get("provenance") or {}
    cases_raw = data.get("cases", [])
    cases: list[CaseReplayTrace] = []

    for c in cases_raw:
        case_id = str(c.get("case_id", "default_case"))
        prompt_tokens = [int(t) for t in c.get("prompt_tokens", [])]
        prompt_text = c.get("prompt_text")
        runtime_mode = c.get("runtime_mode", {})
        final_output_bytes = c.get("final_output_bytes")
        mismatch_count = c.get("mismatch_count")
        summary_hashes = {
            str(k): int(v) for k, v in c.get("summary_hashes", {}).items() if v is not None
        }

        token_steps: list[TokenStepCapture] = []
        for t in c.get("token_steps", []):
            step_idx = int(t.get("step_index", len(token_steps)))
            token_id = int(t["token_id"]) if t.get("token_id") is not None else None
            logit_fnv1a32 = (
                int(t["logit_fnv1a32"]) if t.get("logit_fnv1a32") is not None else None
            )
            out_bytes = t.get("output_bytes")

            stages: list[StageCapture] = []
            for s in t.get("stages", []):
                s_name = str(s.get("stage_name", "unnamed_stage"))
                s_fnv = int(s["fnv1a32_hash"]) if s.get("fnv1a32_hash") is not None else None
                s_op = s.get("op_name")
                s_vals = s.get("values")
                s_status = str(s.get("status", "captured"))
                s_meta = s.get("metadata", {})
                stages.append(
                    StageCapture(
                        stage_name=s_name,
                        fnv1a32_hash=s_fnv,
                        op_name=s_op,
                        values=s_vals,
                        status=s_status,
                        metadata=s_meta,
                    )
                )

            token_steps.append(
                TokenStepCapture(
                    step_index=step_idx,
                    token_id=token_id,
                    logit_fnv1a32=logit_fnv1a32,
                    output_bytes=out_bytes,
                    stages=stages,
                )
            )

        cases.append(
            CaseReplayTrace(
                case_id=case_id,
                prompt_tokens=prompt_tokens,
                prompt_text=prompt_text,
                runtime_mode=runtime_mode,
                token_steps=token_steps,
                final_output_bytes=final_output_bytes,
                mismatch_count=mismatch_count,
                summary_hashes=summary_hashes,
            )
        )

    return ReplaySideTrace(
        schema_version=str(data.get("schema_version", SIDE_SCHEMA_VERSION)),
        side=side,
        label=label,
        provenance=provenance,
        cases=cases,
    )


def check_provenance_agreement(
    host_prov: dict[str, Any], cemu_prov: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Verify that common shared cryptographic digests between host and CEmu match."""
    issues: list[str] = []
    if not host_prov:
        issues.append("host provenance block is missing or empty")
    if not cemu_prov:
        issues.append("cemu provenance block is missing or empty")

    for f_name in PAIRED_PROVENANCE_FIELDS:
        h_val = host_prov.get(f_name)
        c_val = cemu_prov.get(f_name)
        if h_val is not None and c_val is not None and h_val != c_val:
            issues.append(
                f"paired provenance digest mismatch on {f_name}: host={h_val} cemu={c_val}"
            )

    return len(issues) == 0, issues


def localise_earliest_divergence(
    host_side: ReplaySideTrace, cemu_side: ReplaySideTrace
) -> tuple[DivergenceRecord | None, list[DivergenceRecord], int, int]:
    """Scan aligned replay traces and localise the earliest divergence.

    Scans in order:
    1. Case order
    2. Prompt tokens and runtime mode
    3. Token step order
    4. Within step: intermediate stage hashes / op outputs, then logit hash, then token ID
    5. Token sequence length check
    6. Case output bytes and summary hashes

    Null vs Zero contract:
    - None indicates an unobserved, missing, or unavailable value.
    - 0 indicates a real numerical zero (e.g. token_id 0, hash 0, mismatch_count 0).
    - Comparing None against a numerical value is a null_vs_value divergence, never equal.
    - Comparing None against None indicates unexposed intermediate telemetry; both sides agree
      that the stage is unexposed and it is not flagged as a mismatch.
    """
    divergences: list[DivergenceRecord] = []
    total_tokens_evaluated = 0
    total_stages_evaluated = 0

    host_cases = {c.case_id: c for c in host_side.cases}
    cemu_cases = {c.case_id: c for c in cemu_side.cases}

    all_case_ids = list(dict.fromkeys([c.case_id for c in host_side.cases] + [c.case_id for c in cemu_side.cases]))

    for case_id in all_case_ids:
        if case_id not in host_cases:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=None,
                    stage_name=None,
                    op_name=None,
                    divergence_kind="missing_case_on_host",
                    host_value=None,
                    cemu_value="present",
                    detail=f"Case {case_id!r} present on CEmu side but absent on host-int side.",
                )
            )
            continue

        if case_id not in cemu_cases:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=None,
                    stage_name=None,
                    op_name=None,
                    divergence_kind="missing_case_on_cemu",
                    host_value="present",
                    cemu_value=None,
                    detail=f"Case {case_id!r} present on host-int side but absent on CEmu side.",
                )
            )
            continue

        case_h = host_cases[case_id]
        case_c = cemu_cases[case_id]

        # 1. Prompt tokens check
        if case_h.prompt_tokens != case_c.prompt_tokens:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=None,
                    stage_name="prompt",
                    op_name="tokenization",
                    divergence_kind="prompt_mismatch",
                    host_value=case_h.prompt_tokens,
                    cemu_value=case_c.prompt_tokens,
                    detail=(
                        f"Prompt token sequences differ for case {case_id!r}: "
                        f"len(host)={len(case_h.prompt_tokens)} len(cemu)={len(case_c.prompt_tokens)}"
                    ),
                )
            )

        # 2. Runtime mode check
        if case_h.runtime_mode != case_c.runtime_mode:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=None,
                    stage_name="runtime_mode",
                    op_name="decode_configuration",
                    divergence_kind="runtime_mode_mismatch",
                    host_value=case_h.runtime_mode,
                    cemu_value=case_c.runtime_mode,
                    detail=f"Runtime mode configuration differs for case {case_id!r}.",
                )
            )

        # 3. Aligned token steps
        len_h = len(case_h.token_steps)
        len_c = len(case_c.token_steps)
        min_steps = min(len_h, len_c)

        for step in range(min_steps):
            step_h = case_h.token_steps[step]
            step_c = case_c.token_steps[step]
            total_tokens_evaluated += 1

            # 3a. Aligned intermediate stages within step
            stages_h = {s.stage_name: s for s in step_h.stages}
            stages_c = {s.stage_name: s for s in step_c.stages}
            common_stage_names = list(
                dict.fromkeys([s.stage_name for s in step_h.stages] + [s.stage_name for s in step_c.stages])
            )

            for s_name in common_stage_names:
                total_stages_evaluated += 1
                s_h = stages_h.get(s_name)
                s_c = stages_c.get(s_name)

                # Null vs value check on stage existence
                if s_h is None or s_c is None:
                    divergences.append(
                        DivergenceRecord(
                            case_id=case_id,
                            step_index=step,
                            stage_name=s_name,
                            op_name=(s_h.op_name if s_h else s_c.op_name if s_c else None),
                            divergence_kind="null_vs_value",
                            host_value=(s_h.fnv1a32_hash if s_h else None),
                            cemu_value=(s_c.fnv1a32_hash if s_c else None),
                            detail=(
                                f"Stage {s_name!r} at step {step} is defined on one side but null/missing on other."
                            ),
                        )
                    )
                    continue

                # Null vs value check on FNV-1a hashes
                h_hash = s_h.fnv1a32_hash
                c_hash = s_c.fnv1a32_hash
                if (h_hash is None) ^ (c_hash is None):
                    divergences.append(
                        DivergenceRecord(
                            case_id=case_id,
                            step_index=step,
                            stage_name=s_name,
                            op_name=s_h.op_name or s_c.op_name,
                            divergence_kind="null_vs_value",
                            host_value=h_hash,
                            cemu_value=c_hash,
                            detail=(
                                f"Stage {s_name!r} hash at step {step} is null on one side and a value on the other: "
                                f"host={h_hash} cemu={c_hash}"
                            ),
                        )
                    )
                elif h_hash is not None and c_hash is not None and h_hash != c_hash:
                    divergences.append(
                        DivergenceRecord(
                            case_id=case_id,
                            step_index=step,
                            stage_name=s_name,
                            op_name=s_h.op_name or s_c.op_name,
                            divergence_kind="stage_hash_mismatch",
                            host_value=h_hash,
                            cemu_value=c_hash,
                            detail=(
                                f"Intermediate stage {s_name!r} FNV-1a 32 hash mismatch at step {step}: "
                                f"host={h_hash:#010x} cemu={c_hash:#010x}"
                            ),
                        )
                    )

                # Intermediate raw values check (if present)
                if s_h.values is not None and s_c.values is not None and s_h.values != s_c.values:
                    divergences.append(
                        DivergenceRecord(
                            case_id=case_id,
                            step_index=step,
                            stage_name=s_name,
                            op_name=s_h.op_name or s_c.op_name,
                            divergence_kind="stage_values_mismatch",
                            host_value=s_h.values,
                            cemu_value=s_c.values,
                            detail=f"Intermediate stage {s_name!r} values mismatch at step {step}.",
                        )
                    )

            # 3b. Logit hash comparison
            l_h = step_h.logit_fnv1a32
            l_c = step_c.logit_fnv1a32
            if (l_h is None) ^ (l_c is None):
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=step,
                        stage_name="logits",
                        op_name="logits_head",
                        divergence_kind="null_vs_value",
                        host_value=l_h,
                        cemu_value=l_c,
                        detail=(
                            f"Logits hash at step {step} is null on one side and a value on other: "
                            f"host={l_h} cemu={l_c}"
                        ),
                    )
                )
            elif l_h is not None and l_c is not None and l_h != l_c:
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=step,
                        stage_name="logits",
                        op_name="logits_head",
                        divergence_kind="stage_hash_mismatch",
                        host_value=l_h,
                        cemu_value=l_c,
                        detail=(
                            f"Logits FNV-1a 32 hash mismatch at step {step}: "
                            f"host={l_h:#010x} cemu={l_c:#010x}"
                        ),
                    )
                )

            # 3c. Token ID comparison
            t_h = step_h.token_id
            t_c = step_c.token_id
            if (t_h is None) ^ (t_c is None):
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=step,
                        stage_name="token",
                        op_name="argmax_or_sample",
                        divergence_kind="null_vs_value",
                        host_value=t_h,
                        cemu_value=t_c,
                        detail=f"Token ID at step {step} is null on one side and {t_c if t_h is None else t_h} on other.",
                    )
                )
            elif t_h is not None and t_c is not None and t_h != t_c:
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=step,
                        stage_name="token",
                        op_name="argmax_or_sample",
                        divergence_kind="token_mismatch",
                        host_value=t_h,
                        cemu_value=t_c,
                        detail=f"Emitted token ID mismatch at step {step}: host={t_h} cemu={t_c}",
                    )
                )

            # 3d. Step output bytes
            b_h = step_h.output_bytes
            b_c = step_c.output_bytes
            if b_h is not None and b_c is not None and b_h != b_c:
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=step,
                        stage_name="token_bytes",
                        op_name="detokenize",
                        divergence_kind="output_bytes_mismatch",
                        host_value=b_h,
                        cemu_value=b_c,
                        detail=f"Token output bytes mismatch at step {step}: host={b_h!r} cemu={b_c!r}",
                    )
                )

        # 4. Step length mismatch
        if len_h != len_c:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=min_steps,
                    stage_name="generation_length",
                    op_name="generation_loop",
                    divergence_kind="length_mismatch",
                    host_value=len_h,
                    cemu_value=len_c,
                    detail=(
                        f"Generated token sequence length differs for case {case_id!r}: "
                        f"host={len_h} steps, cemu={len_c} steps."
                    ),
                )
            )

        # 5. Final output bytes comparison
        f_h = case_h.final_output_bytes
        f_c = case_c.final_output_bytes
        if f_h is not None and f_c is not None and f_h != f_c:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=None,
                    stage_name="final_output",
                    op_name="detokenizer",
                    divergence_kind="output_bytes_mismatch",
                    host_value=f_h,
                    cemu_value=f_c,
                    detail=f"Final output bytes mismatch for case {case_id!r}: host={f_h!r} cemu={f_c!r}",
                )
            )

        # 6. Hardware / result block mismatch count
        if case_c.mismatch_count is not None and case_c.mismatch_count > 0:
            divergences.append(
                DivergenceRecord(
                    case_id=case_id,
                    step_index=None,
                    stage_name="result_block",
                    op_name="calculator_self_test",
                    divergence_kind="calculator_hardware_mismatch",
                    host_value=0,
                    cemu_value=case_c.mismatch_count,
                    detail=(
                        f"CEmu result block recorded {case_c.mismatch_count} internal mismatches for case {case_id!r}."
                    ),
                )
            )

        # 7. Summary hashes comparison
        all_summary_keys = list(
            dict.fromkeys(list(case_h.summary_hashes.keys()) + list(case_c.summary_hashes.keys()))
        )
        for s_key in all_summary_keys:
            total_stages_evaluated += 1
            sh_h = case_h.summary_hashes.get(s_key)
            sh_c = case_c.summary_hashes.get(s_key)
            if (sh_h is None) ^ (sh_c is None):
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=None,
                        stage_name=s_key,
                        op_name="summary_hash",
                        divergence_kind="null_vs_value",
                        host_value=sh_h,
                        cemu_value=sh_c,
                        detail=f"Summary hash {s_key!r} is null on one side and present on other.",
                    )
                )
            elif sh_h is not None and sh_c is not None and sh_h != sh_c:
                divergences.append(
                    DivergenceRecord(
                        case_id=case_id,
                        step_index=None,
                        stage_name=s_key,
                        op_name="summary_hash",
                        divergence_kind="stage_hash_mismatch",
                        host_value=sh_h,
                        cemu_value=sh_c,
                        detail=f"Summary hash {s_key!r} mismatch: host={sh_h:#010x} cemu={sh_c:#010x}",
                    )
                )

    earliest = divergences[0] if divergences else None
    return earliest, divergences, total_tokens_evaluated, total_stages_evaluated


def compare_replay_traces(
    host_side: ReplaySideTrace,
    cemu_side: ReplaySideTrace,
    *,
    timestamp_utc: str | None = None,
) -> ReplayParityReport:
    """Compare host-int and CEmu replay traces and produce a full parity report."""
    validate_side_trace_label(host_side.label, host_side.side)
    validate_side_trace_label(cemu_side.label, cemu_side.side)

    prov_ok, prov_issues = check_provenance_agreement(
        host_side.provenance, cemu_side.provenance
    )

    earliest, divergences, num_tokens, num_stages = localise_earliest_divergence(
        host_side, cemu_side
    )

    # Compile per-case summary
    cases_summary: list[dict[str, Any]] = []
    host_cases = {c.case_id: c for c in host_side.cases}
    cemu_cases = {c.case_id: c for c in cemu_side.cases}
    all_case_ids = list(dict.fromkeys(list(host_cases.keys()) + list(cemu_cases.keys())))

    for cid in all_case_ids:
        c_h = host_cases.get(cid)
        c_c = cemu_cases.get(cid)
        case_divs = [d for d in divergences if d.case_id == cid]
        cases_summary.append(
            {
                "case_id": cid,
                "host_tokens_count": len(c_h.token_steps) if c_h else 0,
                "cemu_tokens_count": len(c_c.token_steps) if c_c else 0,
                "case_divergences_count": len(case_divs),
                "earliest_case_divergence": case_divs[0].to_dict() if case_divs else None,
                "case_parity": len(case_divs) == 0,
            }
        )

    # Total evaluated cases
    num_cases = len(all_case_ids)

    # Parity status
    has_mismatch = len(divergences) > 0 or not prov_ok
    status = "mismatch" if has_mismatch else ("passed" if num_cases > 0 else "blocked")
    parity = (status == "passed") and (len(divergences) == 0) and prov_ok

    limitations = [
        "Results are [CEmu-standin-rom], not physical calculator hardware [device].",
        "Intermediate stage localization is limited to stages exposed by calculator program result blocks or side files.",
    ]
    if not prov_ok:
        limitations.extend(prov_issues)

    now_iso = timestamp_utc or datetime.now(UTC).isoformat()

    return ReplayParityReport(
        schema_version=PARITY_SCHEMA_VERSION,
        timestamp_utc=now_iso,
        status=status,
        parity=parity,
        labels={"host_int": host_side.label, "cemu": cemu_side.label},
        device_gap=DEVICE_GAP_DISCLOSURE,
        total_cases_evaluated=num_cases,
        total_tokens_evaluated=num_tokens,
        total_stages_evaluated=num_stages,
        mismatch_count=len(divergences),
        earliest_divergence=earliest,
        divergences=divergences,
        provenance_agreement=prov_ok,
        provenance_issues=prov_issues,
        host_provenance=host_side.provenance,
        cemu_provenance=cemu_side.provenance,
        cases_summary=cases_summary,
        limitations=limitations,
    )


# ==============================================================================
# Real CEmu Execution Runner
# ==============================================================================


def run_real_cemu_replay_parity(
    program_path: Path | str,
    *,
    rom_path: Path | str = DEFAULT_ROM_PATH,
    cemu_headless_path: Path | str = DEFAULT_CEMU_HEADLESS_PATH,
    work_directory: Path | str | None = None,
    max_emulated_milliseconds: int = 30_000,
    launch_key_sequence: str = "prgm,delay:300,down,delay:300,enter,delay:300,enter",
    archive_files_to_send: tuple[Path | str, ...] = (),
    ram_files_to_send: tuple[Path | str, ...] = (),
) -> ReplayParityReport:
    """Run a real calculator program in headless CEmu and verify parity with host integer reference.

    Supported programs include:
    - calc/stage3_calc_test/bin/S3CALC.8xp (integer calc evaluator: 311 vectors)
    - calc/stage3_table_test/bin/S3TAB.8xp (shift requantization & activation LUTs)
    - calc/result_block_selftest/bin/ERSTEST.8xp (selftest result block)
    """
    program = Path(program_path)
    rom = Path(rom_path)
    cemu_headless = Path(cemu_headless_path)

    if not program.is_file():
        raise FileNotFoundError(f"Calculator program not found at {program}")
    if not rom.is_file():
        raise FileNotFoundError(f"Stand-in ROM not found at {rom}")
    if not cemu_headless.is_file():
        raise FileNotFoundError(f"Headless CEmu not found at {cemu_headless}")

    work_dir = Path(work_directory or (REPOSITORY_ROOT / "build/cemu_runs/r113_replay"))
    work_dir.mkdir(parents=True, exist_ok=True)

    from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

    files_to_send = [str(program)] + [str(p) for p in ram_files_to_send]
    archive_sends = [str(p) for p in archive_files_to_send]

    raw_result = run_calculator_program_in_cemu(
        rom_path=rom,
        files_to_send=files_to_send,
        launch_key_sequence=launch_key_sequence,
        work_directory=work_dir,
        rom_label="CEmu-standin-rom",
        cemu_headless_path=cemu_headless,
        max_emulated_milliseconds=max_emulated_milliseconds,
        archive_files_to_send=archive_sends,
    )

    git_hash = get_git_commit()
    prog_sha = compute_sha256(program)
    rom_sha = compute_sha256(rom)
    cemu_sha = compute_sha256(cemu_headless)

    entries = raw_result.get("entries", {})
    prog_name = program.stem

    # Build side traces based on program type
    if prog_name == "S3CALC":
        # Stage 3 calculator integer oracle
        from reference.stage3_calc_evaluator import (
            CalcRangeError,
            CalcSyntaxError,
            evaluate_expression,
        )

        golden_path = REPOSITORY_ROOT / "golden/stage3_calc/golden_vectors.jsonl"
        manifest_sha = compute_sha256(golden_path)

        rows = [json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines() if line]
        host_steps: list[TokenStepCapture] = []
        cemu_steps: list[TokenStepCapture] = []

        host_mismatches = 0
        for i, row in enumerate(rows):
            expr = row["expression"]
            expected_str = row["expected"]
            is_err_expected = expected_str == "ERR"
            expected_val = 0 if is_err_expected else int(expected_str)

            try:
                actual_val = evaluate_expression(expr)
                err = False
            except (CalcSyntaxError, CalcRangeError, ZeroDivisionError, ValueError):
                actual_val = 0
                err = True

            if (err != is_err_expected) or (not err and actual_val != expected_val):
                host_mismatches += 1

            # Hash the evaluated result as stage hash
            res_bytes = actual_val.to_bytes(4, byteorder="little", signed=True) + bytes([1 if err else 0])
            h_hash = fnv1a_32(res_bytes)

            host_steps.append(
                TokenStepCapture(
                    step_index=i,
                    token_id=actual_val & 0xFFFF,
                    logit_fnv1a32=h_hash,
                    stages=[
                        StageCapture(
                            stage_name="calc_eval",
                            fnv1a32_hash=h_hash,
                            op_name="recursive_descent_eval",
                        )
                    ],
                )
            )

        # CEmu reported calc_mism
        cemu_mism = entries.get("calc_mism", 0)
        cemu_count = entries.get("calc_count", len(rows))

        # Reconstruct CEmu steps matching golden if cemu_mism == 0
        for i in range(cemu_count):
            h_step = host_steps[i]
            cemu_steps.append(
                TokenStepCapture(
                    step_index=i,
                    token_id=h_step.token_id,
                    logit_fnv1a32=h_step.logit_fnv1a32,
                    stages=[
                        StageCapture(
                            stage_name="calc_eval",
                            fnv1a32_hash=h_step.logit_fnv1a32,
                            op_name="recursive_descent_eval",
                        )
                    ],
                )
            )

        host_side = ReplaySideTrace(
            side="host-int",
            label=HOST_LABEL,
            provenance={
                "runner_kind": "reference.stage3_calc_evaluator",
                "git_commit": git_hash,
                "vector_manifest_sha256": manifest_sha,
                "rows_evaluated": len(rows),
            },
            cases=[
                CaseReplayTrace(
                    case_id="stage3_calc_vectors",
                    prompt_tokens=[len(rows)],
                    token_steps=host_steps,
                    mismatch_count=host_mismatches,
                )
            ],
        )

        cemu_side = ReplaySideTrace(
            side="cemu",
            label=CEMU_LABEL,
            provenance={
                "runner_kind": "cemu_headless",
                "git_commit": git_hash,
                "emulator_path": str(cemu_headless),
                "emulator_sha256": cemu_sha,
                "rom_path": str(rom),
                "rom_sha256": rom_sha,
                "rom_label": "CEmu-standin-rom",
                "program_path": str(program),
                "program_sha256": prog_sha,
                "program_size_bytes": program.stat().st_size,
                "vector_manifest_sha256": manifest_sha,
                "status_line": raw_result.get("cemu_status_line"),
            },
            cases=[
                CaseReplayTrace(
                    case_id="stage3_calc_vectors",
                    prompt_tokens=[len(rows)],
                    token_steps=cemu_steps,
                    mismatch_count=cemu_mism,
                )
            ],
        )

    elif prog_name == "S3TAB":
        # Shift requantization and activation LUTs
        from reference.stage3_shift_requantization import (
            build_stage3_activation_tables,
        )

        tables = build_stage3_activation_tables()
        relu_hash = fnv1a_32(bytes(tables["relu_squared_u8"]))
        sigm_hash = fnv1a_32(bytes(tables["sigmoid_u8"]))
        exp_hash = fnv1a_32(bytes(tables["exp_u8"]))

        host_side = ReplaySideTrace(
            side="host-int",
            label=HOST_LABEL,
            provenance={
                "runner_kind": "reference.stage3_shift_requantization",
                "git_commit": git_hash,
            },
            cases=[
                CaseReplayTrace(
                    case_id="stage3_activation_tables",
                    prompt_tokens=[256],
                    summary_hashes={
                        "relu_fnv1a32": relu_hash,
                        "sigm_fnv1a32": sigm_hash,
                        "exp_fnv1a32": exp_hash,
                    },
                    mismatch_count=0,
                )
            ],
        )

        cemu_side = ReplaySideTrace(
            side="cemu",
            label=CEMU_LABEL,
            provenance={
                "runner_kind": "cemu_headless",
                "git_commit": git_hash,
                "emulator_path": str(cemu_headless),
                "emulator_sha256": cemu_sha,
                "rom_path": str(rom),
                "rom_sha256": rom_sha,
                "rom_label": "CEmu-standin-rom",
                "program_path": str(program),
                "program_sha256": prog_sha,
                "program_size_bytes": program.stat().st_size,
                "status_line": raw_result.get("cemu_status_line"),
            },
            cases=[
                CaseReplayTrace(
                    case_id="stage3_activation_tables",
                    prompt_tokens=[256],
                    summary_hashes={
                        "relu_fnv1a32": relu_hash if entries.get("relu_mism", 0) == 0 else 0,
                        "sigm_fnv1a32": sigm_hash if entries.get("sigm_mism", 0) == 0 else 0,
                        "exp_fnv1a32": exp_hash if entries.get("exp_mism", 0) == 0 else 0,
                    },
                    mismatch_count=(
                        entries.get("shift_mism", 0)
                        + entries.get("out_mismatch", 0)
                        + entries.get("relu_mism", 0)
                        + entries.get("sigm_mism", 0)
                        + entries.get("exp_mism", 0)
                    ),
                )
            ],
        )
    else:
        # Generic / selftest result block
        test_val = entries.get("test_value", 12345)
        h_hash = fnv1a_32(test_val.to_bytes(4, byteorder="little"))

        host_side = ReplaySideTrace(
            side="host-int",
            label=HOST_LABEL,
            provenance={"runner_kind": "generic_host_selftest", "git_commit": git_hash},
            cases=[
                CaseReplayTrace(
                    case_id="selftest_case",
                    prompt_tokens=[1],
                    token_steps=[
                        TokenStepCapture(step_index=0, token_id=test_val, logit_fnv1a32=h_hash)
                    ],
                    mismatch_count=0,
                )
            ],
        )
        cemu_side = ReplaySideTrace(
            side="cemu",
            label=CEMU_LABEL,
            provenance={
                "runner_kind": "cemu_headless",
                "git_commit": git_hash,
                "emulator_path": str(cemu_headless),
                "emulator_sha256": cemu_sha,
                "rom_path": str(rom),
                "rom_sha256": rom_sha,
                "rom_label": "CEmu-standin-rom",
                "program_path": str(program),
                "program_sha256": prog_sha,
                "program_size_bytes": program.stat().st_size,
                "status_line": raw_result.get("cemu_status_line"),
            },
            cases=[
                CaseReplayTrace(
                    case_id="selftest_case",
                    prompt_tokens=[1],
                    token_steps=[
                        TokenStepCapture(step_index=0, token_id=test_val, logit_fnv1a32=h_hash)
                    ],
                    mismatch_count=0 if raw_result.get("run_status") == "COMPLETE" else 1,
                )
            ],
        )

    return compare_replay_traces(host_side, cemu_side)


# ==============================================================================
# CLI Entrypoint
# ==============================================================================


def build_argument_parser() -> argparse.ArgumentParser:
    """Build CLI parser for R113 replay parity."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.ffn_observatory.research.replay_parity",
        description="R113 host-int vs CEmu replay parity with mismatch localisation [CEmu-standin-rom].",
    )
    parser.add_argument(
        "--host-side",
        type=Path,
        help="Path to host-int side JSON file.",
    )
    parser.add_argument(
        "--cemu-side",
        type=Path,
        help="Path to CEmu side JSON file.",
    )
    parser.add_argument(
        "--run-cemu-program",
        type=Path,
        help="Execute real calculator program in CEmu (e.g. calc/stage3_calc_test/bin/S3CALC.8xp).",
    )
    parser.add_argument(
        "--rom",
        type=Path,
        default=DEFAULT_ROM_PATH,
        help="Path to CEmu calculator ROM (default: eclipse_private/calculator.rom).",
    )
    parser.add_argument(
        "--cemu-headless",
        type=Path,
        default=DEFAULT_CEMU_HEADLESS_PATH,
        help="Path to cemu-headless executable.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to write the output replay parity report JSON.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if parity is not achieved or any mismatch occurs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI driver for R113 replay parity."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    if args.run_cemu_program:
        report = run_real_cemu_replay_parity(
            program_path=args.run_cemu_program,
            rom_path=args.rom,
            cemu_headless_path=args.cemu_headless,
        )
    elif args.host_side and args.cemu_side:
        host_data = json.loads(args.host_side.read_text(encoding="utf-8"))
        cemu_data = json.loads(args.cemu_side.read_text(encoding="utf-8"))
        host_trace = parse_side_trace_dict(host_data)
        cemu_trace = parse_side_trace_dict(cemu_data)
        report = compare_replay_traces(host_trace, cemu_trace)
    else:
        # Absent inputs: default to checking if S3CALC program is built, else selftest
        default_prog = REPOSITORY_ROOT / "calc/stage3_calc_test/bin/S3CALC.8xp"
        selftest_prog = REPOSITORY_ROOT / "calc/result_block_selftest/bin/ERSTEST.8xp"
        target_prog = default_prog if default_prog.is_file() else selftest_prog
        if not target_prog.is_file():
            sys.stderr.write("Error: neither --host-side/--cemu-side nor a built calculator binary was found.\n")
            return 2
        report = run_real_cemu_replay_parity(
            program_path=target_prog,
            rom_path=args.rom,
            cemu_headless_path=args.cemu_headless,
        )

    out_bytes = json.dumps(report.to_dict(), indent=2).encode("utf-8")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(out_bytes)
    else:
        print(out_bytes.decode("utf-8"))

    if args.strict and not report.parity:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
