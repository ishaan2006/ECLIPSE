"""Offline collection runner: explicit config, explicit checkpoint, explicit JSONL input (contract F07).

The runner never selects a checkpoint, never reads files it was not given, and refuses to overwrite a run.
Every input file is read once into memory; the bytes that are parsed are the bytes that are hashed, so the
recorded fingerprint always describes the content that was used. Results are labelled ``[host]``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import subprocess
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tools.ffn_observatory.adapters import stage3_sequence
from tools.ffn_observatory.context import BatchContext
from tools.ffn_observatory.session import ObservationSession
from tools.ffn_observatory.storage import RunStore, reconcile_interrupted_run
from train.stage3_model import Stage3Config, Stage3LanguageModel

RESULT_LABEL = "[host]"
SCOPE_NAME = "corpus_positions"
TRACE_POLICY = "off"
RESTARTABLE_PARENT_STATUSES = ("aborted", "failed", "interrupted")


@dataclass(frozen=True)
class InputRecord:
    sample_id: str
    token_ids: tuple[int, ...]
    group: str | None


@dataclass(frozen=True)
class CollectionSummary:
    run_directory: Path
    status: str
    committed_batches: int
    observation_rows: int
    layer_opportunities: dict[int, int]
    duration_seconds: float
    missing_capabilities: tuple[str, ...]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def parse_input_records(text: str, *, source: str, vocabulary_size: int, max_sequence_length: int) -> list[InputRecord]:
    """Parse and validate JSONL text. Duplicate IDs, bad IDs, and over-length sequences are rejected, never truncated."""
    records: list[InputRecord] = []
    seen_sample_ids: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source}:{line_number}: invalid JSON ({error.msg})") from error
        if not isinstance(payload, dict):
            raise TypeError(f"{source}:{line_number}: each record must be a JSON object")
        sample_id = payload.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{source}:{line_number}: sample_id must be a nonempty string")
        if sample_id in seen_sample_ids:
            raise ValueError(f"{source}:{line_number}: duplicate sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)
        token_ids = payload.get("token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError(f"{source}:{line_number}: token_ids must be a nonempty list")
        for token in token_ids:
            if isinstance(token, bool) or not isinstance(token, int):
                raise TypeError(f"{source}:{line_number}: token ids must be integers")
            if not 0 <= token < vocabulary_size:
                raise ValueError(f"{source}:{line_number}: token id {token} is outside vocabulary size {vocabulary_size}")
        if len(token_ids) > max_sequence_length:
            raise ValueError(
                f"{source}:{line_number}: length {len(token_ids)} exceeds model max_seq_len {max_sequence_length};"
                " the runner does not truncate"
            )
        group = payload.get("group")
        if group is not None and not isinstance(group, str):
            raise TypeError(f"{source}:{line_number}: group must be a string when present")
        records.append(InputRecord(sample_id=sample_id, token_ids=tuple(token_ids), group=group))
    if not records:
        raise ValueError(f"{source} contains no records; an empty input is a validation failure")
    return records


def read_input_records(path: Path, *, vocabulary_size: int, max_sequence_length: int) -> list[InputRecord]:
    return parse_input_records(
        Path(path).read_bytes().decode("utf-8"),
        source=str(path),
        vocabulary_size=vocabulary_size,
        max_sequence_length=max_sequence_length,
    )


def config_from_document(document: dict, *, source: str) -> Stage3Config:
    """Architecture fields from a flat config or a wrapper document with a nested ``config`` object.

    Wrapper metadata (variant name, metrics) is not used for model construction; it is recorded in provenance.
    Unknown architecture keys are refused rather than ignored.
    """
    architecture = document.get("config", document)
    if not isinstance(architecture, dict):
        raise TypeError(f"{source}: the 'config' entry must be a JSON object")
    known = {field.name for field in dataclasses.fields(Stage3Config)}
    unknown = sorted(set(architecture) - known)
    if unknown:
        raise ValueError(f"{source}: unknown config keys {unknown}; refusing to ignore them")
    architecture = dict(architecture)
    if "layer_types" in architecture:
        architecture["layer_types"] = tuple(architecture["layer_types"])
    return Stage3Config(**architecture)


def load_stage3_config(path: Path) -> Stage3Config:
    document = json.loads(Path(path).read_bytes().decode("utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"{path}: config must be a JSON object")
    return config_from_document(document, source=str(path))


# Config fields added after some checkpoints were trained. A checkpoint whose embedded config omits one of these keys is
# accepted only when the explicit config value equals the legacy value, which reproduces the pre-field behaviour.
# Add an entry only with a commit citation. Any other missing key is a real architecture mismatch and is refused.
LEGACY_ABSENT_CONFIG_FIELD_VALUES: dict[str, float] = {
    # Commit fa57aac (2026-11-12) replaced the hard-coded `gate * 1.5 * context_presence` with this field, default 1.5.
    "copy_operator_scalar": 1.5,
}


def load_stage3_model(config_path: Path, checkpoint_path: Path, device: str) -> tuple[Stage3LanguageModel, dict]:
    """Build the model from config and load the checkpoint with strict state-dict compatibility.

    Accepts a bare state dict or the training wrapper format with ``model_state_dict``. An embedded config that
    differs from the explicit config is refused.
    """
    config_bytes = Path(config_path).read_bytes()
    document = json.loads(config_bytes.decode("utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"{config_path}: config must be a JSON object")
    config = config_from_document(document, source=str(config_path))
    checkpoint_bytes = Path(checkpoint_path).read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"{checkpoint_path}: expected a checkpoint dict, found {type(checkpoint).__name__}")
    checkpoint_format = "bare-state-dict"
    checkpoint_metadata: dict = {}
    defaulted_config_keys: list[str] = []
    if "model_state_dict" in checkpoint:
        checkpoint_format = "training-wrapper:model_state_dict"
        state = checkpoint["model_state_dict"]
        embedded = checkpoint.get("config")
        if embedded is not None:
            expected_normalized = dict(config.to_dict(), layer_types=list(config.layer_types))
            embedded_normalized = dict(embedded, layer_types=list(embedded.get("layer_types", [])))
            differing = []
            for key in sorted(set(expected_normalized) | set(embedded_normalized)):
                if key not in embedded_normalized:
                    legacy_value = LEGACY_ABSENT_CONFIG_FIELD_VALUES.get(key)
                    if legacy_value is not None and expected_normalized[key] == legacy_value:
                        defaulted_config_keys.append(key)
                    else:
                        differing.append(key)
                elif expected_normalized.get(key) != embedded_normalized[key]:
                    differing.append(key)
            if differing:
                raise ValueError(
                    f"{checkpoint_path} embeds a different architecture than the explicit config: {differing}"
                )
        checkpoint_metadata = {key: checkpoint[key] for key in ("arm_name", "iteration") if key in checkpoint}
    else:
        state = checkpoint
    if not isinstance(state, dict):
        raise TypeError(f"{checkpoint_path}: model state is not a dict")
    model = Stage3LanguageModel(config)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    provenance = {
        "config_path": str(config_path),
        "config_sha256": sha256_bytes(config_bytes),
        "config_variant": document.get("selected_variant"),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_bytes(checkpoint_bytes),
        "checkpoint_format": checkpoint_format,
        "checkpoint_metadata": checkpoint_metadata,
        "resolved_config": config.to_dict(),
        "parameter_dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "embedded_config_defaulted_keys": defaulted_config_keys,
    }
    return model, provenance


def build_batches(
    records: Sequence[InputRecord], *, batch_size: int, pad_token_id: int
) -> Iterator[tuple[BatchContext, np.ndarray]]:
    """Yield (context, token array) per batch. Padding is runner-managed and excluded by the validity mask."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for batch_ordinal, start in enumerate(range(0, len(records), batch_size)):
        chunk = records[start : start + batch_size]
        length = max(len(record.token_ids) for record in chunk)
        tokens = np.full((len(chunk), length), pad_token_id, dtype=np.int64)
        valid = np.zeros((len(chunk), length), dtype=bool)
        for row, record in enumerate(chunk):
            tokens[row, : len(record.token_ids)] = record.token_ids
            valid[row, : len(record.token_ids)] = True
        context = BatchContext(
            batch_ordinal=batch_ordinal,
            sample_ids=tuple(record.sample_id for record in chunk),
            valid_mask=valid,
            observe_mask=np.ones_like(valid),
            token_ids=tokens,
        )
        yield context, tokens


def git_state(repository_root: Path) -> dict:
    """Revision and dirty flag, or nulls when the directory is not a Git checkout."""

    def run_git(arguments: list[str]) -> str | None:
        try:
            completed = subprocess.run(
                ["git", "-C", str(repository_root), *arguments],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    revision = run_git(["rev-parse", "HEAD"])
    if revision is None:
        return {"revision": None, "dirty": None}
    status = run_git(["status", "--porcelain"])
    return {"revision": revision, "dirty": bool(status)}


def load_input_provenance(path: Path) -> dict:
    """Token-ID provenance is required (spec section 10): either a tokenizer hash or an explicit external declaration.

    Accepted: {"tokenizer_sha256": "..."} (for example the summary written by prepare_stage3_chat_input), or
    {"external_token_ids": true, "vocabulary_provenance": "non-empty text"}.
    """
    provenance_bytes = Path(path).read_bytes()
    document = json.loads(provenance_bytes.decode("utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"{path}: input provenance must be a JSON object")
    tokenizer = document.get("tokenizer_sha256")
    if tokenizer is not None:
        if not isinstance(tokenizer, str) or len(tokenizer) != 64 or any(c not in "0123456789abcdefABCDEF" for c in tokenizer):
            raise ValueError(f"{path}: tokenizer_sha256 must be a 64-character hex digest")
        return {"kind": "tokenizer", "tokenizer_sha256": tokenizer, "source": str(path),
                "source_sha256": sha256_bytes(provenance_bytes)}
    if document.get("external_token_ids") is True:
        vocabulary = document.get("vocabulary_provenance")
        if not isinstance(vocabulary, str) or not vocabulary.strip():
            raise ValueError(f"{path}: external token IDs require a nonempty vocabulary_provenance")
        return {"kind": "external", "vocabulary_provenance": vocabulary, "source": str(path),
                "source_sha256": sha256_bytes(provenance_bytes)}
    raise ValueError(f"{path}: provenance must declare tokenizer_sha256 or external_token_ids with vocabulary_provenance")


def _parent_provenance(parent_run: Path | None) -> dict | None:
    if parent_run is None:
        return None
    parent_run = Path(parent_run)
    status = reconcile_interrupted_run(parent_run)
    if status not in RESTARTABLE_PARENT_STATUSES:
        raise ValueError(
            f"parent run {parent_run} has status {status!r}; only aborted, failed or interrupted runs may be restarted"
        )
    parent_manifest = json.loads((parent_run / "manifest.json").read_text(encoding="utf-8"))
    return {"run_id": parent_manifest["run_id"], "path": str(parent_run), "status": status}


def collect_stage3_run(
    *,
    config_path: Path,
    checkpoint_path: Path,
    input_path: Path,
    output_directory: Path,
    device: str = "cpu",
    epsilon: float = 0.0,
    batch_size: int = 8,
    pad_token_id: int = 0,
    repository_root: Path | None = None,
    fault_hook=None,
    parent_run: Path | None = None,
    input_provenance: Path,
    max_samples: int | None = None,
    max_tokens: int | None = None,
) -> CollectionSummary:
    started = time.monotonic()
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    token_provenance = load_input_provenance(Path(input_provenance))
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite existing run {output_directory}")
    parent = _parent_provenance(parent_run)
    model, provenance = load_stage3_model(Path(config_path), Path(checkpoint_path), device)
    config = model.config
    input_bytes = Path(input_path).read_bytes()
    records = parse_input_records(
        input_bytes.decode("utf-8"),
        source=str(input_path),
        vocabulary_size=config.vocab_size,
        max_sequence_length=config.max_seq_len,
    )
    source_record_count = len(records)
    # Deterministic prefix sampling makes budgeted runs reproducible and records the
    # exact source hash separately from the subset actually observed.
    if max_samples is not None:
        records = records[:max_samples]
    if max_tokens is not None:
        bounded: list[InputRecord] = []
        remaining = max_tokens
        for record in records:
            if remaining <= 0:
                break
            token_ids = record.token_ids[:remaining]
            bounded.append(dataclasses.replace(record, token_ids=token_ids))
            remaining -= len(token_ids)
        records = bounded
    if not 0 <= pad_token_id < config.vocab_size:
        raise ValueError(f"pad_token_id {pad_token_id} outside vocabulary")
    fingerprint = sha256_text(
        json.dumps({"config": provenance["config_sha256"], "checkpoint": provenance["checkpoint_sha256"]},
                   sort_keys=True)
    )
    topology = stage3_sequence.build_topology(config.to_dict(), model_fingerprint=fingerprint)
    manifest = {
        "schema_version": 1,
        "run_id": f"ffn-{fingerprint[:12]}-{sha256_text(str(output_directory))[:8]}",
        "status": "running",
        "result_label": RESULT_LABEL,
        "adapter": stage3_sequence.capability_summary(),
        "scope": SCOPE_NAME,
        "trace_policy": TRACE_POLICY,
        "epsilon": float(epsilon),
        "device": device,
        "dtype": provenance["parameter_dtype"],
        "batch_size": batch_size,
        "budgets": {"max_samples": max_samples, "max_tokens": max_tokens,
                    "selected_samples": len(records), "selected_tokens": sum(len(r.token_ids) for r in records)},
        "pad_token_id": pad_token_id,
        "input": {"path": str(input_path), "sha256": sha256_bytes(input_bytes),
                  "source_record_count": source_record_count, "record_count": len(records),
                  "token_provenance": token_provenance},
        "provenance": provenance,
        "parent_run": parent,
        "git": git_state(repository_root or Path(__file__).resolve().parents[2]),
        "dependency_versions": {"torch": torch.__version__, "numpy": np.__version__},
        "topology_sha256": topology.topology_sha256(),
        "topology_summary": {"bank_count": len(topology.banks), "layers": list(topology.layer_indices())},
        "weights_note": "explicit checkpoint supplied by the caller; training provenance is not verified by the tool",
        "processed_batches": 0,
        "committed_batches": 0,
        "omitted_batches": 0,
        "failed_batches": 0,
    }
    store = RunStore.create(output_directory, topology, epsilon=epsilon, manifest=manifest, fault_hook=fault_hook)
    observation_session = ObservationSession(topology, epsilon=epsilon, commit_sink=store.commit_batch)
    processed = 0
    summary: CollectionSummary | None = None
    try:
        for context, tokens in build_batches(records, batch_size=batch_size, pad_token_id=pad_token_id):
            observation_session.begin_batch(context)
            stage3_sequence.attach_session(model, observation_session)
            try:
                if model.training:
                    raise RuntimeError(
                        "FFN Observatory collection requires evaluation mode; call model.eval() before collection"
                    )
                with torch.no_grad():
                    model(torch.as_tensor(tokens, dtype=torch.long, device=device))
                observation_session.end_batch()
            except BaseException:
                observation_session.abort_batch()
                raise
            finally:
                stage3_sequence.detach_session(model)
            processed += 1
        store.finish("completed", {"processed_batches": processed, "committed_batches": store.committed_batch_count()})
        summary = CollectionSummary(
            run_directory=output_directory,
            status=store.run_status(),
            committed_batches=store.committed_batch_count(),
            observation_rows=sum(len(record.token_ids) for record in records),
            layer_opportunities=store.layer_opportunities(),
            duration_seconds=time.monotonic() - started,
            missing_capabilities=tuple(stage3_sequence.capability_summary()["not_supported"]),
        )
    except KeyboardInterrupt:
        store.finish("aborted", {"processed_batches": processed, "committed_batches": store.committed_batch_count()})
        raise
    except BaseException:
        store.finish(
            "failed",
            {"processed_batches": processed, "committed_batches": store.committed_batch_count(), "failed_batches": 1},
        )
        raise
    finally:
        observation_session.abort_batch()
        store.close()
    return summary
