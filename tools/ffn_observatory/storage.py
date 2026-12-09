"""Durable aggregate store: manifest plus SQLite with atomic batch commits (contract F06, schema version 1).

One run directory holds ``manifest.json`` and ``stats.sqlite``. A batch is committed in one ``BEGIN IMMEDIATE``
transaction that merges every bank delta, updates layer opportunities, and inserts the committed-batch key.
A duplicate batch with an identical payload checksum is ignored; a duplicate with a different payload is a
conflict. Readers open the database read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.ffn_observatory.aggregate import (
    FLOAT_SUM_FIELD_NAMES,
    INTEGER_FIELD_NAMES,
    OPTIONAL_COUNT_NAMES,
    BankAccumulator,
    QuantizationSpec,
)
from tools.ffn_observatory.identity import BankTopology, ModelTopology
from tools.ffn_observatory.session import BatchRecord

SCHEMA_VERSION = 1
MANIFEST_FILE_NAME = "manifest.json"
DATABASE_FILE_NAME = "stats.sqlite"
WRITER_LOCK_FILE_NAME = "writer.lock"
TRACE_QUEUE_CAPACITY = 4
RUN_STATUSES = ("running", "completed", "aborted", "failed", "interrupted")
TERMINAL_STATUSES = ("completed", "aborted", "failed", "interrupted")
MOMENT_FIELD_NAMES = ("mean", "m2", "minimum", "maximum")
BASE_NEURON_COLUMNS = (*INTEGER_FIELD_NAMES, *FLOAT_SUM_FIELD_NAMES, *MOMENT_FIELD_NAMES)

_SCHEMA_STATEMENTS = (
    """CREATE TABLE runs (
        run_id TEXT PRIMARY KEY,
        schema_version INTEGER NOT NULL,
        status TEXT NOT NULL,
        last_committed_batch INTEGER,
        epsilon REAL NOT NULL,
        metadata_json TEXT NOT NULL
    )""",
    """CREATE TABLE banks (
        bank_identifier TEXT PRIMARY KEY,
        layer_index INTEGER NOT NULL,
        bank_kind TEXT NOT NULL,
        expert_index INTEGER,
        neuron_count INTEGER NOT NULL,
        bank_opportunities INTEGER NOT NULL DEFAULT 0,
        stage_capabilities_json TEXT,
        quantization_json TEXT
    )""",
    """CREATE TABLE layer_stats (
        layer_index INTEGER PRIMARY KEY,
        opportunities INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE neuron_stats (
        bank_identifier TEXT NOT NULL,
        neuron_index INTEGER NOT NULL,
        finite_count INTEGER NOT NULL DEFAULT 0,
        nonfinite_count INTEGER NOT NULL DEFAULT 0,
        activation_count INTEGER NOT NULL DEFAULT 0,
        positive_count INTEGER NOT NULL DEFAULT 0,
        negative_count INTEGER NOT NULL DEFAULT 0,
        zero_count INTEGER NOT NULL DEFAULT 0,
        selected_count INTEGER,
        pre_mask_nonzero_count INTEGER,
        masked_nonzero_count INTEGER,
        quantization_zero_count INTEGER,
        saturation_count INTEGER,
        boundary_count INTEGER,
        sum_abs REAL NOT NULL DEFAULT 0,
        active_sum REAL NOT NULL DEFAULT 0,
        active_abs_sum REAL NOT NULL DEFAULT 0,
        mean REAL,
        m2 REAL,
        minimum REAL,
        maximum REAL,
        PRIMARY KEY (bank_identifier, neuron_index)
    )""",
    """CREATE TABLE committed_batches (
        batch_ordinal INTEGER PRIMARY KEY,
        payload_sha256 TEXT NOT NULL,
        observation_row_count INTEGER NOT NULL,
        sample_count INTEGER NOT NULL
    )""",
    """CREATE TABLE trace_shards (
        shard_id INTEGER PRIMARY KEY,
        relative_path TEXT NOT NULL UNIQUE,
        row_count INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('committed', 'corrupt'))
    )""",
)

# Migrations are intentionally explicit: additions are applied transactionally and an unknown
# future version is rejected by open(). Version 1 is the first persisted schema.
_SCHEMA_MIGRATIONS: dict[int, tuple[str, ...]] = {}


class BatchConflictError(RuntimeError):
    """A batch ordinal was committed before with a different payload."""


class RunNotWritableError(RuntimeError):
    """The run is not in a state that accepts new batches."""


class IncompatibleSchemaError(RuntimeError):
    """The database schema version is not one this code reads."""


def _payload_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quarantine(path: Path) -> Path:
    destination_dir = path.parent / "quarantine"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{path.name}.{uuid.uuid4().hex}.orphan"
    os.replace(path, destination)
    return destination


def _recover_trace_shards(run_directory: Path, connection: sqlite3.Connection) -> None:
    """Quarantine unregistered, temporary, or checksum-invalid shards on writer open."""
    trace_dir = run_directory / "trace"
    if not trace_dir.exists():
        return
    registered = {
        str(row[0]): str(row[1])
        for row in connection.execute("SELECT relative_path, sha256 FROM trace_shards WHERE status = 'committed'")
    }
    for path in sorted(trace_dir.glob("**/*")):
        if not path.is_file() or "quarantine" in path.parts:
            continue
        relative = path.relative_to(run_directory).as_posix()
        expected = registered.get(relative)
        if path.name.endswith(".tmp") or expected is None:
            _quarantine(path)
            continue
        try:
            actual = _payload_checksum(path)
            if actual != expected:
                _quarantine(path)
                connection.execute("UPDATE trace_shards SET status = 'corrupt' WHERE relative_path = ?", (relative,))
        except OSError:
            _quarantine(path)


class TraceShardWriter:
    """Bounded asynchronous Parquet writer; enqueue blocks at capacity for backpressure."""

    def __init__(self, store: RunStore, *, queue_capacity: int = TRACE_QUEUE_CAPACITY) -> None:
        if queue_capacity <= 0:
            raise ValueError("queue_capacity must be positive")
        self.store = store
        self._queue: queue.Queue[pa.Table | None] = queue.Queue(maxsize=queue_capacity)
        self._error: BaseException | None = None
        self._closed = False
        (store.run_directory / "trace").mkdir(exist_ok=True)
        _recover_trace_shards(store.run_directory, store._connection)
        self._worker = threading.Thread(target=self._run, name="ffn-trace-writer", daemon=True)
        self._worker.start()

    @property
    def queue_capacity(self) -> int:
        return self._queue.maxsize

    def enqueue(self, rows: pa.Table | list[dict]) -> None:
        if self._closed:
            raise RuntimeError("trace writer is closed")
        self._raise_error()
        table = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows)
        self._queue.put(table)  # deliberate blocking backpressure
        self._raise_error()

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if abort:
            while True:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
        self._queue.put(None)
        self._worker.join()
        self._raise_error()

    def _raise_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("trace shard writer failed") from self._error

    def _run(self) -> None:
        while True:
            table = self._queue.get()
            try:
                if table is None:
                    return
                self._write_shard(table)
            except OSError as error:
                self._error = error
            except (ValueError, RuntimeError, sqlite3.Error) as error:
                self._error = error
            finally:
                self._queue.task_done()

    def _write_shard(self, table: pa.Table) -> None:
        connection = self.store._connection
        shard_id = int(connection.execute("SELECT COALESCE(MAX(shard_id), 0) + 1 FROM trace_shards").fetchone()[0])
        trace_dir = self.store.run_directory / "trace"
        final_path = trace_dir / f"part-{shard_id:06d}.parquet"
        temporary_path = trace_dir / f".part-{shard_id:06d}.{uuid.uuid4().hex}.tmp"
        try:
            pq.write_table(table, temporary_path)
            with temporary_path.open("rb") as handle:
                os.fsync(handle.fileno())
            checksum = _payload_checksum(temporary_path)
            os.replace(temporary_path, final_path)
            relative = final_path.relative_to(self.store.run_directory).as_posix()
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "INSERT INTO trace_shards(shard_id, relative_path, row_count, sha256, status)"
                    " VALUES (?, ?, ?, ?, 'committed')",
                    (shard_id, relative, table.num_rows, checksum),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        except BaseException:
            if temporary_path.exists():
                _quarantine(temporary_path)
            raise


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json_atomically(path: Path, document: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _canonical_array_bytes(array: np.ndarray) -> bytes:
    """Bytes with NaN replaced by a fixed value plus a NaN mask, so equal payloads hash equally."""
    values = np.ascontiguousarray(array)
    if values.dtype.kind == "f":
        nan_mask = np.isnan(values)
        return np.where(nan_mask, 0.0, values).tobytes() + nan_mask.tobytes()
    return values.tobytes()


def batch_payload_sha256(record: BatchRecord) -> str:
    """Checksum of everything a batch commit would write. Identical reruns produce identical checksums."""
    header = {
        "batch_ordinal": record.batch_ordinal,
        "sample_ids": list(record.sample_ids),
        "phase": record.phase,
        "layer_opportunities": {str(layer): count for layer, count in sorted(record.layer_opportunities.items())},
        "skipped_bank_identifiers": sorted(record.skipped_bank_identifiers),
        "observation_row_count": record.observation_row_count,
        "scope": record.scope,
        "runtime_origin_count": record.runtime_origin_count,
        "epsilon": repr(record.epsilon),
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for bank_identifier in sorted(record.bank_accumulators):
        accumulator = record.bank_accumulators[bank_identifier]
        digest.update(bank_identifier.encode("utf-8"))
        digest.update(str(accumulator.bank_opportunities).encode("ascii"))
        for name in BASE_NEURON_COLUMNS:
            digest.update(_canonical_array_bytes(getattr(accumulator, name)))
        for name in sorted(accumulator.optional_counts):
            digest.update(name.encode("ascii"))
            digest.update(_canonical_array_bytes(accumulator.optional_counts[name]))
    return digest.hexdigest()


def writer_process_alive(run_directory: Path) -> bool:
    """True when the writer lock names a live process. A missing or unreadable lock counts as not alive."""
    lock_path = Path(run_directory) / WRITER_LOCK_FILE_NAME
    try:
        pid = int(json.loads(lock_path.read_text(encoding="utf-8"))["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def reconcile_interrupted_run(run_directory: Path) -> str:
    """Mark a run whose writer died as interrupted (state register: abrupt death is not completion).

    Returns the run's status after reconciliation. A live writer, or a run already terminal, is left unchanged.
    """
    run_directory = Path(run_directory)
    with (run_directory / MANIFEST_FILE_NAME).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest["status"] != "running" or writer_process_alive(run_directory):
        return manifest["status"]
    connection = sqlite3.connect(run_directory / DATABASE_FILE_NAME, isolation_level=None)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("UPDATE runs SET status = 'interrupted' WHERE status = 'running'")
        connection.execute("COMMIT")
    finally:
        connection.close()
    manifest["status"] = "interrupted"
    manifest["finished_at_utc"] = None
    manifest["interruption_note"] = "writer process was not alive at reconciliation; no completion is claimed"
    _write_json_atomically(run_directory / MANIFEST_FILE_NAME, manifest)
    (run_directory / WRITER_LOCK_FILE_NAME).unlink(missing_ok=True)
    return "interrupted"


def _float_or_none(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


class RunStore:
    """Single-writer handle for a run directory. Construct with ``create`` or ``open``."""

    def __init__(
        self,
        run_directory: Path,
        connection: sqlite3.Connection,
        *,
        fault_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.run_directory = run_directory
        self._connection = connection
        self._fault_hook = fault_hook

    # construction

    @classmethod
    def create(
        cls,
        run_directory: Path,
        topology: ModelTopology,
        *,
        epsilon: float,
        manifest: dict,
        fault_hook: Callable[[str], None] | None = None,
    ) -> RunStore:
        run_directory = Path(run_directory)
        if run_directory.exists():
            raise FileExistsError(f"refusing to overwrite existing run directory {run_directory}")
        run_directory.mkdir(parents=True)
        (run_directory / WRITER_LOCK_FILE_NAME).write_text(
            json.dumps({"pid": os.getpid(), "created_utc": _utc_now_iso()}), encoding="utf-8"
        )
        connection = sqlite3.connect(run_directory / DATABASE_FILE_NAME, isolation_level=None, check_same_thread=False)
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            connection.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA_STATEMENTS:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO runs (run_id, schema_version, status, last_committed_batch, epsilon, metadata_json)"
                " VALUES (?, ?, 'running', NULL, ?, ?)",
                (manifest["run_id"], SCHEMA_VERSION, float(epsilon), json.dumps(manifest["topology_summary"])),
            )
            for layer_index in topology.layer_indices():
                connection.execute("INSERT INTO layer_stats (layer_index, opportunities) VALUES (?, 0)", (layer_index,))
            for bank in topology.banks:
                connection.execute(
                    "INSERT INTO banks (bank_identifier, layer_index, bank_kind, expert_index, neuron_count)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (bank.bank_identifier, bank.layer_index, bank.bank_kind, bank.expert_index, bank.neuron_count),
                )
                connection.executemany(
                    "INSERT INTO neuron_stats (bank_identifier, neuron_index) VALUES (?, ?)",
                    [(bank.bank_identifier, neuron_index) for neuron_index in range(bank.neuron_count)],
                )
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            connection.close()
            raise
        _write_json_atomically(run_directory / MANIFEST_FILE_NAME, manifest)
        return cls(run_directory, connection, fault_hook=fault_hook)

    @classmethod
    def open(cls, run_directory: Path, *, read_only: bool = True) -> RunStore:
        run_directory = Path(run_directory)
        database_path = run_directory / DATABASE_FILE_NAME
        if not database_path.is_file():
            raise FileNotFoundError(f"no stats database at {database_path}")
        if read_only:
            connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True, isolation_level=None,
                                          check_same_thread=False)
        else:
            connection = sqlite3.connect(database_path, isolation_level=None, check_same_thread=False)
        store = cls(run_directory, connection)
        version = store._scalar("SELECT schema_version FROM runs")
        if version is None or version > SCHEMA_VERSION or version < 1:
            connection.close()
            raise IncompatibleSchemaError(f"schema version {version} is not supported (expected {SCHEMA_VERSION})")
        if version < SCHEMA_VERSION:
            if read_only:
                connection.close()
                raise IncompatibleSchemaError(f"schema version {version} requires migration to {SCHEMA_VERSION}")
            try:
                connection.execute("BEGIN IMMEDIATE")
                for migration_version in range(version, SCHEMA_VERSION):
                    for statement in _SCHEMA_MIGRATIONS.get(migration_version, ()):
                        connection.execute(statement)
                connection.execute("UPDATE runs SET schema_version = ?", (SCHEMA_VERSION,))
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                connection.close()
                raise
        if not read_only:
            _recover_trace_shards(run_directory, connection)
        return store

    def close(self) -> None:
        self._connection.close()

    def trace_shards(self) -> list[dict]:
        """Return committed shard metadata whose on-disk checksum still verifies."""
        rows = self._connection.execute(
            "SELECT shard_id, relative_path, row_count, sha256 FROM trace_shards"
            " WHERE status = 'committed' ORDER BY shard_id"
        ).fetchall()
        result = []
        for shard_id, relative_path, row_count, checksum in rows:
            path = self.run_directory / relative_path
            if not path.is_file() or _payload_checksum(path) != checksum:
                raise ValueError(f"trace shard {relative_path} is missing or has an invalid checksum")
            result.append({"shard_id": shard_id, "relative_path": relative_path, "row_count": row_count,
                           "sha256": checksum})
        return result

    # writes

    def commit_batch(self, record: BatchRecord) -> str:
        """Atomically merge one complete batch. Returns "committed" or "duplicate_ignored"."""
        payload_checksum = batch_payload_sha256(record)
        connection = self._connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            status = self._scalar("SELECT status FROM runs")
            if status != "running":
                raise RunNotWritableError(f"run status is {status!r}; batches are accepted only while running")
            existing = connection.execute(
                "SELECT payload_sha256 FROM committed_batches WHERE batch_ordinal = ?", (record.batch_ordinal,)
            ).fetchone()
            if existing is not None:
                connection.execute("ROLLBACK")
                if existing[0] == payload_checksum:
                    return "duplicate_ignored"
                raise BatchConflictError(f"batch {record.batch_ordinal} already committed with a different payload")

            for bank_identifier in sorted(record.bank_accumulators):
                delta = record.bank_accumulators[bank_identifier]
                self._merge_bank(bank_identifier, delta, record.banks_quantization.get(bank_identifier))
            self._fault_point("after_bank_merge")

            for layer_index, opportunities in sorted(record.layer_opportunities.items()):
                current = self._scalar("SELECT opportunities FROM layer_stats WHERE layer_index = ?", (layer_index,))
                if current > (2**63 - 1) - opportunities:
                    raise OverflowError(f"int64 overflow in layer {layer_index} opportunities")
                connection.execute(
                    "UPDATE layer_stats SET opportunities = ? WHERE layer_index = ?",
                    (current + opportunities, layer_index),
                )
            connection.execute(
                "INSERT INTO committed_batches (batch_ordinal, payload_sha256, observation_row_count, sample_count)"
                " VALUES (?, ?, ?, ?)",
                (record.batch_ordinal, payload_checksum, record.observation_row_count, len(record.sample_ids)),
            )
            connection.execute("UPDATE runs SET last_committed_batch = ?", (record.batch_ordinal,))
            self._fault_point("before_commit")
            connection.execute("COMMIT")
            return "committed"
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    def finish(self, status: str, manifest_updates: dict) -> None:
        if status not in ("completed", "aborted", "failed"):
            raise ValueError(f"finish status must be completed, aborted or failed, got {status!r}")
        current = self._scalar("SELECT status FROM runs")
        if current != "running":
            raise RunNotWritableError(f"run already finished with status {current!r}")
        self._connection.execute("UPDATE runs SET status = ?", (status,))
        manifest = self.read_manifest()
        manifest.update(manifest_updates)
        manifest["status"] = status
        manifest["finished_at_utc"] = _utc_now_iso()
        _write_json_atomically(self.run_directory / MANIFEST_FILE_NAME, manifest)
        (self.run_directory / WRITER_LOCK_FILE_NAME).unlink(missing_ok=True)

    # reads

    def read_manifest(self) -> dict:
        with (self.run_directory / MANIFEST_FILE_NAME).open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def run_status(self) -> str:
        return self._scalar("SELECT status FROM runs")

    def committed_batch_count(self) -> int:
        return int(self._scalar("SELECT COUNT(*) FROM committed_batches"))

    def layer_opportunities(self) -> dict[int, int]:
        rows = self._connection.execute("SELECT layer_index, opportunities FROM layer_stats ORDER BY layer_index")
        return {int(layer): int(count) for layer, count in rows.fetchall()}

    def bank_rows(self) -> list[BankTopology]:
        rows = self._connection.execute(
            "SELECT bank_identifier, layer_index, bank_kind, expert_index, neuron_count FROM banks"
            " ORDER BY layer_index, bank_kind, expert_index"
        ).fetchall()
        return [
            BankTopology(
                bank_identifier=row[0],
                layer_index=int(row[1]),
                bank_kind=row[2],
                expert_index=None if row[3] is None else int(row[3]),
                neuron_count=int(row[4]),
            )
            for row in rows
        ]

    def read_bank_accumulator(self, bank_identifier: str) -> BankAccumulator:
        bank_row = self._connection.execute(
            "SELECT neuron_count, bank_opportunities, stage_capabilities_json, quantization_json"
            " FROM banks WHERE bank_identifier = ?",
            (bank_identifier,),
        ).fetchone()
        if bank_row is None:
            raise ValueError(f"unknown bank {bank_identifier!r}")
        neuron_count, bank_opportunities, capabilities_json, quantization_json = bank_row
        epsilon = float(self._scalar("SELECT epsilon FROM runs"))
        quantization = None if quantization_json is None else QuantizationSpec(**json.loads(quantization_json))
        optional_names = () if capabilities_json is None else tuple(json.loads(capabilities_json))
        columns = ", ".join(BASE_NEURON_COLUMNS + optional_names)
        rows = self._connection.execute(
            f"SELECT {columns} FROM neuron_stats WHERE bank_identifier = ? ORDER BY neuron_index",
            (bank_identifier,),
        ).fetchall()
        if len(rows) != neuron_count:
            raise ValueError(f"bank {bank_identifier} has {len(rows)} neuron rows, expected {neuron_count}")
        columns_by_name = {name: [row[index] for row in rows] for index, name in enumerate(BASE_NEURON_COLUMNS)}
        for offset, name in enumerate(optional_names):
            columns_by_name[name] = [row[len(BASE_NEURON_COLUMNS) + offset] for row in rows]

        def integer_array(name: str) -> np.ndarray:
            return np.array([int(value) for value in columns_by_name[name]], dtype=np.int64)

        def float_array(name: str) -> np.ndarray:
            return np.array(
                [np.nan if value is None else float(value) for value in columns_by_name[name]], dtype=np.float64
            )

        return BankAccumulator(
            bank_identifier=bank_identifier,
            neuron_count=int(neuron_count),
            epsilon=epsilon,
            quantization=quantization,
            bank_opportunities=int(bank_opportunities),
            **{name: integer_array(name) for name in INTEGER_FIELD_NAMES},
            **{name: float_array(name) for name in (*FLOAT_SUM_FIELD_NAMES, *MOMENT_FIELD_NAMES)},
            optional_counts={name: integer_array(name) for name in optional_names},
        )

    # internals

    def _merge_bank(
        self, bank_identifier: str, delta: BankAccumulator, quantization: QuantizationSpec | None
    ) -> None:
        capabilities = tuple(name for name in OPTIONAL_COUNT_NAMES if name in delta.optional_counts)
        capabilities_json = json.dumps(list(capabilities))
        quantization_json = None if quantization is None else json.dumps(quantization.to_dict(), sort_keys=True)
        stored = self._connection.execute(
            "SELECT stage_capabilities_json, quantization_json FROM banks WHERE bank_identifier = ?",
            (bank_identifier,),
        ).fetchone()
        if stored is None:
            raise ValueError(f"unknown bank {bank_identifier!r}")
        stored_capabilities, stored_quantization = stored
        if stored_capabilities is None:
            # First commit for this bank: its semantics are fixed now. Initial state equals an empty accumulator.
            self._connection.execute(
                "UPDATE banks SET stage_capabilities_json = ?, quantization_json = ? WHERE bank_identifier = ?",
                (capabilities_json, quantization_json, bank_identifier),
            )
            current = BankAccumulator.empty(
                bank_identifier,
                delta.neuron_count,
                self.run_epsilon(),
                quantization,
                capabilities,
            )
        else:
            if stored_capabilities != capabilities_json or stored_quantization != quantization_json:
                raise BatchConflictError(
                    f"bank {bank_identifier} stage capabilities or quantization changed within one run"
                )
            current = self.read_bank_accumulator(bank_identifier)
        merged = current.merge(delta)
        self._fault_point(f"after_merge:{bank_identifier}")
        self._connection.execute(
            "UPDATE banks SET bank_opportunities = ? WHERE bank_identifier = ?",
            (merged.bank_opportunities, bank_identifier),
        )
        self._write_neuron_rows(bank_identifier, merged)

    def _write_neuron_rows(self, bank_identifier: str, accumulator: BankAccumulator) -> None:
        optional_names = tuple(accumulator.optional_counts)
        column_names = (*BASE_NEURON_COLUMNS, *optional_names)
        assignments = ", ".join(f"{name} = ?" for name in column_names)
        parameter_rows = []
        for neuron_index in range(accumulator.neuron_count):
            values = []
            for name in BASE_NEURON_COLUMNS:
                raw = getattr(accumulator, name)[neuron_index]
                if name in MOMENT_FIELD_NAMES:
                    values.append(_float_or_none(float(raw)))
                elif name in FLOAT_SUM_FIELD_NAMES:
                    values.append(float(raw))
                else:
                    values.append(int(raw))
            for name in optional_names:
                values.append(int(accumulator.optional_counts[name][neuron_index]))
            values.extend([bank_identifier, neuron_index])
            parameter_rows.append(values)
        self._connection.executemany(
            f"UPDATE neuron_stats SET {assignments} WHERE bank_identifier = ? AND neuron_index = ?",
            parameter_rows,
        )

    def run_epsilon(self) -> float:
        return float(self._scalar("SELECT epsilon FROM runs"))

    def _fault_point(self, point: str) -> None:
        if self._fault_hook is not None:
            self._fault_hook(point)

    def _scalar(self, sql: str, parameters: tuple = ()):
        row = self._connection.execute(sql, parameters).fetchone()
        return None if row is None else row[0]
