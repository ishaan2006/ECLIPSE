"""Command-line interface: ``python -m tools.ffn_observatory {collect,inspect,export,serve}``.

Run from the repository root with the repository virtual environment, e.g.:

    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect \
        --adapter stage3-sequence --config CONFIG.json --checkpoint STATE.pt --input RECORDS.jsonl \
        --device cpu --epsilon 0 --output build/ffn_observatory/my-run

``inspect`` and ``export`` read saved runs only; they never need the model, checkpoint, or corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.ffn_observatory.adapters import stage3_sequence
from tools.ffn_observatory.bundle import (
    create_bundle,
    export_bundle_from_spec,
    inspect_bundle,
    unpack_bundle,
    validate_bundle,
)
from tools.ffn_observatory.compare import compare_runs
from tools.ffn_observatory.export import bank_neuron_records, export_csv, find_bank
from tools.ffn_observatory.runner import collect_stage3_run, sha256_file
from tools.ffn_observatory.storage import (
    DATABASE_FILE_NAME,
    MANIFEST_FILE_NAME,
    RunStore,
    reconcile_interrupted_run,
)
from tools.ffn_observatory.verify import verify_run

ADAPTERS = {stage3_sequence.ADAPTER_ID: collect_stage3_run}


def _rate_text(value: float | None) -> str:
    return "not observed" if value is None else f"{100.0 * value:.2f}%"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.ffn_observatory", description=__doc__.split("\n")[0])
    subcommands = parser.add_subparsers(dest="command", required=True)

    collect = subcommands.add_parser("collect", help="run a model over explicit inputs and save aggregates")
    collect.add_argument("--adapter", required=True, choices=sorted(ADAPTERS))
    collect.add_argument("--config", required=True, type=Path)
    collect.add_argument("--checkpoint", required=True, type=Path)
    collect.add_argument("--input", required=True, type=Path, help="JSONL: sample_id, token_ids, optional group")
    collect.add_argument("--output", required=True, type=Path, help="new run directory; existing paths are refused")
    collect.add_argument("--device", default="cpu")
    collect.add_argument("--epsilon", type=float, default=0.0)
    collect.add_argument("--batch-size", type=int, default=8)
    collect.add_argument("--max-samples", type=int, default=None, help="observe only the first N input records")
    collect.add_argument("--max-tokens", type=int, default=None, help="observe at most N token positions")
    collect.add_argument("--pad-token-id", type=int, default=0)
    collect.add_argument("--input-provenance", required=True, type=Path,
                         help="JSON: tokenizer_sha256 (e.g. the prepare summary) or external_token_ids with vocabulary_provenance")
    collect.add_argument("--parent-run", type=Path, default=None,
                         help="restart link: an aborted, failed or interrupted run this run continues from")

    inspect = subcommands.add_parser("inspect", help="print one bank's neurons from a saved run")
    inspect.add_argument("--run", required=True, type=Path)
    inspect.add_argument("--bank", required=True, help="bank identifier such as layer:2/routed:1")
    inspect.add_argument("--limit", type=int, default=32, help="maximum neurons to print")

    verify = subcommands.add_parser("verify", help="check persisted invariants of a saved run (read-only)")
    verify.add_argument("--run", required=True, type=Path)

    export = subcommands.add_parser("export", help="write every neuron of every bank to CSV")
    export.add_argument("--run", required=True, type=Path)
    export.add_argument("--format", required=True, choices=["csv"])
    export.add_argument("--output", required=True, type=Path)

    compare = subcommands.add_parser("compare", help="compare two saved runs bank by bank (read-only)")
    compare.add_argument("--left", required=True, type=Path, help="saved run directory")
    compare.add_argument("--right", required=True, type=Path, help="saved run directory")

    bundle = subcommands.add_parser("bundle", help="create, validate or unpack an investigation bundle")
    bundle_commands = bundle.add_subparsers(dest="bundle_command", required=True)
    bundle_create = bundle_commands.add_parser("create", help="bundle a saved run's manifest and aggregate database")
    bundle_create.add_argument("--run", required=True, type=Path, help="saved run directory")
    bundle_create.add_argument("--output", required=True, type=Path, help="new .zip path or new directory")
    bundle_validate = bundle_commands.add_parser("validate", help="check schema, member set and SHA-256 (read-only)")
    bundle_validate.add_argument("--bundle", required=True, type=Path)
    bundle_unpack = bundle_commands.add_parser("unpack", help="validate, then extract into a NEW directory")
    bundle_unpack.add_argument("--bundle", required=True, type=Path)
    bundle_unpack.add_argument("--destination", required=True, type=Path)

    bundle_export = bundle_commands.add_parser("export", help="export an investigation bundle from a spec JSON file")
    bundle_export.add_argument("--spec", required=True, type=Path, help="investigation spec JSON")
    bundle_export.add_argument("--output", required=True, type=Path, help="new .zip or directory path")
    bundle_export.add_argument("--portable", action="store_true", help="include portable databases/assets")
    bundle_export.add_argument("--allow-checkpoints", action="store_true", help="explicitly permit model weights/checkpoints")
    bundle_export.add_argument("--allow-raw-text", action="store_true", help="explicitly permit raw text/corpus")
    bundle_export.add_argument("--explicit-inclusion", type=Path, default=None, help="JSON file with explicit inclusion configuration")

    bundle_inspect = bundle_commands.add_parser("inspect", help="inspect a bundle's verified manifest and assets")
    bundle_inspect.add_argument("--input", required=True, type=Path, help="path to .zip or directory bundle")

    serve = subcommands.add_parser("serve", help="serve saved runs through a local read-only HTTP API")
    serve.add_argument("--run", required=True, type=Path, help="run directory or directory containing run directories")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _run_collect(arguments: argparse.Namespace) -> int:
    print(
        f"collect adapter={arguments.adapter} label=[host] device={arguments.device} scope=corpus_positions "
        f"epsilon={arguments.epsilon} trace=off output={arguments.output}"
        + (f" parent_run={arguments.parent_run}" if arguments.parent_run else "")
    )
    summary = ADAPTERS[arguments.adapter](
        config_path=arguments.config,
        checkpoint_path=arguments.checkpoint,
        input_path=arguments.input,
        output_directory=arguments.output,
        device=arguments.device,
        epsilon=arguments.epsilon,
        batch_size=arguments.batch_size,
        pad_token_id=arguments.pad_token_id,
        parent_run=arguments.parent_run,
        input_provenance=arguments.input_provenance,
        max_samples=arguments.max_samples,
        max_tokens=arguments.max_tokens,
    )
    print(
        f"completed status={summary.status} committed_batches={summary.committed_batches} "
        f"observation_rows={summary.observation_rows} duration_seconds={summary.duration_seconds:.2f} "
        f"output={summary.run_directory}"
    )
    print("not supported by this adapter: " + ", ".join(summary.missing_capabilities))
    for layer_index, opportunities in sorted(summary.layer_opportunities.items()):
        print(f"  layer {layer_index}: layer_opportunities={opportunities}")
    return 0


def _run_inspect(arguments: argparse.Namespace) -> int:
    reconcile_interrupted_run(arguments.run)  # a dead writer is reported as interrupted, not running
    store = RunStore.open(arguments.run)
    try:
        manifest = store.read_manifest()
        bank = find_bank(store, arguments.bank)
        records = bank_neuron_records(store, bank, manifest)
        layer_opportunities = store.layer_opportunities()[bank.layer_index]
        print(
            f"run={manifest['run_id']} status={store.run_status()} label={manifest['result_label']} "
            f"scope={manifest['scope']} epsilon={manifest['epsilon']}"
        )
        print(
            f"bank={bank.bank_identifier} width={bank.neuron_count} bank_opportunities={records[0]['bank_opportunities']}"
            f" layer_opportunities={layer_opportunities} committed_batches={store.committed_batch_count()}"
        )
        print(f"{'neuron':>6} {'activations':>12} {'conditional':>14} {'global':>12} {'finite':>8} {'zeros':>8}")
        if arguments.limit < 0:
            raise ValueError("--limit must be nonnegative")
        for record in records[: arguments.limit]:
            print(
                f"{record['neuron_index']:>6} {record['activation_count']:>12} "
                f"{_rate_text(record['conditional_rate']):>14} {_rate_text(record['global_rate']):>12} "
                f"{record['finite_count']:>8} {record['zero_count']:>8}"
            )
        if len(records) > arguments.limit:
            print(f"... {len(records) - arguments.limit} more neurons; use export for all rows")
        return 0
    finally:
        store.close()


def _run_verify(arguments: argparse.Namespace) -> int:
    result = verify_run(arguments.run)
    print(
        f"run={result['run_id']} status={result['status']} label={result['result_label']} "
        f"checks={result['checks']} violations={len(result['violations'])}"
    )
    for violation in result["violations"]:
        print(f"  VIOLATION: {violation}")
    return 0 if not result["violations"] else 1


def _run_export(arguments: argparse.Namespace) -> int:
    rows = export_csv(arguments.run, arguments.output)
    print(f"exported rows={rows} format=csv output={arguments.output}")
    return 0


def _run_compare(arguments: argparse.Namespace) -> int:
    result = compare_runs(arguments.left, arguments.right)
    compatibility = result["compatibility"]
    print(
        f"compared left={result['source_run_ids'][0]} right={result['source_run_ids'][1]} "
        f"compatible={compatibility['compatible']} controlled={result['controlled_comparison']} "
        f"banks={len(result['banks'])} semantic_mismatches={len(compatibility['semantic_mismatches'])} "
        f"mismatched_banks={len(compatibility['mismatched_banks'])}"
    )
    return 0


def _run_bundle(arguments: argparse.Namespace) -> int:
    if arguments.bundle_command == "create":
        run_directory = arguments.run
        manifest = json.loads((run_directory / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
        fingerprint = sha256_file(run_directory / MANIFEST_FILE_NAME)
        specification = {
            "source_runs": [{"run_id": manifest["run_id"], "fingerprint": fingerprint, "status": manifest["status"]}],
            "result_label": manifest["result_label"],
        }
        assets = {
            f"run/{MANIFEST_FILE_NAME}": run_directory / MANIFEST_FILE_NAME,
            f"run/{DATABASE_FILE_NAME}": run_directory / DATABASE_FILE_NAME,
        }
        destination = create_bundle(specification, arguments.output, assets=assets, bundle_type="reopenable")
        print(f"bundle created type=reopenable run_id={manifest['run_id']} output={destination}")
        return 0
    if arguments.bundle_command == "validate":
        manifest = validate_bundle(arguments.bundle)
        print(f"bundle valid type={manifest['bundle_type']} assets={len(manifest['assets'])} "
              f"source_runs={len(manifest['source_runs'])}")
        return 0
    if arguments.bundle_command == "export":
        inclusion_config = None
        if arguments.explicit_inclusion:
            inclusion_config = json.loads(arguments.explicit_inclusion.read_text(encoding="utf-8"))
        elif arguments.allow_checkpoints or arguments.allow_raw_text:
            inclusion_config = {
                "allow_checkpoints": arguments.allow_checkpoints,
                "allow_raw_text": arguments.allow_raw_text,
            }
        destination = export_bundle_from_spec(
            arguments.spec,
            arguments.output,
            portable=arguments.portable,
            explicit_inclusion=inclusion_config,
        )
        print(f"bundle exported output={destination}")
        return 0
    if arguments.bundle_command == "inspect":
        info = inspect_bundle(arguments.input)
        print(
            f"bundle inspected type={info['bundle_type']} schema={info['schema_version']} "
            f"runs={len(info['source_runs'])} assets={info['assets_count']}"
        )
        if info.get("aligned_comparisons"):
            print(f"  aligned_comparisons: {len(info['aligned_comparisons'])} comparison(s)")
        if info.get("notes"):
            print(f"  notes: {info['notes']}")
        return 0
    target = unpack_bundle(arguments.bundle, arguments.destination)
    print(f"bundle unpacked destination={target}")
    return 0


def _run_serve(arguments: argparse.Namespace) -> int:
    from tools.ffn_observatory.server import create_server

    try:
        server = create_server(arguments.run, port=arguments.port)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise RuntimeError(
            f"cannot listen on 127.0.0.1:{arguments.port} ({error.strerror or error}); choose another --port"
        ) from error
    print(f"serving read-only runs from {arguments.run} at http://127.0.0.1:{arguments.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    handlers = {
        "collect": _run_collect,
        "inspect": _run_inspect,
        "export": _run_export,
        "verify": _run_verify,
        "serve": _run_serve,
        "compare": _run_compare,
        "bundle": _run_bundle,
    }
    try:
        return handlers[arguments.command](arguments)
    except Exception as error:  # noqa: BLE001 - the CLI maps all runtime failures to its documented code 2.
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
