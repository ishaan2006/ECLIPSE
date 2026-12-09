"""Observe activations and expert routing for a custom prompt on the Stage 3 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import sentencepiece as spm

DEFAULT_CHECKPOINT = Path("build/S3-T19b/student_best.pt")
DEFAULT_CONFIG = Path("train/configs/stage3_final.json")
DEFAULT_TOKENIZER = Path("datasets/stage3_tok_v1/tok_v1.model")
DEFAULT_OUT_DIR = Path("build/ffn_observatory/custom-prompt-run")


def observe_prompt(
    prompt: str,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    config: Path = DEFAULT_CONFIG,
    tokenizer_path: Path = DEFAULT_TOKENIZER,
    out_dir: Path = DEFAULT_OUT_DIR,
    serve: bool = False,
    port: int = 8000,
) -> None:
    if not checkpoint.exists():
        sys.exit(f"Checkpoint not found: {checkpoint}")
    if not config.exists():
        sys.exit(f"Config not found: {config}")
    if not tokenizer_path.exists():
        sys.exit(f"Tokenizer not found: {tokenizer_path}")

    # 1. Tokenize prompt
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    token_ids = sp.encode(prompt)
    pieces = [sp.id_to_piece(i) for i in token_ids]

    print("\n========================================================")
    print(f"  Prompt: {prompt!r}")
    print(f"  Length: {len(token_ids)} tokens")
    print("========================================================")
    print("Token decomposition:")
    for idx, (tid, piece) in enumerate(zip(token_ids, pieces)):
        print(f"  [{idx:02d}] Token {tid:4d} -> {piece!r}")

    # 2. Prepare inputs and provenance summary
    inputs_dir = Path("build/ffn_observatory/inputs")
    inputs_dir.mkdir(parents=True, exist_ok=True)
    input_jsonl = inputs_dir / "custom_prompt.jsonl"
    summary_json = inputs_dir / "custom_prompt.summary.json"

    with open(input_jsonl, "w") as f:
        f.write(json.dumps({"sample_id": "custom_prompt_0", "token_ids": token_ids, "group": "custom"}) + "\n")

    tok_bytes = tokenizer_path.read_bytes()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()

    with open(summary_json, "w") as f:
        json.dump(
            {
                "content_note": "custom user prompt",
                "conversations_path": "custom_prompt",
                "conversations_sha256": hashlib.sha256(input_jsonl.read_bytes()).hexdigest(),
                "counts": {
                    "conversations": 1,
                    "cut_to_window": 0,
                    "skipped_no_bot_tokens": 0,
                    "skipped_overlong": 0,
                    "written": 1,
                },
                "input_convention": "token_ids[:-1] as in train/stage3_dataset.py:sample_chat_batch",
                "max_seq_len": 128,
                "overlong_policy": "skip",
                "tokenizer_path": str(tokenizer_path),
                "tokenizer_sha256": tok_sha,
                "vocabulary_size": 1024,
            },
            f,
            indent=2,
        )

    # 3. Clean and collect
    if out_dir.exists():
        shutil.rmtree(out_dir)

    print("\nRunning model forward pass with FFN Observatory adapter...")
    cmd = [
        sys.executable,
        "-m",
        "tools.ffn_observatory",
        "collect",
        "--adapter",
        "stage3-sequence",
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--input",
        str(input_jsonl),
        "--input-provenance",
        str(summary_json),
        "--output",
        str(out_dir),
        "--device",
        "cpu",
        "--epsilon",
        "0",
        "--batch-size",
        "1",
    ]
    subprocess.run(cmd, check=True)

    # 4. Read results from SQLite and print summary
    db_path = out_dir / "stats.sqlite"
    if db_path.exists():
        con = sqlite3.connect(db_path)
        cur = con.cursor()

        print("\n========================================================")
        print("  Layer Router Dispatch (Tokens Routed Per Expert)")
        print("========================================================")
        banks = cur.execute(
            "SELECT layer_index, expert_index, bank_opportunities "
            "FROM banks WHERE bank_opportunities > 0 "
            "ORDER BY layer_index, expert_index"
        ).fetchall()

        layer_experts: dict[int, list[str]] = {}
        for layer_idx, exp_idx, opps in banks:
            layer_experts.setdefault(layer_idx, []).append(f"Expert {exp_idx}: {opps} tokens")

        for layer, exp_strs in layer_experts.items():
            print(f"  Layer {layer}: " + ", ".join(exp_strs))

        print("\n========================================================")
        print("  Top Active Neurons Across Banks")
        print("========================================================")
        top_neurons = cur.execute(
            """
            SELECT n.bank_identifier, n.neuron_index, n.activation_count, b.bank_opportunities
            FROM neuron_stats n
            JOIN banks b ON n.bank_identifier = b.bank_identifier
            WHERE n.activation_count > 0
            ORDER BY n.activation_count DESC
            LIMIT 10
            """
        ).fetchall()

        if top_neurons:
            print(f"  {'Bank':<18} {'Neuron':<8} {'Fired':<8} {'Rate':<8}")
            print("  " + "-" * 44)
            for bank_id, neuron_idx, count, opps in top_neurons:
                rate = (count / opps * 100) if opps > 0 else 0
                print(f"  {bank_id:<18} #{neuron_idx:<7} {count}/{opps:<6} {rate:5.1f}%")
        else:
            print("  (No neurons activated above zero threshold)")

    # 5. Generate chat response with calculator runtime injection if supported
    try:
        from reference.stage3_chat_runtime import encode_prompt_segments, generate_chat_reply
        from tools.measure_stage3_decode_modes import QatLogitAdapter

        adapter = QatLogitAdapter(checkpoint)
        prompt_ids = encode_prompt_segments(sp, ["<normal>", f"<user>{prompt}", "<bot>"])
        reply = generate_chat_reply(adapter, prompt_ids, sp)
        reply_text = sp.decode(reply.generated_token_ids)

        print("\n========================================================")
        print("  Model Chat Response (Generated Text)")
        print("========================================================")
        print(f"  Reply: {reply_text.strip()}")
        if reply.injections:
            for inj in reply.injections:
                print(f"  Calculator Injection: <calc>{inj['expression']}</calc> -> {inj['result_text']}")
    except (RuntimeError, ValueError, KeyError, OSError, TypeError, ImportError) as exc:
        print(f"  (Chat generation skipped: {exc})")

    print("\n========================================================")
    print("  View full interactive UI in browser:")
    print(f"  ./serve_demo.sh {out_dir}")
    print("========================================================\n")

    if serve:
        print(f"Starting server now on http://127.0.0.1:{port} ...")
        serve_cmd = [
            sys.executable,
            "-m",
            "tools.ffn_observatory",
            "serve",
            "--run",
            str(out_dir),
            "--port",
            str(port),
        ]
        subprocess.run(serve_cmd, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Observe activations for a custom text prompt.")
    parser.add_argument("prompt", type=str, help="Text prompt to tokenize and evaluate")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Model checkpoint path")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Model config path")
    parser.add_argument("--serve", action="store_true", help="Launch web UI viewer immediately")
    parser.add_argument("--port", type=int, default=8000, help="Web viewer port")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")

    args = parser.parse_args()
    observe_prompt(
        prompt=args.prompt,
        checkpoint=args.checkpoint,
        config=args.config,
        out_dir=args.out,
        serve=args.serve,
        port=args.port,
    )


if __name__ == "__main__":
    main()
