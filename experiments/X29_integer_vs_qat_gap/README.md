# X29: integer reference vs QAT forward, 133 selection rows

Question: what is the QAT-vs-integer paired accuracy gap, and does it open the E044 gate?

Producer of the two side files: `integer_parity_cli gap` needs a QAT file and an integer file, each a `run_header` (schema `ffn_integer_parity_side_v1`, provenance) plus `outcome` records. Nothing in the repo wrote these (the spec's INTGAP runner was never built; E044/gate.md said blocked). I added `tools/ffn_observatory/research/decode_run_to_parity_side_files.py` (test `tests/test_x29_decode_run_side_files.py`, doc `docs/ffn_observatory/X29_decode_run_side_files.md`), which converts two `tools.measure_stage3_decode_modes` runs into the side files. Decode mode for both sides: shipped (numbers constraint, whole prompt, keep929), the 133-row selection split only; the 150-row eval is not loaded.

Commands (repo root, `PYTHONPATH=$PWD`, assets from `/Users/ishaandixit/TIG1`):

    python -m tools.measure_stage3_decode_modes --assets-root /Users/ishaandixit/TIG1 --backend int8 --constraint numbers --prompt-encoding whole --injection keep929 --output build/x29/int8.json
    python -m tools.measure_stage3_decode_modes --assets-root /Users/ishaandixit/TIG1 --backend qat  --constraint numbers --prompt-encoding whole --injection keep929 --output build/x29/qat.json
    python -m tools.ffn_observatory.research.decode_run_to_parity_side_files --qat-run build/x29/qat.json --integer-run build/x29/int8.json --tokenizer datasets/stage3_tok_v1/tok_v1.model --out-directory build/x29/sides
    python -m tools.ffn_observatory.research.integer_parity_cli gap --qat build/x29/sides/qat.jsonl --integer build/x29/sides/integer.jsonl --expected-rows 133
    python experiments/X29_integer_vs_qat_gap/analysis.py

Gate (quoted): "Skip E044 if the gap is less than 3 rows. Run only when the gap is at least 3 rows" (experiments/E044_dust_polish/hypothesis.md); code: `e044_gate: run if signed QAT-minus-integer correct rows >= 3`.

Status: complete. See conclusions.md.
