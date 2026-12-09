# E048: shipped decode mode for the Stage 3 integer runtime

Question: without touching weights, which runtime decode mode gives the most correct `<calc>` expressions from
the deployed integer model? Three choices are tested: a constraint on the tokens written inside `<calc>`, how
the prompt is encoded, and how the calculator result is injected after `</calc>`.

Setup: checkpoint `build/S3-T19b/student_best.pt`, the 133-row selection split only, greedy decoding through
`reference/stage3_chat_runtime.generate_chat_reply`. Backends: `int8` (integer reference, `[host-int]`),
`packed32` (S3-T21 grouped INT4 storage reconstructed to integer codes, `[host-int]`), `qat` (float model,
`[host]`, exploratory). The 150-row arithmetic eval, the probe split and the 45-conversation eval are not read.

Reproduce from the repository root (assets are read from the main checkout):

    python -m tools.measure_stage3_decode_modes --assets-root ~/TIG1 --backend int8 \
        --constraint numbers --prompt-encoding whole --injection keep929 \
        --output experiments/E048_deployed_decode_mode/runs/int8_numbers_whole_keep929.json
    python -m experiments.E048_deployed_decode_mode.analysis --assets-root ~/TIG1

One integer run takes about 5 minutes. `runs/` holds one file per combination with per-row model output; it
holds no dataset text. The `packed32` backend needs `compiler/pack_stage3_model.py` from the S3-T21 work.

Status: complete. Decision in `conclusions.md`; tables in `summary.md`.
