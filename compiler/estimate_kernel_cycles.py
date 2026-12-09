"""P4-T02: predicted CPU cycles for the plain-C INT8 dense kernel on the calculator. Host only.

Model (linear, two fitted constants, all others measured):

    predicted_cycles = number_of_macs * cycles_per_multiply_accumulate_plain_c
                     + number_of_outputs * cycles_per_output_requantization_plain_c
                     + number_of_archived_8bit_weight_reads * cycles_extra_per_archived_8bit_read

Constant sources ([CEmu-standin-rom], see agent_state/FACTS.md and experiments/):
- cycles_per_multiply_accumulate_plain_c = loop iteration (E002 loop1000 106250 / 1000)
  + 8x8 multiply call (E002 mul8_1000 minus loop) + 24-bit add (E002 add24_1000 minus loop) = 618.6.
- cycles_per_output_requantization_plain_c = fitted on E006 rung 1 (one 3-layer MLP inference,
  13485088 cycles, 21120 MACs, 138 outputs). Fitted on that one point only.
- cycles_extra_per_archived_8bit_read = 5 (E003 and E004: 81920 extra cycles over 16384 reads).

Held-out check (not used for any constant): E004 one dense layer 256 -> 64 (16384 MACs, 64 outputs),
9628266 cycles with weights in RAM and 9710186 with weights in archived flash. See tests/test_estimate_kernel_cycles.py.

Not modelled: the MLT assembly kernel (rung 3), the zero-point kernel (rung 2), flash cache hits and misses,
and VRAM. Those need their own measurements before they can be predicted (YAGNI until P4-T08 needs them).
"""

CYCLES_PER_MULTIPLY_ACCUMULATE_PLAIN_C = 618.622
CYCLES_PER_OUTPUT_REQUANTIZATION_PLAIN_C = 3041.966
CYCLES_EXTRA_PER_ARCHIVED_8BIT_READ = 5.0


def predict_dense_int8_layer_cycles_plain_c(
    number_of_input_features: int,
    number_of_output_features: int,
    weights_are_in_archived_flash: bool,
) -> float:
    """Return the predicted kernel cycles for one dense INT8 layer computed by the plain C kernel."""
    for argument_name, argument_value in (
        ("number_of_input_features", number_of_input_features),
        ("number_of_output_features", number_of_output_features),
    ):
        if not isinstance(argument_value, int) or argument_value <= 0:
            raise ValueError(f"{argument_name} must be a positive integer, got {argument_value!r}")
    number_of_macs = number_of_input_features * number_of_output_features
    predicted_cycles = (
        number_of_macs * CYCLES_PER_MULTIPLY_ACCUMULATE_PLAIN_C
        + number_of_output_features * CYCLES_PER_OUTPUT_REQUANTIZATION_PLAIN_C
    )
    if weights_are_in_archived_flash:
        predicted_cycles += number_of_macs * CYCLES_EXTRA_PER_ARCHIVED_8BIT_READ
    return predicted_cycles


def predict_dense_int8_network_cycles_plain_c(
    layer_shapes_input_then_output_features: list[tuple[int, int]],
    weights_are_in_archived_flash: bool,
) -> float:
    """Sum the per-layer predictions for a list of (inputs, outputs) pairs."""
    if not layer_shapes_input_then_output_features:
        raise ValueError("at least one layer shape is required")
    return sum(
        predict_dense_int8_layer_cycles_plain_c(inputs, outputs, weights_are_in_archived_flash)
        for inputs, outputs in layer_shapes_input_then_output_features
    )

# E035 measured medians for one 256x256 ternary layer under [CEmu-standin-rom].
# These are Timer 2 32 kHz ticks, not 48 MHz CPU cycles. The lookup prototypes compile from C;
# the baseline calls the existing MLT assembly routine.
STAGE3_E035_MEDIAN_TICKS_32K = {
    "bit_plane": 29_261,
    "byte_5_trit": 183_738,
    "byte_4_trit": 101_747,
    "active_skip": 15_809,
    "mlt_int8": 5_816,
}


def measured_stage3_kernel_cost_ticks_32k(kernel_name: str, input_features: int = 256, output_features: int = 256) -> int:
    """Return the E035 measured CEmu cost for the only measured 256x256 layer shape."""
    if (input_features, output_features) != (256, 256):
        raise ValueError("E035 timing only covers a 256x256 matrix")
    try:
        return STAGE3_E035_MEDIAN_TICKS_32K[kernel_name]
    except KeyError as error:
        raise ValueError(f"unknown Stage 3 kernel {kernel_name!r}") from error


def estimate_stage3_architecture_ticks_32k_per_token(
    *,
    num_layers: int = 6,
    attention_layers: int = 1,
    width: int = 256,
    kv_dim: int = 64,
    expert_hidden: int = 256,
    active_top_k: int = 32,
    expert_count: int = 4,
    class_factored_head: bool = True,
    window_tokens: int = 64,
) -> float:
    """Estimate per-token Timer-2 32kHz ticks for a Stage 3 configuration using E035 MLT INT8 costs.

    Scales linearly with MAC count from the E035 measured 256x256 MLT INT8 median (5,816 ticks for
    65,536 MACs = 0.088745 ticks/MAC) plus causal attention KV dot-product / weighted-sum overhead.
    """
    if not (0 <= attention_layers <= num_layers):
        raise ValueError("attention_layers must be between 0 and num_layers")
    ticks_per_mac = STAGE3_E035_MEDIAN_TICKS_32K["mlt_int8"] / float(256 * 256)
    recurrent_layers = num_layers - attention_layers

    # minGRU layer: gate (width x width) + candidate (width x width)
    mingru_macs = 2 * width * width
    # Attention layer: Q (width x kv_dim) + K (width x kv_dim) + V (width x kv_dim) + O (kv_dim x width) + 2 * window * kv_dim
    attn_macs = 4 * width * kv_dim + 2 * window_tokens * kv_dim
    # Routed expert MLP: router (width x expert_count) + up (width x expert_hidden) + down (active_top_k x width)
    mlp_macs = width * expert_count + width * expert_hidden + active_top_k * width

    layer_macs = (
        recurrent_layers * (mingru_macs + mlp_macs)
        + attention_layers * (attn_macs + mlp_macs)
    )
    # Output head: 32 class rows + 32 token rows (64 x width) vs dense 1024 x width
    head_rows = 64 if class_factored_head else 1024
    head_macs = head_rows * width
    # Requantization + LUT + histogram overhead (~180 ticks per layer)
    non_matmul_ticks = num_layers * 180.0
    return float((layer_macs + head_macs) * ticks_per_mac + non_matmul_ticks)



# ---- Stage 3 estimate rebased on the optimized kernels (2026-11-17) -----------------------------------------------------------
# K1 timed one pass over the real exported layers on OS 5.8.2 in CEmu: gate 256x256, k_proj 64x256, o_proj 256x64 and the
# 1024x256 head, 360,448 MACs in total, 1,600 output rows, bit exact. The seed (the E006/E035 MLT inner loop) took 36,322
# ticks. These are CEmu Timer 2 32 kHz ticks, not calculator measurements. K6 times top-32 selection over 6 vectors of 256
# (one per layer): seed 10,154 ticks, best 363. K5 (requantization divisions) went from 3,418 to 2,442 ticks; how many
# divisions one timed pass covers is not documented here, so the estimate charges it once per token as a worst case.
K1_PASS_MACS = 65_536 + 16_384 + 16_384 + 262_144
K1_SEED_TICKS = 36_322
K1_BEST_COMMITTED_TICKS = 10_330  # best_opus_iter8.c, commit d2c5f77
K1_BEST_FOLLOWUP_TICKS = 9_778  # followup_results.csv iteration 7, not yet committed
K5_BEST_TICKS = 2_442
K6_TOP32_SEED_TICKS = 10_154
K6_TOP32_BEST_TICKS = 363


def estimate_stage3_ticks_32k_per_token_rebased(*, k1_ticks: int = K1_BEST_COMMITTED_TICKS, include_k5: bool = True, num_layers: int = 6,
                                                attention_layers: int = 1, width: int = 256, kv_dim: int = 64, expert_hidden: int = 256,
                                                active_top_k: int = 32, expert_count: int = 4, window_tokens: int = 64) -> dict:
    """Per-token estimate using the K1 measured ticks per MAC, plus K6 top-32 and K5 divisions. Returns the parts.

    The MAC count is the one the older estimator uses (class-factored head); only the cost per MAC, the top-32 cost and
    the divisions are new. The old per-layer overhead (180 ticks) stays, as a conservative stand-in for lookups and histograms.
    """
    ticks_per_mac = k1_ticks / float(K1_PASS_MACS)
    recurrent = num_layers - attention_layers
    mlp = width * expert_count + width * expert_hidden + active_top_k * width
    macs = recurrent * (2 * width * width + mlp) + attention_layers * (4 * width * kv_dim + 2 * window_tokens * kv_dim + mlp) + 64 * width
    parts = {"matrix_multiplies": macs * ticks_per_mac, "top32": float(K6_TOP32_BEST_TICKS) * num_layers / 6.0,
             "divisions": float(K5_BEST_TICKS) if include_k5 else 0.0, "other_overhead": num_layers * 180.0}
    parts["total"] = sum(parts.values())
    parts["macs"] = float(macs)
    parts["ticks_per_mac"] = ticks_per_mac
    return parts


# R44 estimator revision. Bump on any change to a constant, formula, unit, or label in this file or in
# tools/ffn_observatory/research/kernel_cycles.py. Every report and CSV row carries it.
ESTIMATOR_REVISION = "r44-kernel-cycles-rev1"
# Predictions from fitted or derived constants are estimates. Values read from a measured CEmu table are
# labelled with the stand-in ROM source instead; they are still not calculator measurements.
ESTIMATE_LABEL = "[ESTIMATE]"
MEASURED_TABLE_LABEL = "[CEmu-standin-rom]"
