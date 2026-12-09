"""O32 loss-mask visualizer: which tokens get loss, which are injected `<calc>` results, which are padding. [host]

Read-only. Takes token ids and the loss mask produced by train/stage3_dataset.py
(encode_conversation_with_bot_and_calc_mask, or sample_chat_batch), plus the injected-result spans
(half-open [start, end) index pairs) and the padding token id. Reports each token's role and any violation.

Roles: trainable_bot (mask > 0), injected_result (inside a given span), padding (pad id outside a span),
non_loss_context (mask 0 otherwise, e.g. the user turn).

`build_training_view_rows` mirrors train/stage3_dataset.py:sample_chat_batch for one example in one row
(input at position t, target token t+1, loss weight of the target). Tests check it against the real function.
Training uses one example per row (no packing), padded with token 2 and weight 0.
"""

from __future__ import annotations

from collections.abc import Sequence

PAD_TOKEN_ID = 2
END_TOKEN_ID = 5  # `<end>`: a bot-turn target with loss weight 1.0 in the training encoder
LEADING_SPACE_TOKEN_ID = 929  # standalone leading-space token; must not appear inside an injected result


def _validate_inputs(
    token_ids: Sequence[int],
    loss_mask: Sequence[float],
    injected_result_spans: Sequence[tuple[int, int]],
) -> None:
    if len(token_ids) != len(loss_mask):
        raise ValueError(f"token_ids and loss_mask must have the same length: {len(token_ids)} vs {len(loss_mask)}")
    for weight in loss_mask:
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError(f"loss_mask weights must be numeric; got {weight!r} (None means missing, not zero)")
    for start, end in injected_result_spans:
        if not (0 <= start < end <= len(token_ids)):
            raise ValueError(f"injected result span {(start, end)} is outside the sequence of length {len(token_ids)}")


def _injected_positions(injected_result_spans: Sequence[tuple[int, int]]) -> dict[int, int]:
    """Map each injected-result index to the start index of its span."""
    positions: dict[int, int] = {}
    for start, end in injected_result_spans:
        for index in range(start, end):
            positions[index] = start
    return positions


def view_loss_mask(
    token_ids: Sequence[int],
    loss_mask: Sequence[float],
    injected_result_spans: Sequence[tuple[int, int]] = (),
    pad_token_id: int = PAD_TOKEN_ID,
) -> list[dict]:
    """Return one row per token: index, token_id, role, gets_loss."""
    _validate_inputs(token_ids, loss_mask, injected_result_spans)
    injected = _injected_positions(injected_result_spans)
    rows = []
    for index, token_id in enumerate(token_ids):
        if index in injected:
            role = "injected_result"
        elif token_id == pad_token_id and loss_mask[index] == 0:
            role = "padding"
        elif loss_mask[index] > 0:
            role = "trainable_bot"
        else:
            role = "non_loss_context"
        rows.append({"index": index, "token_id": int(token_id), "role": role, "gets_loss": loss_mask[index] > 0})
    return rows


def check_loss_mask(
    token_ids: Sequence[int],
    loss_mask: Sequence[float],
    injected_result_spans: Sequence[tuple[int, int]] = (),
    pad_token_id: int = PAD_TOKEN_ID,
) -> list[dict]:
    """Return a list of violations (empty when the mask is clean).

    Every 929 inside ANY injected span is flagged, whatever its position in the span and whatever its weight.
    """
    _validate_inputs(token_ids, loss_mask, injected_result_spans)
    injected = _injected_positions(injected_result_spans)
    violations = []
    for index, token_id in enumerate(token_ids):
        if index in injected:
            if loss_mask[index] > 0:
                violations.append({"index": index, "kind": "injected_result_has_loss", "token_id": int(token_id)})
            if token_id == LEADING_SPACE_TOKEN_ID:
                violations.append(
                    {"index": index, "kind": "leading_space_token_in_injected_result", "token_id": int(token_id)}
                )
        elif token_id == pad_token_id and loss_mask[index] > 0:
            violations.append({"index": index, "kind": "padding_has_loss", "token_id": int(token_id)})
    return violations


def build_training_view_rows(
    token_ids: Sequence[int],
    loss_mask: Sequence[float],
    injected_result_spans: Sequence[tuple[int, int]] = (),
    *,
    seq_len: int,
    pad_token_id: int = PAD_TOKEN_ID,
) -> list[dict]:
    """One row per input position of a single trainer row, as sample_chat_batch lays it out.

    Position t: input = token t, target = token t+1, loss_weight = loss_mask[t+1], for t < min(seq_len, n-1).
    Positions past that are `ignored` padding (target = pad, weight 0): not zero-weight labels.
    A position inside the sequence whose target has weight 0 is a `zero_weight_label`.
    """
    _validate_inputs(token_ids, loss_mask, injected_result_spans)
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    roles = view_loss_mask(token_ids, loss_mask, injected_result_spans, pad_token_id=pad_token_id)
    number_of_real_positions = min(seq_len, len(token_ids) - 1)
    rows = []
    for position in range(seq_len):
        if position < number_of_real_positions:
            target_index = position + 1
            target_token_id = int(token_ids[target_index])
            weight = float(loss_mask[target_index])
            rows.append(
                {
                    "position": position,
                    "input_token_id": int(token_ids[position]),
                    "target_index": target_index,
                    "target_token_id": target_token_id,
                    "target_role": roles[target_index]["role"],
                    "loss_weight": weight,
                    "ignored": False,
                    "zero_weight_label": weight == 0.0,
                    "target_is_end_token": target_token_id == END_TOKEN_ID,
                    "sample_end": position == number_of_real_positions - 1,
                }
            )
        else:
            rows.append(
                {
                    "position": position,
                    "input_token_id": pad_token_id,
                    "target_index": None,
                    "target_token_id": pad_token_id,
                    "target_role": "padding",
                    "loss_weight": 0.0,
                    "ignored": True,
                    "zero_weight_label": False,
                    "target_is_end_token": False,
                    "sample_end": False,
                }
            )
    return rows


def reconstruct_weighted_loss(per_position_negative_log_likelihood: Sequence[float], loss_weights: Sequence[float]) -> float:
    """sum(nll * weight) / max(sum(weight), 1): the trainer's masked_cross_entropy_loss normalisation.

    The denominator is clamped at 1 exactly as in train/stage3_dataset.py, so all-zero weights give 0.0.
    """
    if len(per_position_negative_log_likelihood) != len(loss_weights):
        raise ValueError("nll and weights must have the same length")
    numerator = sum(float(nll) * float(weight) for nll, weight in zip(per_position_negative_log_likelihood, loss_weights))
    denominator = max(sum(float(weight) for weight in loss_weights), 1.0)
    return numerator / denominator


def render_loss_mask_table(
    rows: Sequence[dict],
    token_texts: Sequence[str] | None = None,
) -> str:
    """Plain-text table: index, role, gets_loss, token id, optional token text."""
    if token_texts is not None and len(token_texts) != len(rows):
        raise ValueError(f"token_texts must match rows: {len(token_texts)} vs {len(rows)}")
    lines = ["index  role              gets_loss  token_id  text"]
    for position, row in enumerate(rows):
        text = token_texts[position] if token_texts is not None else ""
        lines.append(f"{row['index']:>5}  {row['role']:<16}  {row['gets_loss']!s:<9}  {row['token_id']:>8}  {text}")
    return "\n".join(lines)
