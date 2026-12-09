"""Stage 3 chat tokenization, bot-turn loss masking, `<calc>` result masking, and evaluation helpers."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from reference.stage3_calc_evaluator import CalcSyntaxError, evaluate_expression, evaluate_expression_or_error
from reference.stage3_tool_runtime import CALC_CALL_RE, split_calc_spans  # noqa: F401  (shared with the evaluator)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER_PATH = REPOSITORY_ROOT / "datasets/stage3_tok_v1/tok_v1.model"
CALC_SPAN_RE = re.compile(r"(<calc>([^<]*)</calc>)(ERR|-?\d+)")
END_TOKEN_ID = 5
CALC_OPEN_ID = 6
CALC_CLOSE_ID = 7
STE_TOKEN_ID = 8
NORMAL_TOKEN_ID = 9
LEADING_SPACE_TOKEN_ID = 929


@dataclass(frozen=True)
class EncodedChatExample:
    token_ids: tuple[int, ...]
    loss_mask: tuple[float, ...]  # 1.0 where target token at index t is a bot token (not <calc> result), else 0.0
    style: str
    category: str
    raw_conversation: dict[str, Any]


def encode_conversation_with_bot_and_calc_mask(
    conversation: dict[str, Any],
    processor: spm.SentencePieceProcessor,
) -> EncodedChatExample:
    """Encode a conversation into `tok_v1` IDs and a target mask aligned with `token_ids`.

    `loss_mask[i] == 1.0` means token `token_ids[i]` is inside a bot turn (including `<end>`) and
    is NOT an injected `<calc>` result digit/ERR token.
    """
    token_ids: list[int] = []
    loss_mask: list[float] = []

    def append_segment(text: str, *, is_bot_trainable: bool) -> None:
        if not text:
            return
        ids = processor.encode(text, out_type=int)
        token_ids.extend(ids)
        loss_mask.extend([1.0 if is_bot_trainable else 0.0] * len(ids))

    active_style = conversation["style"]
    append_segment("<ste>" if active_style == "ste" else "<normal>", is_bot_trainable=False)
    style_change_pending = False
    previous_result = None  # last tool result in the conversation, for ans

    for turn in conversation["turns"]:
        if turn["role"] == "user":
            append_segment(f"<user>{turn['text']}", is_bot_trainable=False)
            if turn.get("style_after") in ("ste", "normal"):
                active_style = turn["style_after"]
                style_change_pending = True
        else:
            if style_change_pending:
                append_segment("<ste>" if active_style == "ste" else "<normal>", is_bot_trainable=False)
                style_change_pending = False
            append_segment("<bot>", is_bot_trainable=False)
            text = turn["text"]
            pieces, rest, previous_result = split_calc_spans(text, previous_result)
            for before, calc_call, calc_result in pieces:
                if before:
                    append_segment(before, is_bot_trainable=True)
                append_segment(calc_call, is_bot_trainable=True)
                if calc_result:
                    append_segment(calc_result, is_bot_trainable=False)  # injected by the runtime: zero loss
            if rest:
                append_segment(rest, is_bot_trainable=True)
            append_segment("<end>", is_bot_trainable=True)

    return EncodedChatExample(
        token_ids=tuple(token_ids),
        loss_mask=tuple(loss_mask),
        style=str(conversation["style"]),
        category=str(conversation.get("category", "general")),
        raw_conversation=conversation,
    )


def load_encoded_chat_jsonl(
    jsonl_path: Path,
    processor: spm.SentencePieceProcessor,
    max_seq_len: int = 128,
) -> list[EncodedChatExample]:
    resolved = jsonl_path.resolve()
    stat = resolved.stat()
    cache_key = hashlib.sha256(
        f"{jsonl_path.name}|{stat.st_size}|{max_seq_len}".encode()
    ).hexdigest()[:16]
    cache_path = REPOSITORY_ROOT / "build" / "cache" / f"chat_{cache_key}.pkl"
    if cache_path.is_file():
        try:
            with cache_path.open("rb") as handle:
                return pickle.load(handle)
        except (OSError, EOFError, pickle.UnpicklingError):
            pass

    examples: list[EncodedChatExample] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            encoded = encode_conversation_with_bot_and_calc_mask(row, processor)
            if len(encoded.token_ids) > max_seq_len + 1:
                encoded = EncodedChatExample(
                    token_ids=encoded.token_ids[: max_seq_len + 1],
                    loss_mask=encoded.loss_mask[: max_seq_len + 1],
                    style=encoded.style,
                    category=encoded.category,
                    raw_conversation=encoded.raw_conversation,
                )
            if sum(encoded.loss_mask[1:]) > 0:
                examples.append(encoded)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as handle:
            pickle.dump(examples, handle, protocol=pickle.HIGHEST_PROTOCOL)
    except OSError:
        pass
    return examples


_CHAT_BATCH_STAGED_CACHE: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]] = {}

_CATEGORY_SAMPLE_WEIGHTS: dict[str, int] = {
    "quadratic_word": 5,
    "system_word": 6,
    "oos_other": 6,
    "fact_question": 8,
    "oos_math": 4,
    "missing_input": 4,
    "tool_error": 4,
    "evaluate_word": 4,
    "convert_word": 3,
    "distractor_word": 3,
    "linear_word": 3,
    "arithmetic_word": 3,
    "followup": 3,
    "mixed_turn": 2,
}


def sample_chat_batch(
    examples: list[EncodedChatExample],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(inputs [B, T], targets [B, T], target_mask [B, T])` padded with token 2 (`</s>`) and mask 0."""
    cache_key = (id(examples), len(examples), seq_len, str(device))
    staged = _CHAT_BATCH_STAGED_CACHE.get(cache_key)
    if staged is None:
        n = len(examples)
        inputs_np = np.full((n, seq_len), 2, dtype=np.int64)
        targets_np = np.full((n, seq_len), 2, dtype=np.int64)
        masks_np = np.zeros((n, seq_len), dtype=np.float32)
        pool: list[int] = []
        for idx, ex in enumerate(examples):
            t_len = min(seq_len, len(ex.token_ids) - 1)
            if t_len <= 0:
                continue
            inputs_np[idx, :t_len] = ex.token_ids[:t_len]
            targets_np[idx, :t_len] = ex.token_ids[1 : t_len + 1]
            masks_np[idx, :t_len] = ex.loss_mask[1 : t_len + 1]
            w = _CATEGORY_SAMPLE_WEIGHTS.get(ex.category, 1)
            pool.extend([idx] * w)
        pool_np = np.asarray(pool if pool else list(range(n)), dtype=np.int64)
        staged = (
            torch.from_numpy(inputs_np).to(device),
            torch.from_numpy(targets_np).to(device),
            torch.from_numpy(masks_np).to(device),
            pool_np,
        )
        if len(_CHAT_BATCH_STAGED_CACHE) >= 8:
            _CHAT_BATCH_STAGED_CACHE.clear()
        _CHAT_BATCH_STAGED_CACHE[cache_key] = staged

    inp_all, tgt_all, msk_all, pool_np = staged
    draw = rng.integers(0, len(pool_np), size=batch_size)
    indices = pool_np[draw]
    idx_t = torch.from_numpy(indices).to(device)
    return inp_all.index_select(0, idx_t), tgt_all.index_select(0, idx_t), msk_all.index_select(0, idx_t)


def sample_story_batch(
    story_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    starts = rng.integers(0, story_tokens.size - seq_len - 1, size=batch_size)
    idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
    windows = story_tokens[idx].astype(np.int64)
    inputs = torch.from_numpy(np.ascontiguousarray(windows[:, :-1])).to(device)
    targets = torch.from_numpy(np.ascontiguousarray(windows[:, 1:])).to(device)
    masks = torch.ones((batch_size, seq_len), dtype=torch.float32, device=device)
    return inputs, targets, masks


def masked_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    denom = mask.sum().clamp_min(1.0)
    return (per_token * mask).sum() / denom


@torch.no_grad()
def evaluate_bot_token_loss(
    model: torch.nn.Module,
    examples: list[EncodedChatExample],
    seq_len: int,
    device: str,
) -> float:
    model.eval()
    pad_token_id = 2
    batch_size = 64
    items = []
    for ex in examples:
        t_len = min(seq_len, len(ex.token_ids) - 1)
        if t_len > 0:
            items.append((t_len, ex))
    items.sort(key=lambda p: p[0])
    try:
        with torch.inference_mode():
            total_nll = torch.zeros((), dtype=torch.float32, device=device)
            total_tokens = torch.zeros((), dtype=torch.float32, device=device)
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                max_len = chunk[-1][0]
                n = len(chunk)
                tok = torch.full((n, max_len + 1), pad_token_id, dtype=torch.long)
                msk = torch.zeros((n, max_len), dtype=torch.float32)
                for i, (t_len, ex) in enumerate(chunk):
                    tok[i, : t_len + 1] = torch.tensor(ex.token_ids[: t_len + 1], dtype=torch.long)
                    msk[i, :t_len] = torch.tensor(ex.loss_mask[1 : t_len + 1], dtype=torch.float32)
                tok = tok.to(device)
                msk = msk.to(device)
                logits = model(tok[:, :max_len].contiguous())
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), tok[:, 1:].reshape(-1), reduction="none"
                )
                total_nll += (per_tok * msk.reshape(-1)).sum()
                total_tokens += msk.sum()
            nll_value = float(total_nll.item())
            token_value = float(total_tokens.item())
    finally:
        model.train()
    return nll_value / max(1.0, token_value)


@torch.no_grad()
def evaluate_story_validation_loss(
    model: torch.nn.Module,
    valid_tokens: np.ndarray,
    seq_len: int = 128,
    batch_size: int = 32,
    num_batches: int = 16,
    device: str = "mps",
) -> float:
    rng = np.random.default_rng(1234)
    model.eval()
    losses = []
    for _ in range(num_batches):
        inp, tgt, msk = sample_story_batch(valid_tokens, batch_size, seq_len, rng, device)
        logits = model(inp)
        losses.append(float(masked_cross_entropy_loss(logits, tgt, msk).item()))
    model.train()
    return float(np.mean(losses))


def build_prompt_before_last_bot_turn(
    conversation: dict[str, Any],
    processor: spm.SentencePieceProcessor,
) -> tuple[list[int], str]:
    """Return `(prompt_token_ids_ending_with_<bot>, gold_last_bot_text)`."""
    turns = conversation["turns"]
    last_bot_idx = max(i for i, t in enumerate(turns) if t["role"] == "bot")
    prefix_turns = turns[:last_bot_idx]
    active_style = conversation["style"]
    chunks = ["<ste>" if active_style == "ste" else "<normal>"]
    style_change_pending = False
    for turn in prefix_turns:
        if turn["role"] == "user":
            chunks.append(f"<user>{turn['text']}")
            if turn.get("style_after") in ("ste", "normal"):
                active_style = turn["style_after"]
                style_change_pending = True
        else:
            if style_change_pending:
                chunks.append("<ste>" if active_style == "ste" else "<normal>")
                style_change_pending = False
            chunks.append(f"<bot>{turn['text']}<end>")
    if style_change_pending:
        chunks.append("<ste>" if active_style == "ste" else "<normal>")
    chunks.append("<bot>")
    prompt_str = "".join(chunks)
    return processor.encode(prompt_str, out_type=int), str(turns[last_bot_idx]["text"])


@torch.no_grad()
def generate_bot_reply_with_calc_runtime(
    model: torch.nn.Module,
    prompt_ids: list[int],
    processor: spm.SentencePieceProcessor,
    max_new_tokens: int = 45,
    max_seq_len: int = 128,
    device: str = "mps",
) -> tuple[str, bool, list[int]]:
    """Greedy generation up to `max_new_tokens`, injecting `<calc>` runtime results after `</calc>`."""
    model.eval()
    generated: list[int] = []
    ended = False
    in_calc = False
    calc_token_buffer: list[int] = []

    while len(generated) < max_new_tokens:
        context = (prompt_ids + generated)[-max_seq_len:]
        inp = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(inp)
        next_id = int(torch.argmax(logits[0, -1]).item())
        generated.append(next_id)
        if next_id == END_TOKEN_ID:
            ended = True
            break
        if next_id == CALC_OPEN_ID:
            in_calc = True
            calc_token_buffer = []
        elif next_id == CALC_CLOSE_ID and in_calc:
            in_calc = False
            expr_str = processor.decode(calc_token_buffer)
            result_str = evaluate_expression_or_error(expr_str)
            result_ids = encode_calc_result_tokens(result_str, processor)
            for r_id in result_ids:
                if len(generated) < max_new_tokens:
                    generated.append(r_id)
        elif in_calc:
            calc_token_buffer.append(next_id)

    reply_ids = [tid for tid in generated if tid != END_TOKEN_ID]
    reply_text = processor.decode(reply_ids)
    model.train()
    return reply_text, ended, generated


def encode_calc_result_tokens(result_str: str, processor: spm.SentencePieceProcessor) -> list[int]:
    """Encode injected result digits without the standalone leading-space token."""
    result_ids = processor.encode(result_str, out_type=int)
    if result_ids and result_ids[0] == LEADING_SPACE_TOKEN_ID:
        result_ids = result_ids[1:]
    return result_ids


def _has_repeated_4gram(text: str) -> bool:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 8:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(words) - 3):
        gram = tuple(words[i : i + 4])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _extract_recall_targets(conversation: dict[str, Any]) -> list[str]:
    """Extract name/number tokens from the final gold bot reply that also appeared in earlier user turns."""
    user_text = " ".join(t["text"].lower() for t in conversation["turns"][:-1] if t["role"] == "user")
    gold_reply = conversation["turns"][-1]["text"].lower()
    candidates = re.findall(r"\b(?:sam|alex|maya|leo|nina|max|ben|eva|\d+)\b", gold_reply)
    targets = [c for c in candidates if c in user_text]
    return targets if targets else candidates[:1]


def _teacher_kv_prefill(
    tr: torch.nn.Module,
    prompts: list[list[int]],
    device: str,
    max_seq_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Run one batched prefill pass on `llama2.c` Transformer and return `(logits, pos, k_caches, v_caches)`."""
    bsz = len(prompts)
    lens = [len(p) for p in prompts]
    max_l = max(lens)
    n_heads = tr.params.n_heads
    head_dim = tr.params.dim // n_heads
    k_caches = [torch.zeros((bsz, n_heads, max_seq_len, head_dim), device=device) for _ in tr.layers]
    v_caches = [torch.zeros((bsz, n_heads, max_seq_len, head_dim), device=device) for _ in tr.layers]
    ctx = torch.full((bsz, max_l), 2, dtype=torch.long)
    for i, p in enumerate(prompts):
        ctx[i, : len(p)] = torch.tensor(p, dtype=torch.long)
    ctx = ctx.to(device)
    h = tr.tok_embeddings(ctx)
    f_cos = tr.freqs_cos[:max_l].view(1, max_l, 1, -1)
    f_sin = tr.freqs_sin[:max_l].view(1, max_l, 1, -1)
    for l_idx, layer in enumerate(tr.layers):
        attn = layer.attention
        xn = layer.attention_norm(h)
        xq = attn.wq(xn).view(bsz, max_l, attn.n_local_heads, attn.head_dim)
        xk = attn.wk(xn).view(bsz, max_l, attn.n_local_kv_heads, attn.head_dim)
        xv = attn.wv(xn).view(bsz, max_l, attn.n_local_kv_heads, attn.head_dim)
        xq_r, xq_i = xq.float().reshape(bsz, max_l, attn.n_local_heads, -1, 2).unbind(-1)
        xk_r, xk_i = xk.float().reshape(bsz, max_l, attn.n_local_kv_heads, -1, 2).unbind(-1)
        xq = torch.stack([xq_r * f_cos - xq_i * f_sin, xq_r * f_sin + xq_i * f_cos], dim=-1).flatten(3).type_as(xn)
        xk = torch.stack([xk_r * f_cos - xk_i * f_sin, xk_r * f_sin + xk_i * f_cos], dim=-1).flatten(3).type_as(xn)
        if attn.n_rep > 1:
            xk = xk[:, :, :, None, :].expand(bsz, max_l, attn.n_local_kv_heads, attn.n_rep, attn.head_dim).reshape(bsz, max_l, attn.n_local_heads, attn.head_dim)
            xv = xv[:, :, :, None, :].expand(bsz, max_l, attn.n_local_kv_heads, attn.n_rep, attn.head_dim).reshape(bsz, max_l, attn.n_local_heads, attn.head_dim)
        xk_t = xk.transpose(1, 2)
        xv_t = xv.transpose(1, 2)
        k_caches[l_idx][:, :, :max_l, :] = xk_t
        v_caches[l_idx][:, :, :max_l, :] = xv_t
        out = F.scaled_dot_product_attention(xq.transpose(1, 2), xk_t, xv_t, is_causal=True)
        h = h + attn.wo(out.transpose(1, 2).contiguous().view(bsz, max_l, -1))
        h = h + layer.feed_forward(layer.ffn_norm(h))
    pos = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
    logits = tr.output(tr.norm(h[torch.arange(bsz, device=device), pos]))
    return logits, pos, k_caches, v_caches


def _teacher_kv_step(
    tr: torch.nn.Module,
    row_indices: torch.Tensor,
    tok_1d: torch.Tensor,
    pos_1d: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
) -> torch.Tensor:
    """Advance `row_indices` in the KV cache by one token `tok_1d` at `pos_1d` and return next-token logits."""
    bsz = tok_1d.shape[0]
    max_pos = int(pos_1d.max().item())
    h = tr.tok_embeddings(tok_1d[:, None])
    f_cos = tr.freqs_cos[pos_1d][:, None, None, :]
    f_sin = tr.freqs_sin[pos_1d][:, None, None, :]
    mask = (torch.arange(max_pos + 1, device=tok_1d.device)[None, :] <= pos_1d[:, None])[:, None, None, :]
    for l_idx, layer in enumerate(tr.layers):
        attn = layer.attention
        xn = layer.attention_norm(h)
        xq = attn.wq(xn).view(bsz, 1, attn.n_local_heads, attn.head_dim)
        xk = attn.wk(xn).view(bsz, 1, attn.n_local_kv_heads, attn.head_dim)
        xv = attn.wv(xn).view(bsz, 1, attn.n_local_kv_heads, attn.head_dim)
        xq_r, xq_i = xq.float().reshape(bsz, 1, attn.n_local_heads, -1, 2).unbind(-1)
        xk_r, xk_i = xk.float().reshape(bsz, 1, attn.n_local_kv_heads, -1, 2).unbind(-1)
        xq = torch.stack([xq_r * f_cos - xq_i * f_sin, xq_r * f_sin + xq_i * f_cos], dim=-1).flatten(3).type_as(xn)
        xk = torch.stack([xk_r * f_cos - xk_i * f_sin, xk_r * f_sin + xk_i * f_cos], dim=-1).flatten(3).type_as(xn)
        if attn.n_rep > 1:
            xk = xk[:, :, :, None, :].expand(bsz, 1, attn.n_local_kv_heads, attn.n_rep, attn.head_dim).reshape(bsz, 1, attn.n_local_heads, attn.head_dim)
            xv = xv[:, :, :, None, :].expand(bsz, 1, attn.n_local_kv_heads, attn.n_rep, attn.head_dim).reshape(bsz, 1, attn.n_local_heads, attn.head_dim)
        xk_t = xk.transpose(1, 2)
        xv_t = xv.transpose(1, 2)
        k_caches[l_idx][row_indices, :, pos_1d, :] = xk_t[:, :, 0, :]
        v_caches[l_idx][row_indices, :, pos_1d, :] = xv_t[:, :, 0, :]
        k_sub = k_caches[l_idx][row_indices, :, : max_pos + 1, :]
        v_sub = v_caches[l_idx][row_indices, :, : max_pos + 1, :]
        out = F.scaled_dot_product_attention(xq.transpose(1, 2), k_sub, v_sub, attn_mask=mask)
        h = h + attn.wo(out.transpose(1, 2).contiguous().view(bsz, 1, -1))
        h = h + layer.feed_forward(layer.ffn_norm(h))
    return tr.output(tr.norm(h)[:, 0, :])


@torch.no_grad()
def generate_bot_replies_with_calc_runtime_batch(
    model: torch.nn.Module,
    prompts: list[list[int]],
    processor: spm.SentencePieceProcessor,
    max_new_tokens: int = 45,
    max_seq_len: int = 128,
    device: str = "mps",
    batch_size: int = 64,
) -> list[tuple[str, bool, list[int]]]:
    """Batched greedy generation with `<calc>` runtime injection and dynamic active-row compaction."""
    n = len(prompts)
    if n == 0:
        return []
    model.eval()
    results: list[tuple[str, bool, list[int]]] = [("", False, [])] * n
    try:
        with torch.inference_mode():
            tr = getattr(model, "transformer", None)
            if tr is not None:
                short_all = [i for i, p in enumerate(prompts) if len(p) + max_new_tokens <= max_seq_len]
                long_all = [i for i, p in enumerate(prompts) if len(p) + max_new_tokens > max_seq_len]
                ordered_groups = [
                    *[short_all[k : k + batch_size] for k in range(0, len(short_all), batch_size)],
                    *[long_all[k : k + batch_size] for k in range(0, len(long_all), batch_size)],
                ]
            else:
                ordered_groups = [
                    list(range(b_start, min(n, b_start + batch_size)))
                    for b_start in range(0, n, batch_size)
                ]
            for sub_indices in ordered_groups:
                m = len(sub_indices)
                generated: list[list[int]] = [[] for _ in range(m)]
                ended = [False] * m
                in_calc = [False] * m
                calc_buffers: list[list[int]] = [[] for _ in range(m)]
                active = list(range(m))
                sub_prompts = [prompts[idx] for idx in sub_indices]

                if tr is not None and max(len(p) for p in sub_prompts) + max_new_tokens <= max_seq_len:
                    logits, pos, k_caches, v_caches = _teacher_kv_prefill(tr, sub_prompts, device, max_seq_len)
                    next_ids = torch.argmax(logits, dim=-1).tolist()
                    pending_tokens: list[list[int]] = [[] for _ in range(m)]
                    while active:
                        next_active: list[int] = []
                        for row_idx, i in enumerate(active):
                            next_id = int(next_ids[row_idx])
                            generated[i].append(next_id)
                            step_feed = [next_id]
                            if next_id == END_TOKEN_ID:
                                ended[i] = True
                                continue
                            if next_id == CALC_OPEN_ID:
                                in_calc[i] = True
                                calc_buffers[i] = []
                            elif next_id == CALC_CLOSE_ID and in_calc[i]:
                                in_calc[i] = False
                                expr_str = processor.decode(calc_buffers[i])
                                result_str = evaluate_expression_or_error(expr_str)
                                result_ids = encode_calc_result_tokens(result_str, processor)
                                for r_id in result_ids:
                                    if len(generated[i]) < max_new_tokens:
                                        generated[i].append(r_id)
                                        step_feed.append(r_id)
                            elif in_calc[i]:
                                calc_buffers[i].append(next_id)
                            if len(generated[i]) < max_new_tokens:
                                pending_tokens[i] = step_feed
                                next_active.append(i)
                        active = next_active
                        if not active:
                            break
                        # If any active row injected extra calc result tokens, advance its prefix tokens first
                        max_q = max(len(pending_tokens[i]) for i in active)
                        for q_step in range(max_q - 1):
                            multi = [i for i in active if len(pending_tokens[i]) - 1 > q_step]
                            m_rows = torch.tensor(multi, dtype=torch.long, device=device)
                            m_toks = torch.tensor([pending_tokens[i][q_step] for i in multi], dtype=torch.long, device=device)
                            pos[m_rows] = pos[m_rows] + 1
                            _teacher_kv_step(tr, m_rows, m_toks, pos[m_rows], k_caches, v_caches)
                        a_rows = torch.tensor(active, dtype=torch.long, device=device)
                        a_toks = torch.tensor([pending_tokens[i][-1] for i in active], dtype=torch.long, device=device)
                        pos[a_rows] = pos[a_rows] + 1
                        logits = _teacher_kv_step(tr, a_rows, a_toks, pos[a_rows], k_caches, v_caches)
                        next_ids = torch.argmax(logits, dim=-1).tolist()
                else:
                    while active:
                        contexts = [
                            (prompts[sub_indices[i]] + generated[i])[-max_seq_len:]
                            for i in active
                        ]
                        lens = [len(c) for c in contexts]
                        max_l = max(lens)
                        inp = torch.full((len(active), max_l), 2, dtype=torch.long)
                        for row_idx, c in enumerate(contexts):
                            inp[row_idx, : len(c)] = torch.tensor(c, dtype=torch.long)
                        inp = inp.to(device)
                        logits = model(inp)
                        last_pos = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
                        row_arange = torch.arange(len(active), device=device)
                        next_ids = torch.argmax(logits[row_arange, last_pos], dim=-1).tolist()

                        next_active = []
                        for row_idx, i in enumerate(active):
                            next_id = int(next_ids[row_idx])
                            generated[i].append(next_id)
                            if next_id == END_TOKEN_ID:
                                ended[i] = True
                                continue
                            if next_id == CALC_OPEN_ID:
                                in_calc[i] = True
                                calc_buffers[i] = []
                            elif next_id == CALC_CLOSE_ID and in_calc[i]:
                                in_calc[i] = False
                                expr_str = processor.decode(calc_buffers[i])
                                result_str = evaluate_expression_or_error(expr_str)
                                result_ids = encode_calc_result_tokens(result_str, processor)
                                for r_id in result_ids:
                                    if len(generated[i]) < max_new_tokens:
                                        generated[i].append(r_id)
                            elif in_calc[i]:
                                calc_buffers[i].append(next_id)
                            if len(generated[i]) < max_new_tokens:
                                next_active.append(i)
                        active = next_active

                for i, orig_idx in enumerate(sub_indices):
                    reply_ids = [tid for tid in generated[i] if tid != END_TOKEN_ID]
                    results[orig_idx] = (processor.decode(reply_ids), ended[i], generated[i])
    finally:
        model.train()
    return results


@torch.no_grad()
def evaluate_free_running_chat_metrics(
    model: torch.nn.Module,
    general_examples: list[EncodedChatExample],
    recall_examples: list[EncodedChatExample],
    calc_examples: list[EncodedChatExample],
    processor: spm.SentencePieceProcessor,
    device: str = "mps",
) -> dict[str, float]:
    """Compute end-of-reply rate, 4-gram repetition rate, name recall (free + forced), calc accuracy, and STE proxies."""
    all_examples = general_examples + recall_examples + calc_examples
    ended_count = 0
    repeated_4gram_count = 0
    ste_words_per_reply: list[float] = []
    ste_words_per_sentence: list[float] = []
    normal_words_per_reply: list[float] = []
    normal_words_per_sentence: list[float] = []

    prompts_and_gold = [build_prompt_before_last_bot_turn(ex.raw_conversation, processor) for ex in all_examples]
    batch_replies = generate_bot_replies_with_calc_runtime_batch(
        model, [p for p, _ in prompts_and_gold], processor, max_new_tokens=45, device=device
    )

    for ex, (reply_text, ended, _) in zip(all_examples, batch_replies):
        if ended:
            ended_count += 1
        if _has_repeated_4gram(reply_text):
            repeated_4gram_count += 1
        words = re.findall(r"[A-Za-z0-9]+", reply_text)
        sentences = [s.strip() for s in re.split(r"[.!?]+", reply_text) if s.strip()]
        w_reply = float(len(words))
        w_sent = float(len(words)) / max(1.0, float(len(sentences)))
        if ex.style == "ste":
            ste_words_per_reply.append(w_reply)
            ste_words_per_sentence.append(w_sent)
        else:
            normal_words_per_reply.append(w_reply)
            normal_words_per_sentence.append(w_sent)

    # Reuse the already-generated replies for recall_examples and calc_examples
    n_gen = len(general_examples)
    n_rec = len(recall_examples)
    recall_replies = batch_replies[n_gen : n_gen + n_rec]
    calc_replies = batch_replies[n_gen + n_rec :]
    calc_golds = [g for _, g in prompts_and_gold[n_gen + n_rec :]]

    recall_hits = 0
    missed_recall: list[tuple[EncodedChatExample, list[str]]] = []
    for ex, (reply_text, _, _) in zip(recall_examples, recall_replies):
        targets = _extract_recall_targets(ex.raw_conversation)
        reply_low = reply_text.lower()
        if targets and all(t in reply_low for t in targets):
            recall_hits += 1
        else:
            missed_recall.append((ex, targets))

    if missed_recall:
        model.eval()
        try:
            with torch.inference_mode():
                full_seqs = [list(ex.token_ids[:128]) for ex, _ in missed_recall]
                max_len = max(len(s) - 1 for s in full_seqs)
                inp = torch.full((len(missed_recall), max_len), 2, dtype=torch.long)
                for row_i, s in enumerate(full_seqs):
                    inp[row_i, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
                logits_batch = model(inp.to(device))
                for row_i, ((_ex, targets), full_ids) in enumerate(zip(missed_recall, full_seqs)):
                    target_tok_ids: set[int] = set()
                    for t_str in targets:
                        for tid in processor.encode(t_str, out_type=int):
                            if tid >= 10:
                                target_tok_ids.add(tid)
                    if target_tok_ids:
                        logits_row = logits_batch[row_i]
                        for pos in range(max(0, len(full_ids) - 20), len(full_ids) - 1):
                            true_id = full_ids[pos + 1]
                            if true_id in target_tok_ids:
                                top5 = set(torch.topk(logits_row[pos], k=5).indices.tolist())
                                if true_id in top5:
                                    recall_hits += 1
                                    break
        finally:
            model.train()

    # Calc evaluation on calc_examples (reusing calc_replies)
    calc_syntax_valid = 0
    calc_answer_exact = 0
    for (reply_text, _, _), gold_bot in zip(calc_replies, calc_golds):
        match = CALC_SPAN_RE.search(reply_text)
        gold_match = CALC_SPAN_RE.search(gold_bot)
        if match is not None:
            expr = match.group(2)
            expected_res = evaluate_expression_or_error(expr)
            calc_syntax_valid += 1
            if gold_match is not None and expected_res == gold_match.group(3):
                calc_answer_exact += 1

    total_n = max(1, len(all_examples))
    recall_n = max(1, len(recall_examples))
    calc_n = max(1, len(calc_examples))
    return {
        "end_of_reply_rate": ended_count / float(total_n),
        "repetition_4gram_rate": repeated_4gram_count / float(total_n),
        "name_recall_rate": recall_hits / float(recall_n),
        "calc_syntax_valid_rate": calc_syntax_valid / float(calc_n),
        "calc_answer_accuracy": calc_answer_exact / float(calc_n),
        "ste_mean_words_per_reply": float(np.mean(ste_words_per_reply)) if ste_words_per_reply else 0.0,
        "ste_mean_words_per_sentence": float(np.mean(ste_words_per_sentence)) if ste_words_per_sentence else 0.0,
        "normal_mean_words_per_reply": float(np.mean(normal_words_per_reply)) if normal_words_per_reply else 0.0,
        "normal_mean_words_per_sentence": float(np.mean(normal_words_per_sentence)) if normal_words_per_sentence else 0.0,
    }


@torch.no_grad()
def generate_bot_reply_raw_without_calc_injection(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int = 45,
    max_seq_len: int = 128,
    device: str = "mps",
) -> tuple[list[int], bool]:
    """Greedy generation of the model's own tokens, with NO `<calc>` result injection.

    Result digits are masked from the training loss, so the model never learns to write them. Syntax and
    accuracy are therefore measured on the expression the model writes, not on the runtime-injected result.
    """
    model.eval()
    generated: list[int] = []
    ended = False
    while len(generated) < max_new_tokens:
        context = (prompt_ids + generated)[-max_seq_len:]
        inp = torch.tensor([context], dtype=torch.long, device=device)
        next_id = int(torch.argmax(model(inp)[0, -1]).item())
        if next_id == END_TOKEN_ID:
            ended = True
            break
        generated.append(next_id)
    model.train()
    return generated, ended


def classify_first_calc_expression(processor: spm.SentencePieceProcessor, reply_ids: list[int]) -> dict[str, Any]:
    """Find the first `<calc>EXPR</calc>` the model wrote and classify it.

    Returns `has_calc_span`, `expression`, `syntax_valid` (grammar accepts the expression; a range error or
    division by zero still counts as valid syntax because the runtime prints `ERR`), and `evaluated_result`
    (the reference result string, or `ERR`).
    """
    reply_text = processor.decode(reply_ids)
    open_index = reply_text.find("<calc>")
    close_index = reply_text.find("</calc>", open_index + 6) if open_index >= 0 else -1
    if open_index < 0 or close_index < 0:
        return {"has_calc_span": False, "expression": None, "syntax_valid": False, "evaluated_result": None,
                "text_after_calc_close": None}
    expression = reply_text[open_index + len("<calc>") : close_index]
    after_close = reply_text[close_index + len("</calc>") :]
    try:
        result = str(evaluate_expression(expression))
        syntax_valid = True
    except CalcSyntaxError:
        result = None
        syntax_valid = False
    except ValueError:
        result = "ERR"
        syntax_valid = True
    return {
        "has_calc_span": True,
        "expression": expression,
        "syntax_valid": syntax_valid,
        "evaluated_result": result,
        "text_after_calc_close": after_close,
    }


def gold_calc_result_from_reply(gold_bot_text: str) -> str | None:
    """Return the gold result that follows the first `</calc>` in the gold reply, or None."""
    match = CALC_SPAN_RE.search(gold_bot_text)
    return match.group(3) if match is not None else None


@torch.no_grad()
@torch.no_grad()
def evaluate_arithmetic_eval_metrics(
    model: torch.nn.Module,
    examples: list[EncodedChatExample],
    processor: spm.SentencePieceProcessor,
    seq_len: int = 128,
    device: str = "mps",
    keep_records: bool = False,
) -> dict[str, Any]:
    """Arithmetic and unit-conversion eval, reported overall and per category, all `[host]`.

    Metrics per row (teacher-forced loss, then greedy generation without `<calc>` injection):
      - bot_token_loss: masked bot-token cross entropy in nats
      - end_rate: the model emitted `<end>` within 45 tokens
      - calc_syntax_valid_rate: the model wrote a `<calc>` span whose expression the grammar accepts
      - calc_answer_accuracy: the model's expression evaluates to the gold result (`ERR` gold must match `ERR`)
      - raw_text_after_calc_matches_gold: diagnostic only; digits the model writes after `</calc>` equal gold
    """
    per_category: dict[str, dict[str, float]] = {}
    records: list[dict[str, Any]] = []

    def accumulate(bucket: dict[str, float], row: dict[str, Any]) -> None:
        bucket["rows"] += 1
        bucket["bot_token_nll_sum"] += row["bot_token_nll_sum"]
        bucket["bot_tokens"] += row["bot_tokens"]
        bucket["end"] += int(row["ended"])
        bucket["syntax_valid"] += int(row["syntax_valid"])
        bucket["answer_correct"] += int(row["answer_correct"])
        bucket["raw_after_calc_gold"] += int(row["raw_text_after_calc_matches_gold"])

    def empty_bucket() -> dict[str, float]:
        return {"rows": 0.0, "bot_token_nll_sum": 0.0, "bot_tokens": 0.0, "end": 0.0, "syntax_valid": 0.0,
                "answer_correct": 0.0, "raw_after_calc_gold": 0.0}

    overall = empty_bucket()
    model.eval()
    try:
        with torch.inference_mode():
            # 1. Batched teacher-forced NLL per example (right-padded, mask=0 on pad)
            n = len(examples)
            nll_sums = [0.0] * n
            bot_tok_counts = [0.0] * n
            bs = 64
            for start in range(0, n, bs):
                chunk = examples[start : start + bs]
                t_lens = [min(seq_len, len(ex.token_ids) - 1) for ex in chunk]
                max_t = max(t_lens)
                tok = torch.full((len(chunk), max_t + 1), 2, dtype=torch.long)
                msk = torch.zeros((len(chunk), max_t), dtype=torch.float32)
                for i, (ex, tl) in enumerate(zip(chunk, t_lens)):
                    tok[i, : tl + 1] = torch.tensor(ex.token_ids[: tl + 1], dtype=torch.long)
                    msk[i, :tl] = torch.tensor(ex.loss_mask[1 : tl + 1], dtype=torch.float32)
                tok = tok.to(device)
                msk = msk.to(device)
                logits = model(tok[:, :max_t].contiguous())
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), tok[:, 1:].reshape(-1), reduction="none"
                ).reshape(len(chunk), max_t)
                row_nll = (per_tok * msk).sum(dim=1).tolist()
                row_toks = msk.sum(dim=1).tolist()
                for i in range(len(chunk)):
                    nll_sums[start + i] = float(row_nll[i])
                    bot_tok_counts[start + i] = float(row_toks[i])

            # 2. Batched greedy generation with KV-cache (teacher) or causal right-padding + active compaction
            prompt_items = [
                build_prompt_before_last_bot_turn(ex.raw_conversation, processor)
                for ex in examples
            ]
            gen_results: list[tuple[list[int], bool, str]] = [([], False, "")] * n
            max_new = 45
            tr = getattr(model, "transformer", None)
            if tr is not None:
                short_all = [i for i, (p, _) in enumerate(prompt_items) if len(p) + max_new <= seq_len]
                long_all = [i for i, (p, _) in enumerate(prompt_items) if len(p) + max_new > seq_len]
                ordered_groups = [
                    *[short_all[k : k + bs] for k in range(0, len(short_all), bs)],
                    *[long_all[k : k + bs] for k in range(0, len(long_all), bs)],
                ]
            else:
                ordered_groups = [
                    list(range(g_start, min(n, g_start + bs)))
                    for g_start in range(0, n, bs)
                ]
            for sub_indices in ordered_groups:
                m_sub = len(sub_indices)
                finished = [False] * m_sub
                gen_lists: list[list[int]] = [[] for _ in range(m_sub)]
                active = list(range(m_sub))
                sub_prompts = [prompt_items[idx][0] for idx in sub_indices]
                if tr is not None and max(len(p) for p in sub_prompts) + max_new <= seq_len:
                    logits, pos, k_caches, v_caches = _teacher_kv_prefill(tr, sub_prompts, device, seq_len)
                    next_py = torch.argmax(logits, dim=-1).tolist()
                    for _step in range(max_new):
                        next_active: list[int] = []
                        for row_idx, i in enumerate(active):
                            nid = int(next_py[row_idx])
                            if nid == END_TOKEN_ID:
                                finished[i] = True
                            else:
                                gen_lists[i].append(nid)
                                next_active.append(i)
                        active = next_active
                        if not active or _step + 1 >= max_new:
                            break
                        a_rows = torch.tensor(active, dtype=torch.long, device=device)
                        a_toks = torch.tensor([gen_lists[i][-1] for i in active], dtype=torch.long, device=device)
                        pos[a_rows] = pos[a_rows] + 1
                        logits = _teacher_kv_step(tr, a_rows, a_toks, pos[a_rows], k_caches, v_caches)
                        next_py = torch.argmax(logits, dim=-1).tolist()
                else:
                    for _step in range(max_new):
                        if not active:
                            break
                        contexts = [
                            (prompt_items[sub_indices[i]][0] + gen_lists[i])[-seq_len:]
                            for i in active
                        ]
                        lens = [len(c) for c in contexts]
                        max_l = max(lens)
                        ctx = torch.full((len(active), max_l), 2, dtype=torch.long)
                        for row_idx, c in enumerate(contexts):
                            ctx[row_idx, : len(c)] = torch.tensor(c, dtype=torch.long)
                        logits = model(ctx.to(device))
                        last_pos = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
                        row_arange = torch.arange(len(active), device=device)
                        next_py = torch.argmax(logits[row_arange, last_pos], dim=-1).tolist()
                        next_active = []
                        for row_idx, i in enumerate(active):
                            nid = int(next_py[row_idx])
                            if nid == END_TOKEN_ID:
                                finished[i] = True
                            else:
                                gen_lists[i].append(nid)
                                next_active.append(i)
                        active = next_active
                for i, orig_idx in enumerate(sub_indices):
                    gen_results[orig_idx] = (gen_lists[i], finished[i], prompt_items[orig_idx][1])
    finally:
        model.train()

    for idx, ex in enumerate(examples):
        nll_sum = nll_sums[idx]
        bot_tokens = bot_tok_counts[idx]
        reply_ids, ended, gold_bot = gen_results[idx]
        classified = classify_first_calc_expression(processor, reply_ids)
        gold_result = gold_calc_result_from_reply(gold_bot)
        answer_correct = bool(
            classified["syntax_valid"] and gold_result is not None
            and classified["evaluated_result"] == gold_result
        )
        after = classified["text_after_calc_close"]
        after_digits = re.match(r"\s*(ERR|-?\d+)", after).group(1) if after and re.match(r"\s*(ERR|-?\d+)", after) else None
        row = {
            "category": ex.category,
            "style": ex.style,
            "bot_token_nll_sum": nll_sum,
            "bot_tokens": bot_tokens,
            "ended": ended,
            "syntax_valid": classified["syntax_valid"],
            "answer_correct": answer_correct,
            "raw_text_after_calc_matches_gold": after_digits is not None and after_digits == gold_result,
        }
        accumulate(overall, row)
        accumulate(per_category.setdefault(ex.category, empty_bucket()), row)
        if keep_records:
            records.append({
                "category": ex.category,
                "style": ex.style,
                "user_prompt": ex.raw_conversation["turns"][-2]["text"] if len(ex.raw_conversation["turns"]) >= 2 else "",
                "gold_bot_reply": gold_bot,
                "model_reply": processor.decode(reply_ids),
                "expression": classified["expression"],
                "gold_result": gold_result,
                "evaluated_result": classified["evaluated_result"],
                "syntax_valid": classified["syntax_valid"],
                "answer_correct": answer_correct,
                "ended": ended,
            })
    model.train()

    def summarize(bucket: dict[str, float]) -> dict[str, float]:
        rows = max(1.0, bucket["rows"])
        return {
            "rows": int(bucket["rows"]),
            "bot_token_loss": bucket["bot_token_nll_sum"] / max(1.0, bucket["bot_tokens"]),
            "end_rate": bucket["end"] / rows,
            "calc_syntax_valid_rate": bucket["syntax_valid"] / rows,
            "calc_answer_accuracy": bucket["answer_correct"] / rows,
            "raw_text_after_calc_matches_gold_rate": bucket["raw_after_calc_gold"] / rows,
        }

    return {
        "overall": summarize(overall),
        "per_category": {name: summarize(bucket) for name, bucket in sorted(per_category.items())},
        "records": records,
    }


def split_selection_rows_out_of_training(
    examples: list[EncodedChatExample],
    fraction: float = 0.05,
    seed: int = 20261112,
    max_selection_rows: int = 64,
) -> tuple[list[EncodedChatExample], list[EncodedChatExample]]:
    """Hold out a fixed random fraction of TRAINING rows for checkpoint selection (never the arithmetic eval)."""
    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    if len(examples) < 20:
        raise ValueError(f"need at least 20 training rows to split, got {len(examples)}")
    order = np.random.default_rng(seed).permutation(len(examples))
    selection_count = min(max_selection_rows, max(1, round(len(examples) * fraction)))
    selection_indices = set(order[:selection_count].tolist())
    training = [ex for i, ex in enumerate(examples) if i not in selection_indices]
    selection = [ex for i, ex in enumerate(examples) if i in selection_indices]
    return training, selection
