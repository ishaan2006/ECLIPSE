#!/usr/bin/env python3
"""
ECLIPSE E019: Bonsai weight forensics.

Compares PrismML's released Bonsai weights (unpacked, full-precision export)
against the base Qwen weights they were derived from, and against a naive
"sign + mean-abs scale" rounding of those base weights.

Questions it answers, per tensor, per layer and per category (q/k/v/o/gate/up/down/embed/head):
  1. Sign agreement      : what fraction of Bonsai signs match the base model's signs?
                           (naive rounding = 1.0 by construction)
  2. Where flips happen  : flip rate binned by |w| / group mean-abs of the base weight.
                           Flips concentrated on tiny weights  -> error-compensating rounding (GPTQ/OBS-like).
                           Flips spread across all magnitudes  -> gradient retraining moved the weights.
  3. Scale behaviour     : Bonsai group scale / base group mean-abs (naive = 1.0).
  4. Weight-space error  : relative error vs base for Bonsai and for naive rounding.
                           If Bonsai is FURTHER from the base weights than naive rounding,
                           it was optimised for the function, not for matching weights.
  5. Format check        : verifies groups of 128 really are {-s, +s} (binary) or {-s, 0, +s} (ternary),
                           and reports the zero fraction.

Only public, licensed artifacts are used (Apache-2.0 Bonsai weights, Qwen base weights).

Usage
  pip install torch safetensors numpy matplotlib
  huggingface-cli download prism-ml/Bonsai-8B-unpacked --local-dir bonsai8b
  huggingface-cli download Qwen/Qwen3-8B --local-dir qwen3-8b
  python bonsai_forensics.py --bonsai bonsai8b --base qwen3-8b --out e019_results

  Quick partial run (first 4 layers only):
  python bonsai_forensics.py --bonsai bonsai8b --base qwen3-8b --out e019_results --layers 0-3

  Self-test with synthetic tensors (no downloads, numpy only):
  python bonsai_forensics.py --selftest

Notes
  * Check the exact repo names on Hugging Face before downloading; the Bonsai GGUF model card
    lists "prism-ml/Bonsai-8B-unpacked" as its base model.
  * Bonsai 8B (v1) is the clean target. Bonsai 2 folds a blockwise Hadamard rotation into its
    weights, so a direct sign comparison against Qwen is meaningless there (agreement near 0.5);
    the script flags that case instead of reporting it as "flips".
  * Large tensors are streamed in row chunks; peak RAM is a few GB.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

# Flip-rate bins over r = |w_base| / mean|w_base| within its group of 128.
MAG_BINS = [0.0, 0.25, 0.5, 1.0, 2.0, float("inf")]
MAG_LABELS = ["<0.25", "0.25-0.5", "0.5-1", "1-2", ">2"]
CATEGORIES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
              "embed_tokens", "lm_head"]


# ----------------------------------------------------------------------------
# Core analysis on numpy arrays (no torch needed)
# ----------------------------------------------------------------------------

def to_groups(w, group):
    """[rows, cols] -> [rows, cols // group, group]. Groups run along the input (last) dim."""
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"last dim {cols} not divisible by group {group}")
    return w.reshape(rows, cols // group, group)


def decode_codes(wq_g, tol=1e-2):
    """
    Recover integer codes and per-group scales from dequantized weights.
    wq_g: [rows, ngroups, group]. Returns codes (int8), scales [rows, ngroups], valid_fraction.
    A group is valid if every weight is within tol*s of {-s, 0, +s}.
    """
    s = np.abs(wq_g).max(axis=-1)                       # group scale = largest magnitude
    safe = np.where(s > 0, s, 1.0)
    norm = wq_g / safe[..., None]
    codes = np.rint(norm).astype(np.int8)               # -> {-1, 0, 1}
    resid = np.abs(norm - codes).max(axis=-1)
    valid = (resid < tol) & (s > 0)
    return codes, s, float(valid.mean())


def naive_round(wb_g, ternary):
    """Naive reference: sign + group mean-abs (binary) or TWN threshold rule (ternary)."""
    a = np.abs(wb_g)
    meanabs = a.mean(axis=-1)
    if not ternary:
        codes = np.where(wb_g >= 0, 1, -1).astype(np.int8)
        scale = meanabs
    else:
        thr = 0.7 * meanabs[..., None]                   # Ternary Weight Networks threshold
        codes = (np.sign(wb_g) * (a > thr)).astype(np.int8)
        nz = np.maximum((codes != 0).sum(axis=-1), 1)
        scale = (a * (codes != 0)).sum(axis=-1) / nz
    return codes, scale, meanabs


class TensorStats:
    """Streaming accumulator so huge tensors can be processed in row chunks."""

    def __init__(self):
        self.n = 0
        self.n_both_nonzero = 0
        self.n_sign_agree = 0
        self.n_zero = 0
        self.bin_total = np.zeros(len(MAG_LABELS), dtype=np.int64)
        self.bin_flip = np.zeros(len(MAG_LABELS), dtype=np.int64)
        self.err_bonsai = 0.0
        self.err_naive = 0.0
        self.norm_base = 0.0
        self.dot = 0.0
        self.norm_q = 0.0
        self.valid_weighted = 0.0
        self.groups = 0
        self.scale_ratios = []

    def update(self, wq, wb, group, ternary_hint=None):
        wq_g = to_groups(wq, group)
        wb_g = to_groups(wb, group)
        codes, s, valid = decode_codes(wq_g)
        ngroups = codes.shape[0] * codes.shape[1]
        self.valid_weighted += valid * ngroups
        self.groups += ngroups

        zero = codes == 0
        ternary = ternary_hint if ternary_hint is not None else zero.mean() > 0.01
        n_codes, n_scale, meanabs = naive_round(wb_g, ternary)

        self.n += codes.size
        self.n_zero += int(zero.sum())

        base_sign = np.where(wb_g >= 0, 1, -1)
        both = (codes != 0)
        agree = (codes == base_sign) & both
        self.n_both_nonzero += int(both.sum())
        self.n_sign_agree += int(agree.sum())

        # Flip rate by relative magnitude of the base weight inside its group.
        r = np.abs(wb_g) / np.where(meanabs > 0, meanabs, 1.0)[..., None]
        idx = np.digitize(r, MAG_BINS[1:-1])            # 0..len(bins)-2
        flip = both & ~agree
        for b in range(len(MAG_LABELS)):
            m = (idx == b) & both
            self.bin_total[b] += int(m.sum())
            self.bin_flip[b] += int((m & flip).sum())

        # Scale ratio: Bonsai scale / base mean-abs (naive binary would be exactly 1.0).
        ok = meanabs > 0
        self.scale_ratios.append((s[ok] / meanabs[ok]).astype(np.float32).ravel())

        # Weight-space errors and cosine similarity.
        wq64 = wq_g.astype(np.float64)
        wb64 = wb_g.astype(np.float64)
        naive = (n_codes * n_scale[..., None]).astype(np.float64)
        self.err_bonsai += float(((wq64 - wb64) ** 2).sum())
        self.err_naive += float(((naive - wb64) ** 2).sum())
        self.norm_base += float((wb64 ** 2).sum())
        self.dot += float((wq64 * wb64).sum())
        self.norm_q += float((wq64 ** 2).sum())

    def result(self):
        ratios = np.concatenate(self.scale_ratios) if self.scale_ratios else np.array([np.nan])
        q25, q50, q75 = np.nanpercentile(ratios, [25, 50, 75])
        sign_agree = self.n_sign_agree / max(self.n_both_nonzero, 1)
        out = {
            "numel": self.n,
            "format_valid_frac": self.valid_weighted / max(self.groups, 1),
            "zero_frac": self.n_zero / max(self.n, 1),
            "sign_agree": sign_agree,
            "scale_ratio_q25": float(q25),
            "scale_ratio_med": float(q50),
            "scale_ratio_q75": float(q75),
            "rel_err_bonsai": math.sqrt(self.err_bonsai / max(self.norm_base, 1e-30)),
            "rel_err_naive": math.sqrt(self.err_naive / max(self.norm_base, 1e-30)),
            "cosine": self.dot / max(math.sqrt(self.norm_q * self.norm_base), 1e-30),
            "rotation_suspected": bool(0.45 <= sign_agree <= 0.55),
        }
        for b, lab in enumerate(MAG_LABELS):
            out[f"flip_rate_{lab}"] = self.bin_flip[b] / max(self.bin_total[b], 1)
            out[f"bin_share_{lab}"] = self.bin_total[b] / max(self.bin_total.sum(), 1)
        return out


def categorize(name):
    for c in CATEGORIES:
        if c in name:
            return c
    return "other"


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


# ----------------------------------------------------------------------------
# Loading real checkpoints (torch + safetensors, streamed)
# ----------------------------------------------------------------------------

class Checkpoint:
    def __init__(self, path):
        from safetensors import safe_open  # imported lazily so --selftest needs only numpy
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        self.handles = {}
        for f in files:
            h = safe_open(f, framework="pt")
            key_names = list(h.keys())
            for k in key_names:
                self.handles[k] = h

    def keys(self):
        return set(self.handles)

    def shape(self, key):
        return tuple(self.handles[key].get_slice(key).get_shape())

    def rows(self, key, start, end):
        t = self.handles[key].get_slice(key)[start:end]
        return t.float().numpy()  # handles bf16/fp16 via torch


def parse_layers(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def run(args):
    os.makedirs(args.out, exist_ok=True)
    bq = Checkpoint(args.bonsai)
    bb = Checkpoint(args.base)
    layers = parse_layers(args.layers)

    common = sorted(k for k in bq.keys() & bb.keys() if k.endswith(".weight"))
    only_q = sorted(bq.keys() - bb.keys())
    only_b = sorted(bb.keys() - bq.keys())
    if only_q or only_b:
        print(f"[warn] {len(only_q)} tensors only in Bonsai, {len(only_b)} only in base "
              f"(e.g. {(only_q + only_b)[:3]})")

    rows_out = []
    for key in common:
        shp_q, shp_b = bq.shape(key), bb.shape(key)
        if len(shp_q) != 2 or shp_q != shp_b:
            continue  # skip norms, biases, mismatched shapes
        if layers is not None and layer_of(key) not in layers and layer_of(key) != -1:
            continue
        if shp_q[1] % args.group:
            print(f"[skip] {key}: last dim {shp_q[1]} not divisible by {args.group}")
            continue
        st = TensorStats()
        for start in range(0, shp_q[0], args.chunk):
            end = min(start + args.chunk, shp_q[0])
            st.update(bq.rows(key, start, end), bb.rows(key, start, end), args.group)
        res = st.result()
        res.update({"tensor": key, "category": categorize(key), "layer": layer_of(key),
                    "shape": "x".join(map(str, shp_q))})
        rows_out.append(res)
        print(f"{key:60s} agree={res['sign_agree']:.3f} valid={res['format_valid_frac']:.3f} "
              f"zero={res['zero_frac']:.3f} scale_med={res['scale_ratio_med']:.2f} "
              f"err B/N={res['rel_err_bonsai']:.3f}/{res['rel_err_naive']:.3f}")

    write_outputs(rows_out, args.out)


def write_outputs(rows_out, out_dir):
    if not rows_out:
        print("no tensors analysed")
        return
    os.makedirs(out_dir, exist_ok=True)
    fields = ["tensor", "category", "layer", "shape"] + [k for k in rows_out[0]
                                                         if k not in ("tensor", "category", "layer", "shape")]
    with open(os.path.join(out_dir, "per_tensor.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)

    # Size-weighted summary per category.
    summary = {}
    by_cat = defaultdict(list)
    for r in rows_out:
        by_cat[r["category"]].append(r)
    for cat, rs in by_cat.items():
        tot = sum(r["numel"] for r in rs)
        def wavg(k, rs=rs, tot=tot):
            return sum(r[k] * r["numel"] for r in rs) / tot
        summary[cat] = {k: wavg(k) for k in ["sign_agree", "zero_frac", "format_valid_frac",
                                             "scale_ratio_med", "rel_err_bonsai", "rel_err_naive",
                                             "cosine"] + [f"flip_rate_{l}" for l in MAG_LABELS]}
        summary[cat]["tensors"] = len(rs)
    with open(os.path.join(out_dir, "summary_by_category.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== summary by category (size-weighted) ===")
    for cat, s in sorted(summary.items()):
        flips = " ".join(f"{s[f'flip_rate_{l}']:.2f}" for l in MAG_LABELS)
        print(f"{cat:13s} agree={s['sign_agree']:.3f} scale_med={s['scale_ratio_med']:.2f} "
              f"err B/N={s['rel_err_bonsai']:.3f}/{s['rel_err_naive']:.3f} flips[{flips}]")
    print("\nReading guide:")
    print("  agree ~1.0                    -> close to naive rounding")
    print("  agree ~0.5                    -> rotation/permutation not undone; comparison invalid")
    print("  flips mostly in '<0.25' bin   -> error-compensating rounding (OBS/GPTQ-like)")
    print("  flips spread across all bins  -> weights moved by gradient retraining")
    print("  err Bonsai > err naive        -> optimised for model output, not weight matching")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[info] matplotlib not installed; skipping plots")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    for cat in CATEGORIES:
        pts = sorted((r["layer"], r["sign_agree"]) for r in rows_out
                     if r["category"] == cat and r["layer"] >= 0)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, label=cat)
    ax.axhline(1.0, ls="--", lw=1, color="gray")
    ax.set_xlabel("layer")
    ax.set_ylabel("sign agreement with base")
    ax.set_title("Bonsai vs base: sign agreement by layer (naive rounding = 1.0)")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sign_agreement_by_layer.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(MAG_LABELS))
    width = 0.8 / max(len(summary), 1)
    for i, (cat, s) in enumerate(sorted(summary.items())):
        ax.bar(x + i * width, [s[f"flip_rate_{l}"] for l in MAG_LABELS], width, label=cat)
    ax.set_xticks(x + width * (len(summary) - 1) / 2)
    ax.set_xticklabels(MAG_LABELS)
    ax.set_xlabel("|w_base| / group mean-abs")
    ax.set_ylabel("sign flip rate")
    ax.set_title("Where do sign flips happen?")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "flip_rate_by_magnitude.png"), dpi=150)
    print(f"[info] plots written to {out_dir}")


# ----------------------------------------------------------------------------
# Self-test on synthetic tensors
# ----------------------------------------------------------------------------

def selftest():
    rng = np.random.default_rng(0)
    G = 128
    base = rng.laplace(0, 0.02, size=(256, 1024)).astype(np.float32)
    bg = to_groups(base, G)

    # Case A: Bonsai == naive binary rounding of base -> agree 1.0, scale ratio 1.0.
    codes, scale, _ = naive_round(bg, ternary=False)
    naive_w = (codes * scale[..., None]).reshape(base.shape)
    st = TensorStats()
    st.update(naive_w, base, G)
    ra = st.result()
    assert abs(ra["sign_agree"] - 1.0) < 1e-9, ra
    assert abs(ra["scale_ratio_med"] - 1.0) < 1e-5, ra
    assert ra["format_valid_frac"] > 0.999, ra
    assert abs(ra["rel_err_bonsai"] - ra["rel_err_naive"]) < 1e-6, ra

    # Case B: 25% random sign flips (uniform over magnitudes) and scales x1.3 -> agree ~0.75.
    flip = rng.random(codes.shape) < 0.25
    cb = np.where(flip, -codes, codes)
    wb = (cb * (1.3 * scale)[..., None]).reshape(base.shape)
    st = TensorStats()
    st.update(wb, base, G)
    rb = st.result()
    assert 0.73 < rb["sign_agree"] < 0.77, rb
    assert abs(rb["scale_ratio_med"] - 1.3) < 1e-3, rb
    assert rb["rel_err_bonsai"] > rb["rel_err_naive"], rb
    rates = [rb[f"flip_rate_{l}"] for l in MAG_LABELS]
    assert max(rates) - min(rates) < 0.06, rates          # spread evenly across magnitudes

    # Case C: flips only on tiny weights (error-compensation signature).
    r = np.abs(bg) / np.abs(bg).mean(axis=-1, keepdims=True)
    cc = np.where(r < 0.25, -codes, codes)
    wc = (cc * scale[..., None]).reshape(base.shape)
    st = TensorStats()
    st.update(wc, base, G)
    rc = st.result()
    assert rc["flip_rate_<0.25"] > 0.99 and rc["flip_rate_>2"] == 0.0, rc

    # Case D: ternary format detection and zero fraction.
    tcodes, tscale, _ = naive_round(bg, ternary=True)
    wt = (tcodes * tscale[..., None]).reshape(base.shape)
    st = TensorStats()
    st.update(wt, base, G)
    rd = st.result()
    assert rd["zero_frac"] > 0.2 and rd["format_valid_frac"] > 0.999, rd
    assert abs(rd["sign_agree"] - 1.0) < 1e-9, rd

    # Case E: a random sign pattern (as from an un-undone rotation) is flagged.
    we = (np.where(rng.random(codes.shape) < 0.5, 1, -1) * scale[..., None]).reshape(base.shape)
    st = TensorStats()
    st.update(we.astype(np.float32), base, G)
    assert st.result()["rotation_suspected"]

    print(f"selftest passed: A naive=1.000  B agree={rb['sign_agree']:.3f}  C small-weight flips  "
          f"D zero={rd['zero_frac']:.2f}  E rotation flagged")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bonsai", help="dir with Bonsai unpacked *.safetensors")
    p.add_argument("--base", help="dir with base model *.safetensors (e.g. Qwen3-8B)")
    p.add_argument("--out", default="e019_results")
    p.add_argument("--group", type=int, default=128)
    p.add_argument("--chunk", type=int, default=2048, help="rows per streamed chunk")
    p.add_argument("--layers", help="e.g. 0-3 or 0,10,35 (embeddings/head always included)")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    if not (args.bonsai and args.base):
        p.error("--bonsai and --base are required (or use --selftest)")
    run(args)


if __name__ == "__main__":
    main()
