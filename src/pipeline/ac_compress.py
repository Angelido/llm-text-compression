"""
ac_compress.py — Arithmetic-coding text compression pipeline.
=============================================================

Compresses text using a causal LM as an adaptive predictor: each token is
range-coded against the LLM's per-step softmax probability distribution,
targeting the LLM's cross-entropy (~2.0–2.2 bits/token for Llama-3.1-8B on
English text) — the information-theoretic lower bound for this model.

Unlike the rank pipeline (compress.py), no token rank is stored. The LLM's
full probability distribution is quantised to integer counts (total = 2²³)
and fed directly to the range coder.

Context / masked split
----------------------
Each window of W tokens is partitioned into:
  - Context (first k tokens): stored verbatim in the .llmac file; fed to the
    model as a conditioning prefix via a single forward pass.
  - Masked (last W − k tokens): AC-encoded against the model's predictions.

The split is controlled by exactly one of:
  ``--mask-ratio r``       last round(W × r) tokens masked  (0 < r ≤ 1.0)
  ``--context-tokens N``   first N tokens kept as context   (0 ≤ N < W)

With mask_ratio=1.0 or context_tokens=0, a BOS token is prepended as the
sole context, and all W window tokens are AC-encoded.

Pipeline
--------
1.  Load tokeniser and causal-LM; move model to device.
2.  Tokenise input text; split into fixed-size windows.
3.  For each batch of B windows (batch_size configurable via ``--batch-size``):
      a. Determine context / masked split from mask_ratio or context_tokens.
      b. Feed a [B, ctx_len] tensor ([BOS] + context_ids per window) in one
         forward pass to warm the KV cache for all B windows simultaneously.
      c. For each masked token step i:
           - Compute softmax over logits[B, vocab] → range-encode token i for
             each window against its distribution.
           - Feed the B known tokens as [B, 1] to advance all KV caches.
      d. Optionally collect per-token bits, implicit ranks, position fractions,
         and token IDs for statistics.
4.  Assemble .llmac binary (header + per-window context_ids + ac_bytes).
5.  Optionally write detailed stats (JSON + TXT) to --stats-dir.
6.  Write output file.

Two inference paths (controlled by ``--kv`` / ``use_kv_cache``)
----------------------------------------------------------------
Default (no ``--kv``) — teacher forcing + slow autoregressive decompress:
  Compression: one full forward pass on [BOS + context + all_masked_tokens]
  produces logits for all masked positions simultaneously.  Fast: O(1) forward
  passes per batch of windows.
  Decompression: one full forward pass per token step (no KV cache); each step
  feeds the growing [BOS + context + decoded_so_far] sequence.  Slow: O(N)
  forward passes per window of N masked tokens.
  Both sides compute the logit for position i via the same causal-masked
  forward pass over the same prefix, so logits are bit-exact.

With ``--kv`` — KV-cache compress + KV-cache decompress:
  Compression: token-by-token forward passes reusing past KV-cache tensors.
  Decompression: same.  Faster decompression than the default path; batch_size
  is stored in the header so both sides use identical CUDA kernel shapes.

Batching B > 1 windows per step changes the matmul shape, so both compress
and decompress must use the **same batch_size**.  batch_size is written to the
.llmac header and read back at decompression time.

Statistics collected (--stats)
------------------------------
  bits_per_token      mean/std/min/max/p5–p95 of −log₂ p per masked token
  bits_histogram      counts per [0–1), [1–2), …, [7–8), [8+] bucket
  top_k_accuracy      fraction of tokens in model top-k (k=1,5,10,50,100)
  rank_distribution   implicit rank (tokens with higher probability) histogram
  rank_shannon_entropy Shannon entropy of the implicit rank distribution
  position_analysis   mean bits and rank across 10 decile segments of the
                      masked suffix
  token_type_analysis mean bits and rank-0 rate by token category
                      (word_start, continuation, numeric, punctuation, special)
  char_entropy        character-level Shannon entropy of the input text

Output format
-------------
File extension: .llmac  (format v2, defined in ac_file_format.py).
No outer compressor is applied; the range-coder output is near-incompressible.

Usage (programmatic)
--------------------
::

    success, timings = ac_compress(args)

CLI entry point: main.py  (``python src/main.py -C --ac ...``).
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from formats.ac_file_format import ACHeader, ACWindowData, serialize_ac_file
from pipeline.compress import split_into_windows
from utils.data import read_data
from coders.range_coder import DEFAULT_TOTAL, RangeEncoder, make_cumsum, quantize_probs
from coders.rans_coder import RansEncoder
from utility import (
    apply_model_optimizations,
    prepare_lora,
    _lora_mode as _lora_mode_from_args,
    get_bos_token_id,
    measure_elapsed_seconds,
    select_device,
    select_tokenizer_and_model,
    synchronize_device_if_needed,
    timing_now,
)


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------

def _window_batches(windows, batch_size: int):
    """
    Yield consecutive sub-lists of *windows*, each containing at most
    *batch_size* entries that all share the same window width W.

    Splitting on W ensures every tensor in a batch has the same context
    length, which is required for a single batched forward pass.
    In practice only the last window may have a smaller W, so this
    produces at most two differently-sized groups.
    """
    buf: list = []
    cur_w: int | None = None
    for win in windows:
        w = win.shape[1]
        if buf and (w != cur_w or len(buf) >= batch_size):
            yield buf
            buf = []
        cur_w = w
        buf.append(win)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


# ---------------------------------------------------------------------------
# GPU interval capture
# ---------------------------------------------------------------------------

def _quantize_intervals_gpu(
    probs: "torch.Tensor",  # [B, nm, vocab] float32, on CUDA
    tids:  "torch.Tensor",  # [B, nm] int64,  on CUDA
    total: int,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """
    Vectorised GPU equivalent of ``quantize_probs + make_cumsum + gather``.

    Replicates the CPU float64 arithmetic so that the (low, high) intervals
    produced here match what the CPU decompressor would compute from the same
    float32 probabilities.

    Returns
    -------
    lows  : [B, nm] int64  — cumsum[tid]
    highs : [B, nm] int64  — cumsum[tid + 1]
    """
    B, nm, vocab = probs.shape
    device = probs.device

    # Cast to float64 WITHOUT renormalizing.  Softmax output already sums to 1.0
    # in float32; skipping the reduction avoids GPU-vs-CPU float64 parallel-vs-
    # sequential sum divergence that would cause different floor(raw) values at
    # integer boundaries.  float32→float64 cast and *total (an int) are both
    # bit-exact per element, so GPU and CPU see identical raw values.
    raw    = probs.to(torch.float64) * total
    counts = raw.floor().to(torch.int64).clamp(min=1)  # [B, nm, vocab]

    deficit = total - counts.sum(dim=-1)               # [B, nm] int64

    # ── deficit > 0: add 1 to symbols with the largest fractional parts ──────
    pos_def = deficit > 0
    if pos_def.any():
        fracs = raw - raw.floor()                       # [B, nm, vocab]
        k = int(deficit.clamp(min=0).max().item())
        if k > 0:
            # Use stable argsort (not topk) so tie-breaking matches numpy's
            # argsort(kind="stable"): lower vocab index wins for equal fracs.
            # topk on CUDA is non-deterministic for equal values.
            topk_idx = torch.argsort(-fracs, dim=-1, stable=True)[..., :k]  # [B, nm, k]
            rank_in_k   = torch.arange(
                k, device=device, dtype=torch.int64,
            ).expand(B, nm, k)
            valid = (
                pos_def.unsqueeze(-1)
                & (rank_in_k < deficit.clamp(min=0).unsqueeze(-1))
            )
            counts.scatter_add_(-1, topk_idx, valid.to(torch.int64))
        del fracs
    del raw

    # ── deficit < 0: remove from highest-count symbols, never below 1 ────────
    neg_def = deficit < 0
    if neg_def.any():
        budget = (-deficit).clamp(min=0)               # [B, nm] int64
        # stable=True: lower vocab index wins for equal counts, matching
        # np.argsort(-counts, kind="stable") in quantize_probs.
        sorted_counts, sorted_idx = counts.sort(dim=-1, descending=True, stable=True)
        max_rem  = (sorted_counts - 1).clamp(min=0)    # [B, nm, vocab]
        cum_rem  = torch.cumsum(max_rem, dim=-1)
        prev_cum = torch.cat([
            torch.zeros(B, nm, 1, dtype=torch.int64, device=device),
            cum_rem[..., :-1],
        ], dim=-1)
        remaining      = (budget.unsqueeze(-1) - prev_cum).clamp(min=0)
        remove_at_rank = torch.min(max_rem, remaining)
        remove         = torch.zeros_like(counts)
        remove.scatter_(-1, sorted_idx, remove_at_rank)
        counts = counts - neg_def.unsqueeze(-1).to(torch.int64) * remove

    del deficit

    # ── Build CDF and gather (low, high) for the target tokens ───────────────
    zero_col = torch.zeros(B, nm, 1, dtype=torch.int64, device=device)
    cdf      = torch.cat([zero_col, torch.cumsum(counts, dim=-1)], dim=-1)
    del counts

    lows  = cdf.gather(-1, tids.unsqueeze(-1)).squeeze(-1)          # [B, nm]
    highs = cdf.gather(-1, (tids + 1).unsqueeze(-1)).squeeze(-1)    # [B, nm]
    return lows, highs


# ---------------------------------------------------------------------------
# Stats saver
# ---------------------------------------------------------------------------

def _mean(lst: list) -> float | None:
    return sum(lst) / len(lst) if lst else None


def _build_ac_text_summary(stats: dict, prefix: str, args: Any) -> list[str]:
    sep   = "=" * 60
    lines = [sep, f"AC COMPRESSION STATISTICS — {prefix}"]

    _ct = getattr(args, "context_tokens", None)
    _mr = getattr(args, "mask_ratio", 1.0)
    lines.append(f"  model      : {getattr(args, 'model_name', '?')}")
    lines.append(f"  tokenizer  : {getattr(args, 'tokenizer_name', '?')}")
    lines.append(f"  input      : {getattr(args, 'input_path', '?')}")
    if _ct is not None:
        lines.append(f"  mask_mode  : context_tokens={_ct}")
    else:
        lines.append(f"  mask_mode  : mask_ratio={_mr}")
    lines.append(sep)

    n = stats.get("num_positions_stats", 0)
    lines.append("GLOBAL")
    lines.append(f"  tokens (stats)      : {n:,}")
    lines.append(f"  tokens (total)      : {stats.get('num_tokens_total', '?'):,}")

    bp = stats.get("bits_per_token", {})
    lines.append(f"  mean bits/token     : {bp.get('mean', '?'):.4f} ± {bp.get('std', '?'):.4f}")
    lines.append(f"  p5/p50/p95          : {bp.get('p5', '?'):.3f} / {bp.get('p50', '?'):.3f} / {bp.get('p95', '?'):.3f}")
    lines.append(f"  min / max           : {bp.get('min', '?'):.3f} / {bp.get('max', '?'):.3f}")
    lines.append(f"  rank Shannon entropy: {stats.get('rank_shannon_entropy_bits', '?')} bits")
    lines.append("")

    bh = stats.get("bits_histogram", {})
    if bh:
        lines.append("BITS HISTOGRAM")
        lines.append(f"  {'bucket':>6}  {'count':>9}  {'pct':>7}")
        lines.append("  " + "-" * 28)
        for bucket, info in bh.items():
            lines.append(f"  {bucket:>6}  {info['count']:>9,}  {info['pct']:>6.2f}%")
        lines.append("")

    tk = stats.get("top_k_accuracy", {})
    if tk:
        lines.append("TOP-K ACCURACY")
        for k_name, v in tk.items():
            lines.append(f"  {k_name:<10}: {v:.2%}")
        lines.append("")

    rd = stats.get("rank_distribution_counts", {})
    rp = stats.get("rank_distribution_percent", {})
    if rd:
        lines.append("RANK DISTRIBUTION")
        lines.append(f"  {'bucket':>8}  {'count':>9}  {'pct':>7}")
        lines.append("  " + "-" * 30)
        for grp, cnt in rd.items():
            pct = rp.get(grp, 0.0)
            lines.append(f"  {grp:>8}  {cnt:>9,}  {pct:>6.2f}%")
        lines.append("")

    pa = stats.get("position_analysis", {})
    if pa:
        lines.append("POSITION ANALYSIS (by decile of compressed suffix)")
        lines.append("  (0–10% = first tokens in masked region, 90–100% = last)")
        labels    = pa.get("segment_labels", [])
        m_bits    = pa.get("segment_mean_bits", [])
        m_ranks   = pa.get("segment_mean_rank", [])
        r0_pcts   = pa.get("segment_rank0_pct", [])
        tok_cnts  = pa.get("segment_token_count", [])
        lines.append(f"  {'segment':>10}  {'tokens':>7}  {'mean bits':>10}  {'mean rank':>10}  {'rank=0 %':>9}")
        lines.append("  " + "-" * 55)
        for lbl, mb, mr, r0, tc in zip(labels, m_bits, m_ranks, r0_pcts, tok_cnts):
            mb_s = f"{mb:.4f}" if mb is not None else "  n/a"
            mr_s = f"{mr:.4f}" if mr is not None else "  n/a"
            r0_s = f"{r0:.2f}%" if r0 is not None else "  n/a"
            lines.append(f"  {lbl:>10}  {tc:>7,}  {mb_s:>10}  {mr_s:>10}  {r0_s:>9}")
        lines.append("")

    ta = stats.get("token_type_analysis")
    if ta:
        lines.append("TOKEN TYPE ANALYSIS")
        lines.append(f"  {'category':>14}  {'count':>7}  {'pct':>6}  {'mean bits':>10}  {'mean rank':>10}  {'rank=0 %':>9}")
        lines.append("  " + "-" * 68)
        for cat, info in sorted(ta.items()):
            lines.append(
                f"  {cat:>14}  {info['count']:>7,}  {info['pct_of_compressed']:>5.1f}%"
                f"  {info['mean_bits']:>10.4f}  {info['mean_rank']:>10.4f}  {info['rank_0_pct']:>8.2f}%"
            )
        lines.append("")

    ce = stats.get("char_entropy")
    if ce:
        lines.append("CHARACTER ENTROPY")
        lines.append(f"  text length         : {ce.get('text_length_chars', 0):,} chars")
        lines.append(f"  unique chars        : {ce.get('unique_chars', '?')}")
        lines.append(f"  H (bits/char)       : {ce.get('H_bits_per_char', '?')}")
        if "avg_chars_per_token" in ce:
            lines.append(f"  avg chars/token     : {ce.get('avg_chars_per_token', '?')}")
            lines.append(f"  H (bits/token)      : {ce.get('H_bits_per_token', '?')}")
        lines.append("")

    ci = stats.get("compression_info")
    if ci:
        lines.append("COMPRESSION INFO")
        inp = ci.get("input_text_bytes")
        out = ci.get("output_size_bytes")
        if inp is not None:
            lines.append(f"  input text          : {inp:,} bytes")
        if out is not None:
            lines.append(f"  output size         : {out:,} bytes")
        ratio = ci.get("compression_ratio")
        if ratio is not None:
            lines.append(f"  compression ratio   : {ratio:.4f}x")
        bpt = ci.get("bits_per_token")
        if bpt is not None:
            lines.append(f"  bits/token          : {bpt:.4f}")
        bpc = ci.get("bits_per_char")
        if bpc is not None:
            lines.append(f"  bits/char           : {bpc:.4f}")
        lines.append("")

    lines.append(sep)
    return lines


def _save_ac_stats(
    all_bits: list[float],
    all_ranks: list[int],
    all_pos: list[float],
    all_tids: list[int],
    args: Any,
    num_tokens_total: int,
    tokenizer=None,
    text: str | None = None,
    output_size_bytes: int | None = None,
    input_text_bytes: int | None = None,
) -> None:
    """Save detailed AC stats (bits, ranks, positions, token types, char entropy) to JSON + text."""
    from utils.stats import _classify_token, compute_char_entropy

    stats_dir = Path(args.stats_dir)
    stats_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.input_path.stem
    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")

    bits_arr  = np.array(all_bits,  dtype=np.float64)
    ranks_arr = np.array(all_ranks, dtype=np.int64)
    n         = len(bits_arr)

    # --- bits/token stats
    percentiles = np.percentile(bits_arr, [5, 10, 25, 50, 75, 90, 95])
    bits_stats = {
        "mean": float(bits_arr.mean()),
        "std":  float(bits_arr.std()),
        "min":  float(bits_arr.min()),
        "max":  float(bits_arr.max()),
        "p5":   float(percentiles[0]),
        "p10":  float(percentiles[1]),
        "p25":  float(percentiles[2]),
        "p50":  float(percentiles[3]),
        "p75":  float(percentiles[4]),
        "p90":  float(percentiles[5]),
        "p95":  float(percentiles[6]),
    }

    # --- bits histogram (0–1, 1–2, ..., 7–8, 8+)
    BITS_EDGES = list(range(9))
    bits_hist: dict = {}
    for lo, hi in zip(BITS_EDGES[:-1], BITS_EDGES[1:]):
        cnt = int(((bits_arr >= lo) & (bits_arr < hi)).sum())
        bits_hist[f"{lo}–{hi}"] = {"count": cnt, "pct": round(100.0 * cnt / n, 2)}
    cnt8 = int((bits_arr >= 8).sum())
    bits_hist["8+"] = {"count": cnt8, "pct": round(100.0 * cnt8 / n, 2)}

    # --- top-k accuracy
    top_k = {f"top_{k}": round(float((ranks_arr < k).mean()), 4) for k in [1, 5, 10, 50, 100]}

    # --- rank distribution
    rank_groups = {
        "0":       int((ranks_arr == 0).sum()),
        "1":       int((ranks_arr == 1).sum()),
        "2-4":     int(((ranks_arr >= 2)   & (ranks_arr <= 4)).sum()),
        "5-9":     int(((ranks_arr >= 5)   & (ranks_arr <= 9)).sum()),
        "10-49":   int(((ranks_arr >= 10)  & (ranks_arr <= 49)).sum()),
        "50-99":   int(((ranks_arr >= 50)  & (ranks_arr <= 99)).sum()),
        "100-499": int(((ranks_arr >= 100) & (ranks_arr <= 499)).sum()),
        "500+":    int((ranks_arr >= 500).sum()),
    }

    # --- Shannon entropy of rank distribution
    rank_counter = Counter(all_ranks)
    rank_entropy = -sum((c / n) * math.log2(c / n) for c in rank_counter.values())

    # --- position analysis (10 deciles)
    NUM_SEG = 10
    seg_bits:  list[list[float]] = [[] for _ in range(NUM_SEG)]
    seg_ranks: list[list[int]]   = [[] for _ in range(NUM_SEG)]
    for bv, rv, pf in zip(all_bits, all_ranks, all_pos):
        bucket = min(int(pf * NUM_SEG), NUM_SEG - 1)
        seg_bits[bucket].append(bv)
        seg_ranks[bucket].append(rv)

    position_analysis = {
        "num_segments":    NUM_SEG,
        "segment_labels":  [f"{i*10}–{(i+1)*10}%" for i in range(NUM_SEG)],
        "segment_mean_bits":  [round(_mean(s), 4) if s else None for s in seg_bits],
        "segment_mean_rank":  [round(_mean(s), 4) if s else None for s in seg_ranks],
        "segment_rank0_pct":  [
            round(100.0 * sum(1 for r in s if r == 0) / len(s), 2) if s else None
            for s in seg_ranks
        ],
        "segment_token_count": [len(s) for s in seg_bits],
    }

    # --- token type analysis (optional)
    token_type_analysis: dict | None = None
    if tokenizer is not None and all_tids:
        type_bits:  dict[str, list[float]] = {}
        type_ranks: dict[str, list[int]]   = {}
        for tid, bv, rv in zip(all_tids, all_bits, all_ranks):
            cat = _classify_token(tid, tokenizer)
            type_bits.setdefault(cat, []).append(bv)
            type_ranks.setdefault(cat, []).append(rv)
        token_type_analysis = {}
        for cat in sorted(type_bits):
            tb = type_bits[cat]
            tr = type_ranks[cat]
            token_type_analysis[cat] = {
                "count":           len(tb),
                "pct_of_compressed": round(100.0 * len(tb) / n, 2),
                "mean_bits":       round(_mean(tb), 4),
                "mean_rank":       round(_mean(tr), 4),
                "rank_0_pct":      round(100.0 * sum(1 for r in tr if r == 0) / len(tr), 2),
            }

    # --- character entropy (optional)
    char_entropy: dict | None = None
    if text is not None:
        char_entropy = compute_char_entropy(text, num_tokens=n)

    # --- meta
    _ct = getattr(args, "context_tokens", None)
    _mr = getattr(args, "mask_ratio", 1.0)
    stats: dict = {
        "_meta": {
            "timestamp":      datetime.now().isoformat(timespec="seconds"),
            "pipeline":       "ac",
            "input_file":     str(args.input_path),
            "model_name":     args.model_name,
            "tokenizer_name": getattr(args, "tokenizer_name", None),
            "mask_mode":      "context_tokens" if _ct is not None else "mask_ratio",
            "mask_ratio":     _mr,
            "context_tokens": _ct,
            "window_size":    getattr(args, "window_size", None),
            "quantization":   getattr(args, "quantization", None),
        },
        "num_tokens_total":           num_tokens_total,
        "num_positions_stats":        n,
        "bits_per_token":             bits_stats,
        "bits_histogram":             bits_hist,
        "top_k_accuracy":             top_k,
        "rank_distribution_counts":   rank_groups,
        "rank_distribution_percent":  {k: round(100.0 * v / n, 2) for k, v in rank_groups.items()},
        "rank_shannon_entropy_bits":  round(rank_entropy, 4),
        "position_analysis":          position_analysis,
    }
    if token_type_analysis is not None:
        stats["token_type_analysis"] = token_type_analysis
    if char_entropy is not None:
        stats["char_entropy"] = char_entropy

    # --- compression info (optional)
    if output_size_bytes is not None:
        _n_chr = len(text) if text else None
        _ci: dict = {"output_size_bytes": output_size_bytes}
        if input_text_bytes is not None:
            _ci["input_text_bytes"] = input_text_bytes
            if output_size_bytes > 0:
                _ci["compression_ratio"] = round(input_text_bytes / output_size_bytes, 4)
        if num_tokens_total > 0:
            _ci["bits_per_token"] = round(output_size_bytes * 8 / num_tokens_total, 4)
        if _n_chr and _n_chr > 0:
            _ci["bits_per_char"] = round(output_size_bytes * 8 / _n_chr, 4)
        stats["compression_info"] = _ci

    json_path = stats_dir / f"{prefix}_{ts}_ac_stats.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    summary_lines = _build_ac_text_summary(stats, prefix, args)
    txt_path = stats_dir / f"{prefix}_{ts}_ac_summary.txt"
    txt_path.write_text("\n".join(summary_lines), encoding="utf-8")
    logging.info("AC stats saved:\n  JSON: %s\n  text: %s", json_path, txt_path)


# ---------------------------------------------------------------------------
# Low-level batch helper (teacher-forcing, reusable by archive pipeline)
# ---------------------------------------------------------------------------

def _ac_encode_window_batch_tf(
    model,
    batch: list[torch.Tensor],
    bos_token_id: int,
    num_context: int,
    num_masked: int,
    batch_size: int,
    ac_total: int,
    use_rans: bool,
    device,
    collect_stats: bool = False,
) -> list[tuple]:
    """
    Teacher-forcing AC encoding for a batch of windows (all same width W).

    Pads to batch_size rows for CUDA matmul shape consistency (R11 fix):
    partial batches run with the same matmul shape as full ones so bfloat16
    logits are bit-exact, matching the decompress path.

    Returns one tuple per window (same order as *batch*):
      (ac_bytes, context_ids, bits_list, ranks_list, pos_list, tids_list)
    where bits/ranks/pos/tids are None when collect_stats=False.
    """
    B = len(batch)
    context_ids_batch = [w[0, :num_context].tolist() for w in batch]
    masked_ids_batch  = [w[0, num_context:].tolist()  for w in batch]

    full_seqs = torch.tensor(
        [[bos_token_id] + context_ids_batch[b] + masked_ids_batch[b] for b in range(B)],
        dtype=torch.long, device=device,
    )
    if B < batch_size:
        pad = full_seqs[:1].expand(batch_size - B, -1).clone()
        full_seqs = torch.cat([full_seqs, pad], dim=0)

    out        = model(full_seqs, use_cache=False)
    all_logits = out.logits[:B, num_context:num_context + num_masked, :]
    del out

    bits_lists  = [[] if collect_stats else None for _ in range(B)]
    ranks_lists = [[] if collect_stats else None for _ in range(B)]
    pos_lists   = [[] if collect_stats else None for _ in range(B)]
    tids_lists  = [[] if collect_stats else None for _ in range(B)]

    # Compute all softmax in one GPU op, then transfer once [B, nm, vocab] → CPU.
    all_probs    = torch.softmax(all_logits.float(), dim=-1)  # [B, nm, vocab] on GPU
    probs_np_all = all_probs.cpu().numpy()                     # single GPU→CPU transfer
    del all_logits, all_probs

    if collect_stats:
        for step in range(num_masked):
            for b in range(B):
                tid      = masked_ids_batch[b][step]
                p        = float(probs_np_all[b, step, tid])
                neg_log2 = -math.log2(max(p, 1e-45))
                bits_lists[b].append(neg_log2)
                ranks_lists[b].append(int((probs_np_all[b, step] > p).sum()))
                pos_lists[b].append(step / max(num_masked - 1, 1))
                tids_lists[b].append(tid)

    if use_rans:
        # Encode B independent RANS streams in parallel: constriction releases
        # the GIL so ThreadPoolExecutor gives real CPU parallelism.
        encs = [RansEncoder() for _ in range(B)]
        n_workers = min(B, os.cpu_count() or 1)

        def _encode_rans(b: int) -> bytes:
            symbols = np.array(masked_ids_batch[b], dtype=np.int32)
            probs   = probs_np_all[b].astype(np.float64)   # [nm, vocab]
            return encs[b].flush_from_batch(probs, symbols)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            ac_bytes_list = list(pool.map(_encode_rans, range(B)))
    else:
        # Range coder: Python implementation, no GIL release → sequential.
        # Transfer is already batched; only the per-symbol loop remains.
        encs = [RangeEncoder() for _ in range(B)]
        for step in range(num_masked):
            for b in range(B):
                tid    = masked_ids_batch[b][step]
                counts = quantize_probs(probs_np_all[b, step], ac_total, is_probs=True)
                cumsum = make_cumsum(counts)
                encs[b].encode(int(cumsum[tid]), int(cumsum[tid + 1]), ac_total)
        ac_bytes_list = [encs[b].flush() for b in range(B)]

    del probs_np_all

    return [
        (ac_bytes_list[b], context_ids_batch[b],
         bits_lists[b], ranks_lists[b], pos_lists[b], tids_lists[b])
        for b in range(B)
    ]


# ---------------------------------------------------------------------------
# Core encoding helper (reusable by archive pipeline)
# ---------------------------------------------------------------------------

def _ac_encode_file(
    model,
    tokenizer,
    text: str,
    args: Any,
    device,
    bos_token_id: int,
    use_kv_cache: bool = False,
) -> tuple[list[ACWindowData], dict]:
    """
    Tokenise *text*, split into windows, and run the batched KV-cache
    AC encoding loop.

    Parameters
    ----------
    model, tokenizer:
        Already-loaded, already-moved-to-device model and tokenizer.
    text:
        Raw input text to compress.
    args:
        CLI namespace with window_size, mask_ratio / context_tokens,
        batch_size, ac_total, ac_coder, stats, show_progress.
    device:
        Torch device the model lives on.
    bos_token_id:
        Token ID to use as the conditioning BOS prefix.

    Returns
    -------
    window_data : list[ACWindowData]
        Ready for :func:`serialize_ac_file`.
    partial_timings : dict
        Timing fields and counts for the caller to merge.

        Public keys: ``num_chars``, ``tokenization_seconds``,
        ``windowing_seconds``, ``ac_encoding_seconds``,
        ``inference_and_encoding_seconds`` (alias),
        ``model_forward_seconds``, ``encoding_overhead_seconds``,
        ``num_masked_tokens``, ``num_tokens`` (= num_masked_tokens),
        ``num_windows``, ``num_tokens_total``.

        Private keys (pop before persisting): ``_total_neg_log2``,
        ``_result_ac_bytes``.
    """
    partial_timings: dict = {}
    partial_timings["num_chars"] = len(text)

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------
    phase_start = timing_now()
    tokens = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    )
    input_ids        = tokens.input_ids  # [1, seq_len]
    num_tokens_total = input_ids.shape[1]
    partial_timings["tokenization_seconds"] = measure_elapsed_seconds(phase_start)
    partial_timings["num_tokens_total"]     = num_tokens_total

    logging.debug("Tokenised: %d tokens  shape=%s", num_tokens_total, tuple(input_ids.shape))

    if num_tokens_total == 0:
        partial_timings.update({
            "windowing_seconds":             0.0,
            "ac_encoding_seconds":           0.0,
            "inference_and_encoding_seconds": 0.0,
            "model_forward_seconds":          0.0,
            "encoding_overhead_seconds":      0.0,
            "num_masked_tokens":              0,
            "num_tokens":                     0,
            "num_windows":                    0,
            "_total_neg_log2":                0.0,
            "_result_ac_bytes":               [],
        })
        return [], partial_timings

    # ------------------------------------------------------------------
    # Window splitting
    # ------------------------------------------------------------------
    phase_start = timing_now()
    windows     = split_into_windows(input_ids, args.window_size)
    num_windows = len(windows)
    partial_timings["windowing_seconds"] = measure_elapsed_seconds(phase_start)

    logging.debug(
        "Split into %d windows  (window_size=%d, seq_len=%d)",
        num_windows, args.window_size, num_tokens_total,
    )

    # ------------------------------------------------------------------
    # Batched KV-cache inference + on-the-fly range encoding
    # ------------------------------------------------------------------
    total           = getattr(args, "ac_total",      DEFAULT_TOTAL)
    collect_stats   = getattr(args, "stats",          False)
    _context_tokens = getattr(args, "context_tokens", None)
    _mask_ratio     = getattr(args, "mask_ratio",     None) or 1.0
    batch_size      = max(1, getattr(args, "batch_size", None) or 1)
    use_rans        = getattr(args, "ac_coder",        "rans") == "rans"
    # Interval capture: compute (low,high) on GPU → transfer ~32 KB instead of ~2 GB
    use_ic          = not use_rans and str(device).startswith("cuda")

    result_ac_bytes: list = []
    phase_start           = timing_now()
    model_forward_seconds = 0.0
    num_masked_total      = 0

    # ------------------------------------------------------------------
    # Encoding helper — runs in a background thread.
    # probs_np_all : float32 [B, nm, vocab] — None when intervals_np provided.
    # intervals_np : int64  [B, nm, 2]      — GPU-precomputed (low, high) pairs.
    # Returns      : list[bytes] of length B (one encoded stream per window).
    # ------------------------------------------------------------------
    def _encode_batch(
        probs_np_all: "np.ndarray | None",
        masked_ids_batch: list,
        B: int,
        num_masked: int,
        intervals_np: "np.ndarray | None" = None,
    ) -> list:
        if use_rans:
            if B == 1:
                enc = RansEncoder()
                return [enc.flush_from_batch(
                    probs_np_all[0].astype(np.float64),
                    np.array(masked_ids_batch[0], dtype=np.int32),
                )]
            n_w = min(B, os.cpu_count() or 1)
            def _enc_b(b):
                enc = RansEncoder()
                return enc.flush_from_batch(
                    probs_np_all[b].astype(np.float64),
                    np.array(masked_ids_batch[b], dtype=np.int32),
                )
            with ThreadPoolExecutor(max_workers=n_w) as inner:
                return list(inner.map(_enc_b, range(B)))
        elif intervals_np is not None:
            # Interval capture path: (low, high) already quantised on GPU.
            result = []
            for b in range(B):
                enc = RangeEncoder()
                for step in range(num_masked):
                    enc.encode(
                        int(intervals_np[b, step, 0]),
                        int(intervals_np[b, step, 1]),
                        total,
                    )
                result.append(enc.flush())
            return result
        else:
            result = []
            for b in range(B):
                enc = RangeEncoder()
                for step in range(num_masked):
                    tid    = masked_ids_batch[b][step]
                    counts = quantize_probs(probs_np_all[b, step], total, is_probs=True)
                    cs     = make_cumsum(counts)
                    enc.encode(int(cs[tid]), int(cs[tid + 1]), total)
                result.append(enc.flush())
            return result

    def _collect(fut, meta):
        ac_bytes_b = fut.result()
        for b in range(meta["B"]):
            result_ac_bytes.append((
                ac_bytes_b[b], meta["snl2"][b], meta["ctx"][b],
                meta["bits"][b], meta["ranks"][b], meta["pos"][b], meta["tids"][b],
            ))

    def _stats_vec(probs_np_all, masked_ids_batch, B, num_masked):
        """Vectorized neg-log2 sums and per-token stats — replaces B×nm Python loop."""
        tids_np = np.array(masked_ids_batch, dtype=np.int64)       # [B, nm]
        b_idx   = np.arange(B,          dtype=np.int64)[:, None]   # [B, 1]
        s_idx   = np.arange(num_masked, dtype=np.int64)[None, :]   # [1, nm]
        target  = probs_np_all[b_idx, s_idx, tids_np]              # [B, nm] float32
        nl2     = -np.log2(np.maximum(target, np.float32(1e-45)))  # [B, nm]
        snl2    = nl2.sum(axis=1).tolist()                          # [B]
        if not collect_stats:
            return snl2, [None]*B, [None]*B, [None]*B, [None]*B
        ranks  = (probs_np_all > target[:, :, np.newaxis]).sum(axis=-1)  # [B, nm]
        pos    = (np.arange(num_masked, dtype=np.float32)
                  / max(num_masked - 1, 1)).tolist()
        bits_l  = [nl2[b].tolist()    for b in range(B)]
        ranks_l = [ranks[b].tolist()  for b in range(B)]
        pos_l   = [pos]  * B          # identical for every window — read-only downstream
        tids_l  = [list(masked_ids_batch[b]) for b in range(B)]
        return snl2, bits_l, ranks_l, pos_l, tids_l

    with torch.inference_mode():
        pbar = tqdm(
            total=len(windows),
            desc="AC compress",
            unit="window",
            disable=not getattr(args, "show_progress", False),
        )

        _pinned_buf  = None   # [batch_size, nm, vocab] float32 — TF path, CUDA only
        _pinned_step = None   # [B, vocab] float32             — KV path, CUDA only

        with ThreadPoolExecutor(max_workers=1) as executor:
            pending_fut  = None
            pending_meta = None

            for batch in _window_batches(windows, batch_size):
                B = len(batch)
                W = batch[0].shape[1]

                if _context_tokens is not None:
                    num_context = 0 if _context_tokens == 0 else min(_context_tokens, W - 1)
                    num_masked  = W - num_context
                elif _mask_ratio >= 1.0:
                    num_context = 0
                    num_masked  = W
                else:
                    num_masked  = max(1, min(int(round(W * _mask_ratio)), W - 1))
                    num_context = W - num_masked

                context_ids_batch = [batch[b][0, :num_context].tolist() for b in range(B)]
                masked_ids_batch  = [batch[b][0, num_context:].tolist()  for b in range(B)]
                num_masked_total += num_masked * B

                if not use_kv_cache:
                    # ── Teacher forcing ───────────────────────────────────────
                    full_seqs = torch.tensor(
                        [[bos_token_id] + context_ids_batch[b] + masked_ids_batch[b]
                         for b in range(B)],
                        dtype=torch.long, device=device,
                    )
                    if B < batch_size:
                        pad = full_seqs[:1].expand(batch_size - B, -1).clone()
                        full_seqs = torch.cat([full_seqs, pad], dim=0)
                    synchronize_device_if_needed(device)
                    fwd_start = timing_now()
                    out = model(full_seqs, use_cache=False)
                    synchronize_device_if_needed(device)
                    model_forward_seconds += measure_elapsed_seconds(fwd_start)
                    all_logits = out.logits[:B, num_context:num_context + num_masked, :]
                    del out

                    all_probs = torch.softmax(all_logits.float(), dim=-1)  # [B, nm, vocab]
                    del all_logits

                    if use_ic:
                        # Interval capture: quantise on GPU → transfer [B,nm,2] int64 (~32KB).
                        tids_gpu = torch.tensor(
                            masked_ids_batch, dtype=torch.long, device=device,
                        )                                                      # [B, nm]
                        lows_gpu, highs_gpu = _quantize_intervals_gpu(
                            all_probs, tids_gpu, total,
                        )
                        intervals_np = torch.stack(
                            [lows_gpu, highs_gpu], dim=-1,
                        ).cpu().numpy()                                        # [B, nm, 2] int64

                        if collect_stats:
                            # Ranks need the full distribution on CPU.
                            nonlocal_shape = (batch_size, num_masked, all_probs.shape[-1])
                            if _pinned_buf is None or _pinned_buf.shape != nonlocal_shape:
                                _pinned_buf = torch.empty(
                                    *nonlocal_shape, dtype=torch.float32, pin_memory=True,
                                )
                            _pinned_buf[:B].copy_(all_probs, non_blocking=True)
                            torch.cuda.synchronize()
                            probs_np_all = _pinned_buf[:B].numpy().copy()
                            sum_neg_log2s, bits_lists, ranks_lists, pos_lists, tids_lists = \
                                _stats_vec(probs_np_all, masked_ids_batch, B, num_masked)
                        else:
                            # Compute snl2 from target token probabilities on GPU.
                            b_idx = torch.arange(B, device=device, dtype=torch.long)[:, None]
                            s_idx = torch.arange(num_masked, device=device, dtype=torch.long)[None, :]
                            target_p = all_probs[b_idx, s_idx, tids_gpu].to(torch.float64)
                            nl2_gpu  = -torch.log2(target_p.clamp(min=1e-45))
                            sum_neg_log2s = nl2_gpu.sum(dim=1).cpu().tolist()
                            bits_lists = ranks_lists = pos_lists = tids_lists = [None] * B
                            probs_np_all = None
                        del all_probs

                    else:
                        intervals_np = None
                        # GPU→CPU: use pinned memory on CUDA for full PCIe bandwidth.
                        if str(device).startswith("cuda"):
                            nonlocal_shape = (batch_size, num_masked, all_probs.shape[-1])
                            if _pinned_buf is None or _pinned_buf.shape != nonlocal_shape:
                                _pinned_buf = torch.empty(
                                    *nonlocal_shape, dtype=torch.float32, pin_memory=True,
                                )
                            _pinned_buf[:B].copy_(all_probs, non_blocking=True)
                            torch.cuda.synchronize()
                            probs_np_all = _pinned_buf[:B].numpy().copy()
                        else:
                            probs_np_all = all_probs.cpu().numpy()
                        del all_probs

                        # Vectorized stats — replaces B×nm Python loop.
                        sum_neg_log2s, bits_lists, ranks_lists, pos_lists, tids_lists = \
                            _stats_vec(probs_np_all, masked_ids_batch, B, num_masked)

                else:
                    # ── KV-cache: token-by-token ──────────────────────────────
                    probs_acc     = [] if (not use_ic or collect_stats) else None
                    intervals_acc = [] if use_ic else None
                    snl2_acc      = [] if (use_ic and not collect_stats) else None

                    ctx_tensor = torch.tensor(
                        [[bos_token_id] + context_ids_batch[b] for b in range(B)],
                        dtype=torch.long, device=device,
                    )
                    synchronize_device_if_needed(device)
                    fwd_start = timing_now()
                    out = model(ctx_tensor, use_cache=True)
                    synchronize_device_if_needed(device)
                    model_forward_seconds += measure_elapsed_seconds(fwd_start)
                    past_kv = out.past_key_values
                    logits  = out.logits[:, -1, :]

                    for step in range(num_masked):
                        probs_step = torch.softmax(logits.float(), dim=-1)  # [B, vocab]

                        if use_ic:
                            tids_step_gpu = torch.tensor(
                                [masked_ids_batch[b][step] for b in range(B)],
                                dtype=torch.long, device=device,
                            )                                                  # [B]
                            lows_s, highs_s = _quantize_intervals_gpu(
                                probs_step.unsqueeze(1),
                                tids_step_gpu.unsqueeze(1),
                                total,
                            )                                                  # [B, 1] each
                            intervals_acc.append(torch.stack(
                                [lows_s.squeeze(1), highs_s.squeeze(1)], dim=-1,
                            ))                                                 # [B, 2]
                            if not collect_stats:
                                b_range = torch.arange(B, device=device, dtype=torch.long)
                                tp = probs_step[b_range, tids_step_gpu].to(torch.float64)
                                snl2_acc.append(-torch.log2(tp.clamp(min=1e-45)))  # [B]

                        if not use_ic or collect_stats:
                            # Pinned transfer: needed for RANS path or for rank stats.
                            if str(device).startswith("cuda"):
                                if _pinned_step is None or _pinned_step.shape != probs_step.shape:
                                    _pinned_step = torch.empty(probs_step.shape, dtype=probs_step.dtype, pin_memory=True)
                                _pinned_step.copy_(probs_step, non_blocking=True)
                                torch.cuda.synchronize()
                                probs_np = _pinned_step.numpy().copy()
                            else:
                                probs_np = probs_step.cpu().numpy()
                            probs_acc.append(probs_np)

                        if step < num_masked - 1:
                            tids_step = [masked_ids_batch[b][step] for b in range(B)]
                            next_toks = torch.tensor(
                                [[tids_step[b]] for b in range(B)],
                                dtype=torch.long, device=device,
                            )
                            synchronize_device_if_needed(device)
                            fwd_start = timing_now()
                            out = model(next_toks, past_key_values=past_kv, use_cache=True)
                            synchronize_device_if_needed(device)
                            model_forward_seconds += measure_elapsed_seconds(fwd_start)
                            past_kv = out.past_key_values
                            logits  = out.logits[:, -1, :]
                    del past_kv

                    if use_ic:
                        intervals_np = torch.stack(intervals_acc, dim=1).cpu().numpy()
                        if collect_stats:
                            probs_np_all = np.stack(probs_acc, axis=0).transpose(1, 0, 2)
                            sum_neg_log2s, bits_lists, ranks_lists, pos_lists, tids_lists = \
                                _stats_vec(probs_np_all, masked_ids_batch, B, num_masked)
                        else:
                            sum_neg_log2s = (
                                torch.stack(snl2_acc, dim=1).sum(dim=1).cpu().tolist()
                            )
                            bits_lists = ranks_lists = pos_lists = tids_lists = [None] * B
                            probs_np_all = None
                    else:
                        intervals_np = None
                        probs_np_all = np.stack(probs_acc, axis=0).transpose(1, 0, 2)
                        sum_neg_log2s, bits_lists, ranks_lists, pos_lists, tids_lists = \
                            _stats_vec(probs_np_all, masked_ids_batch, B, num_masked)

                # Collect previous batch encoding (ran during GPU forward above).
                if pending_fut is not None:
                    _collect(pending_fut, pending_meta)
                    pending_fut = pending_meta = None

                # Submit encoding for current batch — overlaps with next GPU forward.
                pending_fut  = executor.submit(
                    _encode_batch, probs_np_all, masked_ids_batch, B, num_masked, intervals_np,
                )
                pending_meta = dict(
                    B=B, ctx=context_ids_batch, snl2=sum_neg_log2s,
                    bits=bits_lists, ranks=ranks_lists, pos=pos_lists, tids=tids_lists,
                )

                pbar.update(B)

            # Collect final batch.
            if pending_fut is not None:
                _collect(pending_fut, pending_meta)

        pbar.close()

    _ac_encoding_seconds = measure_elapsed_seconds(phase_start)
    partial_timings["ac_encoding_seconds"]            = _ac_encoding_seconds
    partial_timings["inference_and_encoding_seconds"] = _ac_encoding_seconds  # backward-compat alias
    partial_timings["model_forward_seconds"]          = model_forward_seconds
    partial_timings["encoding_overhead_seconds"]      = max(
        0.0, _ac_encoding_seconds - model_forward_seconds,
    )
    partial_timings["num_masked_tokens"] = num_masked_total
    partial_timings["num_tokens"]        = num_masked_total  # alias required by archive pipeline
    partial_timings["num_windows"]       = num_windows

    logging.debug(
        "Inference + encoding done: %d windows, fwd=%.4fs, total=%.4fs",
        num_windows, model_forward_seconds, _ac_encoding_seconds,
    )

    # ------------------------------------------------------------------
    # Build ACWindowData list
    # ------------------------------------------------------------------
    ac_bytes_list       = [r[0] for r in result_ac_bytes]
    total_neg_log2      = sum(r[1] for r in result_ac_bytes)
    context_ids_per_win = [r[2] for r in result_ac_bytes]

    window_data = [
        ACWindowData(
            num_tokens        = windows[i].shape[1] - len(context_ids_per_win[i]),
            ac_bytes          = ac_bytes_list[i],
            context_token_ids = context_ids_per_win[i],
        )
        for i in range(num_windows)
    ]

    # Private keys — caller should pop before persisting to timings
    partial_timings["_total_neg_log2"]  = total_neg_log2
    partial_timings["_result_ac_bytes"] = result_ac_bytes

    return window_data, partial_timings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ac_compress(args: Any) -> tuple[bool, dict[str, float]]:
    """
    Run the AC compression pipeline.

    Parameters
    ----------
    args:
        Validated CLI namespace (or any object with the same attributes).
        Expected attributes:
          input_path, output_path, encoding,
          tokenizer_name, model_name, dtype, quantization, trust_remote_code,
          window_size, device, show_progress,
          mask_ratio (optional, defaults to 1.0),
          ac_total   (optional, defaults to DEFAULT_TOTAL),
          stats      (optional bool, defaults to False),
          stats_dir  (optional str,  defaults to './results/stats').

    Returns
    -------
    tuple[bool, dict[str, float]]
        ``(success, timing_breakdown)``
    """
    timings: dict[str, float] = {}

    try:
        # ------------------------------------------------------------------ #
        # Phase 1: Device selection                                           #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        device = select_device(args.device)
        timings["device_selection_seconds"] = measure_elapsed_seconds(phase_start)

        if device is None:
            logging.error("No suitable device found for AC compression.")
            return False, timings

        logging.debug("Selected device: %s", device)

        # ------------------------------------------------------------------ #
        # Phase 2: Model and tokeniser loading                                #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        tokenizer, model = select_tokenizer_and_model(
            args.tokenizer_name,
            args.model_name,
            args.dtype,
            quantization=args.quantization,
            trust_remote_code=args.trust_remote_code,
        )
        bos_token_id = get_bos_token_id(tokenizer)
        timings["model_tokenizer_load_seconds"] = measure_elapsed_seconds(phase_start)

        logging.debug(
            "Model and tokenizer loaded:\n  model:    %s\n  tok:      %s\n  quant:    %s",
            args.model_name, args.tokenizer_name, args.quantization,
        )

        phase_start = timing_now()
        model = model.to(device)
        model.eval()
        synchronize_device_if_needed(device)
        timings["model_move_to_device_seconds"] = measure_elapsed_seconds(phase_start)

        # ------------------------------------------------------------------ #
        # Phase 3: Read input and tokenise                                    #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        text = read_data(args.input_path, args.encoding)
        original_input_size = args.input_path.stat().st_size
        timings["read_input_seconds"] = measure_elapsed_seconds(phase_start)
        # LoRA: train on input text or load pre-trained adapter.
        # Must happen before torch.compile.
        phase_start = timing_now()
        model, _lora_bytes, _lora_stats = prepare_lora(model, tokenizer, text, args)
        synchronize_device_if_needed(device)
        timings["lora_seconds"]       = measure_elapsed_seconds(phase_start)
        timings["lora_used"]          = _lora_bytes is not None
        timings["lora_mode"]          = _lora_stats.get("lora_mode") or _lora_mode_from_args(args)
        timings["lora_adapter_bytes"] = len(_lora_bytes) if _lora_bytes is not None else 0
        timings.update({k: v for k, v in _lora_stats.items() if k != "lora_mode"})

        if getattr(args, "lora_only", False):
            logging.info("--lora-only: adapter ready, skipping compression.")
            return True, timings

        model = apply_model_optimizations(model, args)

        # ------------------------------------------------------------------ #
        # Phases 3b–5: Tokenise, window, and AC-encode (delegated helper)    #
        # ------------------------------------------------------------------ #
        window_data, _ac_timings = _ac_encode_file(
            model, tokenizer, text, args, device, bos_token_id,
            use_kv_cache=getattr(args, "kv", False),
        )
        total_neg_log2  = _ac_timings.pop("_total_neg_log2")
        result_ac_bytes = _ac_timings.pop("_result_ac_bytes")
        timings.update(_ac_timings)

        num_tokens_total = int(timings["num_tokens_total"])
        num_masked_total = int(timings["num_masked_tokens"])
        num_windows      = int(timings["num_windows"])

        if num_tokens_total == 0:
            logging.error("Input tokenised to zero tokens — nothing to compress.")
            return False, timings

        # These args-derived parameters are needed in Phase 6 header construction
        _context_tokens = getattr(args, "context_tokens", None)
        _mask_ratio     = getattr(args, "mask_ratio",     None) or 1.0
        batch_size      = max(1, getattr(args, "batch_size", None) or 1)
        use_rans        = getattr(args, "ac_coder",        "rans") == "rans"
        total           = getattr(args, "ac_total",        DEFAULT_TOTAL)
        collect_stats   = getattr(args, "stats",           False)

        # ------------------------------------------------------------------ #
        # Phase 6: Assemble AC binary file                                    #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()

        if _context_tokens is not None:
            _header_mask_ratio = (
                1.0 if _context_tokens == 0
                else (args.window_size - _context_tokens) / args.window_size
            )
        else:
            _header_mask_ratio = _mask_ratio

        header = ACHeader(
            model_name        = args.model_name,
            tokenizer_name    = args.tokenizer_name,
            dtype             = args.dtype,
            quantization      = args.quantization,
            window_size       = args.window_size,
            num_tokens_total  = num_tokens_total,
            mask_ratio        = _header_mask_ratio,
            ac_total          = total,
            trust_remote_code = args.trust_remote_code,
            batch_size        = batch_size,
            coder_type        = "rans" if use_rans else "range",
            has_seek_table    = getattr(args, "random_access", False),
            lora_bytes        = _lora_bytes,
            uses_kv_cache     = getattr(args, "kv", False),
        )
        blob, _ac_header_end = serialize_ac_file(header, window_data)

        timings["blob_build_seconds"] = measure_elapsed_seconds(phase_start)
        timings["raw_blob_bytes"]     = len(blob)
        timings["num_tokens_total"]   = num_tokens_total
        timings["num_windows"]        = num_windows
        timings["has_seek_table"]     = getattr(args, "random_access", False)
        timings["header_bytes"]       = _ac_header_end

        timings["bits_per_token"] = (
            len(blob) * 8 / num_tokens_total if num_tokens_total > 0 else None
        )
        timings["theoretical_bits_per_token"] = (
            total_neg_log2 / num_masked_total if num_masked_total > 0 else None
        )

        _mode_str = (
            f"context_tokens={_context_tokens}" if _context_tokens is not None
            else f"mask_ratio={_mask_ratio:.4f}"
        )
        logging.debug("Encoding mode: %s", _mode_str)

        # ------------------------------------------------------------------ #
        # Phase 6b: Optional stats                                            #
        # ------------------------------------------------------------------ #
        if collect_stats:
            all_bits  = [b   for r in result_ac_bytes for b   in (r[3] or [])]
            all_ranks = [rk  for r in result_ac_bytes for rk  in (r[4] or [])]
            all_pos   = [pos for r in result_ac_bytes for pos in (r[5] or [])]
            all_tids  = [tid for r in result_ac_bytes for tid in (r[6] or [])]
            if all_bits:
                _save_ac_stats(
                    all_bits, all_ranks, all_pos, all_tids,
                    args, num_tokens_total, tokenizer, text,
                    output_size_bytes=len(blob),
                    input_text_bytes=original_input_size,
                )

        # ------------------------------------------------------------------ #
        # Phase 7: Write output                                               #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        if not getattr(args, "dry_run", False):
            args.output_path.write_bytes(blob)
        timings["write_output_seconds"] = measure_elapsed_seconds(phase_start)

        ratio = original_input_size / len(blob) if len(blob) > 0 else 0.0
        logging.info(
            "AC compression complete.\n"
            "  tokens:              %d\n"
            "  masked tokens:       %d\n"
            "  windows:             %d\n"
            "  input:               %d bytes\n"
            "  output:              %d bytes\n"
            "  ratio:               %.3fx\n"
            "  bits/token (actual): %.4f\n"
            "  bits/token (theory): %.4f  (model cross-entropy on masked tokens)\n"
            "  output:              %s",
            num_tokens_total, num_masked_total, num_windows,
            original_input_size, len(blob), ratio,
            timings.get("bits_per_token") or 0.0,
            timings.get("theoretical_bits_per_token") or 0.0,
            args.output_path,
        )

        top_level_keys = [
            "device_selection_seconds",
            "model_tokenizer_load_seconds",
            "model_move_to_device_seconds",
            "read_input_seconds",
            "tokenization_seconds",
            "windowing_seconds",
            "inference_and_encoding_seconds",
            "blob_build_seconds",
            "write_output_seconds",
        ]
        timings["total_full_internal_seconds"] = sum(
            timings.get(k, 0.0) for k in top_level_keys
        )
        timings["core_pipeline_seconds"] = (
            timings["total_full_internal_seconds"]
            - timings.get("device_selection_seconds", 0.0)
            - timings.get("model_tokenizer_load_seconds", 0.0)
            - timings.get("model_move_to_device_seconds", 0.0)
        )

        return True, timings

    except UnicodeDecodeError as exc:
        logging.exception(
            "Failed to decode input '%s' with encoding '%s': %s",
            args.input_path, args.encoding, exc,
        )
        return False, timings

    except torch.cuda.OutOfMemoryError as exc:
        logging.exception("CUDA OOM during AC compression: %s", exc)
        return False, timings

    except RuntimeError as exc:
        logging.exception("Runtime error during AC compression: %s", exc)
        return False, timings

    except Exception as exc:
        logging.exception("Unexpected error during AC compression: %s", exc)
        return False, timings
