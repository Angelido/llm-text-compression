"""
stats.py — Compression statistics collection and reporting (rank pipeline).

Activated by --stats during rank-pipeline compression. Collects rich
statistics about the rank distribution produced by the LLM and writes
them to --stats-dir as a pair of timestamped files.

For AC-pipeline statistics see _save_ac_stats() in ac_compress.py.

Statistics collected
--------------------
global
    Total compressed tokens; mean/median/std/p95/p99 rank; rank-0, rank≤2,
    rank≤9, rank>100 rates; avg bits/rank (exp-Golomb); Shannon entropy of
    rank distribution (theoretical lower bound); savings over fixed 8-bit.

rank_distribution
    Histogram across buckets [0], [1], [2], [3–6], [7–14], [15–30], [31–100],
    [101+] with counts, percentages, and average exp-Golomb bits per bucket.

position_analysis
    Mean rank across 10 equal decile segments of the compressed suffix
    (0–10% = first compressed tokens; 90–100% = last). Reveals whether
    prediction difficulty correlates with position in the masked region.

window_analysis
    Per-window mean rank, max rank, and rank-0 rate. Identifies the hardest
    and easiest windows in the corpus.

token_type_analysis  (requires tokenizer)
    Mean rank broken down by token category:
      word_start   — BPE tokens beginning with Ġ / ▁ / space (word boundaries)
      continuation — mid-word BPE continuations
      numeric      — tokens that decode to digits only
      punctuation  — tokens that decode to punctuation only
      special      — BOS / EOS / padding tokens

overflow_stats  (only when --max-rank is set)
    Escape count and percentage; overflow mean, median, and max rank.

char_entropy
    Character-level Shannon entropy of the input text: H (bits/char),
    unique character count, avg chars/token, H (bits/token).  Provides an
    input-agnostic lower bound on compressibility from a character model.

compression_info  (rank pipeline, single-compressor mode only)
    Outer compressor, level, raw LLM blob size, compressed output size,
    and outer-compressor gain (raw_blob / output_size).

Output
------
  <stats-dir>/<stem>_<timestamp>_stats.json   full structured data
  <stats-dir>/<stem>_<timestamp>_summary.txt  human-readable report
"""

import json
import logging
import math
import string
from collections import Counter
from datetime import datetime
from pathlib import Path

from coders.rank_coders import eg_bits as _exp_golomb_bits


def _shannon_entropy(values: list[int]) -> float:
    """Shannon entropy in bits of a flat list of non-negative integers."""
    n = len(values)
    if n == 0:
        return 0.0
    counts = Counter(values)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def compute_char_entropy(text: str, num_tokens: int = 0) -> dict:
    """
    Character-level Shannon entropy of the input text.

    Returns a dict with H in bits/char and, when ``num_tokens > 0``,
    an estimate of bits/token and avg chars/token (useful for comparing
    with LLM cross-entropy).
    """
    n = len(text)
    if n == 0:
        return {}
    counts = Counter(text)
    H = -sum((c / n) * math.log2(c / n) for c in counts.values())
    result: dict = {
        "text_length_chars": n,
        "unique_chars": len(counts),
        "H_bits_per_char": round(H, 4),
    }
    if num_tokens > 0:
        avg_cpt = n / num_tokens
        result["avg_chars_per_token"] = round(avg_cpt, 4)
        result["H_bits_per_token"]    = round(H * avg_cpt, 4)
    return result


def _percentile(sorted_vals: list[float | int], p: float) -> float:
    """p-th percentile (0–100) from a sorted list (linear interpolation)."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    idx = (n - 1) * p / 100.0
    lo = int(idx)
    hi = lo + 1
    frac = idx - lo
    if hi >= n:
        return float(sorted_vals[-1])
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _mean(values: list[int | float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(sorted_vals: list[int | float]) -> float:
    return _percentile(sorted_vals, 50.0)


def _std(values: list[int | float], mu: float) -> float:
    if len(values) < 2:
        return 0.0
    return math.sqrt(sum((x - mu) ** 2 for x in values) / (len(values) - 1))


# ====================================================
# Token type classification
# ====================================================

_PUNCT = set(string.punctuation + "–—…''""«»")

def _classify_token(token_id: int, tokenizer) -> str:
    """
    Classify a token into one of five categories.

    Categories
    ----------
    word_start    Token whose surface form starts with a space / Ġ / ▁ (BPE
                  word boundary marker). Includes word-initial numeric tokens.
    numeric       Token that decodes to digits only (no word boundary marker).
    punctuation   Token that decodes exclusively to punctuation characters.
    special       BOS / EOS / padding or other tokens wrapped in < >.
    continuation  Everything else (mid-word BPE continuation).
    """
    try:
        raw = tokenizer.convert_ids_to_tokens([token_id])[0] or ""
    except Exception:
        return "special"

    if not raw:
        return "special"

    # Special tokens: <s>, </s>, [PAD], etc.
    if (raw.startswith("<") and raw.endswith(">")) or (raw.startswith("[") and raw.endswith("]")):
        return "special"

    # Strip BPE word-boundary markers
    has_boundary = raw[0] in ("Ġ", "▁", " ")
    inner = raw.lstrip("Ġ▁ ")

    if not inner:
        return "special"

    if inner.isdigit():
        return "numeric"

    if all(c in _PUNCT for c in inner):
        return "punctuation"

    if has_boundary:
        return "word_start"

    return "continuation"


# ====================================================
# Rank bucket definitions
# ====================================================

RANK_BUCKETS: list[tuple[str, int, int]] = [
    ("0",       0,   0),
    ("1",       1,   1),
    ("2",       2,   2),
    ("3–6",     3,   6),
    ("7–14",    7,  14),
    ("15–30",  15,  30),
    ("31–100", 31, 100),
    ("101+",  101, 10**9),
]

def _bucket_for_rank(rank: int) -> str:
    for label, lo, hi in RANK_BUCKETS:
        if lo <= rank <= hi:
            return label
    return "101+"

def _avg_bits_in_bucket(lo: int, hi: int) -> float:
    """Average exp-Golomb bits for ranks in [lo, hi] (capped at lo+99)."""
    if hi > lo + 99:
        hi = lo + 99
    values = [_exp_golomb_bits(r) for r in range(lo, hi + 1)]
    return _mean(values)


# ====================================================
# Core collection
# ====================================================

def collect_rank_stats(
    encoded_windows: list[list[int]],
    visible_positions_per_window: list[list[int]],
    tokenizer=None,
    original_windows: list[list[int]] | None = None,
    max_rank: int | None = None,
    text: str | None = None,
) -> dict:
    """
    Compute all statistics from rank-encoded windows.

    Parameters
    ----------
    encoded_windows : list[list[int]]
        Output of the rank-inference phase: each list has ``window_length``
        entries where visible positions hold token IDs and compressed
        positions hold rank values.
    visible_positions_per_window : list[list[int]]
        Visible (context) positions for each window.
    tokenizer : PreTrainedTokenizer | None
        When provided, enables token-type analysis by classifying the original
        token at each compressed position.
    original_windows : list[list[int]] | None
        Original token IDs for every position in every window (same shape as
        ``encoded_windows``).  Required for token-type analysis; when ``None``
        that section is omitted.
    max_rank : int | None
        When set, tracks how many tokens triggered the escape mechanism.

    Returns
    -------
    dict
        Nested statistics dictionary ready for JSON serialisation.
    """
    # --- Extract raw ranks and metadata -----------------------------------------
    all_ranks: list[int] = []
    # (rank, position_fraction_in_suffix)
    position_records: list[tuple[int, float]] = []
    # Per-window aggregates
    per_window_mean: list[float] = []
    per_window_max: list[int] = []
    per_window_rank0_pct: list[float] = []
    # Token type: {category: [ranks]}
    type_ranks: dict[str, list[int]] = {}
    # Overflow (ranks above max_rank)
    overflow_ranks: list[int] = []

    for window_idx, (window, vis_pos) in enumerate(
        zip(encoded_windows, visible_positions_per_window)
    ):
        vis_set = set(vis_pos)
        comp_positions = [p for p in range(len(window)) if p not in vis_set]
        if not comp_positions:
            continue

        n_comp = len(comp_positions)
        window_ranks: list[int] = []

        for suffix_idx, pos in enumerate(comp_positions):
            rank = window[pos]
            all_ranks.append(rank)
            window_ranks.append(rank)

            # Position fraction within the compressed suffix (0.0 = first, 1.0 = last)
            rel = suffix_idx / max(n_comp - 1, 1)
            position_records.append((rank, rel))

            # Token type
            if tokenizer is not None and original_windows is not None:
                try:
                    orig_id = original_windows[window_idx][pos]
                    cat = _classify_token(orig_id, tokenizer)
                except (IndexError, Exception):
                    cat = "special"
                type_ranks.setdefault(cat, []).append(rank)

            # Overflow tracking
            if max_rank is not None and rank > max_rank:
                overflow_ranks.append(rank)

        if window_ranks:
            per_window_mean.append(_mean(window_ranks))
            per_window_max.append(max(window_ranks))
            per_window_rank0_pct.append(
                100.0 * sum(1 for r in window_ranks if r == 0) / len(window_ranks)
            )

    if not all_ranks:
        return {"error": "No compressed tokens found."}

    # --- Global stats -----------------------------------------------------------
    sorted_ranks = sorted(all_ranks)
    mu = _mean(all_ranks)
    bits_used = [_exp_golomb_bits(r) for r in all_ranks]
    avg_bits = _mean(bits_used)
    entropy = _shannon_entropy(all_ranks)
    n_total = len(all_ranks)

    global_stats = {
        "total_compressed_tokens": n_total,
        "mean_rank": round(mu, 4),
        "median_rank": round(_median(sorted_ranks), 4),
        "std_rank": round(_std(all_ranks, mu), 4),
        "p95_rank": round(_percentile(sorted_ranks, 95), 1),
        "p99_rank": round(_percentile(sorted_ranks, 99), 1),
        "max_rank_observed": sorted_ranks[-1],
        "rank_0_pct": round(100.0 * sum(1 for r in all_ranks if r == 0) / n_total, 2),
        "rank_le2_pct": round(100.0 * sum(1 for r in all_ranks if r <= 2) / n_total, 2),
        "rank_le9_pct": round(100.0 * sum(1 for r in all_ranks if r <= 9) / n_total, 2),
        "rank_gt100_pct": round(100.0 * sum(1 for r in all_ranks if r > 100) / n_total, 2),
        "avg_bits_per_rank_expgolomb": round(avg_bits, 4),
        "shannon_entropy_bits": round(entropy, 4),
        "savings_vs_fixed_8bit_pct": round(100.0 * (1.0 - avg_bits / 8.0), 2),
        "savings_vs_entropy_bits": round(avg_bits - entropy, 4),
    }

    # --- Rank distribution histogram --------------------------------------------
    bucket_counts = [
        sum(1 for r in all_ranks if lo <= r <= hi)
        for _, lo, hi in RANK_BUCKETS
    ]
    distribution = {
        "buckets": [label for label, _, _ in RANK_BUCKETS],
        "counts": bucket_counts,
        "percentages": [round(100.0 * c / n_total, 2) for c in bucket_counts],
        "avg_bits_per_bucket": [
            round(_avg_bits_in_bucket(lo, hi), 2) for _, lo, hi in RANK_BUCKETS
        ],
    }

    # --- Position analysis (10 decile segments) ---------------------------------
    NUM_SEGMENTS = 10
    segments: list[list[int]] = [[] for _ in range(NUM_SEGMENTS)]
    for rank, rel in position_records:
        bucket = min(int(rel * NUM_SEGMENTS), NUM_SEGMENTS - 1)
        segments[bucket].append(rank)

    position_analysis = {
        "num_segments": NUM_SEGMENTS,
        "segment_labels": [f"{i*10}–{(i+1)*10}%" for i in range(NUM_SEGMENTS)],
        "segment_mean_rank": [
            round(_mean(seg), 4) if seg else None for seg in segments
        ],
        "segment_median_rank": [
            round(_median(sorted(seg)), 4) if seg else None for seg in segments
        ],
        "segment_rank0_pct": [
            round(100.0 * sum(1 for r in seg if r == 0) / len(seg), 2) if seg else None
            for seg in segments
        ],
        "segment_token_count": [len(seg) for seg in segments],
    }

    # --- Window-level analysis --------------------------------------------------
    hardest_idx = int(per_window_mean.index(max(per_window_mean))) if per_window_mean else None
    easiest_idx = int(per_window_mean.index(min(per_window_mean))) if per_window_mean else None
    window_analysis = {
        "num_windows": len(per_window_mean),
        "mean_rank_per_window": [round(v, 4) for v in per_window_mean],
        "max_rank_per_window": per_window_max,
        "rank0_pct_per_window": [round(v, 2) for v in per_window_rank0_pct],
        "hardest_window_idx": hardest_idx,
        "hardest_window_mean_rank": round(per_window_mean[hardest_idx], 4) if hardest_idx is not None else None,
        "easiest_window_idx": easiest_idx,
        "easiest_window_mean_rank": round(per_window_mean[easiest_idx], 4) if easiest_idx is not None else None,
    }

    # --- Token type analysis (optional) ----------------------------------------
    token_type_analysis: dict | None = None
    if type_ranks:
        token_type_analysis = {}
        for cat, ranks in sorted(type_ranks.items()):
            s = sorted(ranks)
            token_type_analysis[cat] = {
                "count": len(ranks),
                "pct_of_compressed": round(100.0 * len(ranks) / n_total, 2),
                "mean_rank": round(_mean(ranks), 4),
                "median_rank": round(_median(s), 4),
                "rank_0_pct": round(100.0 * sum(1 for r in ranks if r == 0) / len(ranks), 2),
            }

    # --- Overflow stats (optional) ----------------------------------------------
    overflow_stats: dict | None = None
    if max_rank is not None:
        s_ov = sorted(overflow_ranks)
        overflow_stats = {
            "max_rank_threshold": max_rank,
            "escape_count": len(overflow_ranks),
            "escape_pct": round(100.0 * len(overflow_ranks) / n_total, 4),
            "overflow_mean_rank": round(_mean(overflow_ranks), 2) if overflow_ranks else None,
            "overflow_median_rank": round(_median(s_ov), 2) if overflow_ranks else None,
            "overflow_max_rank": s_ov[-1] if overflow_ranks else None,
        }

    # --- Character-level entropy (optional) -------------------------------------
    char_entropy: dict | None = None
    if text is not None:
        char_entropy = compute_char_entropy(text, num_tokens=n_total)

    # --- Token-level entropy (optional) -----------------------------------------
    # Shannon entropy of the token ID distribution at compressed positions.
    # Measures text predictability independently of the LLM.
    token_entropy: dict | None = None
    if original_windows is not None:
        compressed_tids: list[int] = []
        for window, vis_pos in zip(original_windows, visible_positions_per_window):
            vis_set = set(vis_pos)
            for pos in range(len(window)):
                if pos not in vis_set:
                    compressed_tids.append(window[pos])
        if compressed_tids:
            token_entropy = {
                "compressed_token_count": len(compressed_tids),
                "unique_tokens": len(set(compressed_tids)),
                "H_bits_per_token": round(_shannon_entropy(compressed_tids), 4),
            }

    # Total tokens (visible + compressed) across all windows
    global_stats["total_tokens"] = sum(len(w) for w in encoded_windows)

    # --- Assemble ---------------------------------------------------------------
    result: dict = {
        "global": global_stats,
        "rank_distribution": distribution,
        "position_analysis": position_analysis,
        "window_analysis": window_analysis,
    }
    if token_type_analysis is not None:
        result["token_type_analysis"] = token_type_analysis
    if overflow_stats is not None:
        result["overflow_stats"] = overflow_stats
    if char_entropy is not None:
        result["char_entropy"] = char_entropy
    if token_entropy is not None:
        result["token_entropy"] = token_entropy

    return result


# ====================================================
# Output
# ====================================================

def _build_text_summary(stats: dict, prefix: str, args=None) -> str:
    """Render a human-readable summary of the statistics."""
    lines: list[str] = []
    sep = "=" * 60

    lines.append(sep)
    lines.append(f"COMPRESSION STATISTICS — {prefix}")
    if args is not None:
        _ct_hdr = getattr(args, "context_tokens", None)
        _mr_hdr = getattr(args, "mask_ratio", "?")
        lines.append(f"  model      : {getattr(args, 'model_name', '?')}")
        lines.append(f"  tokenizer  : {getattr(args, 'tokenizer_name', '?')}")
        lines.append(f"  input      : {getattr(args, 'input_path', '?')}")
        if _ct_hdr is not None:
            lines.append(f"  mask_mode  : context_tokens={_ct_hdr}")
        else:
            lines.append(f"  mask_mode  : mask_ratio={_mr_hdr}")
        lines.append(f"  max_rank   : {getattr(args, 'max_rank', None)}")
    lines.append(sep)

    g = stats.get("global", {})
    lines.append("GLOBAL")
    lines.append(f"  total tokens        : {g.get('total_tokens', '?'):,}")
    lines.append(f"  compressed tokens   : {g.get('total_compressed_tokens', '?'):,}")
    lines.append(f"  mean rank           : {g.get('mean_rank', '?')}")
    lines.append(f"  median rank         : {g.get('median_rank', '?')}")
    lines.append(f"  std rank            : {g.get('std_rank', '?')}")
    lines.append(f"  p95 rank            : {g.get('p95_rank', '?')}")
    lines.append(f"  max rank observed   : {g.get('max_rank_observed', '?')}")
    lines.append(f"  rank=0 rate         : {g.get('rank_0_pct', '?')} %")
    lines.append(f"  rank ≤ 2 rate       : {g.get('rank_le2_pct', '?')} %")
    lines.append(f"  rank ≤ 9 rate       : {g.get('rank_le9_pct', '?')} %")
    lines.append(f"  rank > 100 rate     : {g.get('rank_gt100_pct', '?')} %")
    lines.append(f"  avg bits/rank       : {g.get('avg_bits_per_rank_expgolomb', '?')} (exp-Golomb)")
    lines.append(f"  Shannon entropy     : {g.get('shannon_entropy_bits', '?')} bits")
    lines.append(f"  savings vs 8-bit    : {g.get('savings_vs_fixed_8bit_pct', '?')} %")
    lines.append("")

    d = stats.get("rank_distribution", {})
    lines.append("RANK DISTRIBUTION")
    buckets  = d.get("buckets", [])
    counts   = d.get("counts", [])
    pcts     = d.get("percentages", [])
    avg_bits = d.get("avg_bits_per_bucket", [])
    header = f"  {'bucket':>8}  {'count':>9}  {'pct':>7}  {'avg bits':>9}"
    lines.append(header)
    lines.append("  " + "-" * 38)
    for b, c, p, ab in zip(buckets, counts, pcts, avg_bits):
        lines.append(f"  {b:>8}  {c:>9,}  {p:>6.2f}%  {ab:>9.2f}")
    lines.append("")

    pa = stats.get("position_analysis", {})
    lines.append("POSITION ANALYSIS (rank by decile of compressed suffix)")
    lines.append("  (0–10% = first tokens after visible prefix, 90–100% = last)")
    labels      = pa.get("segment_labels", [])
    means       = pa.get("segment_mean_rank", [])
    rank0_pcts  = pa.get("segment_rank0_pct", [])
    tok_counts  = pa.get("segment_token_count", [])
    lines.append(f"  {'segment':>10}  {'tokens':>7}  {'mean rank':>10}  {'rank=0 %':>9}")
    lines.append("  " + "-" * 42)
    for lbl, m, r0, tc in zip(labels, means, rank0_pcts, tok_counts):
        m_s  = f"{m:.4f}"  if m  is not None else "  n/a"
        r0_s = f"{r0:.2f}%" if r0 is not None else "  n/a"
        lines.append(f"  {lbl:>10}  {tc:>7,}  {m_s:>10}  {r0_s:>9}")
    lines.append("")

    wa = stats.get("window_analysis", {})
    lines.append("WINDOW ANALYSIS")
    lines.append(f"  num windows         : {wa.get('num_windows', '?')}")
    lines.append(f"  hardest window      : #{wa.get('hardest_window_idx', '?')}  "
                 f"(mean rank {wa.get('hardest_window_mean_rank', '?')})")
    lines.append(f"  easiest window      : #{wa.get('easiest_window_idx', '?')}  "
                 f"(mean rank {wa.get('easiest_window_mean_rank', '?')})")
    lines.append("")

    ta = stats.get("token_type_analysis")
    if ta:
        lines.append("TOKEN TYPE ANALYSIS")
        lines.append(f"  {'category':>14}  {'count':>7}  {'pct':>6}  {'mean rank':>10}  {'rank=0 %':>9}")
        lines.append("  " + "-" * 54)
        for cat, info in sorted(ta.items()):
            lines.append(
                f"  {cat:>14}  {info['count']:>7,}  {info['pct_of_compressed']:>5.1f}%"
                f"  {info['mean_rank']:>10.4f}  {info['rank_0_pct']:>8.2f}%"
            )
        lines.append("")

    ov = stats.get("overflow_stats")
    if ov:
        lines.append("OVERFLOW STATS (--max-rank active)")
        lines.append(f"  threshold           : {ov.get('max_rank_threshold', '?')}")
        lines.append(f"  escaped tokens      : {ov.get('escape_count', '?'):,}  "
                     f"({ov.get('escape_pct', '?')} %)")
        lines.append(f"  overflow mean rank  : {ov.get('overflow_mean_rank', '?')}")
        lines.append(f"  overflow max rank   : {ov.get('overflow_max_rank', '?')}")
        lines.append("")

    ce = stats.get("char_entropy")
    if ce:
        lines.append("CHARACTER ENTROPY")
        n_chars = ce.get("text_length_chars", 0)
        lines.append(f"  text length         : {n_chars:,} chars")
        lines.append(f"  unique chars        : {ce.get('unique_chars', '?')}")
        lines.append(f"  H (bits/char)       : {ce.get('H_bits_per_char', '?')}")
        if "avg_chars_per_token" in ce:
            lines.append(f"  avg chars/token     : {ce.get('avg_chars_per_token', '?')}")
            lines.append(f"  H (bits/token)      : {ce.get('H_bits_per_token', '?')}")
        lines.append("")

    te = stats.get("token_entropy")
    if te:
        lines.append("TOKEN ENTROPY (compressed positions)")
        lines.append(f"  token count         : {te.get('compressed_token_count', '?'):,}")
        lines.append(f"  unique tokens       : {te.get('unique_tokens', '?'):,}")
        lines.append(f"  H (bits/token)      : {te.get('H_bits_per_token', '?')}")
        lines.append("")

    ci = stats.get("compression_info")
    if ci:
        comp = ci.get("compressor", "?")
        lvl  = ci.get("level", "?")
        raw  = ci.get("raw_blob_bytes")
        out  = ci.get("output_size_bytes")
        lines.append("COMPRESSION INFO")
        if comp is not None:
            lines.append(f"  compressor          : {comp} (level {lvl})")
        if raw is not None:
            lines.append(f"  raw LLM blob        : {raw:,} bytes")
        inp = ci.get("input_text_bytes")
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
        gain = ci.get("outer_compressor_gain")
        if gain is not None:
            lines.append(f"  outer gain          : {gain:.4f}x")
        lines.append("")

    lines.append(sep)
    return "\n".join(lines)


def save_stats(
    stats: dict,
    stats_dir: str | Path,
    prefix: str,
    args=None,
    compression_info: dict | None = None,
) -> None:
    """
    Write statistics to disk and log a human-readable summary.

    Creates two files in ``stats_dir``:
      <prefix>_<timestamp>_stats.json    — full structured data
      <prefix>_<timestamp>_summary.txt   — human-readable report

    Parameters
    ----------
    stats : dict
        Output of ``collect_rank_stats``.
    stats_dir : str | Path
        Directory where files will be written (created if absent).
    prefix : str
        Short identifier (e.g. input file stem) included in filenames.
    args : argparse.Namespace | None
        Full args namespace; metadata is embedded in the summary and JSON.
    """
    out_dir = Path(stats_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{prefix}_{ts}"

    # Embed metadata in JSON
    output = dict(stats)
    _ct = getattr(args, "context_tokens", None) if args else None
    _mr = getattr(args, "mask_ratio", None) if args else None
    output["_meta"] = {
        "timestamp":      datetime.now().isoformat(timespec="seconds"),
        "pipeline":       "rank",
        "input_file":     str(getattr(args, "input_path", None)),
        "model_name":     getattr(args, "model_name", None),
        "tokenizer_name": getattr(args, "tokenizer_name", None),
        "mask_mode":      "context_tokens" if _ct is not None else "mask_ratio",
        "mask_ratio":     _mr,
        "context_tokens": _ct,
        "window_size":    getattr(args, "window_size", None),
        "max_rank":       getattr(args, "max_rank", None),
        "quantization":   getattr(args, "quantization", None),
    }
    if compression_info is not None:
        output["compression_info"] = compression_info

    json_path = out_dir / f"{base}_stats.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    summary = _build_text_summary(stats, prefix, args)
    txt_path = out_dir / f"{base}_summary.txt"
    txt_path.write_text(summary, encoding="utf-8")

    logging.info("\n%s", summary)
    logging.info(
        "Statistics written.\n  json   : %s\n  summary: %s",
        json_path, txt_path,
    )
