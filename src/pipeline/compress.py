"""
compress.py — LLM-based text compression pipeline.

Pipeline
--------
1. Load tokeniser and model (optionally quantised).
2. Tokenise the input text with truncation disabled.
3. Split tokens into fixed-size windows.
4. Build a suffix-compression mask: the last (mask_ratio × window) tokens of
   each window are the positions to compress; the rest are visible context.
5. Run batched causal-LM forward passes to compute, for each masked position,
   the *rank* of the true token in the model's sorted logit distribution.
6. Encode ranks with exponential-Golomb coding and visible token IDs as
   varints (see llm_file_format.py for the full payload layout).
7. Serialise a self-describing binary header (model name, tokeniser name,
   dtype, device, quantisation, window schedule, optional max-rank).
8. Append a CRC32 checksum of the raw blob.
9. Apply the outer compressor(s) and write to disk.
   In single-compressor mode: one output file.
   In multi-compress mode (--multi-compress): one output file per built-in
   variant (zstd-9, zstd-22, bzip2-9, gzip-9, lzma-9). Steps 1-8 run once;
   step 9 repeats per variant.
"""
import logging
import argparse
import gzip
import lzma
import sys
import zlib
import torch
import zstandard as zstd
import bz2
from pathlib import Path
from tqdm import tqdm

from utils.data import read_data
from formats.llm_file_format import (
    decode_varint,
    encode_varint,
    encode_window_payloads,
    build_compression_header,
    serialize_compression_header,
    encode_seek_table,
)
from coders.rank_coders import (
    find_optimal_max_rank,
    find_optimal_enc_param,
    find_optimal_dense,
)
from utility import (
    apply_model_optimizations,
    prepare_lora,
    _lora_mode as _lora_mode_from_args,
    select_device,
    select_tokenizer_and_model,
    get_bos_token_id,
    timing_now,
    measure_elapsed_seconds,
    synchronize_device_if_needed,
)


# ====================================================
# Tokenization helpers
# ====================================================

def split_into_windows(
    input_ids: torch.Tensor,
    window_size: int,
) -> list[torch.Tensor]:
    """
    Split the input token sequence into consecutive context windows.

    Parameters
    ----------
    input_ids : torch.Tensor
        Shape [1, seq_len].
    window_size : int
        Maximum tokens per window.

    Returns
    -------
    list[torch.Tensor]
        Each element has shape [1, window_len] where window_len <= window_size.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must have shape [1, seq_len].")
    seq_len = input_ids.shape[1]
    if seq_len == 0:
        raise ValueError("input_ids cannot be empty.")
    return [
        input_ids[:, start:min(start + window_size, seq_len)]
        for start in range(0, seq_len, window_size)
    ]


def prepend_bos_to_windows(
    windows_tensor: torch.Tensor,
    bos_token_id: int,
) -> torch.Tensor:
    """
    Prepend the BOS token to each window in a batch.

    Parameters
    ----------
    windows_tensor : torch.Tensor
        Shape [num_windows, seq_len].
    bos_token_id : int
        BOS token ID to prepend.

    Returns
    -------
    torch.Tensor
        Shape [num_windows, seq_len + 1].
    """
    if windows_tensor.ndim != 2:
        raise ValueError("windows_tensor must have shape [num_windows, seq_len].")
    bos_column = torch.full(
        (windows_tensor.shape[0], 1),
        fill_value=bos_token_id,
        dtype=windows_tensor.dtype,
        device=windows_tensor.device,
    )
    return torch.cat([bos_column, windows_tensor], dim=1)


def build_suffix_compression_mask(
    input_ids: torch.Tensor,
    mask_ratio: float = None,
    context_count: int = None,
) -> torch.Tensor:
    """
    Build the boolean suffix-compression mask for a batch of windows.

    True marks positions that belong to the compressed suffix. The prefix
    (visible) tokens are left as False.

    Exactly one of ``mask_ratio`` or ``context_count`` must be supplied:
    - ``mask_ratio``: fraction of tokens to compress (0 < ratio <= 1).
    - ``context_count``: fixed number of leading positions to leave unmasked;
      the remaining positions are masked.

    Parameters
    ----------
    input_ids : torch.Tensor
        Shape [num_windows, seq_len].
    mask_ratio : float, optional
    context_count : int, optional

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape [num_windows, seq_len].
    """
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [num_windows, seq_len].")
    if (mask_ratio is None) == (context_count is None):
        raise ValueError("Exactly one of mask_ratio or context_count must be provided.")

    num_windows, seq_len = input_ids.shape
    to_mask = torch.zeros((num_windows, seq_len), dtype=torch.bool, device=input_ids.device)

    if seq_len < 2:
        return to_mask

    if context_count is not None:
        num_to_mask = seq_len - context_count
    else:
        if not (0.0 < mask_ratio <= 1.0):
            raise ValueError("mask_ratio must satisfy 0 < mask_ratio <= 1.")
        num_to_mask = int(round(seq_len * mask_ratio))

    num_to_mask = max(1, min(num_to_mask, seq_len - 1))
    to_mask[:, seq_len - num_to_mask:] = True
    return to_mask


# ====================================================
# Rank computation (vectorized)
# ====================================================

def _compute_ranks_for_selected_positions_vectorized(
    selected_logits: torch.Tensor,
    true_token_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Return the rank of each true token in its sorted logit distribution.

    Tie-break: higher logit first; equal logits broken by smaller token ID.
    Shapes: logits [N, vocab], token_ids [N] → ranks [N] (torch.long).
    """
    if selected_logits.ndim != 2:
        raise ValueError("selected_logits must have shape [num_selected, vocab_size].")
    if true_token_ids.ndim != 1:
        raise ValueError("true_token_ids must have shape [num_selected].")
    if selected_logits.shape[0] != true_token_ids.shape[0]:
        raise ValueError("selected_logits and true_token_ids must have the same length.")

    true_token_ids = true_token_ids.to(torch.long)

    true_logits = selected_logits.gather(
        dim=1,
        index=true_token_ids.unsqueeze(1),
    )

    greater_counts = (selected_logits > true_logits).sum(dim=1, dtype=torch.long)

    equal_matches = (selected_logits == true_logits).to(torch.int32)
    equal_before_counts = (
        equal_matches.cumsum(dim=1)
        .gather(dim=1, index=true_token_ids.unsqueeze(1))
        .squeeze(1)
        .to(torch.long)
        - 1
    )

    return greater_counts + equal_before_counts


def _compute_rank_encoded_chunk_causal_vectorized(
    model,
    original_chunk: torch.Tensor,
    masked_positions_chunk: list[list[int]],
    encoded_chunk: torch.Tensor,
    masked_tokens_block_size: int = 512,
) -> tuple[float, float]:
    """
    One causal-LM forward pass over a chunk; write ranks into ``encoded_chunk``.

    For a causal LM the logit at position ``pos-1`` predicts the token at
    ``pos``. Rank computation is vectorised and split into blocks of at most
    ``masked_tokens_block_size`` positions to bound peak GPU memory.

    Returns (model_forward_seconds, rank_vectorized_seconds).
    """
    if masked_tokens_block_size <= 0:
        raise ValueError("masked_tokens_block_size must be greater than 0.")

    rows_list: list[int] = []
    cols_list: list[int] = []
    for local_idx, masked_positions in enumerate(masked_positions_chunk):
        for pos in masked_positions:
            if pos <= 0:
                raise ValueError(
                    "Causal rank encoding requires compressed positions pos >= 1."
                )
            rows_list.append(local_idx)
            cols_list.append(pos)

    synchronize_device_if_needed(original_chunk.device)
    phase_start = timing_now()

    outputs = model(original_chunk)
    logits = outputs.logits  # [batch, seq_len, vocab]

    synchronize_device_if_needed(original_chunk.device)
    model_forward_seconds = measure_elapsed_seconds(phase_start)

    if not rows_list:
        del logits
        return model_forward_seconds, 0.0

    rows = torch.tensor(rows_list, dtype=torch.long, device=original_chunk.device)
    cols = torch.tensor(cols_list, dtype=torch.long, device=original_chunk.device)

    synchronize_device_if_needed(original_chunk.device)
    phase_start = timing_now()

    for start in range(0, rows.numel(), masked_tokens_block_size):
        end = min(start + masked_tokens_block_size, rows.numel())
        block_rows = rows[start:end]
        block_cols = cols[start:end]

        selected_logits = logits[block_rows, block_cols - 1, :].float()
        true_token_ids = original_chunk[block_rows, block_cols]

        block_ranks = _compute_ranks_for_selected_positions_vectorized(
            selected_logits=selected_logits,
            true_token_ids=true_token_ids,
        )
        encoded_chunk[block_rows, block_cols] = block_ranks.to(encoded_chunk.dtype)

    del logits

    synchronize_device_if_needed(original_chunk.device)
    rank_vectorized_seconds = measure_elapsed_seconds(phase_start)

    return model_forward_seconds, rank_vectorized_seconds


def compute_rank_encoded_windows_batched(
    model,
    original_windows: torch.Tensor,
    masked_positions_per_window: list[list[int]],
    batch_size: int,
    masked_tokens_block_size: int = 512,
    show_progress: bool = False,
) -> tuple[list[list[int]], dict[str, float]]:
    """
    Rank-encode all windows in batches, returning a nested list and timing dict.

    Each window in the returned list mirrors the input: visible positions hold
    the original token IDs, masked positions hold their computed ranks.
    """
    if original_windows.ndim != 2:
        raise ValueError("original_windows must have shape [num_windows, seq_len].")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    model_device = next(model.parameters()).device
    original_windows = original_windows.to(model_device)

    # Normalise positions: sort and deduplicate
    normalised = [
        sorted(set(pos_list)) for pos_list in masked_positions_per_window
    ]

    encoded_tensor = original_windows.clone()

    total_model_forward_seconds = 0.0
    total_rank_vectorized_seconds = 0.0

    num_windows = original_windows.shape[0]
    chunk_starts = range(0, num_windows, batch_size)

    with torch.inference_mode():
        for chunk_start in tqdm(
            chunk_starts,
            desc="Encoding windows",
            unit="batch",
            disable=not show_progress,
        ):
            chunk_end = min(chunk_start + batch_size, num_windows)
            B_real = chunk_end - chunk_start
            chunk = original_windows[chunk_start:chunk_end]

            # Pad to batch_size rows so CUDA matmul shapes match the decompress
            # path, which always pads partial batches to batch_size (R11 fix).
            # Batch rows are independent under causal attention; padded rows
            # never appear in block_rows → writes to encoded_chunk are unaffected.
            # NOTE: do NOT apply to KV-cache path (_compute_rank_encoded_windows_kv_batched).
            if B_real < batch_size:
                pad = chunk[:1].expand(batch_size - B_real, -1).clone()
                chunk = torch.cat([chunk, pad], dim=0)

            fwd_s, rank_s = _compute_rank_encoded_chunk_causal_vectorized(
                model=model,
                original_chunk=chunk,
                masked_positions_chunk=normalised[chunk_start:chunk_end],
                encoded_chunk=encoded_tensor[chunk_start:chunk_end],
                masked_tokens_block_size=masked_tokens_block_size,
            )
            total_model_forward_seconds += fwd_s
            total_rank_vectorized_seconds += rank_s

    return (
        encoded_tensor.detach().cpu().tolist(),
        {
            "model_forward_seconds": total_model_forward_seconds,
            "rank_vectorized_seconds": total_rank_vectorized_seconds,
        },
    )


# ====================================================
# KV-cache rank inference (--kv path)
# ====================================================

def _compute_rank_encoded_windows_kv_batched(
    model,
    original_windows: torch.Tensor,
    masked_positions_per_window: list[list[int]],
    batch_size: int,
    show_progress: bool = False,
) -> tuple[list[list[int]], dict[str, float]]:
    """
    Rank-encode all windows token-by-token with KV-cache, returning a nested list and timing dict.

    Symmetric with _reconstruct_chunk_kvcache in decompress.py: feeds the visible prefix
    at once to seed the KV-cache, then processes each compressed position one at a time.

    All windows in a batch must share the same compressed-position schedule (always true
    for full suffix-masked windows).
    """
    if original_windows.ndim != 2:
        raise ValueError("original_windows must have shape [num_windows, seq_len].")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    model_device = next(model.parameters()).device
    original_windows = original_windows.to(model_device)

    normalised = [sorted(set(pos_list)) for pos_list in masked_positions_per_window]
    encoded_tensor = original_windows.clone()

    total_fwd = 0.0
    total_vect = 0.0
    num_windows = original_windows.shape[0]
    chunk_starts = range(0, num_windows, batch_size)

    with torch.inference_mode():
        for chunk_start in tqdm(
            chunk_starts,
            desc="Encoding windows (kv)",
            unit="batch",
            disable=not show_progress,
        ):
            chunk_end = min(chunk_start + batch_size, num_windows)
            chunk = original_windows[chunk_start:chunk_end]
            pos_chunk = normalised[chunk_start:chunk_end]

            compressed_positions = pos_chunk[0] if pos_chunk else []
            if not compressed_positions:
                continue

            first_compressed = compressed_positions[0]

            synchronize_device_if_needed(model_device)
            t0 = timing_now()
            outputs = model(chunk[:, :first_compressed], use_cache=True)
            past_key_values = outputs.past_key_values
            current_logits = outputs.logits[:, -1, :].float()
            del outputs
            synchronize_device_if_needed(model_device)
            total_fwd += measure_elapsed_seconds(t0)

            for step_idx, pos in enumerate(compressed_positions):
                synchronize_device_if_needed(model_device)
                t1 = timing_now()

                true_toks = chunk[:, pos]
                ranks = _compute_ranks_for_selected_positions_vectorized(
                    selected_logits=current_logits,
                    true_token_ids=true_toks,
                )
                encoded_tensor[chunk_start:chunk_end, pos] = ranks.to(encoded_tensor.dtype)

                synchronize_device_if_needed(model_device)
                total_vect += measure_elapsed_seconds(t1)

                if step_idx < len(compressed_positions) - 1:
                    next_pos = compressed_positions[step_idx + 1]
                    tokens_to_feed = chunk[:, pos:next_pos]

                    synchronize_device_if_needed(model_device)
                    t2 = timing_now()
                    outputs = model(tokens_to_feed, past_key_values=past_key_values, use_cache=True)
                    past_key_values = outputs.past_key_values
                    current_logits = outputs.logits[:, -1, :].float()
                    del outputs
                    synchronize_device_if_needed(model_device)
                    total_fwd += measure_elapsed_seconds(t2)

    return (
        encoded_tensor.detach().cpu().tolist(),
        {
            "model_forward_seconds": total_fwd,
            "rank_vectorized_seconds": total_vect,
        },
    )


# ====================================================
# Outer compressors
# ====================================================

# Ordered list of (variant_name, compressor, level) for --multi-compress mode.
MULTI_COMPRESS_VARIANTS: list[tuple[str, str, int]] = [
    ("zstd9",  "zstd",  9),
    ("zstd22", "zstd",  22),
    ("bzip2",  "bzip2", 9),
    ("gzip9",  "gzip",  9),
    ("lzma9",  "lzma",  9),
]

_MULTI_COMPRESS_EXTENSIONS: dict[str, str] = {
    "zstd":  ".zst",
    "bzip2": ".bz2",
    "gzip":  ".gz",
    "lzma":  ".xz",
}


def _compress_blob(data: bytes, compressor: str, level: int) -> bytes:
    """Apply the selected outer compressor to the binary blob."""
    if compressor == "zstd":
        return zstd.ZstdCompressor(level=level).compress(data)
    if compressor == "bzip2":
        return bz2.compress(data, compresslevel=level)
    if compressor == "gzip":
        return gzip.compress(data, compresslevel=level)
    if compressor == "lzma":
        return lzma.compress(data, preset=level)
    raise ValueError(f"Unsupported compressor: '{compressor}'.")


# ====================================================
# Rank inference / encoding helpers (reusable by archive pipeline)
# ====================================================

def _prepare_windows(
    tokenizer,
    text: str,
    args,
    device,
    bos_token_id,
) -> tuple[
    torch.Tensor | None,   # scheduled_windows_full  (inference-ready, BOS prepended if needed)
    torch.Tensor | None,   # scheduled_tail_window   (inference-ready, BOS prepended if needed)
    list[list[int]],       # masked_positions_full
    list[int] | None,      # tail_masked_positions
    list[list[int]],       # visible_positions_per_window  (all windows, including tail)
    dict,                  # partial_timings
]:
    """
    Tokenise text, split into windows, build suffix mask.

    Shared by both rank inference paths (_run_rank_inference and
    _run_rank_inference_kv). Returns everything needed to run encoding;
    the only difference between the two paths is which encoding function
    they call on the prepared windows.

    ``scheduled_windows_full`` and ``scheduled_tail_window`` are already the
    correct inputs for model forward passes: they have the BOS token prepended
    when ``bos_token_id is not None``, and are the plain windows otherwise.
    """
    partial_timings: dict = {"num_chars": len(text)}

    use_bos_for_full_mask = bos_token_id is not None
    _context_tokens = getattr(args, "context_tokens", None)
    _mask_ratio = getattr(args, "mask_ratio", 1.0) or 1.0

    if use_bos_for_full_mask:
        _mask_kwargs: dict = {"context_count": 1}
    elif _context_tokens is not None:
        _mask_kwargs = {"context_count": _context_tokens}
    else:
        _mask_kwargs = {"mask_ratio": _mask_ratio}

    phase_start = timing_now()
    tokens = tokenizer(
        text, return_tensors="pt", add_special_tokens=False, truncation=False
    ).to(device)
    synchronize_device_if_needed(device)
    input_ids = tokens.input_ids
    partial_timings["tokenization_seconds"] = measure_elapsed_seconds(phase_start)
    logging.debug("Tokenised: %d tokens, shape %s", input_ids.numel(), tuple(input_ids.shape))

    seq_len = input_ids.shape[1]
    phase_start = timing_now()
    if args.window_size >= seq_len:
        windows = [input_ids]
        logging.debug("Windowing skipped (seq_len=%d <= window_size=%d).", seq_len, args.window_size)
    else:
        windows = split_into_windows(input_ids, args.window_size)
        logging.debug("Split into %d windows (size=%d, tokens=%d).", len(windows), args.window_size, seq_len)
    partial_timings["windowing_seconds"] = measure_elapsed_seconds(phase_start)

    if windows and windows[-1].shape[1] < args.window_size:
        full_windows = windows[:-1]
        tail_window = windows[-1]
    else:
        full_windows = windows
        tail_window = None

    phase_start = timing_now()

    scheduled_windows_full: torch.Tensor | None = None
    masked_positions_full: list[list[int]] = []
    visible_positions_full: list[list[int]] = []
    scheduled_tail_window: torch.Tensor | None = None
    tail_masked_positions: list[int] | None = None
    tail_visible_positions: list[int] | None = None

    if full_windows:
        full_windows_tensor = torch.cat(full_windows, dim=0)
        scheduled_windows_full = (
            prepend_bos_to_windows(full_windows_tensor, bos_token_id)
            if use_bos_for_full_mask else full_windows_tensor
        )
        to_mask = build_suffix_compression_mask(scheduled_windows_full, **_mask_kwargs)
        for i in range(scheduled_windows_full.shape[0]):
            masked_positions_full.append(torch.nonzero(to_mask[i], as_tuple=False).flatten().tolist())
            visible_positions_full.append(torch.nonzero(~to_mask[i], as_tuple=False).flatten().tolist())

    if tail_window is not None:
        scheduled_tail_window = (
            prepend_bos_to_windows(tail_window, bos_token_id)
            if use_bos_for_full_mask else tail_window
        )
        to_mask_tail = build_suffix_compression_mask(scheduled_tail_window, **_mask_kwargs)
        tail_masked_positions = torch.nonzero(to_mask_tail[0], as_tuple=False).flatten().tolist()
        tail_visible_positions = torch.nonzero(~to_mask_tail[0], as_tuple=False).flatten().tolist()

    visible_positions_per_window = list(visible_positions_full)
    if tail_window is not None:
        visible_positions_per_window.append(tail_visible_positions)

    partial_timings["masking_seconds"] = measure_elapsed_seconds(phase_start)

    _mode_str = (
        f"context_tokens={_context_tokens}" if _context_tokens is not None
        else f"mask_ratio={_mask_ratio:.4f}"
    )
    logging.debug(
        "Mask schedule: %d full windows, tail=%s, %s",
        len(full_windows) if full_windows else 0,
        tail_window.shape[1] if tail_window is not None else "none",
        _mode_str,
    )

    return (
        scheduled_windows_full,
        scheduled_tail_window,
        masked_positions_full,
        tail_masked_positions,
        visible_positions_per_window,
        partial_timings,
    )


def _run_rank_inference(
    model,
    tokenizer,
    text: str,
    args,
    device,
    bos_token_id,
    *,
    use_kv_cache: bool = False,
) -> tuple[list[list[int]], list[list[int]], object | None, object | None, dict]:
    """
    Tokenise text, split into windows, build suffix mask, run batched rank inference.

    When use_kv_cache=True, uses the KV-cache path (token-by-token, symmetric with
    _reconstruct_chunk_kvcache in decompress.py, guarantees bit-exact logits).
    When False, uses the standard full-sequence batched path.

    Returns
    -------
    tuple of:
      encoded_windows               : list[list[int]]
      visible_positions_per_window  : list[list[int]]
      scheduled_windows_full        : torch.Tensor | None
      scheduled_tail_window         : torch.Tensor | None
      partial_timings               : dict
    """
    (
        scheduled_windows_full,
        scheduled_tail_window,
        masked_positions_full,
        tail_masked_positions,
        visible_positions_per_window,
        partial_timings,
    ) = _prepare_windows(tokenizer, text, args, device, bos_token_id)

    phase_start = timing_now()
    encoded_windows: list[list[int]] = []
    rank_model_forward_seconds = 0.0
    rank_vectorized_seconds = 0.0

    def _encode(windows, masked_pos, batch_size, show_progress):
        if use_kv_cache:
            return _compute_rank_encoded_windows_kv_batched(
                model=model,
                original_windows=windows,
                masked_positions_per_window=masked_pos,
                batch_size=batch_size,
                show_progress=show_progress,
            )
        return compute_rank_encoded_windows_batched(
            model=model,
            original_windows=windows,
            masked_positions_per_window=masked_pos,
            batch_size=batch_size,
            masked_tokens_block_size=args.masked_tokens_block_size,
            show_progress=show_progress,
        )

    if scheduled_windows_full is not None:
        encoded_full, full_timings = _encode(
            scheduled_windows_full, masked_positions_full, args.batch_size, args.show_progress,
        )
        encoded_windows.extend(encoded_full)
        rank_model_forward_seconds += full_timings["model_forward_seconds"]
        rank_vectorized_seconds += full_timings["rank_vectorized_seconds"]

    if scheduled_tail_window is not None:
        encoded_tail, tail_timings = _encode(
            scheduled_tail_window, [tail_masked_positions], 1, False,
        )
        encoded_windows.extend(encoded_tail)
        rank_model_forward_seconds += tail_timings["model_forward_seconds"]
        rank_vectorized_seconds += tail_timings["rank_vectorized_seconds"]

    synchronize_device_if_needed(device)
    rank_inference_seconds = measure_elapsed_seconds(phase_start)

    partial_timings["rank_inference_seconds"] = rank_inference_seconds
    partial_timings["rank_model_forward_seconds"] = rank_model_forward_seconds
    partial_timings["rank_vectorized_seconds"] = rank_vectorized_seconds
    partial_timings["rank_phase_overhead_seconds"] = max(
        0.0, rank_inference_seconds - rank_model_forward_seconds - rank_vectorized_seconds
    )
    partial_timings["num_windows"] = len(encoded_windows)

    logging.debug(
        "Rank inference done: %d windows, model_fwd=%.4fs, rank_vect=%.4fs, total=%.4fs",
        len(encoded_windows), rank_model_forward_seconds, rank_vectorized_seconds, rank_inference_seconds,
    )

    return (
        encoded_windows,
        visible_positions_per_window,
        scheduled_windows_full,
        scheduled_tail_window,
        partial_timings,
    )


def _resolve_encoding_params(
    encoded_windows: list[list[int]],
    visible_positions_per_window: list[list[int]],
    args,
    compressed_token_ids_per_window: list[list[int]] | None = None,
) -> tuple[int, int, int | None, dict]:
    """
    Resolve enc_param, enc_param2, max_rank from args and rank distribution.

    Returns (enc_param, enc_param2, max_rank, partial_timings).
    partial_timings keys: rank_0_rate, mean_rank.
    Mutates args.max_rank when "auto" (replaces it with "auto(N)" string).
    compressed_token_ids_per_window: when provided, used by find_optimal_max_rank
    to compute accurate v12+ overflow costs (varint(token_id) per token).
    """
    partial_timings: dict = {}

    # Build vis_sets once; reused for both auto-param resolution and stats.
    _vis_sets = [set(vp) for vp in visible_positions_per_window]
    _all_ranks: list[int] = [
        encoded_windows[w][pos]
        for w, vis_set in enumerate(_vis_sets)
        for pos in range(len(encoded_windows[w]))
        if pos not in vis_set
    ]

    enc_param2 = 0
    if args.rank_encoding == "dense":
        sc_k = getattr(args, "sc_k", 8)
        sc_s = getattr(args, "sc_s", None)
        sc_c = getattr(args, "sc_c", None)
        k_fixed = sc_k if isinstance(sc_k, int) else None
        s_fixed = sc_s if isinstance(sc_s, int) else None

        if k_fixed is not None and s_fixed is not None:
            enc_param2 = k_fixed
            enc_param  = s_fixed
        elif k_fixed is not None and s_fixed is None and isinstance(sc_c, int):
            enc_param2 = k_fixed
            enc_param  = (1 << k_fixed) - sc_c
        else:
            k_bits, best_s = find_optimal_dense(_all_ranks, k=k_fixed, s=s_fixed, c=sc_c)
            enc_param2 = k_bits
            enc_param  = best_s
            logging.debug(
                "auto dense selected: k_bits=%d s=%d (%d ranks)",
                enc_param2, enc_param, len(_all_ranks),
            )

        if enc_param2 == 8 and k_fixed is None and getattr(args, "compressor_explicitly_none", False):
            print(
                "WARNING: dense byte-level (k=8) without outer compressor is "
                "suboptimal; consider --compressor zstd.",
                file=sys.stderr,
            )
    else:
        _enc_param_raw = {
            "rice":  getattr(args, "rice_k",  0),
            "egk":   getattr(args, "eg_k",    0),
            "zeta":  getattr(args, "zeta_k",  2),
        }.get(args.rank_encoding, 0)

        if _enc_param_raw == "auto":
            enc_param = find_optimal_enc_param(_all_ranks, args.rank_encoding)
            logging.debug(
                "auto enc_param selected: %d  (encoding=%s, %d ranks)",
                enc_param, args.rank_encoding, len(_all_ranks),
            )
        else:
            enc_param = _enc_param_raw if isinstance(_enc_param_raw, int) else 0

    if args.max_rank == "auto":
        _all_ctids: list[int] | None = None
        if compressed_token_ids_per_window is not None:
            _all_ctids = [
                t
                for ctids in compressed_token_ids_per_window
                for t in ctids
            ]
        max_rank = find_optimal_max_rank(
            _all_ranks,
            encoding=args.rank_encoding,
            enc_param=enc_param,
            enc_param2=enc_param2,
            token_ids=_all_ctids,
        )
        logging.debug(
            "auto max_rank selected: %s  (encoding=%s, %d ranks, mean=%.1f)",
            max_rank, args.rank_encoding,
            len(_all_ranks), sum(_all_ranks) / max(len(_all_ranks), 1),
        )
        args.max_rank = f"auto({max_rank})" if max_rank is not None else "auto(∞)"
    else:
        max_rank = args.max_rank

    if _all_ranks:
        partial_timings["rank_0_rate"] = (
            sum(1 for r in _all_ranks if r == 0) / len(_all_ranks)
        )
        partial_timings["mean_rank"] = sum(_all_ranks) / len(_all_ranks)

    return enc_param, enc_param2, max_rank, partial_timings


def _encode_payloads(
    encoded_windows: list[list[int]],
    visible_positions_per_window: list[list[int]],
    enc_param: int,
    enc_param2: int,
    max_rank: int | None,
    rank_encoding: str,
    compressed_token_ids_per_window: list[list[int]] | None = None,
) -> list[bytes]:
    """Returns list of raw payload bytes (one per window)."""
    return encode_window_payloads(
        encoded_windows=encoded_windows,
        visible_positions_per_window=visible_positions_per_window,
        max_rank=max_rank,
        rank_encoding=rank_encoding,
        enc_param=enc_param,
        enc_param2=enc_param2,
        compressed_token_ids_per_window=compressed_token_ids_per_window,
    )


# ====================================================
# Compress main
# ====================================================

def compress(args: argparse.Namespace) -> tuple[bool, dict[str, float]]:
    """
    Compress the input file using the selected LLM and tokenizer.

    Parameters
    ----------
    args : argparse.Namespace
        Validated command-line arguments.

    Returns
    -------
    tuple[bool, dict[str, float]]
        (success, timing_breakdown)
    """
    timings: dict[str, float] = {}

    try:
        phase_start = timing_now()
        device = select_device(args.device)
        timings["device_selection_seconds"] = measure_elapsed_seconds(phase_start)

        if device is None:
            logging.error("No suitable device found for compression.")
            return False, timings

        logging.debug("Selected device: %s", device)

        phase_start = timing_now()
        _attn_impl = "flash_attention_2" if getattr(args, "flash_attention", False) else None
        tokenizer, model = select_tokenizer_and_model(
            args.tokenizer_name,
            args.model_name,
            args.dtype,
            quantization=args.quantization,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=_attn_impl,
        )

        # Resolve context / mask mode.
        # --context-tokens takes precedence over --mask-ratio when set.
        _context_tokens = getattr(args, "context_tokens", None)
        _mask_ratio     = getattr(args, "mask_ratio", 1.0) or 1.0

        if _context_tokens is not None:
            use_bos_for_full_mask = (_context_tokens == 0)
            # For the mask function:
            #   context_tokens=0 → BOS prepended → context_count=1 on padded seq
            #   context_tokens=N → no BOS → context_count=N on raw seq
            _mask_kwargs = {"context_count": 1 if _context_tokens == 0 else _context_tokens}
        else:
            use_bos_for_full_mask = (_mask_ratio >= 1.0)
            # Unify: when BOS is used, the BOS at pos 0 is the single context token
            _mask_kwargs = (
                {"context_count": 1} if use_bos_for_full_mask
                else {"mask_ratio": _mask_ratio}
            )

        bos_token_id = None
        if use_bos_for_full_mask:
            bos_token_id = get_bos_token_id(tokenizer)
            logging.debug("BOS-prefix mode: BOS token ID %d.", bos_token_id)

        timings["model_tokenizer_load_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug(
            "Tokenizer and model loaded:\n  tokenizer: %s\n  model:     %s\n  quant:     %s",
            args.tokenizer_name, args.model_name, args.quantization,
        )

        phase_start = timing_now()
        model = model.to(device)
        model.eval()
        synchronize_device_if_needed(device)
        timings["model_move_to_device_seconds"] = measure_elapsed_seconds(phase_start)

        phase_start = timing_now()
        text = read_data(args.input_path, args.encoding)
        original_input_size = args.input_path.stat().st_size
        timings["read_input_seconds"] = measure_elapsed_seconds(phase_start)
        timings["num_chars"] = len(text)

        # LoRA: train on input text or load pre-trained adapter.
        # Must happen before torch.compile (training with compiled model is unsupported).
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
        logging.debug(
            "Input read from: %s  (%d bytes)", args.input_path, original_input_size
        )

        # ----------------------------------------------------
        # Phase 1 + 2: Tokenise, window, mask, rank-encode
        # ----------------------------------------------------
        (
            encoded_windows,
            visible_positions_per_window,
            scheduled_windows_full,
            scheduled_tail_window,
            _inf_timings,
        ) = _run_rank_inference(
            model, tokenizer, text, args, device, bos_token_id,
            use_kv_cache=getattr(args, "kv", False),
        )
        timings.update(_inf_timings)

        # ----------------------------------------------------
        # Phase 2b: Resolve enc_param, enc_param2, then auto max-rank
        # ----------------------------------------------------
        # Collect original token_ids at compressed positions for v12 overflow encoding.
        _vis_sets_for_ctids = [set(vp) for vp in visible_positions_per_window]
        _orig_wins_flat: list[list[int]] = []
        if scheduled_windows_full is not None:
            _orig_wins_flat.extend(scheduled_windows_full.cpu().tolist())
        if scheduled_tail_window is not None:
            _orig_wins_flat.append(scheduled_tail_window.squeeze(0).cpu().tolist())
        compressed_token_ids_per_window: list[list[int]] = [
            [_orig_wins_flat[w][pos] for pos in range(len(_orig_wins_flat[w])) if pos not in _vis_sets_for_ctids[w]]
            for w in range(len(encoded_windows))
        ]

        enc_param, enc_param2, max_rank, _enc_timings = _resolve_encoding_params(
            encoded_windows, visible_positions_per_window, args,
            compressed_token_ids_per_window=compressed_token_ids_per_window,
        )
        timings.update(_enc_timings)

        # ----------------------------------------------------
        # Phase 2c: Statistics collection (optional — saved after Phase 6)
        # ----------------------------------------------------
        _save_stats_fn = None
        rank_stats     = None
        if args.stats:
            from utils.stats import collect_rank_stats, save_stats as _save_stats_fn

            orig_wins: list[list[int]] = []
            if scheduled_windows_full is not None:
                orig_wins.extend(scheduled_windows_full.cpu().tolist())
            if scheduled_tail_window is not None:
                orig_wins.append(scheduled_tail_window.squeeze(0).cpu().tolist())

            phase_start = timing_now()
            rank_stats = collect_rank_stats(
                encoded_windows=encoded_windows,
                visible_positions_per_window=visible_positions_per_window,
                tokenizer=tokenizer,
                original_windows=orig_wins if orig_wins else None,
                max_rank=max_rank,
                text=text,
            )
            timings["stats_collection_seconds"] = measure_elapsed_seconds(phase_start)

        # ----------------------------------------------------
        # Phase 3: Encode payload (exp-Golomb ranks + visible tokens)
        # ----------------------------------------------------
        phase_start = timing_now()
        encoded_window_payloads = _encode_payloads(
            encoded_windows, visible_positions_per_window,
            enc_param=enc_param, enc_param2=enc_param2,
            max_rank=max_rank, rank_encoding=args.rank_encoding,
            compressed_token_ids_per_window=compressed_token_ids_per_window,
        )
        timings["payload_encoding_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug("Payload encoding done.")

        # ── Seek table (if --random-access and no outer compressor) ──────────
        _random_access = getattr(args, "random_access", False) and args.compressor is None
        _seek_deltas: list[int] = []
        if _random_access:
            _seek_deltas = [
                len(encode_varint(len(p))) + len(p)
                for p in encoded_window_payloads
            ]

        # ----------------------------------------------------
        # Phase 4: Build and serialise the compression header
        # ----------------------------------------------------
        phase_start = timing_now()

        header_windows = []
        if scheduled_windows_full is not None:
            for i in range(scheduled_windows_full.shape[0]):
                header_windows.append(scheduled_windows_full[i:i + 1])
        if scheduled_tail_window is not None:
            header_windows.append(scheduled_tail_window[0:1])

        header = build_compression_header(
            model_name=args.model_name,
            tokenizer_name=args.tokenizer_name,
            dtype_name=args.dtype,
            device=device,
            quantization=args.quantization,
            batch_size=args.batch_size,
            windows=header_windows,
            visible_positions_per_window=visible_positions_per_window,
            uses_bos_prefix_for_full_mask=use_bos_for_full_mask,
            max_rank=max_rank,
            rank_encoding=args.rank_encoding,
            enc_param=enc_param,
            enc_param2=enc_param2,
            has_seek_table=_random_access,
            lora_bytes=_lora_bytes,
            uses_kv_cache=getattr(args, "kv", False),
        )
        timings["header_build_seconds"] = measure_elapsed_seconds(phase_start)

        phase_start = timing_now()
        header_bytes = serialize_compression_header(header)
        timings["header_serialization_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug("Header serialised: %d bytes.", len(header_bytes))

        # ----------------------------------------------------
        # Phase 5: Assemble binary blob
        # ----------------------------------------------------
        phase_start = timing_now()
        blob = bytearray(header_bytes)
        if _random_access and _seek_deltas:
            blob.extend(encode_seek_table(_seek_deltas))
        for payload in encoded_window_payloads:
            blob.extend(encode_varint(len(payload)))
            blob.extend(payload)
        # Append CRC32 of everything so far (4 bytes LE)
        crc = zlib.crc32(bytes(blob)) & 0xFFFFFFFF
        blob.extend(crc.to_bytes(4, "little"))
        blob = bytes(blob)
        timings["binary_blob_build_seconds"] = measure_elapsed_seconds(phase_start)
        timings["raw_blob_bytes"]  = len(blob)
        timings["num_windows"]    = len(encoded_window_payloads)
        timings["has_seek_table"] = _random_access
        timings["header_bytes"]   = len(header_bytes)

        # Walk payloads to measure visible-token bytes vs rank-stream bytes
        _total_vis_bytes  = 0
        _total_rank_bytes = 0
        for _w_payload, _w_vis_pos in zip(encoded_window_payloads, visible_positions_per_window):
            _bpos = 0
            for _ in range(len(_w_vis_pos)):
                _, _bpos = decode_varint(_w_payload, _bpos)
            _total_vis_bytes += _bpos
            _rank_len, _new_bpos = decode_varint(_w_payload, _bpos)
            _total_rank_bytes += (_new_bpos - _bpos) + _rank_len
        timings["visible_bytes"]     = _total_vis_bytes
        timings["rank_stream_bytes"] = _total_rank_bytes

        logging.debug(
            "Binary blob: %d windows, %d bytes total (incl. 4-byte CRC32).",
            len(encoded_window_payloads), len(blob),
        )

        # ----------------------------------------------------
        # Phase 6: Outer compression
        # ----------------------------------------------------
        if getattr(args, "multi_compress", False):
            variant_results: dict[str, dict] = {}
            total_outer_seconds = 0.0
            output_dir = Path(args.output_dir)

            for variant_name, comp, level in MULTI_COMPRESS_VARIANTS:
                phase_start = timing_now()
                compressed_output = _compress_blob(blob, comp, level)
                variant_seconds = measure_elapsed_seconds(phase_start)
                total_outer_seconds += variant_seconds

                ext = _MULTI_COMPRESS_EXTENSIONS[comp]
                variant_path = output_dir / f"{args.output_base_name}.{variant_name}.llm{ext}"
                if not getattr(args, "dry_run", False):
                    variant_path.write_bytes(compressed_output)

                variant_results[variant_name] = {
                    "compressor": comp,
                    "level": level,
                    "seconds": variant_seconds,
                    "output_size_bytes": len(compressed_output),
                    "output_path": str(variant_path),
                }

                logging.info(
                    "[multi-compress] %-8s  %10d bytes  ratio %.3fx  %.4fs",
                    variant_name,
                    len(compressed_output),
                    original_input_size / len(compressed_output),
                    variant_seconds,
                )

            timings["outer_compression_per_variant"] = variant_results
            timings["outer_compression_seconds"] = total_outer_seconds
            timings["write_output_seconds"] = 0.0

            # Save stats without outer-compressor gain (multiple outputs, no single size)
            if rank_stats is not None and _save_stats_fn is not None:
                _n_tok = rank_stats.get("global", {}).get("total_tokens") or 1
                _n_chr = len(text) or 1
                _mc_compression_info = {
                    "input_text_bytes": original_input_size,
                    "raw_blob_bytes":   len(blob),
                    "bits_per_token":   round(len(blob) * 8 / _n_tok, 4),
                    "bits_per_char":    round(len(blob) * 8 / _n_chr, 4),
                }
                phase_start = timing_now()
                _save_stats_fn(
                    stats=rank_stats,
                    stats_dir=args.stats_dir,
                    prefix=args.input_path.stem,
                    args=args,
                    compression_info=_mc_compression_info,
                )
                timings["stats_collection_seconds"] = (
                    timings.get("stats_collection_seconds", 0.0)
                    + measure_elapsed_seconds(phase_start)
                )

        else:
            if args.compressor is None:
                # Non-varint encoding: write raw blob directly, no outer compression.
                phase_start = timing_now()
                if not getattr(args, "dry_run", False):
                    args.output_path.write_bytes(blob)
                timings["outer_compression_seconds"] = 0.0
                timings["write_output_seconds"] = measure_elapsed_seconds(phase_start)

                logging.debug(
                    "No outer compression (rank-encoding=%s).\n"
                    "  raw blob:   %d bytes\n"
                    "  output:     %s",
                    args.rank_encoding,
                    len(blob),
                    args.output_path,
                )
            else:
                phase_start = timing_now()
                compressed_output = _compress_blob(blob, args.compressor, args.level)
                timings["outer_compression_seconds"] = measure_elapsed_seconds(phase_start)

                phase_start = timing_now()
                if not getattr(args, "dry_run", False):
                    args.output_path.write_bytes(compressed_output)
                timings["write_output_seconds"] = measure_elapsed_seconds(phase_start)

                logging.debug(
                    "Outer compression done.\n"
                    "  compressor:      %s (level %s)\n"
                    "  original:        %d bytes\n"
                    "  llm blob:        %d bytes\n"
                    "  compressed:      %d bytes\n"
                    "  output:          %s",
                    args.compressor, args.level,
                    original_input_size, len(blob), len(compressed_output),
                    args.output_path,
                )

            # Save stats
            if rank_stats is not None and _save_stats_fn is not None:
                _out_bytes = (
                    len(blob) if args.compressor is None else len(compressed_output)
                )
                _n_tok = rank_stats.get("global", {}).get("total_tokens") or 1
                _n_chr = len(text) or 1
                _compression_info = {
                    "compressor":            args.compressor,
                    "level":                 args.level,
                    "raw_blob_bytes":        len(blob),
                    "input_text_bytes":      original_input_size,
                    "output_size_bytes":     _out_bytes,
                    "compression_ratio":     round(original_input_size / _out_bytes, 4),
                    "bits_per_token":        round(_out_bytes * 8 / _n_tok, 4),
                    "bits_per_char":         round(_out_bytes * 8 / _n_chr, 4),
                    "outer_compressor_gain": (
                        1.0 if args.compressor is None
                        else (len(blob) / len(compressed_output) if compressed_output else 1.0)
                    ),
                }
                phase_start = timing_now()
                _save_stats_fn(
                    stats=rank_stats,
                    stats_dir=args.stats_dir,
                    prefix=args.input_path.stem,
                    args=args,
                    compression_info=_compression_info,
                )
                timings["stats_collection_seconds"] = (
                    timings.get("stats_collection_seconds", 0.0)
                    + measure_elapsed_seconds(phase_start)
                )

        # Token counts and bits_per_token (always, not only when --stats is on)
        _n_tok_total  = sum(len(v) + len(e)
                            for v, e in zip(visible_positions_per_window, encoded_windows))
        _n_masked_tok = sum(len(e) for e in encoded_windows)
        timings["num_tokens_total"]  = _n_tok_total
        timings["num_masked_tokens"] = _n_masked_tok
        if _n_tok_total > 0 and not getattr(args, "dry_run", False):
            if not getattr(args, "multi_compress", False) and args.output_path.exists():
                _out_sz = args.output_path.stat().st_size
            else:
                _out_sz = len(blob)
            timings["bits_per_token"] = round(_out_sz * 8 / _n_tok_total, 4)

        top_level_keys = [
            "device_selection_seconds",
            "model_tokenizer_load_seconds",
            "model_move_to_device_seconds",
            "read_input_seconds",
            "tokenization_seconds",
            "windowing_seconds",
            "masking_seconds",
            "rank_inference_seconds",
            "payload_encoding_seconds",
            "header_build_seconds",
            "header_serialization_seconds",
            "binary_blob_build_seconds",
            "outer_compression_seconds",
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

    except (zstd.ZstdError, OSError) as exc:
        logging.exception("Compression I/O or codec error: %s", exc)
        return False, timings

    except torch.cuda.OutOfMemoryError as exc:
        logging.exception("CUDA out-of-memory during compression: %s", exc)
        return False, timings

    except RuntimeError as exc:
        logging.exception("Runtime error during compression: %s", exc)
        return False, timings

    except Exception as exc:
        logging.exception("Unexpected error during compression: %s", exc)
        return False, timings
