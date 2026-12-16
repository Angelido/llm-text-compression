"""
decompress.py — LLM-based text decompression pipeline.

Pipeline
--------
1. Read and outer-decompress the file (zstd, bzip2, gzip, or lzma).
2. Verify the CRC32 checksum at the end of the raw blob.
3. Parse the binary header to recover model name, dtype, quantisation,
   and the per-window visible-position schedule.
4. Decode per-window payloads: extract visible token IDs and stored ranks.
5. Load the same model that was used during compression.
6. Reconstruct each compressed token autoregressively:
   - Fast path (shared schedule): process the visible prefix once to build a
     KV-cache, then advance the cache one token at a time by recovering each
     compressed token from its stored rank.
   - Fallback (different schedules or KV-cache unsupported): full forward pass
     per step.
7. Concatenate reconstructed windows and decode back to text.
"""
import logging
import argparse
import bz2
import gzip
import lzma
import sys
import zlib
import torch
import zstandard as zstd
from tqdm import tqdm

from formats.llm_file_format import (
    deserialize_compression_header,
    recover_compression_metadata,
    deserialize_window_payloads,
    decode_seek_table,
    decode_varint,
)
from utility import (
    apply_model_optimizations,
    load_lora_adapter,
    select_device,
    select_tokenizer_and_model,
    get_bos_token_id,
    timing_now,
    measure_elapsed_seconds,
    synchronize_device_if_needed,
)


# ====================================================
# Window reconstruction helpers
# ====================================================

def rebuild_scheduled_windows_for_rank_reconstruction(
    encoded_windows: list[list[int]],
    window_lengths: list[int],
    visible_positions_per_window: list[list[int]],
    placeholder_token_id: int = 0,
    overflow_maps: list[dict[int, int]] | None = None,
) -> tuple[list[torch.Tensor], list[list[int]], list[list[int]]]:
    """
    Rebuild causal working windows from decoded payload windows.

    For each window:
    - visible positions are restored with their original token IDs;
    - v12+ overflow positions (token_id known from file) are pre-filled and
      excluded from compressed-rank processing;
    - remaining compressed positions are filled with `placeholder_token_id`;
    - the stored rank values are extracted into a separate list.

    Parameters
    ----------
    encoded_windows : list[list[int]]
        Decoded payload windows. Visible positions hold token IDs;
        compressed positions hold rank values.
    window_lengths : list[int]
        Scheduled window lengths from the compression header.
    visible_positions_per_window : list[list[int]]
        Visible positions from the compression header.
    placeholder_token_id : int
        Temporary filler at compressed positions before reconstruction.
    overflow_maps : list[dict[int, int]] | None
        Per-window mapping of window_position → token_id for v12+ overflow
        positions.  When provided, those positions are pre-filled and skipped
        during rank-based reconstruction.

    Returns
    -------
    tuple
        (rebuilt_windows, compressed_positions_per_window, compressed_ranks_per_window)
    """
    if not (
        len(encoded_windows)
        == len(window_lengths)
        == len(visible_positions_per_window)
    ):
        raise ValueError(
            "encoded_windows, window_lengths, and visible_positions_per_window "
            "must have the same number of elements."
        )

    rebuilt_windows: list[torch.Tensor] = []
    compressed_positions_per_window: list[list[int]] = []
    compressed_ranks_per_window: list[list[int]] = []

    for idx, (encoded_window, window_length, visible_positions) in enumerate(
        zip(encoded_windows, window_lengths, visible_positions_per_window)
    ):
        if len(encoded_window) != window_length:
            raise ValueError(
                f"encoded_windows[{idx}] has length {len(encoded_window)}, "
                f"but header declares length {window_length}."
            )

        visible_positions = sorted(set(visible_positions))

        for pos in visible_positions:
            if pos < 0 or pos >= window_length:
                raise ValueError(
                    f"Invalid visible position {pos} in window {idx}."
                )

        overflow_by_pos: dict[int, int] = (
            overflow_maps[idx] if overflow_maps is not None else {}
        )

        window_t = torch.tensor(encoded_window, dtype=torch.long)
        rebuilt_ids = torch.full((window_length,), placeholder_token_id, dtype=torch.long)
        known_mask = torch.zeros(window_length, dtype=torch.bool)

        if visible_positions:
            vis_idx = torch.tensor(visible_positions, dtype=torch.long)
            rebuilt_ids[vis_idx] = window_t[vis_idx]
            known_mask[vis_idx] = True

        if overflow_by_pos:
            ov_positions = torch.tensor(list(overflow_by_pos.keys()), dtype=torch.long)
            ov_tids = torch.tensor(list(overflow_by_pos.values()), dtype=torch.long)
            rebuilt_ids[ov_positions] = ov_tids
            # known_mask is intentionally NOT set for overflow positions.
            # They stay in compressed_positions with rank=-1 sentinel so every
            # window shares the same step schedule — required for a constant
            # batch size across all forward passes (bfloat16 reproducibility)
            # and for the KV-cache path (which assumes uniform schedule length).

        compressed_mask = ~known_mask
        compressed_positions = compressed_mask.nonzero(as_tuple=True)[0].tolist()
        if overflow_by_pos:
            overflow_pos_set = set(overflow_by_pos.keys())
            compressed_ranks = [
                -1 if pos in overflow_pos_set else int(window_t[pos].item())
                for pos in compressed_positions
            ]
        else:
            compressed_ranks = window_t[compressed_mask].tolist()

        rebuilt_windows.append(rebuilt_ids.unsqueeze(0))
        compressed_positions_per_window.append(compressed_positions)
        compressed_ranks_per_window.append(compressed_ranks)

    return rebuilt_windows, compressed_positions_per_window, compressed_ranks_per_window


def remove_bos_prefix_from_reconstructed_windows(
    reconstructed_windows: list[torch.Tensor],
) -> list[torch.Tensor]:
    """
    Remove the artificial BOS prefix from fully reconstructed windows.

    Required only when compression used an artificial BOS prefix
    (mask_ratio == 1).
    """
    output: list[torch.Tensor] = []
    for idx, window in enumerate(reconstructed_windows):
        if window.ndim != 2 or window.shape[0] != 1:
            raise ValueError(f"reconstructed_windows[{idx}] must have shape [1, seq_len].")
        if window.shape[1] < 1:
            raise ValueError(f"reconstructed_windows[{idx}] must contain at least one token.")
        output.append(window[:, 1:].detach().cpu())
    return output


def flatten_reconstructed_windows(
    reconstructed_windows: list[torch.Tensor],
) -> torch.Tensor:
    """
    Concatenate all reconstructed windows into a 1D token-ID tensor.

    Parameters
    ----------
    reconstructed_windows : list[torch.Tensor]
        Each element must have shape [1, seq_len].

    Returns
    -------
    torch.Tensor
        1D tensor containing all token IDs in window order.
    """
    if not reconstructed_windows:
        raise ValueError("reconstructed_windows cannot be empty.")
    parts: list[torch.Tensor] = []
    for idx, window in enumerate(reconstructed_windows):
        if window.ndim != 2 or window.shape[0] != 1:
            raise ValueError(f"reconstructed_windows[{idx}] must have shape [1, seq_len].")
        parts.append(window.squeeze(0).detach().cpu())
    return torch.cat(parts, dim=0)


def decode_reconstructed_token_ids(token_ids: torch.Tensor, tokenizer) -> str:
    """Decode a 1D token-ID tensor back to the original text."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a 1D tensor.")
    return tokenizer.decode(token_ids.tolist(), skip_special_tokens=False)


# ====================================================
# Model inference — KV-cache reconstruction
# ====================================================

def _recover_token_ids_from_ranks_vectorized(
    selected_logits: torch.Tensor,
    ranks: torch.Tensor,
) -> torch.Tensor:
    """
    Recover token IDs for many active positions in one vectorized step.

    Parameters
    ----------
    selected_logits : torch.Tensor
        Shape [num_active, vocab_size].
    ranks : torch.Tensor
        Shape [num_active], dtype long.

    Returns
    -------
    torch.Tensor
        Recovered token IDs, shape [num_active].
    """
    if selected_logits.ndim != 2:
        raise ValueError("selected_logits must have shape [num_active, vocab_size].")
    if ranks.ndim != 1:
        raise ValueError("ranks must have shape [num_active].")
    if selected_logits.shape[0] != ranks.shape[0]:
        raise ValueError("selected_logits and ranks must have the same first dimension.")

    vocab_size = selected_logits.shape[1]
    ranks = ranks.to(torch.long)
    if torch.any(ranks < 0) or torch.any(ranks >= vocab_size):
        raise ValueError(f"Invalid rank found. Vocabulary size is {vocab_size}.")

    max_r = int(ranks.max().item())

    # Fast path: all rank-0 → just argmax (O(V) vs O(V log V))
    if max_r == 0:
        return selected_logits.argmax(dim=1)

    # Stable argsort: required for consistent tie-breaking with compression.
    # topk on CUDA is NOT stable for equal logit values (common with bfloat16),
    # which would recover the wrong token and cascade into garbage output.
    # argsort(stable=True) breaks ties by ascending token_id, matching compress.py.
    sorted_token_ids = torch.argsort(selected_logits, dim=1, descending=True, stable=True)
    return sorted_token_ids.gather(dim=1, index=ranks.unsqueeze(1)).squeeze(1)


def _reconstruct_chunk_kvcache(
    model,
    working_chunk: torch.Tensor,
    compressed_positions: list[int],
    ranks_per_step: list[list[int]],
) -> tuple[torch.Tensor, float, float]:
    """
    Reconstruct a batch of windows using KV-cache incremental inference (fast path).

    All windows in the batch must share the same compressed-position schedule
    (always true for full windows with suffix masking).

    The visible prefix is processed once to seed the KV-cache. Each subsequent
    step recovers one token from its stored rank and feeds it back into the model
    to advance the cache — O(prefix + N) work instead of O(N × seq_len).

    ``ranks_per_step[step][window_idx]`` = rank for that step and window.
    Returns (working_chunk, model_forward_seconds, vectorized_seconds).
    """
    if not compressed_positions:
        return working_chunk, 0.0, 0.0

    device = working_chunk.device
    total_fwd = 0.0
    total_vect = 0.0
    first_compressed = compressed_positions[0]

    with torch.inference_mode():
        # ── Step 0: process the visible prefix ──────────────────────────────
        synchronize_device_if_needed(device)
        t0 = timing_now()

        outputs = model(
            working_chunk[:, :first_compressed],
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        # logits[:, -1, :] → distribution for position first_compressed
        current_logits = outputs.logits[:, -1, :].float()
        del outputs

        synchronize_device_if_needed(device)
        total_fwd += measure_elapsed_seconds(t0)

        # ── Steps 1..N: decode each compressed position ─────────────────────
        for step_idx, (pos, ranks_at_step) in enumerate(
            zip(compressed_positions, ranks_per_step)
        ):
            synchronize_device_if_needed(device)
            t1 = timing_now()

            # ranks_at_step may contain -1 for overflow positions (pre-filled).
            non_ov = [i for i, r in enumerate(ranks_at_step) if r >= 0]
            if non_ov:
                non_ov_tensor = torch.tensor(non_ov, dtype=torch.long, device=device)
                non_ov_ranks = torch.tensor(
                    [ranks_at_step[i] for i in non_ov], dtype=torch.long, device=device
                )
                recovered_ids = _recover_token_ids_from_ranks_vectorized(
                    selected_logits=current_logits[non_ov_tensor],
                    ranks=non_ov_ranks,
                )
                working_chunk[non_ov_tensor, pos] = recovered_ids
            # Overflow windows: working_chunk[:, pos] is already pre-filled ✓

            synchronize_device_if_needed(device)
            total_vect += measure_elapsed_seconds(t1)

            # Advance KV-cache unless this is the last compressed position
            if step_idx < len(compressed_positions) - 1:
                next_pos = compressed_positions[step_idx + 1]
                # Feed tokens from pos (just recovered) up to next_pos-1 (visible).
                # working_chunk[:, pos+1..next_pos-1] already holds the correct
                # visible token IDs.
                tokens_to_feed = working_chunk[:, pos:next_pos]  # [batch, span]

                synchronize_device_if_needed(device)
                t2 = timing_now()

                outputs = model(
                    tokens_to_feed,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = outputs.past_key_values
                current_logits = outputs.logits[:, -1, :].float()
                del outputs

                synchronize_device_if_needed(device)
                total_fwd += measure_elapsed_seconds(t2)

    return working_chunk, total_fwd, total_vect


def _reconstruct_chunk_generic(
    model,
    working_chunk: torch.Tensor,
    compressed_positions_chunk: list[list[int]],
    compressed_ranks_chunk: list[list[int]],
) -> tuple[torch.Tensor, float, float]:
    """
    Reconstruct a chunk of windows when windows have different compressed-position
    schedules (fallback path; rarely triggered with suffix masking).

    Uses full forward passes with an active-subset approach to handle windows
    that exhaust their compressed positions at different steps.

    Full forward passes (not KV-cache) are intentional here: this path is
    used when window schedules differ across the batch, so there is no shared
    prefix to cache.  A full pass also guarantees bit-exact logits matching
    the compression side, which is required for correct rank inversion.
    """
    if len(compressed_positions_chunk) != len(compressed_ranks_chunk):
        raise ValueError(
            "compressed_positions_chunk and compressed_ranks_chunk must have the same length."
        )
    for idx, (pos_list, rank_list) in enumerate(
        zip(compressed_positions_chunk, compressed_ranks_chunk)
    ):
        if len(pos_list) != len(rank_list):
            raise ValueError(f"Window {idx}: mismatched positions and ranks lengths.")

    max_steps = max(len(p) for p in compressed_positions_chunk)
    device = working_chunk.device
    total_fwd = 0.0
    total_vect = 0.0

    with torch.inference_mode():
        for step_idx in range(max_steps):
            active_local: list[int] = []
            active_pos: list[int] = []
            active_ranks: list[int] = []

            for local_idx, (pos_list, rank_list) in enumerate(
                zip(compressed_positions_chunk, compressed_ranks_chunk)
            ):
                if step_idx < len(pos_list) and rank_list[step_idx] >= 0:
                    active_local.append(local_idx)
                    active_pos.append(pos_list[step_idx])
                    active_ranks.append(rank_list[step_idx])

            if not active_local:
                continue

            for pos in active_pos:
                if pos <= 0:
                    raise ValueError(
                        "Causal reconstruction requires compressed positions pos >= 1."
                    )

            # Run forward pass on the FULL chunk (not just active windows).
            # When some windows finish early (e.g. due to max_rank overflow positions),
            # slicing to active_local would reduce the batch size vs compression.
            # With bfloat16 on CUDA, different batch sizes can produce different logit
            # values for the same sequence (different parallel-reduction orderings),
            # which breaks tie-breaking and causes wrong token recovery.
            # Using the full chunk keeps the batch size identical to compression.
            synchronize_device_if_needed(device)
            t0 = timing_now()
            outputs = model(working_chunk)
            logits = outputs.logits
            del outputs
            synchronize_device_if_needed(device)
            total_fwd += measure_elapsed_seconds(t0)

            active_local_tensor = torch.tensor(active_local, dtype=torch.long, device=device)
            active_pos_tensor = torch.tensor(active_pos, dtype=torch.long, device=device)
            active_ranks_tensor = torch.tensor(active_ranks, dtype=torch.long, device=device)

            selected_logits = logits[active_local_tensor, active_pos_tensor - 1, :].float()
            del logits

            synchronize_device_if_needed(device)
            t1 = timing_now()

            recovered_ids = _recover_token_ids_from_ranks_vectorized(
                selected_logits=selected_logits,
                ranks=active_ranks_tensor,
            )
            working_chunk[active_local_tensor, active_pos_tensor] = recovered_ids

            synchronize_device_if_needed(device)
            total_vect += measure_elapsed_seconds(t1)

    return working_chunk, total_fwd, total_vect


def reconstruct_windows_from_ranks_batched(
    model,
    rebuilt_windows: list[torch.Tensor],
    compressed_positions_per_window: list[list[int]],
    compressed_ranks_per_window: list[list[int]],
    batch_size: int,
    show_progress: bool = False,
    use_kv_cache: bool = False,
    kv_target_batch: list[int] | None = None,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """
    Reconstruct all windows from stored ranks using batched autoregressive inference.

    kv_target_batch (KV-cache path, partial decoding only): for every window, the batch size B
    that the compressor used for the batch the window belonged to (batch_size for all batches
    except the last partial one).  bfloat16 logits depend on B, so each decoded chunk must have
    exactly that many rows: chunks are padded with copies of their first row (rows are
    independent, only the first B_real rows are kept).  None = decode in order, chunks of batch_size
    (full decompression, where the chunks coincide with the compressor's batches).

    Uses the KV-cache fast path when all windows in a chunk share the same
    compressed-position schedule (always the case for full suffix-masked windows).
    Falls back to full forward passes per step otherwise, and also on any
    RuntimeError/TypeError raised by the KV-cache path.

    Returns (reconstructed_windows, timing_dict).
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if not (
        len(rebuilt_windows)
        == len(compressed_positions_per_window)
        == len(compressed_ranks_per_window)
    ):
        raise ValueError(
            "rebuilt_windows, compressed_positions_per_window, and "
            "compressed_ranks_per_window must have the same number of elements."
        )

    if not rebuilt_windows:
        return [], {"model_forward_seconds": 0.0, "reconstruction_vectorized_seconds": 0.0}

    model_device = next(model.parameters()).device
    reconstructed: list[torch.Tensor] = []
    total_fwd = 0.0
    total_vect = 0.0

    n_windows = len(rebuilt_windows)
    if use_kv_cache and kv_target_batch is not None:
        if len(kv_target_batch) != n_windows:
            raise ValueError("kv_target_batch must have one entry per window.")
        chunks = []                       # (start, end, target rows); consecutive windows with the same target
        i = 0
        while i < n_windows:
            tgt = max(1, int(kv_target_batch[i]))
            j = i
            while j < n_windows and j - i < tgt and int(kv_target_batch[j]) == tgt:
                j += 1
            chunks.append((i, j, tgt))
            i = j
    else:
        chunks = [(c, min(c + batch_size, n_windows), None) for c in range(0, n_windows, batch_size)]

    for chunk_start, chunk_end, kv_tgt in tqdm(
        chunks,
        desc="Reconstructing windows",
        unit="batch",
        disable=not show_progress,
    ):

        chunk_windows = rebuilt_windows[chunk_start:chunk_end]
        pos_chunk = compressed_positions_per_window[chunk_start:chunk_end]
        rank_chunk = compressed_ranks_per_window[chunk_start:chunk_end]

        for local_idx, window in enumerate(chunk_windows):
            if window.ndim != 2 or window.shape[0] != 1:
                raise ValueError(
                    f"rebuilt_windows[{chunk_start + local_idx}] must have shape [1, seq_len]."
                )

        B_real = chunk_end - chunk_start
        working_chunk = torch.cat(chunk_windows, dim=0).to(model_device)

        if use_kv_cache:
            # KV-cache path: symmetric with the KV-cache compression side.
            # All windows in the batch share the same compressed positions
            # (guaranteed for suffix-masked full windows).
            # Transpose rank_chunk from [window][step] to [step][window].
            compressed_positions = pos_chunk[0] if pos_chunk else []
            if kv_tgt is not None and B_real < kv_tgt:
                # partial decoding: reproduce the compressor's batch shape (see docstring)
                pad_n = kv_tgt - B_real
                working_chunk = torch.cat([working_chunk, working_chunk[:1].expand(pad_n, -1).clone()], dim=0)
                rank_chunk = list(rank_chunk) + [rank_chunk[0]] * pad_n
            num_steps = len(compressed_positions)
            ranks_per_step = [
                [rank_chunk[w][s] for w in range(len(rank_chunk))]
                for s in range(num_steps)
            ]
            reconstructed_chunk, fwd_s, vect_s = _reconstruct_chunk_kvcache(
                model=model,
                working_chunk=working_chunk,
                compressed_positions=compressed_positions,
                ranks_per_step=ranks_per_step,
            )
        else:
            # Default: full-window forward pass at every step.
            # Pad to batch_size rows so CUDA matmul shapes match the compression-
            # side forward passes exactly.  The non-KV compress path batches with
            # the same batch_size, so a partial final chunk (B_real < batch_size)
            # was originally part of a full batch — different B*S → different
            # bfloat16 reduction order → wrong logits.  Dummy rows are copies of
            # row 0; the batch dimension is independent in transformers, so only
            # real rows 0..B_real-1 are used for rank recovery.
            # NOTE: do NOT apply this to the KV-cache path — there the compress
            # side runs [B_real, 1] single-token steps (not a fixed batch_size),
            # so B_real already matches and padding would introduce a mismatch.
            if B_real < batch_size:
                pad = working_chunk[:1].expand(batch_size - B_real, -1).clone()
                working_chunk = torch.cat([working_chunk, pad], dim=0)
            reconstructed_chunk, fwd_s, vect_s = _reconstruct_chunk_generic(
                model=model,
                working_chunk=working_chunk,
                compressed_positions_chunk=pos_chunk,
                compressed_ranks_chunk=rank_chunk,
            )

        total_fwd += fwd_s
        total_vect += vect_s

        for local_idx in range(B_real):
            reconstructed.append(
                reconstructed_chunk[local_idx:local_idx + 1].detach().cpu()
            )

    return (
        reconstructed,
        {
            "model_forward_seconds": total_fwd,
            "reconstruction_vectorized_seconds": total_vect,
        },
    )


# ====================================================
# Outer decompressors
# ====================================================

def _decompress_blob(data: bytes, compressor: str | None) -> bytes:
    """Apply the inverse of the outer compression layer. Returns data unchanged when compressor is None."""
    if compressor is None:
        return data
    if compressor == "zstd":
        return zstd.ZstdDecompressor().decompress(data)
    if compressor == "bzip2":
        return bz2.decompress(data)
    if compressor == "gzip":
        return gzip.decompress(data)
    if compressor == "lzma":
        return lzma.decompress(data)
    raise ValueError(f"Unsupported compressor: '{compressor}'.")


# ====================================================
# Decompress main
# ====================================================

def decompress(args: argparse.Namespace) -> tuple[bool, dict[str, float]]:
    """
    Decompress a file produced by the LLM compressor.

    Pipeline:
    1. Read compressed bytes.
    2. Undo the outer compressor (zstd or bzip2).
    3. Parse the custom binary header.
    4. Decode window payloads (exp-Golomb ranks + visible tokens).
    5. Rebuild scheduled causal windows.
    6. Reconstruct compressed tokens via KV-cache autoregressive inference.
    7. Decode the token stream to text.
    8. Write the reconstructed text to disk.

    Parameters
    ----------
    args : argparse.Namespace
        Validated CLI arguments.

    Returns
    -------
    tuple[bool, dict[str, float]]
        (success, timing_breakdown)
    """
    timings: dict[str, float] = {}

    try:
        logging.debug(
            "Starting decompression.\n  input:  %s\n  output: %s",
            args.input_path, args.output_path,
        )

        phase_start = timing_now()
        compressed_data = args.input_path.read_bytes()
        timings["read_input_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug("Compressed file read: %d bytes.", len(compressed_data))

        phase_start = timing_now()
        decompressed_blob = _decompress_blob(compressed_data, args.compressor)
        del compressed_data
        timings["outer_decompression_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug(
            "Outer decompression (%s): %d bytes.", args.compressor, len(decompressed_blob)
        )

        phase_start = timing_now()
        header, payload_offset = deserialize_compression_header(decompressed_blob)
        metadata = recover_compression_metadata(header)
        timings["header_parse_seconds"] = measure_elapsed_seconds(phase_start)
        timings["inference_mode"] = "KV" if getattr(header, "uses_kv_cache", False) else "TF"

        # CRC32 verification (format v4 appends 4-byte checksum at end of blob)
        if header.format_version >= 4:
            if len(decompressed_blob) < 4:
                logging.error("Decompressed blob too short to contain CRC32 checksum.")
                return False, timings
            stored_crc = int.from_bytes(decompressed_blob[-4:], "little")
            actual_crc = zlib.crc32(decompressed_blob[:-4]) & 0xFFFFFFFF
            if actual_crc != stored_crc:
                logging.error(
                    "CRC32 mismatch: stored=0x%08X actual=0x%08X — file is corrupt or truncated.",
                    stored_crc, actual_crc,
                )
                return False, timings
            logging.debug("CRC32 verified OK (0x%08X).", actual_crc)
            effective_end = len(decompressed_blob) - 4
        else:
            effective_end = len(decompressed_blob)

        logging.debug(
            "Header decoded.\n"
            "  format_version: %d\n"
            "  model:          %s\n"
            "  tokenizer:      %s\n"
            "  dtype:          %s\n"
            "  device:         %s\n"
            "  quantization:   %s\n"
            "  batch_size:     %d\n"
            "  num_windows:    %d\n"
            "  uses_bos:       %s",
            metadata["format_version"],
            metadata["model_name"],
            metadata["tokenizer_name"],
            metadata["dtype_name"],
            metadata["device_name"],
            metadata["quantization"],
            metadata["batch_size"],
            metadata["num_windows"],
            "yes" if metadata["uses_bos_prefix_for_full_mask"] else "no",
        )

        # ── Read seek table (if present in format v7+) ──────────────────────
        _seek_deltas: list[int] = []
        _payload_start = payload_offset
        if header.has_seek_table:
            _seek_deltas, _payload_start = decode_seek_table(
                decompressed_blob, payload_offset, header.num_windows
            )
            logging.debug("Seek table read: %d deltas.", len(_seek_deltas))

        # ── Resolve window range for partial decompression ───────────────────
        _window_start = getattr(args, "window_start", None) or 0
        _window_end   = getattr(args, "window_end", None)
        _doing_partial = (
            getattr(args, "window_start", None) is not None
            or getattr(args, "window_end", None) is not None
        )

        if _doing_partial:
            if _window_end is None:
                _window_end = header.num_windows - 1
            # Validate range
            if _window_start >= header.num_windows:
                logging.error(
                    "--window-start %d out of range: file has %d windows (valid range 0–%d).",
                    _window_start, header.num_windows, header.num_windows - 1,
                )
                return False, timings
            if _window_end >= header.num_windows:
                logging.error(
                    "--window-end %d out of range: file has %d windows (valid range 0–%d).",
                    _window_end, header.num_windows, header.num_windows - 1,
                )
                return False, timings
            if not _seek_deltas and _window_start > 0:
                print(
                    f"WARNING: file has no seek table; using sequential scan to reach "
                    f"window {_window_start}.",
                    file=sys.stderr,
                )

        # ── Compute effective payload offset for window_start ────────────────
        if _doing_partial and _window_start > 0:
            if _seek_deltas:
                _effective_offset = _payload_start + sum(_seek_deltas[:_window_start])
            else:
                _effective_offset = _payload_start
                for _ in range(_window_start):
                    _skip_len, _effective_offset = decode_varint(decompressed_blob, _effective_offset)
                    _effective_offset += _skip_len
        else:
            _effective_offset = _payload_start

        # ── Deserialize payloads ─────────────────────────────────────────────
        _windows_override = None
        if _doing_partial:
            _we = (_window_end if _window_end is not None else header.num_windows - 1)
            _windows_override = header.windows[_window_start:_we + 1]

        phase_start = timing_now()
        encoded_windows, final_offset, overflow_maps = deserialize_window_payloads(
            data=decompressed_blob,
            header=header,
            offset=_effective_offset,
            windows_override=_windows_override,
        )
        timings["payload_parse_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug("Payloads decoded: %d windows.", len(encoded_windows))

        if not _doing_partial and final_offset != effective_end:
            logging.error(
                "Decompressed blob has %d trailing byte(s) before checksum — file may be corrupt.",
                effective_end - final_offset,
            )
            return False, timings

        del decompressed_blob

        phase_start = timing_now()
        device = select_device(metadata["device_name"])
        timings["device_selection_seconds"] = measure_elapsed_seconds(phase_start)

        if device is None:
            logging.error(
                "Device '%s' (from file header) is not available on this system.",
                metadata["device_name"],
            )
            return False, timings

        logging.debug("Selected device: %s", device)

        phase_start = timing_now()
        _attn_impl = "flash_attention_2" if getattr(args, "flash_attention", False) else None
        tokenizer, model = select_tokenizer_and_model(
            metadata["tokenizer_name"],
            metadata["model_name"],
            metadata["dtype_name"],
            quantization=metadata["quantization"],
            trust_remote_code=args.trust_remote_code,
            attn_implementation=_attn_impl,
        )

        if metadata["uses_bos_prefix_for_full_mask"]:
            bos_token_id = get_bos_token_id(tokenizer)
            logging.debug("BOS prefix mode: bos_token_id=%d.", bos_token_id)

        timings["model_tokenizer_load_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug(
            "Model loaded: %s (quant=%s).", metadata["model_name"], metadata["quantization"]
        )

        phase_start = timing_now()
        model = model.to(device)
        model.eval()
        if header.lora_bytes is not None:
            model = load_lora_adapter(model, header.lora_bytes)
        model = apply_model_optimizations(model, args)
        synchronize_device_if_needed(device)
        timings["model_move_to_device_seconds"] = measure_elapsed_seconds(phase_start)

        # Slice metadata to the requested window range
        if _doing_partial:
            _we = (_window_end if _window_end is not None else header.num_windows - 1)
            _meta_window_lengths = metadata["window_lengths"][_window_start:_we + 1]
            _meta_visible_positions = metadata["visible_positions_per_window"][_window_start:_we + 1]
        else:
            _meta_window_lengths = metadata["window_lengths"]
            _meta_visible_positions = metadata["visible_positions_per_window"]

        # Slice overflow maps to the requested window range (matches encoded_windows slice).
        _overflow_maps = overflow_maps if overflow_maps else None

        phase_start = timing_now()
        rebuilt_windows, compressed_positions_per_window, compressed_ranks_per_window = (
            rebuild_scheduled_windows_for_rank_reconstruction(
                encoded_windows=encoded_windows,
                window_lengths=_meta_window_lengths,
                visible_positions_per_window=_meta_visible_positions,
                overflow_maps=_overflow_maps,
            )
        )
        timings["rebuild_scheduled_windows_seconds"] = measure_elapsed_seconds(phase_start)

        # Split into full-size windows + optional tail
        # Global (whole-file) window length: a partial range may contain only the short tail window.
        standard_window_length = max(metadata["window_lengths"])

        if rebuilt_windows and _meta_window_lengths[-1] < standard_window_length:
            rebuilt_full = rebuilt_windows[:-1]
            rebuilt_tail = rebuilt_windows[-1]
            full_pos = compressed_positions_per_window[:-1]
            tail_pos = compressed_positions_per_window[-1]
            full_ranks = compressed_ranks_per_window[:-1]
            tail_ranks = compressed_ranks_per_window[-1]
        else:
            rebuilt_full = rebuilt_windows
            rebuilt_tail = None
            full_pos = compressed_positions_per_window
            tail_pos = None
            full_ranks = compressed_ranks_per_window
            tail_ranks = None

        synchronize_device_if_needed(device)
        phase_start = timing_now()

        reconstructed_windows: list[torch.Tensor] = []
        recon_fwd = 0.0
        recon_vect = 0.0

        _use_kv = getattr(header, "uses_kv_cache", False)

        _kv_targets = None
        if rebuilt_full and _use_kv and _doing_partial:
            # Batch sizes of the compressor: batch_size everywhere except the last partial batch of full windows.
            _all_len = metadata["window_lengths"]
            _n_full_total = sum(1 for L in _all_len if L == standard_window_length)
            _bs = metadata["batch_size"]
            _last_start = (_n_full_total // _bs) * _bs
            _b_last = _n_full_total - _last_start
            _kv_targets = [
                _bs if (_window_start + k) < _last_start else _b_last
                for k in range(len(rebuilt_full))
            ]

        if rebuilt_full:
            full_recon, full_timings = reconstruct_windows_from_ranks_batched(
                model=model,
                rebuilt_windows=rebuilt_full,
                compressed_positions_per_window=full_pos,
                compressed_ranks_per_window=full_ranks,
                batch_size=metadata["batch_size"],
                show_progress=args.show_progress,
                use_kv_cache=_use_kv,
                kv_target_batch=_kv_targets,
            )
            reconstructed_windows.extend(full_recon)
            recon_fwd += full_timings["model_forward_seconds"]
            recon_vect += full_timings["reconstruction_vectorized_seconds"]

        if rebuilt_tail is not None:
            tail_recon, tail_timings = reconstruct_windows_from_ranks_batched(
                model=model,
                rebuilt_windows=[rebuilt_tail],
                compressed_positions_per_window=[tail_pos],
                compressed_ranks_per_window=[tail_ranks],
                batch_size=1,
                show_progress=False,
                use_kv_cache=_use_kv,
            )
            reconstructed_windows.extend(tail_recon)
            recon_fwd += tail_timings["model_forward_seconds"]
            recon_vect += tail_timings["reconstruction_vectorized_seconds"]

        synchronize_device_if_needed(device)
        timings["rank_reconstruction_seconds"] = measure_elapsed_seconds(phase_start)
        timings["reconstruction_model_forward_seconds"] = recon_fwd
        timings["reconstruction_vectorized_seconds"] = recon_vect
        timings["reconstruction_phase_overhead_seconds"] = max(
            0.0,
            timings["rank_reconstruction_seconds"] - recon_fwd - recon_vect,
        )

        logging.debug(
            "Reconstruction done: model_fwd=%.4fs, vect=%.4fs, total=%.4fs",
            recon_fwd, recon_vect, timings["rank_reconstruction_seconds"],
        )

        if metadata["uses_bos_prefix_for_full_mask"]:
            phase_start = timing_now()
            reconstructed_windows = remove_bos_prefix_from_reconstructed_windows(
                reconstructed_windows
            )
            timings["remove_bos_prefix_seconds"] = measure_elapsed_seconds(phase_start)

        phase_start = timing_now()
        reconstructed_token_ids = flatten_reconstructed_windows(reconstructed_windows)
        timings["flatten_windows_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug("Token stream: %d tokens.", reconstructed_token_ids.numel())

        phase_start = timing_now()
        decoded_text = decode_reconstructed_token_ids(reconstructed_token_ids, tokenizer)
        timings["decode_tokens_seconds"] = measure_elapsed_seconds(phase_start)

        phase_start = timing_now()
        args.output_path.write_text(decoded_text, encoding=args.encoding)
        timings["write_output_seconds"] = measure_elapsed_seconds(phase_start)
        logging.debug(
            "Output written: %s  (%d chars).", args.output_path, len(decoded_text)
        )

        top_level_keys = [
            "read_input_seconds",
            "outer_decompression_seconds",
            "header_parse_seconds",
            "payload_parse_seconds",
            "device_selection_seconds",
            "model_tokenizer_load_seconds",
            "model_move_to_device_seconds",
            "rebuild_scheduled_windows_seconds",
            "rank_reconstruction_seconds",
            "remove_bos_prefix_seconds",
            "flatten_windows_seconds",
            "decode_tokens_seconds",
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

    except (zstd.ZstdError, OSError) as exc:
        logging.exception("Decompression I/O or codec error: %s", exc)
        return False, timings

    except torch.cuda.OutOfMemoryError as exc:
        logging.exception("CUDA out-of-memory during decompression: %s", exc)
        return False, timings

    except Exception as exc:
        logging.exception("Unexpected error during decompression: %s", exc)
        return False, timings
