"""
ac_decompress.py — Arithmetic-coding text decompression pipeline.
=================================================================

Reconstructs text from a .llmac file produced by ac_compress.py.

The decompressor is necessarily autoregressive: to recover each masked token
it must first obtain the LLM's probability distribution conditioned on all
previously decoded tokens, then use the range decoder to invert the AC step.

Context / masked split
----------------------
Each window stores an explicit list of verbatim context token IDs followed by
an AC-encoded bitstream for the masked tokens.  The decompressor processes B
windows simultaneously (batch_size read from the .llmac header) to match the
exact CUDA kernel shapes used during compression — a requirement for bit-exact
logits and a correct lossless round-trip.

Pipeline (per batch of B windows)
----------------------------------
1. Read context_ids and AC bitstream for B windows from the .llmac file.
2. Initialise one RangeDecoder per window.
3. Feed [B, ctx_len] tensor ([BOS] + context_ids) → warm KV cache for all B.
4. For each masked token step i:
     a. Compute softmax over logits[B, vocab].
     b. For each window b: range-decode one token against probs[b].
     c. Feed the B decoded tokens as [B, 1] to advance all KV caches.
5. Append context_ids + decoded tokens for each window to the running sequence.
6. Concatenate all windows and detokenise to text.

Performance note
----------------
Each masked-token step requires one forward pass over B windows — identical
in structure to batched LLM text generation.  A window of W tokens with k
context tokens requires W − k steps.  KV-cache reuse across steps minimises
per-step overhead, but decompression is inherently sequential in the token
dimension and therefore slower than compression.

Usage (programmatic)
--------------------
::

    success, timings = ac_decompress(args)

CLI entry point: main.py  (``python src/main.py -D --ac ...``).
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import torch
from tqdm import tqdm

from formats.ac_file_format import _parse_ac_record, deserialize_ac_file
from formats.llm_file_format import decode_varint
from coders.range_coder import DEFAULT_TOTAL, RangeDecoder, make_cumsum, quantize_probs
from coders.rans_coder import RansDecoder
from utility import (
    apply_model_optimizations,
    load_lora_adapter,
    get_bos_token_id,
    measure_elapsed_seconds,
    select_device,
    select_tokenizer_and_model,
    synchronize_device_if_needed,
    timing_now,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ac_decompress(args: Any) -> tuple[bool, dict[str, float]]:
    """
    Run the AC decompression pipeline.

    Parameters
    ----------
    args:
        Validated CLI namespace.  Expected attributes:
          input_path, output_path, encoding (for output),
          device (optional override), show_progress.
        Model parameters are read from the compressed file's header.

    Returns
    -------
    tuple[bool, dict[str, float]]
        ``(success, timing_breakdown)``
    """
    timings: dict[str, float] = {}

    try:
        # ------------------------------------------------------------------ #
        # Phase 1: Read and parse the .llmac file                             #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        raw = args.input_path.read_bytes()
        timings["read_input_seconds"] = measure_elapsed_seconds(phase_start)

        _window_start = getattr(args, "window_start", None)
        _window_end   = getattr(args, "window_end",   None)
        _doing_partial = _window_start is not None or _window_end is not None

        phase_start = timing_now()
        try:
            header, windows = deserialize_ac_file(
                raw,
                window_start=_window_start or 0,
                window_end=_window_end,
            )
        except ValueError as exc:
            logging.error("Failed to parse AC file: %s", exc)
            return False, timings
        del raw
        timings["parse_header_seconds"] = measure_elapsed_seconds(phase_start)
        timings["inference_mode"] = "KV" if getattr(header, "uses_kv_cache", False) else "TF"

        # Warn if no seek table and a non-zero window_start was requested (sequential scan).
        if _doing_partial:
            _ws = _window_start or 0
            if not header.has_seek_table and _ws > 0:
                print(
                    f"WARNING: AC file has no seek table; using sequential scan "
                    f"to reach window {_ws}.",
                    file=sys.stderr,
                )
            # Out-of-range check: if window_start is beyond the file, windows will be empty.
            if _ws > 0 and not windows:
                logging.error(
                    "--window-start %d out of range: file has fewer windows.",
                    _ws,
                )
                return False, timings

        logging.debug(
            "AC file parsed: %d windows, %d tokens total, ac_total=%d",
            len(windows), header.num_tokens_total, header.ac_total,
        )

        # ------------------------------------------------------------------ #
        # Phase 2: Device selection                                           #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        # Prefer the device from the CLI if supplied, otherwise auto-select.
        device_arg = getattr(args, "device", None) or "auto"
        device = select_device(device_arg)
        timings["device_selection_seconds"] = measure_elapsed_seconds(phase_start)

        if device is None:
            logging.error("No suitable device found for AC decompression.")
            return False, timings

        logging.debug("Selected device: %s", device)

        # ------------------------------------------------------------------ #
        # Phase 3: Load model and tokeniser (from header metadata)            #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        tokenizer, model = select_tokenizer_and_model(
            header.tokenizer_name,
            header.model_name,
            header.dtype,
            quantization=header.quantization,
            trust_remote_code=header.trust_remote_code,
        )
        bos_token_id = get_bos_token_id(tokenizer)
        timings["model_tokenizer_load_seconds"] = measure_elapsed_seconds(phase_start)

        logging.debug(
            "Model and tokenizer loaded:\n  model:  %s\n  tok:    %s\n  quant:  %s",
            header.model_name, header.tokenizer_name, header.quantization,
        )

        phase_start = timing_now()
        model = model.to(device)
        model.eval()
        if header.lora_bytes is not None:
            model = load_lora_adapter(model, header.lora_bytes)
        model = apply_model_optimizations(model, args)
        synchronize_device_if_needed(device)
        timings["model_move_to_device_seconds"] = measure_elapsed_seconds(phase_start)

        # ------------------------------------------------------------------ #
        # Phase 4: Autoregressive decoding — two paths                       #
        #                                                                      #
        # Default (uses_kv_cache=False): non-KV autoregressive.              #
        # Each step rebuilds the full [BOS+ctx+decoded_so_far] sequence and   #
        # does a fresh forward pass (use_cache=False).  Slow but bit-exact    #
        # with the teacher-forcing compress path.                              #
        #                                                                      #
        # With --kv (uses_kv_cache=True): KV-cache token-by-token.  batch_size#
        # is read from the header so CUDA kernel shapes match compress side.  #
        # ------------------------------------------------------------------ #
        total         = header.ac_total
        batch_size    = header.batch_size
        use_rans      = header.coder_type == "rans"
        use_kv_cache  = getattr(header, "uses_kv_cache", False)
        all_token_ids: list[int] = []

        def _win_batches(wins, bs):
            """Yield consecutive sub-lists that share the same num_tokens."""
            buf: list = []
            cur_nt: int | None = None
            for w in wins:
                nt = w.num_tokens
                if buf and (nt != cur_nt or len(buf) >= bs):
                    yield buf
                    buf = []
                cur_nt = nt
                buf.append(w)
                if len(buf) >= bs:
                    yield buf
                    buf = []
            if buf:
                yield buf

        phase_start = timing_now()
        model_forward_seconds = 0.0

        with torch.inference_mode():
            pbar = tqdm(
                total=len(windows),
                desc="AC decompress",
                unit="window",
                disable=not getattr(args, "show_progress", False),
            )

            for batch in _win_batches(windows, batch_size):
                B          = len(batch)
                num_tokens = batch[0].num_tokens  # same for all in batch

                context_ids_batch = [win.context_token_ids for win in batch]
                decs = [
                    RansDecoder(win.ac_bytes) if use_rans else RangeDecoder(win.ac_bytes)
                    for win in batch
                ]
                decoded_masked_batch: list[list[int]] = [[] for _ in range(B)]

                if not use_kv_cache:
                    # ── Non-KV: fixed-length forward pass, matching compress shape ─
                    # Compress uses teacher forcing on [BOS, ctx, mask_0..mask_{W-1}]
                    # with shape [B, total_len].  We must run the same shape here so
                    # bfloat16 CUDA kernels dispatch identically → bit-exact logits.
                    # Causal attention ensures logit at position (nc + step) depends
                    # only on positions 0..nc+step; the zero-padded tail is invisible.
                    #
                    # For partial decompression B may be smaller than batch_size (the
                    # original compress batch).  Pad dummy rows to restore the exact
                    # [batch_size, total_len] shape; transformer batch rows are
                    # independent, so the dummy rows never affect real-row logits.
                    num_context_b = len(context_ids_batch[0])
                    total_len = 1 + num_context_b + num_tokens  # == compress sequence len
                    cur_seqs = torch.zeros(B, total_len, dtype=torch.long, device=device)
                    cur_seqs[:, 0] = bos_token_id
                    for b in range(B):
                        for j, ctx_tid in enumerate(context_ids_batch[b]):
                            cur_seqs[b, 1 + j] = ctx_tid
                    if B < batch_size:
                        pad = cur_seqs[:1].expand(batch_size - B, -1).clone()
                        cur_seqs = torch.cat([cur_seqs, pad], dim=0)

                    for step in range(num_tokens):
                        synchronize_device_if_needed(device)
                        fwd_start = timing_now()
                        out = model(cur_seqs, use_cache=False)
                        synchronize_device_if_needed(device)
                        model_forward_seconds += measure_elapsed_seconds(fwd_start)
                        # Position num_context_b + step predicts masked token `step`
                        logits = out.logits[:B, num_context_b + step, :]  # [B, vocab]
                        probs_batch = torch.softmax(logits.float(), dim=-1)
                        probs_np    = probs_batch.cpu().numpy()
                        for b in range(B):
                            if use_rans:
                                tid = decs[b].decode(probs_np[b])
                            else:
                                counts = quantize_probs(probs_np[b], total, is_probs=True)
                                cumsum = make_cumsum(counts)
                                tid    = decs[b].decode(cumsum, total)
                            decoded_masked_batch[b].append(tid)
                            # Write decoded token into the pre-allocated tensor so
                            # the next step sees it via causal attention.
                            cur_seqs[b, 1 + num_context_b + step] = tid

                else:
                    # ── KV-cache: token-by-token with past_key_values ──────────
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
                    logits  = out.logits[:, -1, :]  # [B, vocab]

                    for step in range(num_tokens):
                        probs_batch = torch.softmax(logits.float(), dim=-1)
                        probs_np    = probs_batch.cpu().numpy()
                        tids_step: list[int] = []
                        for b in range(B):
                            if use_rans:
                                tid = decs[b].decode(probs_np[b])
                            else:
                                counts = quantize_probs(probs_np[b], total, is_probs=True)
                                cumsum = make_cumsum(counts)
                                tid    = decs[b].decode(cumsum, total)
                            decoded_masked_batch[b].append(tid)
                            tids_step.append(tid)
                        if step == num_tokens - 1:
                            break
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

                for b in range(B):
                    all_token_ids.extend(context_ids_batch[b] + decoded_masked_batch[b])

                pbar.update(B)

            pbar.close()

        timings["inference_and_decoding_seconds"] = measure_elapsed_seconds(phase_start)
        timings["model_forward_seconds"] = model_forward_seconds

        logging.debug(
            "Decoding done: %d tokens recovered, fwd=%.4fs, total=%.4fs",
            len(all_token_ids), model_forward_seconds,
            timings["inference_and_decoding_seconds"],
        )

        # Sanity check: length should match header (skip for partial decompression)
        if not _doing_partial and len(all_token_ids) != header.num_tokens_total:
            logging.warning(
                "Decoded token count mismatch: expected %d, got %d.",
                header.num_tokens_total, len(all_token_ids),
            )

        # ------------------------------------------------------------------ #
        # Phase 5: Detokenise and write output                                #
        # ------------------------------------------------------------------ #
        phase_start = timing_now()
        text = tokenizer.decode(all_token_ids, skip_special_tokens=True)
        timings["detokenization_seconds"] = measure_elapsed_seconds(phase_start)

        phase_start = timing_now()
        encoding = getattr(args, "encoding", "utf-8")
        args.output_path.write_bytes(text.encode(encoding))
        timings["write_output_seconds"] = measure_elapsed_seconds(phase_start)

        output_size = args.output_path.stat().st_size
        logging.info(
            "AC decompression complete.\n"
            "  tokens:  %d\n"
            "  output:  %d bytes\n"
            "  path:    %s",
            len(all_token_ids), output_size, args.output_path,
        )

        # Aggregate timing summary
        top_level_keys = [
            "read_input_seconds",
            "parse_header_seconds",
            "device_selection_seconds",
            "model_tokenizer_load_seconds",
            "model_move_to_device_seconds",
            "inference_and_decoding_seconds",
            "detokenization_seconds",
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

    except torch.cuda.OutOfMemoryError as exc:
        logging.exception("CUDA OOM during AC decompression: %s", exc)
        return False, timings

    except RuntimeError as exc:
        logging.exception("Runtime error during AC decompression: %s", exc)
        return False, timings

    except Exception as exc:
        logging.exception("Unexpected error during AC decompression: %s", exc)
        return False, timings


# ---------------------------------------------------------------------------
# Archive helper: reconstruct text from a raw archive payload
# ---------------------------------------------------------------------------

def reconstruct_ac_text(
    model,
    tokenizer,
    bos_token_id: int,
    device: str,
    payload_data: bytes,
    num_windows: int,
    batch_size: int = 1,
    show_progress: bool = False,
    window_start: int | None = None,
    window_end: int | None = None,
    ac_total: int = DEFAULT_TOTAL,
    coder_type: str = "range",
    use_kv_cache: bool = False,
    **_ignored,
) -> str:
    """Decode text from an archive file payload (seek_table + window_records).

    Parameters
    ----------
    model, tokenizer, bos_token_id, device:
        Pre-loaded model and device (shared across files in the archive).
    payload_data:
        Raw bytes of the per-file payload as stored in the archive:
        ``seek_table (N varints) + window_records``.  No outer magic, no CRC.
    num_windows:
        Total number of windows in this file's payload (from the index entry).
    batch_size:
        Windows per forward-pass batch — must match the value used at compress
        time so that CUDA kernels are identical and logits are bit-exact.
    show_progress:
        Show a tqdm progress bar if True.
    window_start, window_end:
        Inclusive range of windows to decode.  None means first/last window.
    ac_total:
        Probability total used by the range coder (from the shared header).
    coder_type:
        ``"range"`` or ``"rans"`` (from the shared header).

    Returns
    -------
    str
        Detokenized text reconstructed from the decoded token IDs.
    """
    # ------------------------------------------------------------------
    # 1. Read seek table: num_windows varints
    # ------------------------------------------------------------------
    pos = 0
    seek_sizes: list[int] = []
    for _ in range(num_windows):
        size, pos = decode_varint(payload_data, pos)
        seek_sizes.append(size)
    records_start = pos

    # ------------------------------------------------------------------
    # 2. Determine window range
    # ------------------------------------------------------------------
    w_start = window_start if window_start is not None else 0
    w_end = window_end if window_end is not None else num_windows - 1
    w_end = min(w_end, num_windows - 1)

    # ------------------------------------------------------------------
    # 3. Seek to w_start using cumulative offsets
    # ------------------------------------------------------------------
    record_pos = records_start + sum(seek_sizes[:w_start])

    # ------------------------------------------------------------------
    # 4. Parse window records w_start..w_end
    # ------------------------------------------------------------------
    windows = []
    for _ in range(w_start, w_end + 1):
        win, record_pos = _parse_ac_record(payload_data, record_pos)
        windows.append(win)

    if not windows:
        return ""

    # ------------------------------------------------------------------
    # 5. Autoregressive decoding — mirrors ac_decompress (two paths)
    # ------------------------------------------------------------------
    use_rans = coder_type == "rans"
    total = ac_total
    all_token_ids: list[int] = []

    def _win_batches(wins, bs):
        buf: list = []
        cur_nt: int | None = None
        for w in wins:
            nt = w.num_tokens
            if buf and (nt != cur_nt or len(buf) >= bs):
                yield buf
                buf = []
            cur_nt = nt
            buf.append(w)
            if len(buf) >= bs:
                yield buf
                buf = []
        if buf:
            yield buf

    with torch.inference_mode():
        pbar = tqdm(
            total=len(windows),
            desc="AC decompress",
            unit="window",
            disable=not show_progress,
        )

        for batch in _win_batches(windows, batch_size):
            B = len(batch)
            num_tokens = batch[0].num_tokens

            context_ids_batch = [win.context_token_ids for win in batch]
            decs = [
                RansDecoder(win.ac_bytes) if use_rans else RangeDecoder(win.ac_bytes)
                for win in batch
            ]
            decoded_masked_batch: list[list[int]] = [[] for _ in range(B)]

            if not use_kv_cache:
                # ── Non-KV: fixed-length forward pass, matching compress shape ─
                # Pad to batch_size rows if this is a partial batch so CUDA kernel
                # shapes match the compress-time forward pass exactly.
                num_context_b = len(context_ids_batch[0])
                total_len = 1 + num_context_b + num_tokens
                cur_seqs = torch.zeros(B, total_len, dtype=torch.long, device=device)
                cur_seqs[:, 0] = bos_token_id
                for b in range(B):
                    for j, ctx_tid in enumerate(context_ids_batch[b]):
                        cur_seqs[b, 1 + j] = ctx_tid
                if B < batch_size:
                    pad = cur_seqs[:1].expand(batch_size - B, -1).clone()
                    cur_seqs = torch.cat([cur_seqs, pad], dim=0)

                for step in range(num_tokens):
                    synchronize_device_if_needed(device)
                    out = model(cur_seqs, use_cache=False)
                    synchronize_device_if_needed(device)
                    logits = out.logits[:B, num_context_b + step, :]
                    probs_batch = torch.softmax(logits.float(), dim=-1)
                    probs_np    = probs_batch.cpu().numpy()
                    for b in range(B):
                        if use_rans:
                            tid = decs[b].decode(probs_np[b])
                        else:
                            counts = quantize_probs(probs_np[b], total, is_probs=True)
                            cumsum = make_cumsum(counts)
                            tid    = decs[b].decode(cumsum, total)
                        decoded_masked_batch[b].append(tid)
                        cur_seqs[b, 1 + num_context_b + step] = tid

            else:
                # ── KV-cache: token-by-token with past_key_values ──────────
                ctx_tensor = torch.tensor(
                    [[bos_token_id] + context_ids_batch[b] for b in range(B)],
                    dtype=torch.long, device=device,
                )
                synchronize_device_if_needed(device)
                out = model(ctx_tensor, use_cache=True)
                synchronize_device_if_needed(device)
                past_kv = out.past_key_values
                logits  = out.logits[:, -1, :]

                for step in range(num_tokens):
                    probs_batch = torch.softmax(logits.float(), dim=-1)
                    probs_np    = probs_batch.cpu().numpy()
                    tids_step: list[int] = []
                    for b in range(B):
                        if use_rans:
                            tid = decs[b].decode(probs_np[b])
                        else:
                            counts = quantize_probs(probs_np[b], total, is_probs=True)
                            cumsum = make_cumsum(counts)
                            tid    = decs[b].decode(cumsum, total)
                        decoded_masked_batch[b].append(tid)
                        tids_step.append(tid)
                    if step == num_tokens - 1:
                        break
                    next_toks = torch.tensor(
                        [[tids_step[b]] for b in range(B)],
                        dtype=torch.long, device=device,
                    )
                    synchronize_device_if_needed(device)
                    out = model(next_toks, past_key_values=past_kv, use_cache=True)
                    synchronize_device_if_needed(device)
                    past_kv = out.past_key_values
                    logits  = out.logits[:, -1, :]
                del past_kv

            for b in range(B):
                all_token_ids.extend(context_ids_batch[b] + decoded_masked_batch[b])

            pbar.update(B)

        pbar.close()

    return tokenizer.decode(all_token_ids, skip_special_tokens=True)
