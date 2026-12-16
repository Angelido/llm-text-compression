"""archive_decompress.py — Multi-file rank pipeline archive decompression."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from tqdm import tqdm

from formats.archive_file_format import LLMA_MAGIC, deserialize_archive_index
from formats.llm_file_format import (
    RANK_ENCODING_ID_REGISTRY,
    decode_seek_table,
    decode_varint,
    decode_window_payload,
    deserialize_compression_header,
)
from utility import (
    apply_model_optimizations,
    get_bos_token_id,
    load_lora_adapter,
    select_device,
    select_tokenizer_and_model,
)


def is_archive(data: bytes) -> bool:
    """Return True if *data* starts with the LLMA magic bytes."""
    return data[:8] == LLMA_MAGIC


def list_archive(data: bytes, archive_name: str) -> None:
    """Print a summary table of the archive contents (no model load required)."""
    shared_header_bytes, lora_bytes, entries, _ = deserialize_archive_index(data)
    hdr, _ = deserialize_compression_header(shared_header_bytes)

    rank_encoding = RANK_ENCODING_ID_REGISTRY.get(hdr.rank_encoding_id, "expgolomb")
    total_orig = sum(e.original_bytes for e in entries)
    print(f"Archive:  {archive_name}")
    print(f"Model:    {hdr.model_name}  |  dtype: {RANK_ENCODING_ID_REGISTRY.get(hdr.dtype_id, '?')}  |  encoding: {rank_encoding}")
    print(f"Pipeline: rank")
    print(f"LoRA:     {'yes' if lora_bytes else 'no'}")
    print(
        f"Files:    {len(entries)}  |  "
        f"Original total: {total_orig:,} bytes  |  "
        f"Compressed: {len(data):,} bytes"
    )
    print()
    print(f" {'#':>4}  {'Path':<40}  {'Orig bytes':>11}  {'Tokens':>8}  {'Windows':>8}")
    print(f" {'---':>4}  {'-'*40}  {'-'*11}  {'-'*8}  {'-'*8}")
    for i, e in enumerate(entries):
        print(
            f" {i:>4}  {e.path:<40}  {e.original_bytes:>11,}  "
            f"{e.num_tokens:>8,}  {e.num_windows:>8,}"
        )


# ====================================================
# Window-record decoding (no model inference)
# ====================================================

def _decode_file_windows(
    data: bytes,
    entry,
    hdr,
) -> tuple[list[list[int]], list[int], list[list[int]], list[dict[int, int]]]:
    """
    Read and decode all window records for one file's payload region.

    Returns (encoded_windows, window_lengths, visible_positions_per_window, overflow_maps).
    No model inference is performed.
    """
    rank_encoding = RANK_ENCODING_ID_REGISTRY.get(hdr.rank_encoding_id, "expgolomb")
    overflow_offset = hdr.format_version >= 9
    overflow_is_token_ids = hdr.format_version >= 12

    pos = entry.payload_offset
    _seek_deltas, pos = decode_seek_table(data, pos, entry.num_windows)
    # pos now points to the first window record

    encoded_windows: list[list[int]] = []
    window_lengths: list[int] = []
    vis_pos_per_window: list[list[int]] = []
    overflow_maps: list[dict[int, int]] = []

    for _ in range(entry.num_windows):
        record_len, pos = decode_varint(data, pos)
        record = data[pos : pos + record_len]
        pos += record_len

        r_pos = 0
        window_length, r_pos = decode_varint(record, r_pos)
        num_visible, r_pos = decode_varint(record, r_pos)
        visible_positions = list(range(num_visible))

        encoded_window, _, overflow_by_pos = decode_window_payload(
            data=record,
            visible_positions=visible_positions,
            window_length=window_length,
            outer_offset=r_pos,
            max_rank=hdr.max_rank,
            rank_encoding=rank_encoding,
            enc_param=hdr.enc_param,
            enc_param2=hdr.enc_param2,
            overflow_offset=overflow_offset,
            overflow_is_token_ids=overflow_is_token_ids,
        )

        encoded_windows.append(encoded_window)
        window_lengths.append(window_length)
        vis_pos_per_window.append(visible_positions)
        overflow_maps.append(overflow_by_pos)

    return encoded_windows, window_lengths, vis_pos_per_window, overflow_maps


# ====================================================
# Per-file decompression helper (KV mode or fallback)
# ====================================================

def _decompress_file_payload(
    data: bytes,
    entry,
    hdr,
    model,
    tokenizer,
    device: str,
    args,
    window_start: int | None = None,
    window_end: int | None = None,
) -> str:
    """
    Decompress one file's payload region from the archive blob and return text.

    Used for KV-cache mode (per-file is required) and as a fallback for other cases.
    For TF rank mode with batch_size > 1, use the cross-file path in decompress_archive
    to guarantee the same batch composition as the compressor.
    """
    from pipeline.decompress import (
        flatten_reconstructed_windows,
        rebuild_scheduled_windows_for_rank_reconstruction,
        reconstruct_windows_from_ranks_batched,
        remove_bos_prefix_from_reconstructed_windows,
        decode_reconstructed_token_ids,
    )

    rank_encoding = RANK_ENCODING_ID_REGISTRY.get(hdr.rank_encoding_id, "expgolomb")
    overflow_offset = hdr.format_version >= 9
    overflow_is_token_ids = hdr.format_version >= 12

    pos = entry.payload_offset

    # ── Read seek table ──────────────────────────────────────────────────────
    seek_deltas, pos = decode_seek_table(data, pos, entry.num_windows)
    payload_start = pos  # start of the first window record

    # ── Resolve window range ─────────────────────────────────────────────────
    w_start = window_start if window_start is not None else 0
    w_end = entry.num_windows if window_end is None else min(window_end, entry.num_windows)

    if w_start >= entry.num_windows:
        logging.error(
            "window_start %d out of range: file '%s' has %d windows.",
            w_start, entry.path, entry.num_windows,
        )
        return ""
    if w_end <= w_start:
        return ""

    # ── Seek to window w_start ───────────────────────────────────────────────
    offset_to_w_start = sum(seek_deltas[:w_start])
    pos = payload_start + offset_to_w_start

    # ── Decode window records ────────────────────────────────────────────────
    encoded_windows: list[list[int]] = []
    window_lengths: list[int] = []
    visible_positions_per_window: list[list[int]] = []
    overflow_maps: list[dict[int, int]] = []

    for _w in range(w_start, w_end):
        record_len, pos = decode_varint(data, pos)
        record = data[pos : pos + record_len]
        pos += record_len

        r_pos = 0
        window_length, r_pos = decode_varint(record, r_pos)
        num_visible, r_pos = decode_varint(record, r_pos)
        visible_positions = list(range(num_visible))

        encoded_window, _, overflow_by_pos = decode_window_payload(
            data=record,
            visible_positions=visible_positions,
            window_length=window_length,
            outer_offset=r_pos,
            max_rank=hdr.max_rank,
            rank_encoding=rank_encoding,
            enc_param=hdr.enc_param,
            enc_param2=hdr.enc_param2,
            overflow_offset=overflow_offset,
            overflow_is_token_ids=overflow_is_token_ids,
        )

        encoded_windows.append(encoded_window)
        window_lengths.append(window_length)
        visible_positions_per_window.append(visible_positions)
        overflow_maps.append(overflow_by_pos)

    if not encoded_windows:
        return ""

    rebuilt_windows, compressed_positions_per_window, compressed_ranks_per_window = (
        rebuild_scheduled_windows_for_rank_reconstruction(
            encoded_windows=encoded_windows,
            window_lengths=window_lengths,
            visible_positions_per_window=visible_positions_per_window,
            overflow_maps=overflow_maps if overflow_maps else None,
        )
    )

    standard_window_length = max(window_lengths)
    batch_size = getattr(hdr, "batch_size", None) or getattr(args, "batch_size", 1) or 1
    show_progress = getattr(args, "show_progress", False)

    if rebuilt_windows and window_lengths[-1] < standard_window_length:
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

    reconstructed_windows = []

    _use_kv = getattr(hdr, "uses_kv_cache", False)

    if rebuilt_full:
        full_recon, _ = reconstruct_windows_from_ranks_batched(
            model=model,
            rebuilt_windows=rebuilt_full,
            compressed_positions_per_window=full_pos,
            compressed_ranks_per_window=full_ranks,
            batch_size=batch_size,
            show_progress=show_progress,
            use_kv_cache=_use_kv,
        )
        reconstructed_windows.extend(full_recon)

    if rebuilt_tail is not None:
        tail_recon, _ = reconstruct_windows_from_ranks_batched(
            model=model,
            rebuilt_windows=[rebuilt_tail],
            compressed_positions_per_window=[tail_pos],
            compressed_ranks_per_window=[tail_ranks],
            batch_size=1,
            show_progress=False,
            use_kv_cache=_use_kv,
        )
        reconstructed_windows.extend(tail_recon)

    if hdr.uses_bos_prefix_for_full_mask:
        reconstructed_windows = remove_bos_prefix_from_reconstructed_windows(
            reconstructed_windows
        )

    token_ids = flatten_reconstructed_windows(reconstructed_windows)
    return decode_reconstructed_token_ids(token_ids, tokenizer)


# ====================================================
# Cross-file TF rank reconstruction
# ====================================================

def _tf_rank_decompress(
    data: bytes,
    all_entries,
    target_indices: list[int],
    hdr,
    model,
    tokenizer,
    batch_size: int,
    show_progress: bool,
) -> dict[int, str]:
    """
    Decompress files at *target_indices* using the same cross-file batch composition
    as the compressor.

    The compressor pools full windows from ALL files (in archive index order) into
    a single global tensor and processes them in batches of *batch_size*.  To get
    identical logits on the decompressor side we must reproduce those exact batches.

    Algorithm
    ---------
    1. Decode all files' window records (no model inference).
    2. Rebuild scheduled windows per file; split full / tail.
    3. Compute global full-window offsets to know which files share a batch with
       any target file.
    4. Determine the minimal contiguous global-window range that covers all batches
       needed by the target files.
    5. Pool the relevant files' full windows (in global order) and call
       reconstruct_windows_from_ranks_batched once — same batch composition as the
       compressor.
    6. Process each file's tail independently (batch_size=1, per-file is correct).
    7. Return {entry_index: text} for every target index.
    """
    from pipeline.decompress import (
        flatten_reconstructed_windows,
        rebuild_scheduled_windows_for_rank_reconstruction,
        reconstruct_windows_from_ranks_batched,
        remove_bos_prefix_from_reconstructed_windows,
        decode_reconstructed_token_ids,
    )

    n_files = len(all_entries)

    # ── Step 1: decode all window records ────────────────────────────────────
    all_decoded = [_decode_file_windows(data, e, hdr) for e in all_entries]

    # ── Step 2: rebuild per-file; split full / tail ───────────────────────────
    all_rf: list[list] = []   # rebuilt_full per file
    all_rp: list[list] = []   # compressed_positions of full windows per file
    all_rr: list[list] = []   # compressed_ranks of full windows per file
    all_rt: list = []         # rebuilt_tail per file (tensor or None)
    all_tp: list = []         # tail compressed_positions (list or None)
    all_tr: list = []         # tail compressed_ranks (list or None)

    for enc_wins, wlens, vis_pos, overflow in all_decoded:
        if not enc_wins:
            all_rf.append([]); all_rp.append([]); all_rr.append([])
            all_rt.append(None); all_tp.append(None); all_tr.append(None)
            continue

        rebuilt, comp_pos, comp_ranks = rebuild_scheduled_windows_for_rank_reconstruction(
            encoded_windows=enc_wins,
            window_lengths=wlens,
            visible_positions_per_window=vis_pos,
            overflow_maps=overflow if overflow else None,
        )

        std_wl = max(wlens)
        if rebuilt and wlens[-1] < std_wl:
            all_rf.append(rebuilt[:-1]);  all_rp.append(comp_pos[:-1]); all_rr.append(comp_ranks[:-1])
            all_rt.append(rebuilt[-1]);   all_tp.append(comp_pos[-1]);   all_tr.append(comp_ranks[-1])
        else:
            all_rf.append(rebuilt); all_rp.append(comp_pos); all_rr.append(comp_ranks)
            all_rt.append(None);    all_tp.append(None);     all_tr.append(None)

    # ── Step 3: compute global full-window offsets ────────────────────────────
    # offsets[i] = index of file i's first full window in the global pool
    num_full = [len(rf) for rf in all_rf]
    offsets = [0] * (n_files + 1)
    for i, nf in enumerate(num_full):
        offsets[i + 1] = offsets[i] + nf
    total_full = offsets[n_files]

    # ── Step 4: find the minimal global range needed for all target files ─────
    # Each target file needs every batch that overlaps its full-window range.
    if total_full == 0:
        # No full windows anywhere — skip model inference entirely.
        g_start, g_end = 0, 0
    else:
        g_start = total_full   # will be reduced to the minimum needed
        g_end   = 0            # will be extended to the maximum needed
        for ti in target_indices:
            fi_start = offsets[ti]
            fi_end   = offsets[ti + 1]
            if fi_end <= fi_start:
                continue  # file has no full windows
            batch_lo = fi_start // batch_size
            batch_hi = (fi_end - 1) // batch_size
            g_start = min(g_start, batch_lo * batch_size)
            g_end   = max(g_end,   (batch_hi + 1) * batch_size)
        g_end = min(g_end, total_full)
        if g_start >= g_end:
            g_start = g_end = 0

    # ── Step 5: pool the relevant global-range windows ────────────────────────
    global_rebuilt: list = []
    global_pos:     list = []
    global_ranks:   list = []
    rel_map: list[tuple[int, int]] = []  # (file_idx, win_idx_in_file) for each global slot

    for fi in range(n_files):
        fi_start = offsets[fi]
        fi_end   = offsets[fi + 1]
        # intersection of [fi_start, fi_end) with [g_start, g_end)
        lo = max(fi_start, g_start)
        hi = min(fi_end,   g_end)
        for g in range(lo, hi):
            wi = g - fi_start
            global_rebuilt.append(all_rf[fi][wi])
            global_pos.append(all_rp[fi][wi])
            global_ranks.append(all_rr[fi][wi])
            rel_map.append((fi, wi))

    # ── Run the cross-file model inference (matches compressor batch layout) ──
    # per_file_full[fi][wi] = reconstructed window tensor
    per_file_full: dict[int, dict[int, object]] = {fi: {} for fi in range(n_files)}

    if global_rebuilt:
        logging.info(
            "Cross-file TF rank decompression: %d full windows (batch_size=%d)",
            len(global_rebuilt), batch_size,
        )
        all_full_recon, _ = reconstruct_windows_from_ranks_batched(
            model=model,
            rebuilt_windows=global_rebuilt,
            compressed_positions_per_window=global_pos,
            compressed_ranks_per_window=global_ranks,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        for i, (fi, wi) in enumerate(rel_map):
            per_file_full[fi][wi] = all_full_recon[i]

    # ── Step 6 & 7: per-file tail + text reconstruction ───────────────────────
    results: dict[int, str] = {}
    for ti in target_indices:
        full_recon = [per_file_full[ti][wi] for wi in sorted(per_file_full[ti])]

        rt = all_rt[ti]
        if rt is not None:
            tail_recon, _ = reconstruct_windows_from_ranks_batched(
                model=model,
                rebuilt_windows=[rt],
                compressed_positions_per_window=[all_tp[ti]],
                compressed_ranks_per_window=[all_tr[ti]],
                batch_size=1,
                show_progress=False,
            )
            all_windows = full_recon + tail_recon
        else:
            all_windows = full_recon

        if not all_windows:
            results[ti] = ""
            continue

        if hdr.uses_bos_prefix_for_full_mask:
            all_windows = remove_bos_prefix_from_reconstructed_windows(all_windows)

        token_ids = flatten_reconstructed_windows(all_windows)
        results[ti] = decode_reconstructed_token_ids(token_ids, tokenizer)

    return results


# ====================================================
# Public API
# ====================================================

def decompress_archive(args) -> tuple[bool, dict]:
    """
    Decompress a .llma rank archive.

    Parameters
    ----------
    args : argparse.Namespace
        Expects at minimum:
          args.input_file      — path to the .llma archive
          args.list_archive    — if True, print table and return
          args.extract_file    — path string or integer index of one file to extract
          args.output_dir      — directory to extract all files into
          args.output_file     — output path when extracting a single file
          args.window_start    — optional int: start window for partial decompression
          args.window_end      — optional int: end window (exclusive) for partial
          args.batch_size      — inference batch size
          args.device          — device string ('auto', 'cpu', 'cuda', 'mps')

    Returns
    -------
    tuple[bool, dict]
        (success, summary_dict)
    """
    input_path = Path(args.input_file)

    try:
        data = input_path.read_bytes()
    except OSError as exc:
        print(f"ERROR: Cannot read '{input_path}': {exc}", file=sys.stderr)
        return False, {}

    if not is_archive(data):
        return False, {"error": "Not an LLMA archive (wrong magic bytes)"}

    # ── List mode (no model load) ─────────────────────────────────────────────
    if getattr(args, "list_archive", False):
        list_archive(data, str(input_path))
        return True, {}

    # ── Parse index ───────────────────────────────────────────────────────────
    shared_header_bytes, lora_bytes, entries, _ = deserialize_archive_index(data)
    hdr, _ = deserialize_compression_header(shared_header_bytes)

    if not entries:
        logging.warning("Archive '%s' contains no files.", input_path)
        return True, {"num_files": 0}

    # ── Load model once ───────────────────────────────────────────────────────
    device = select_device(getattr(args, "device", "auto") or "auto")
    if device is None:
        print("ERROR: Requested device is not available.", file=sys.stderr)
        return False, {}

    from formats.llm_file_format import DTYPE_ID_REGISTRY, QUANTIZATION_ID_REGISTRY
    dtype_name = DTYPE_ID_REGISTRY.get(hdr.dtype_id, "float16")
    quantization = QUANTIZATION_ID_REGISTRY.get(hdr.quantization_id, "none")

    tokenizer, model = select_tokenizer_and_model(
        hdr.tokenizer_name,
        hdr.model_name,
        dtype_name,
        quantization=quantization,
        trust_remote_code=getattr(args, "trust_remote_code", False),
    )
    model = model.to(device)
    model.eval()

    if lora_bytes is not None:
        model = load_lora_adapter(model, lora_bytes)

    model = apply_model_optimizations(model, args)

    if hdr.uses_bos_prefix_for_full_mask:
        _bos_id = get_bos_token_id(tokenizer)
        logging.debug("BOS prefix mode: bos_token_id=%d", _bos_id)

    # ── Resolve extraction target(s) ─────────────────────────────────────────
    extract_file  = getattr(args, "extract_file", None)
    output_dir    = Path(getattr(args, "output_dir", None) or ".")
    output_file   = getattr(args, "output_file", None)
    window_start  = getattr(args, "window_start", None)
    window_end    = getattr(args, "window_end", None)
    _show_progress = getattr(args, "show_progress", False)

    _use_kv      = getattr(hdr, "uses_kv_cache", False)
    batch_size   = getattr(hdr, "batch_size", None) or getattr(args, "batch_size", 1) or 1
    _partial_win = window_start is not None or window_end is not None

    # ── Decide decompression strategy ─────────────────────────────────────────
    # TF rank with batch_size > 1: cross-file batching matches the compressor.
    # KV, batch_size == 1, or partial-window requests: per-file fallback.
    _use_cross_file = (not _use_kv) and (batch_size > 1) and (not _partial_win)

    def _write_file(text: str, entry) -> bool:
        if output_file:
            _p = Path(output_file)
            out_path = output_dir / _p if not _p.is_absolute() else _p
        else:
            out_path = output_dir / entry.path
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"ERROR: Cannot write '{out_path}': {exc}", file=sys.stderr)
            return False
        logging.info("Extracted %s → %s", entry.path, out_path)
        return True

    def _per_file_extract(entry) -> bool:
        text = _decompress_file_payload(
            data=data, entry=entry, hdr=hdr,
            model=model, tokenizer=tokenizer, device=device, args=args,
            window_start=window_start, window_end=window_end,
        )
        return _write_file(text, entry)

    # ── Single-file extraction ────────────────────────────────────────────────
    if extract_file is not None:
        if isinstance(extract_file, int) or (
            isinstance(extract_file, str) and extract_file.isdigit()
        ):
            idx = int(extract_file)
            if idx < 0 or idx >= len(entries):
                print(
                    f"ERROR: --extract-file index {idx} out of range "
                    f"(archive has {len(entries)} files).",
                    file=sys.stderr,
                )
                return False, {}
        else:
            matches = [i for i, e in enumerate(entries) if e.path == extract_file]
            if not matches:
                print(
                    f"ERROR: --extract-file '{extract_file}' not found in archive.",
                    file=sys.stderr,
                )
                print("Available files:", file=sys.stderr)
                for e in entries:
                    print(f"  {e.path}", file=sys.stderr)
                return False, {}
            idx = matches[0]

        if _use_cross_file:
            results = _tf_rank_decompress(
                data=data,
                all_entries=entries,
                target_indices=[idx],
                hdr=hdr,
                model=model,
                tokenizer=tokenizer,
                batch_size=batch_size,
                show_progress=_show_progress,
            )
            ok = _write_file(results[idx], entries[idx])
        else:
            ok = _per_file_extract(entries[idx])

        return ok, {}

    # ── Extract all files ─────────────────────────────────────────────────────
    if _use_cross_file:
        if _show_progress:
            args.show_progress = False
        results = _tf_rank_decompress(
            data=data,
            all_entries=entries,
            target_indices=list(range(len(entries))),
            hdr=hdr,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            show_progress=_show_progress,
        )
        if _show_progress:
            args.show_progress = True
        failed: list[str] = []
        for i, entry in enumerate(entries):
            logging.info("[%d/%d] Writing %s", i + 1, len(entries), entry.path)
            if not _write_file(results.get(i, ""), entry):
                failed.append(entry.path)
    else:
        if _show_progress:
            args.show_progress = False
        failed = []
        entries_iter = tqdm(entries, desc="Extracting", unit="file", disable=not _show_progress)
        for i, entry in enumerate(entries_iter):
            logging.info("[%d/%d] Extracting %s", i + 1, len(entries), entry.path)
            if not _per_file_extract(entry):
                failed.append(entry.path)
        if _show_progress:
            args.show_progress = True

    if failed:
        print(
            f"ERROR: {len(failed)} file(s) failed to extract: {failed}",
            file=sys.stderr,
        )
        return False, {"failed": failed}

    return True, {"num_files": len(entries)}
