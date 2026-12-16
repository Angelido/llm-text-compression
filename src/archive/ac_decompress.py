"""ac_archive_decompress.py — Multi-file AC pipeline archive decompression."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import torch
from tqdm import tqdm

from formats.ac_file_format import _parse_ac_record, ACWindowData
from formats.archive_file_format import LLMA_MAGIC, deserialize_archive_index
from formats.llm_file_format import decode_varint
from coders.range_coder import DEFAULT_TOTAL, RangeDecoder, make_cumsum, quantize_probs
from coders.rans_coder import RansDecoder
from utility import (
    apply_model_optimizations,
    get_bos_token_id,
    load_lora_adapter,
    select_device,
    select_tokenizer_and_model,
)


# ====================================================
# Window-record decoding (no model inference)
# ====================================================

def _decode_ac_file_windows(payload_data: bytes, num_windows: int) -> list[ACWindowData]:
    """Parse all AC window records for one file's payload. No inference."""
    pos = 0
    # Skip seek table (num_windows varints = byte sizes of each record)
    for _ in range(num_windows):
        _, pos = decode_varint(payload_data, pos)
    # Read records sequentially
    windows: list[ACWindowData] = []
    for _ in range(num_windows):
        win, pos = _parse_ac_record(payload_data, pos)
        windows.append(win)
    return windows


# ====================================================
# Single-batch autoregressive decode (TF mode)
# ====================================================

def _decode_ac_batch_tf(
    batch_windows: list[ACWindowData],
    batch_size: int,
    model,
    bos_token_id: int,
    device: str,
    use_rans: bool,
    ac_total: int,
) -> list[list[int]]:
    """
    Autoregressive TF decode for one batch of windows (all same nc, same nm).

    Pads to *batch_size* rows when B < batch_size, exactly mirroring the
    compressor's _ac_encode_window_batch_tf padding strategy.

    Returns decoded masked token IDs per window (list of lists).
    """
    B = len(batch_windows)
    nc = len(batch_windows[0].context_token_ids)
    nm = batch_windows[0].num_tokens
    total_len = 1 + nc + nm  # BOS + context + masked positions

    context_ids_batch = [w.context_token_ids for w in batch_windows]
    decs = [
        RansDecoder(w.ac_bytes) if use_rans else RangeDecoder(w.ac_bytes)
        for w in batch_windows
    ]

    cur_seqs = torch.zeros(B, total_len, dtype=torch.long, device=device)
    cur_seqs[:, 0] = bos_token_id
    for b in range(B):
        for j, ctx_id in enumerate(context_ids_batch[b]):
            cur_seqs[b, 1 + j] = ctx_id

    if B < batch_size:
        pad = cur_seqs[:1].expand(batch_size - B, -1).clone()
        cur_seqs = torch.cat([cur_seqs, pad], dim=0)

    decoded: list[list[int]] = [[] for _ in range(B)]

    with torch.inference_mode():
        for step in range(nm):
            out = model(cur_seqs, use_cache=False)
            logits = out.logits[:B, nc + step, :]
            probs_batch = torch.softmax(logits.float(), dim=-1)
            probs_np = probs_batch.cpu().numpy()
            del out, logits
            for b in range(B):
                if use_rans:
                    tid = decs[b].decode(probs_np[b])
                else:
                    counts = quantize_probs(probs_np[b], ac_total, is_probs=True)
                    cumsum = make_cumsum(counts)
                    tid = decs[b].decode(cumsum, ac_total)
                decoded[b].append(tid)
                cur_seqs[b, 1 + nc + step] = tid

    return decoded


# ====================================================
# Cross-file TF AC reconstruction
# ====================================================

def _tf_ac_decompress(
    data: bytes,
    all_entries,
    target_indices: list[int],
    model,
    tokenizer,
    bos_token_id: int,
    device: str,
    batch_size: int,
    use_rans: bool,
    ac_total: int,
    show_progress: bool,
) -> dict[int, str]:
    """
    Decompress files at *target_indices* using the same cross-file batch
    composition as the compressor.

    The compressor pools all files' full windows globally (file-index order)
    and processes them in batches of *batch_size*. To obtain identical bfloat16
    logits on the decompressor side we reproduce those exact batch compositions.

    Algorithm
    ---------
    1. Decode all files' AC window records (no model inference).
    2. Determine nm_full (standard masked-token count for full windows).
    3. Split per-file: full windows vs. optional tail window.
    4. Compute global full-window offsets (same layout as compressor pool).
    5. Find the minimal contiguous range of global batches that cover every
       target file's full windows.
    6. Pool the relevant files' full windows (global order) and run cross-file
       autoregressive decoding — matching the compressor's batch layout.
    7. Decode each target file's tail independently (per-file, padded to
       batch_size — same as the compressor's per-file tail step).
    8. Reconstruct text for each target file and return {entry_index: text}.
    """
    n_files = len(all_entries)

    # ── Step 1: decode all window records ────────────────────────────────────
    all_wins: list[list[ACWindowData]] = []
    for entry in all_entries:
        payload_data = data[entry.payload_offset:]
        wins = _decode_ac_file_windows(payload_data, entry.num_windows)
        all_wins.append(wins)

    # ── Step 2: determine nm_full ─────────────────────────────────────────────
    nm_full = max(
        (w.num_tokens for fw in all_wins for w in fw),
        default=0,
    )
    if nm_full == 0:
        return {ti: "" for ti in target_indices}

    # ── Step 3: split per-file full / tail ───────────────────────────────────
    full_wins: list[list[ACWindowData]] = []  # full windows per file
    tail_win:  list[ACWindowData | None] = []  # tail window per file (or None)

    for fw in all_wins:
        if not fw:
            full_wins.append([])
            tail_win.append(None)
        elif fw[-1].num_tokens < nm_full:
            full_wins.append(fw[:-1])
            tail_win.append(fw[-1])
        else:
            full_wins.append(fw)
            tail_win.append(None)

    # ── Step 4: global full-window offsets ────────────────────────────────────
    num_full = [len(fw) for fw in full_wins]
    offsets = [0] * (n_files + 1)
    for i, nf in enumerate(num_full):
        offsets[i + 1] = offsets[i] + nf
    total_full = offsets[n_files]

    # ── Step 5: minimal global batch range covering all target files ──────────
    if total_full == 0:
        g_start, g_end = 0, 0
    else:
        g_start = total_full
        g_end   = 0
        for ti in target_indices:
            fi_start = offsets[ti]
            fi_end   = offsets[ti + 1]
            if fi_end <= fi_start:
                continue
            batch_lo = fi_start // batch_size
            batch_hi = (fi_end - 1) // batch_size
            g_start = min(g_start, batch_lo * batch_size)
            g_end   = max(g_end,   (batch_hi + 1) * batch_size)
        g_end = min(g_end, total_full)
        if g_start >= g_end:
            g_start = g_end = 0

    # ── Step 6: cross-file autoregressive decoding of full windows ────────────
    # Build the contiguous global-range window list and track (fi, wi) → result
    global_wins: list[ACWindowData] = []
    rel_map: list[tuple[int, int]] = []  # (file_idx, win_idx) for each global slot

    for fi in range(n_files):
        fi_start = offsets[fi]
        fi_end   = offsets[fi + 1]
        lo = max(fi_start, g_start)
        hi = min(fi_end,   g_end)
        for g in range(lo, hi):
            wi = g - fi_start
            global_wins.append(full_wins[fi][wi])
            rel_map.append((fi, wi))

    # per_file_full_decoded[fi][wi] = list of decoded masked token IDs
    per_file_full: dict[int, dict[int, list[int]]] = {fi: {} for fi in range(n_files)}

    if global_wins:
        logging.info(
            "Cross-file TF AC decompression: %d full windows (batch_size=%d)",
            len(global_wins), batch_size,
        )
        n_batches = (len(global_wins) + batch_size - 1) // batch_size
        batches_iter = tqdm(
            range(0, len(global_wins), batch_size),
            desc="AC decode (cross-file)",
            unit="batch",
            disable=not show_progress,
        )
        for bs in batches_iter:
            batch = global_wins[bs:bs + batch_size]
            decoded_batch = _decode_ac_batch_tf(
                batch_windows=batch,
                batch_size=batch_size,
                model=model,
                bos_token_id=bos_token_id,
                device=device,
                use_rans=use_rans,
                ac_total=ac_total,
            )
            for k, decoded_ids in enumerate(decoded_batch):
                fi, wi = rel_map[bs + k]
                per_file_full[fi][wi] = decoded_ids

    # ── Step 7 & 8: tail + text reconstruction per target file ───────────────
    results: dict[int, str] = {}

    for ti in target_indices:
        all_token_ids: list[int] = []

        # Full windows (in order)
        for wi in sorted(per_file_full[ti].keys()):
            win = full_wins[ti][wi]
            all_token_ids.extend(win.context_token_ids)
            all_token_ids.extend(per_file_full[ti][wi])

        # Tail window (per-file, same padding strategy as compressor)
        tw = tail_win[ti]
        if tw is not None:
            tail_decoded = _decode_ac_batch_tf(
                batch_windows=[tw],
                batch_size=batch_size,
                model=model,
                bos_token_id=bos_token_id,
                device=device,
                use_rans=use_rans,
                ac_total=ac_total,
            )
            all_token_ids.extend(tw.context_token_ids)
            all_token_ids.extend(tail_decoded[0])

        if not all_token_ids:
            results[ti] = ""
            continue

        results[ti] = tokenizer.decode(all_token_ids, skip_special_tokens=True)

    return results


# ====================================================
# Public API
# ====================================================

def ac_decompress_archive(args) -> tuple[bool, dict]:
    """
    Decompress a multi-file AC pipeline archive (.llma) back to individual files.

    Parameters
    ----------
    args : namespace
        CLI arguments.  Key attributes:
          input_file     — path to the .llma archive
          list_archive   — print listing and exit (no model load)
          extract_file   — path or integer index of a single file to extract
          output_file    — write extracted file here (single-file extraction only)
          output_dir     — root directory for extracted files
          device, quantization, trust_remote_code
          show_progress, window_start, window_end

    Returns
    -------
    tuple[bool, dict]
        (success, summary_dict)
    """
    input_path = Path(args.input_file)
    data = input_path.read_bytes()

    if data[:8] != LLMA_MAGIC:
        print(f"ERROR: '{input_path}' is not an LLMA archive.", file=sys.stderr)
        return False, {"error": "Not an LLMA archive"}

    shared_header_bytes, lora_bytes, entries, _ = deserialize_archive_index(data)
    shared_header = json.loads(shared_header_bytes.decode("utf-8"))

    # ── List-only mode: no model load ────────────────────────────────────────
    if getattr(args, "list_archive", False):
        total_orig = sum(e.original_bytes for e in entries)
        print(f"Archive:  {input_path}")
        print(
            f"Model:    {shared_header.get('model_name')}  |  "
            f"dtype: {shared_header.get('dtype')}  |  "
            f"pipeline: ac_archive"
        )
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
        return True, {}

    # ── Load model ────────────────────────────────────────────────────────────
    device = select_device(getattr(args, "device", "auto") or "auto")
    model_name     = shared_header["model_name"]
    tokenizer_name = shared_header.get("tokenizer_name", model_name)
    dtype          = shared_header.get("dtype", "bfloat16")

    tokenizer, model = select_tokenizer_and_model(
        tokenizer_name, model_name, dtype,
        quantization=getattr(args, "quantization", "none") or "none",
        trust_remote_code=getattr(args, "trust_remote_code", False),
    )
    model = model.to(device)
    model.eval()

    if lora_bytes is not None:
        model = load_lora_adapter(model, lora_bytes)

    model = apply_model_optimizations(model, args)
    bos_token_id = get_bos_token_id(tokenizer)

    # ── Parse shared header fields ────────────────────────────────────────────
    batch_size    = shared_header.get("batch_size", 1)
    ac_total_val  = shared_header.get("ac_total", DEFAULT_TOTAL)
    coder_type    = shared_header.get("coder_type", "rans")
    use_rans      = coder_type == "rans"
    use_kv        = shared_header.get("uses_kv_cache", False)

    _show_progress = getattr(args, "show_progress", False)
    _partial_win   = (
        getattr(args, "window_start", None) is not None
        or getattr(args, "window_end", None) is not None
    )

    # TF cross-file batching is safe when:
    #   - not KV mode (KV state is per-file sequential)
    #   - batch_size > 1 (batch_size=1 → composition trivially matches)
    #   - no partial-window request (seek-based extraction; per-file is simpler)
    _use_cross_file = (not use_kv) and (batch_size > 1) and (not _partial_win)

    # ── Resolve extraction target(s) ─────────────────────────────────────────
    extract_file = getattr(args, "extract_file", None)
    output_dir   = Path(getattr(args, "output_dir", None) or ".")
    output_file  = getattr(args, "output_file", None)

    def _resolve_target_indices() -> list[int] | None:
        if extract_file is None:
            return list(range(len(entries)))
        spec = extract_file
        if isinstance(spec, int) or (isinstance(spec, str) and str(spec).isdigit()):
            idx = int(spec)
            if idx < 0 or idx >= len(entries):
                print(f"ERROR: index {idx} out of range (archive has {len(entries)} files).",
                      file=sys.stderr)
                return None
            return [idx]
        matches = [i for i, e in enumerate(entries) if e.path == spec]
        if not matches:
            print(f"ERROR: '{spec}' not found in archive.", file=sys.stderr)
            return None
        return [matches[0]]

    target_indices = _resolve_target_indices()
    if target_indices is None:
        return False, {}

    def _write_file(text: str, entry, target_idx: int) -> bool:
        if output_file and extract_file is not None:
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

    # ── Cross-file TF path ────────────────────────────────────────────────────
    if _use_cross_file:
        results = _tf_ac_decompress(
            data=data,
            all_entries=entries,
            target_indices=target_indices,
            model=model,
            tokenizer=tokenizer,
            bos_token_id=bos_token_id,
            device=device,
            batch_size=batch_size,
            use_rans=use_rans,
            ac_total=ac_total_val,
            show_progress=_show_progress,
        )
        failed = []
        for ti in target_indices:
            if not _write_file(results.get(ti, ""), entries[ti], ti):
                failed.append(entries[ti].path)
        if failed:
            print(f"ERROR: {len(failed)} file(s) failed: {failed}", file=sys.stderr)
            return False, {"failed": failed}
        return True, {}

    # ── Per-file fallback (KV mode, batch_size=1, or partial-window) ──────────
    from pipeline.ac_decompress import reconstruct_ac_text

    extra_kwargs: dict = {
        "ac_total":    ac_total_val,
        "coder_type":  coder_type,
        "use_kv_cache": use_kv,
    }

    n_extract = len(target_indices)
    entries_to_extract = [entries[ti] for ti in target_indices]
    entries_iter = tqdm(
        zip(target_indices, entries_to_extract),
        total=n_extract,
        desc="Extracting",
        unit="file",
        disable=not _show_progress,
    )
    failed = []
    for ti, entry in entries_iter:
        logging.info("Decompressing %s (%d windows)…", entry.path, entry.num_windows)
        payload_data = data[entry.payload_offset:]
        text = reconstruct_ac_text(
            model=model,
            tokenizer=tokenizer,
            bos_token_id=bos_token_id,
            device=device,
            payload_data=payload_data,
            num_windows=entry.num_windows,
            batch_size=batch_size,
            show_progress=False,
            window_start=getattr(args, "window_start", None),
            window_end=getattr(args, "window_end", None),
            **extra_kwargs,
        )
        if not _write_file(text, entry, ti):
            failed.append(entry.path)

    if failed:
        print(f"ERROR: {len(failed)} file(s) failed: {failed}", file=sys.stderr)
        return False, {"failed": failed}
    return True, {}
