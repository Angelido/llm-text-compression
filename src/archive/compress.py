"""archive_compress.py — Multi-file rank pipeline archive compression."""
from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from datetime import datetime

from tqdm import tqdm

from formats.archive_file_format import FileIndexEntry, serialize_archive
import torch
from pipeline.compress import (
    _encode_payloads,
    _prepare_windows,
    _resolve_encoding_params,
    _run_rank_inference,
    compute_rank_encoded_windows_batched,
)
from utils.data import read_data
from formats.llm_file_format import (
    build_compression_header,
    encode_seek_table,
    encode_varint,
    serialize_compression_header,
)
from utility import (
    _lora_mode as _lora_mode_from_args,
    apply_model_optimizations,
    get_bos_token_id,
    measure_elapsed_seconds,
    prepare_lora,
    save_archive_csvs,
    select_device,
    select_tokenizer_and_model,
    timing_now,
)


def compress_archive(args) -> tuple[bool, dict]:
    """Compress a directory of files into a single .llma rank archive.

    Parameters
    ----------
    args : argparse.Namespace
        Validated command-line arguments.  Expects at minimum:
          args.input_file       — directory to archive
          args.model_name       — HuggingFace model ID or local path
          args.tokenizer_name   — HuggingFace tokenizer ID or local path
          args.dtype            — one of 'float16', 'bfloat16', 'float32'
          args.device           — 'auto' | 'cpu' | 'cuda' | 'mps'
          args.batch_size       — inference batch size
          args.rank_encoding    — e.g. 'expgolomb'
          args.max_rank         — int | 'auto' | None
          args.window_size      — token window size

    Returns
    -------
    tuple[bool, dict]
        (success, summary_dict)
    """
    # --compressor is incompatible with archive mode (random access requires
    # uncompressed byte offsets).
    if getattr(args, "compressor", None) not in (None, "none"):
        print(
            "ERROR: --compressor is incompatible with archive mode. "
            "Random access requires uncompressed byte offsets. "
            "Use --compressor none or omit it.",
            file=sys.stderr,
        )
        return False, {}

    input_dir = Path(args.input_file)
    all_files = sorted(p for p in input_dir.rglob("*") if p.is_file())
    if not all_files:
        print(
            f"WARNING: No files found under {input_dir}. Nothing to do.",
            file=sys.stderr,
        )
        return True, {}

    # Determine output path.
    output_path = Path(
        getattr(args, "output_file", None)
        or (Path(getattr(args, "output_dir", None) or ".") / (input_dir.name + ".llma"))
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_start = timing_now()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # --- Load model once ---
    device = select_device(args.device)  # None (no --device) means "auto"
    if device is None:
        logging.error("No suitable device found for archive compression.")
        return False, {}
    tokenizer, model = select_tokenizer_and_model(
        args.tokenizer_name,
        args.model_name,
        args.dtype,
        quantization=getattr(args, "quantization", "none") or "none",
        trust_remote_code=getattr(args, "trust_remote_code", False),
    )
    model = model.to(device)

    # --- Read all file texts ---
    all_texts: list[str] = []
    encoding = getattr(args, "encoding", "utf-8") or "utf-8"
    for fpath in all_files:
        text = read_data(str(fpath), encoding)
        all_texts.append(text)

    # --- LoRA: train on concatenation of all files (or --lora-train-file) ---
    lora_train_text = "\n".join(all_texts)
    model, _lora_bytes, _lora_stats = prepare_lora(model, tokenizer, lora_train_text, args)
    _lora_adapter_bytes = len(_lora_bytes) if _lora_bytes is not None else 0
    model = apply_model_optimizations(model, args)

    # Mirror compress.py: use BOS prefix only when the full window is masked.
    _ctx = getattr(args, "context_tokens", None)
    _mr  = getattr(args, "mask_ratio", 1.0) or 1.0
    _use_bos = (_ctx == 0) if _ctx is not None else (_mr >= 1.0)
    bos_token_id = get_bos_token_id(tokenizer) if _use_bos else None

    # --- Per-file rank inference ---
    per_file_encoded_windows: list[list[list[int]]] = []
    per_file_visible_positions: list[list[list[int]]] = []
    per_file_timings: list[dict] = []
    _collect_stats = getattr(args, "stats", False)
    # Original windows kept always for v12 overflow token_id encoding.
    per_file_orig_windows: list[list[list[int]] | None] = []

    n_files = len(all_files)
    _show_progress = getattr(args, "show_progress", False)
    _use_kv = getattr(args, "kv", False)

    if _use_kv:
        # KV-cache path: per-file sequential inference.
        # Batch composition affects KV state, so cross-file mixing is unsafe here.
        if _show_progress:
            args.show_progress = False
        files_iter = tqdm(
            zip(all_files, all_texts),
            total=n_files,
            desc="Compressing (kv)",
            unit="file",
            disable=not _show_progress,
        )
        for i, (fpath, text) in enumerate(files_iter):
            logging.info("[%d/%d] Rank inference (kv): %s", i + 1, n_files, fpath)
            enc_wins, vis_pos, scheduled_full, scheduled_tail, inf_timings = _run_rank_inference(
                model, tokenizer, text, args, device, bos_token_id, use_kv_cache=True,
            )
            per_file_encoded_windows.append(enc_wins)
            per_file_visible_positions.append(vis_pos)
            per_file_timings.append(inf_timings)
            orig_wins: list[list[int]] = []
            if scheduled_full is not None:
                orig_wins.extend(scheduled_full.cpu().tolist())
            if scheduled_tail is not None:
                orig_wins.append(scheduled_tail.squeeze(0).cpu().tolist())
            per_file_orig_windows.append(orig_wins or None)
        if _show_progress:
            args.show_progress = True

    else:
        # Teacher-forcing path: cross-file batching.
        # All full windows (same seq_len) are pooled across files into one tensor
        # and processed in a single compute_rank_encoded_windows_batched call,
        # filling every batch slot regardless of file boundaries.
        # Tail windows (variable length) are processed per-file at batch_size=1.
        #
        # The decompressor mirrors this: it reconstitutes the same cross-file batch
        # order (global window pool in file-index order) to obtain identical logits
        # and therefore identical ranks.

        # Phase 1: tokenize + window all files (CPU only, no model forward pass)
        if _show_progress:
            args.show_progress = False
        per_file_prep = []
        for i, (fpath, text) in enumerate(zip(all_files, all_texts)):
            logging.info("[%d/%d] Preparing windows: %s", i + 1, n_files, fpath)
            prep = _prepare_windows(tokenizer, text, args, device, bos_token_id)
            per_file_prep.append(prep)

        # Phase 2: pool all full windows across files into one tensor
        global_full_rows: list[torch.Tensor] = []  # each row: [seq_len]
        global_masked_full: list[list[int]] = []
        file_window_map: list[tuple[int, int]] = []  # (file_idx, win_idx_in_file)

        for file_idx, (sched_full, _st, masked_full, _tm, _vp, _pt) in enumerate(per_file_prep):
            if sched_full is not None:
                for w in range(sched_full.shape[0]):
                    global_full_rows.append(sched_full[w])
                    global_masked_full.append(masked_full[w])
                    file_window_map.append((file_idx, w))

        # Phase 3: single batched forward pass over all full windows
        encoded_full_global: dict[tuple[int, int], list[int]] = {}
        global_fwd_s = 0.0
        global_vect_s = 0.0

        if global_full_rows:
            all_full_tensor = torch.stack(global_full_rows)  # [N_total, seq_len]
            logging.info(
                "Cross-file batching: %d full windows from %d files (batch_size=%d)",
                len(global_full_rows), n_files, args.batch_size,
            )
            encoded_all, _bt = compute_rank_encoded_windows_batched(
                model=model,
                original_windows=all_full_tensor,
                masked_positions_per_window=global_masked_full,
                batch_size=args.batch_size,
                masked_tokens_block_size=args.masked_tokens_block_size,
                show_progress=_show_progress,
            )
            for i, (file_idx, win_idx) in enumerate(file_window_map):
                encoded_full_global[(file_idx, win_idx)] = encoded_all[i]
            global_fwd_s  = _bt["model_forward_seconds"]
            global_vect_s = _bt["rank_vectorized_seconds"]

        # Phase 4: tail windows — per-file, batch_size=1 (variable seq_len)
        encoded_tail_per_file: dict[int, list[int]] = {}
        tail_fwd_s = 0.0
        tail_vect_s = 0.0

        for file_idx, (_sf, sched_tail, _mf, tail_masked, _vp, _pt) in enumerate(per_file_prep):
            if sched_tail is not None:
                encoded_tail_list, _tt = compute_rank_encoded_windows_batched(
                    model=model,
                    original_windows=sched_tail,
                    masked_positions_per_window=[tail_masked],
                    batch_size=1,
                    masked_tokens_block_size=args.masked_tokens_block_size,
                    show_progress=False,
                )
                encoded_tail_per_file[file_idx] = encoded_tail_list[0]
                tail_fwd_s  += _tt["model_forward_seconds"]
                tail_vect_s += _tt["rank_vectorized_seconds"]

        if _show_progress:
            args.show_progress = True

        # Phase 5: reconstruct per-file structures
        total_wins = max(len(global_full_rows) + len(encoded_tail_per_file), 1)
        total_fwd  = global_fwd_s + tail_fwd_s
        total_vect = global_vect_s + tail_vect_s

        for file_idx, (sched_full, sched_tail, masked_full, tail_masked, vis_pos, prep_timings) in enumerate(per_file_prep):
            enc_wins: list[list[int]] = []
            n_full = sched_full.shape[0] if sched_full is not None else 0
            for w in range(n_full):
                enc_wins.append(encoded_full_global[(file_idx, w)])
            if sched_tail is not None:
                enc_wins.append(encoded_tail_per_file[file_idx])

            per_file_encoded_windows.append(enc_wins)
            per_file_visible_positions.append(vis_pos)

            # Distribute inference time proportionally by window count for CSV logging
            n_wins = len(enc_wins)
            frac = n_wins / total_wins
            per_file_timings.append({
                **prep_timings,
                "rank_inference_seconds":      round((total_fwd + total_vect) * frac, 6),
                "rank_model_forward_seconds":  round(total_fwd * frac, 6),
                "rank_vectorized_seconds":     round(total_vect * frac, 6),
                "rank_phase_overhead_seconds": 0.0,
                "num_windows":                 n_wins,
            })

            orig_wins = []
            if sched_full is not None:
                orig_wins.extend(sched_full.cpu().tolist())
            if sched_tail is not None:
                orig_wins.append(sched_tail.squeeze(0).cpu().tolist())
            per_file_orig_windows.append(orig_wins or None)

    # --- Global enc_param / max_rank resolution over all ranks from all files ---
    args_copy = copy.copy(args)
    all_encoded = [w for file_wins in per_file_encoded_windows for w in file_wins]
    all_vis = [vp for file_vis in per_file_visible_positions for vp in file_vis]
    # Flatten compressed token_ids across all files for v12 overflow cost model.
    _all_vis_sets = [set(vp) for vp in all_vis]
    _all_orig_flat = [w for orig in per_file_orig_windows if orig for w in orig]
    all_compressed_token_ids_flat: list[list[int]] | None = None
    if len(_all_orig_flat) == len(all_encoded):
        all_compressed_token_ids_flat = [
            [_all_orig_flat[w][pos] for pos in range(len(_all_orig_flat[w])) if pos not in _all_vis_sets[w]]
            for w in range(len(all_encoded))
        ]
    enc_param, enc_param2, max_rank, _enc_timings = _resolve_encoding_params(
        all_encoded, all_vis, args_copy,
        compressed_token_ids_per_window=all_compressed_token_ids_flat,
    )
    # Propagate resolved max_rank string back so callers / CSV rows see it.
    args.max_rank = args_copy.max_rank

    # --- Per-file payload encoding + seek tables ---
    file_payloads: list[bytes] = []
    index_entries: list[FileIndexEntry] = []

    for fpath, text, enc_wins, vis_pos, orig_wins in zip(
        all_files, all_texts, per_file_encoded_windows,
        per_file_visible_positions, per_file_orig_windows,
    ):
        # Compute compressed token_ids for v12+ overflow encoding.
        _vis_sets_f = [set(vp) for vp in vis_pos]
        ctids_per_window: list[list[int]] | None = None
        if orig_wins is not None and len(orig_wins) == len(enc_wins):
            ctids_per_window = [
                [orig_wins[w][pos] for pos in range(len(orig_wins[w])) if pos not in _vis_sets_f[w]]
                for w in range(len(enc_wins))
            ]
        payloads = _encode_payloads(
            enc_wins,
            vis_pos,
            enc_param=enc_param,
            enc_param2=enc_param2,
            max_rank=max_rank,
            rank_encoding=args.rank_encoding,
            compressed_token_ids_per_window=ctids_per_window,
        )

        # Each archive window record is self-describing: prefix each payload with
        # varint(window_length) + varint(num_visible) so the decompressor can
        # reconstruct visible_positions without the shared header's window list.
        records: list[bytes] = []
        for p, vis_pos_w, enc_win in zip(payloads, vis_pos, enc_wins):
            meta = encode_varint(len(enc_win)) + encode_varint(len(vis_pos_w))
            records.append(meta + p)

        # Seek table is always enabled in archive mode (random access is mandatory).
        seek_deltas = [len(encode_varint(len(r))) + len(r) for r in records]
        seek_bytes = encode_seek_table(seek_deltas)

        payload_blob = bytearray(seek_bytes)
        for r in records:
            payload_blob += encode_varint(len(r))
            payload_blob += r
        file_payloads.append(bytes(payload_blob))

        rel_path = str(fpath.relative_to(input_dir))
        original_bytes_count = len(text.encode("utf-8"))
        num_tokens = sum(len(w) for w in enc_wins)
        index_entries.append(
            FileIndexEntry(
                path=rel_path,
                original_bytes=original_bytes_count,
                original_chars=len(text),
                num_tokens=num_tokens,
                num_windows=len(enc_wins),
            )
        )

    # --- Shared header ---
    # windows=[] / visible_positions_per_window=[] is valid (len check passes).
    # The archive format stores per-file payloads; per-window data lives in the
    # file payloads themselves, not in the shared header.
    _uses_bos = bos_token_id is not None
    shared_header = build_compression_header(
        model_name=args.model_name,
        tokenizer_name=args.tokenizer_name,
        dtype_name=args.dtype,
        device=device,
        quantization=getattr(args, "quantization", "none") or "none",
        batch_size=args.batch_size,
        windows=[],
        visible_positions_per_window=[],
        uses_bos_prefix_for_full_mask=_uses_bos,
        max_rank=max_rank,
        rank_encoding=args.rank_encoding,
        enc_param=enc_param,
        enc_param2=enc_param2,
        has_seek_table=True,   # always on in archive mode
        lora_bytes=None,       # LoRA bytes stored separately in the archive format
        uses_kv_cache=getattr(args, "kv", False),
    )
    shared_header_bytes = serialize_compression_header(shared_header)

    # --- Assemble archive ---
    archive_blob = serialize_archive(
        shared_header_bytes=shared_header_bytes,
        lora_bytes=_lora_bytes,
        entries=index_entries,
        file_payloads=file_payloads,
    )
    output_path.write_bytes(archive_blob)
    _payload_bytes = len(archive_blob) - _lora_adapter_bytes
    logging.info(
        "Archive written: %s (%d bytes total, %d payload, %d LoRA adapter, %d files)",
        output_path,
        len(archive_blob),
        _payload_bytes,
        _lora_adapter_bytes,
        len(all_files),
    )

    total_seconds = measure_elapsed_seconds(run_start)
    summary = {
        "archive_path": str(output_path),
        "num_files": len(all_files),
        "archive_bytes": len(archive_blob),
        "payload_bytes": _payload_bytes,
        "lora_adapter_bytes": _lora_adapter_bytes,
        "total_seconds": total_seconds,
        "run_id": run_id,
    }

    # --- Optional CSV logging (one row per file) ---
    if getattr(args, "save_results", False):
        for entry, f_timings in zip(index_entries, per_file_timings):
            save_archive_csvs(
                args=args,
                run_id=run_id,
                archive_path=str(output_path),
                rel_path=entry.path,
                pipeline="rank_archive",
                internal_timings={
                    **f_timings,
                    "enc_param": enc_param,
                    "enc_param2": enc_param2,
                    "lora_adapter_bytes": _lora_adapter_bytes,
                    "lora_used": _lora_bytes is not None,
                },
                input_size_bytes=entry.original_bytes,
                output_size_bytes=len(archive_blob),
                total_external_seconds=total_seconds,
            )

    # --- Optional per-file + aggregate stats (--stats) ---
    if _collect_stats:
        from utils.stats import collect_rank_stats, save_stats
        _stats_args = copy.copy(args)
        _stats_args.stats_dir = args.stats_dir
        aggregate_enc: list[list[int]] = []
        aggregate_vis: list[list[int]] = []
        aggregate_orig: list[list[int]] = []
        for fpath, text, entry, enc_wins, vis_pos, orig_wins in zip(
            all_files, all_texts, index_entries, per_file_encoded_windows,
            per_file_visible_positions, per_file_orig_windows
        ):
            _stats_args.input_path = fpath
            file_stats = collect_rank_stats(
                encoded_windows=enc_wins,
                visible_positions_per_window=vis_pos,
                tokenizer=tokenizer,
                original_windows=orig_wins,
                max_rank=max_rank,
                text=text,
            )
            save_stats(
                stats=file_stats,
                stats_dir=args.stats_dir,
                prefix=fpath.stem,
                args=_stats_args,
            )
            aggregate_enc.extend(enc_wins)
            aggregate_vis.extend(vis_pos)
            if orig_wins:
                aggregate_orig.extend(orig_wins)
        if n_files > 1:
            _stats_args.input_path = input_dir
            agg_stats = collect_rank_stats(
                encoded_windows=aggregate_enc,
                visible_positions_per_window=aggregate_vis,
                tokenizer=tokenizer,
                original_windows=aggregate_orig or None,
                max_rank=max_rank,
            )
            save_stats(
                stats=agg_stats,
                stats_dir=args.stats_dir,
                prefix=input_dir.stem + "_aggregate",
                args=_stats_args,
            )

    return True, summary
