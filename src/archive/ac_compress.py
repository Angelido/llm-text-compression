"""ac_archive_compress.py — Multi-file AC pipeline archive compression."""
from __future__ import annotations

import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

from pipeline.ac_compress import _ac_encode_file, _ac_encode_window_batch_tf, _save_ac_stats
from formats.ac_file_format import ACHeader, ACWindowData, _serialize_ac_window_record, serialize_ac_file
from formats.llm_file_format import encode_varint
from formats.archive_file_format import FileIndexEntry, serialize_archive
from utils.data import read_data
from coders.range_coder import DEFAULT_TOTAL
from utility import (
    apply_model_optimizations,
    get_bos_token_id,
    measure_elapsed_seconds,
    prepare_lora,
    save_archive_csvs,
    select_device,
    select_tokenizer_and_model,
    timing_now,
)


def ac_compress_archive(args) -> tuple[bool, dict]:
    """
    Compress a directory of text files into a single .llma AC-pipeline archive.

    Parameters
    ----------
    args : namespace
        CLI arguments.  Key attributes: input_file (directory), output_file,
        output_dir, model_name, tokenizer_name, dtype, batch_size, device,
        mask_ratio, context_tokens, window_size, ac_total, ac_coder,
        save_results_base_dir, encoding.

    Returns
    -------
    tuple[bool, dict]
        (success, summary_dict)
    """
    logging.info("ac_compress_archive: start (kv=%s, device=%s, ws=%s, bs=%s)",
                 getattr(args, "kv", False), getattr(args, "device", "?"),
                 getattr(args, "window_size", "?"), getattr(args, "batch_size", "?"))

    if getattr(args, "compressor", None) not in (None, "none"):
        print(
            "ERROR: --compressor is incompatible with archive mode.",
            file=sys.stderr,
        )
        return False, {}

    input_dir = Path(args.input_file)
    all_files = sorted(p for p in input_dir.rglob("*") if p.is_file())
    if not all_files:
        print(f"WARNING: No files found under {input_dir}.", file=sys.stderr)
        return True, {}

    # Determine output path
    output_file = getattr(args, "output_file", None)
    if output_file:
        output_path = Path(output_file)
    else:
        output_dir = getattr(args, "output_dir", None) or "."
        output_path = Path(output_dir) / (input_dir.name + ".llma")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_start = timing_now()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # ------------------------------------------------------------------
    # Load model once
    # ------------------------------------------------------------------
    device = select_device(args.device)  # None (no --device) means "auto"
    if device is None:
        logging.error("No suitable device found for archive compression.")
        return False, {}
    tokenizer, model = select_tokenizer_and_model(
        args.tokenizer_name,
        args.model_name,
        args.dtype,
        getattr(args, "quantization", "none"),
        getattr(args, "trust_remote_code", False),
    )
    model = model.to(device)
    model.eval()

    # Read all files
    encoding = getattr(args, "encoding", "utf-8") or "utf-8"
    all_texts = [read_data(str(f), encoding) for f in all_files]

    # Apply LoRA once on concatenated text
    all_text = "\n".join(all_texts)
    model, _lora_bytes, _lora_stats = prepare_lora(model, tokenizer, all_text, args)
    _lora_adapter_bytes = len(_lora_bytes) if _lora_bytes is not None else 0
    model = apply_model_optimizations(model, args)

    bos_token_id = get_bos_token_id(tokenizer)

    # ------------------------------------------------------------------
    # Shared header parameters
    # ------------------------------------------------------------------
    _context_tokens = getattr(args, "context_tokens", None)
    _mask_ratio = getattr(args, "mask_ratio", None) or 1.0
    batch_size = max(1, getattr(args, "batch_size", None) or 1)
    use_rans = getattr(args, "ac_coder", "rans") == "rans"
    ac_total = getattr(args, "ac_total", DEFAULT_TOTAL)

    # Compute header mask_ratio (same logic as ac_compress.py phase 6)
    if _context_tokens is not None:
        _header_mask_ratio = (
            1.0 if _context_tokens == 0
            else (args.window_size - _context_tokens) / args.window_size
        )
    else:
        _header_mask_ratio = _mask_ratio

    shared_header_dict = {
        "model_name": args.model_name,
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "batch_size": batch_size,
        "mask_ratio": _header_mask_ratio,
        "context_tokens": _context_tokens,
        "pipeline": "ac_archive",
        "format_version": 2,
        "ac_total": ac_total,
        "coder_type": "rans" if use_rans else "range",
        "uses_kv_cache": getattr(args, "kv", False),
    }
    shared_header_bytes = json.dumps(shared_header_dict).encode("utf-8")

    # ------------------------------------------------------------------
    # Per-file AC encoding and payload construction
    # ------------------------------------------------------------------
    file_payloads: list[bytes] = []
    index_entries: list[FileIndexEntry] = []

    _collect_stats = getattr(args, "stats", False)
    _agg_bits:  list[float] = []
    _agg_ranks: list[int]   = []
    _agg_pos:   list[float] = []
    _agg_tids:  list[int]   = []
    _agg_ntok:  int         = 0

    n_files = len(all_files)
    _show_progress = getattr(args, "show_progress", False)
    _use_kv = getattr(args, "kv", False)

    # ------------------------------------------------------------------
    # Teacher-forcing path: cross-file batching (pool windows across files
    # so every forward pass sees a full batch regardless of file size)
    # ------------------------------------------------------------------
    _per_file_tf: list[tuple] | None = None  # filled when not _use_kv

    _per_file_timings: list[dict] = []  # populated below (both TF and KV paths)
    _csv_pending: list[dict] = []       # deferred until total_seconds is known

    if not _use_kv:
        ws = args.window_size

        # Phase 1: tokenize + window all files (CPU, no model) — timed per file
        per_file_wins: list[tuple] = []
        per_file_tok_s: list[float] = []
        for text in all_texts:
            _t0 = timing_now()
            ids = tokenizer(
                text, return_tensors="pt", add_special_tokens=False, truncation=False,
            ).input_ids[0]
            per_file_tok_s.append(measure_elapsed_seconds(_t0))
            starts = list(range(0, ids.shape[0], ws))
            windows = [ids[s:s + ws].unsqueeze(0) for s in starts]  # [1, W] each
            if windows and windows[-1].shape[1] < ws:
                per_file_wins.append((windows[:-1], windows[-1], int(ids.shape[0])))
            else:
                per_file_wins.append((windows, None, int(ids.shape[0])))

        # Compute context/masked split for full windows (same W = ws for all)
        if _context_tokens is not None:
            _nc = 0 if _context_tokens == 0 else min(_context_tokens, ws - 1)
        elif _mask_ratio >= 1.0:
            _nc = 0
        else:
            _nc = ws - max(1, min(int(round(ws * _mask_ratio)), ws - 1))
        _nm = ws - _nc

        # Phase 2: pool all full windows globally
        global_wins: list[torch.Tensor] = []
        file_win_map: list[tuple[int, int]] = []
        for fi, (full_wins, _, _) in enumerate(per_file_wins):
            for wi, win in enumerate(full_wins):
                global_wins.append(win)
                file_win_map.append((fi, wi))

        # Phase 3: batched TF inference + entropy coding on global pool — timed
        encoded_full: dict[tuple[int, int], tuple] = {}  # (fi, wi) -> result tuple
        _t_infer = timing_now()
        with torch.inference_mode():
            for bs in tqdm(
                range(0, max(len(global_wins), 1), batch_size),
                desc="AC encode (TF, cross-file)",
                unit="batch",
                disable=not _show_progress,
            ):
                batch = global_wins[bs:bs + batch_size]
                if not batch:
                    continue
                results = _ac_encode_window_batch_tf(
                    model=model, batch=batch,
                    bos_token_id=bos_token_id,
                    num_context=_nc, num_masked=_nm,
                    batch_size=batch_size, ac_total=ac_total, use_rans=use_rans,
                    device=device, collect_stats=_collect_stats,
                )
                for k, res in enumerate(results):
                    encoded_full[file_win_map[bs + k]] = res
        _global_infer_s = measure_elapsed_seconds(_t_infer)

        # Phase 4: tail windows per-file (variable W, each processed alone).
        # batch_size must be the SAME as for full windows so the CUDA kernel
        # chooses the same matmul path → identical bfloat16 logits as the
        # decompressor (which always pads to batch_size, even for the tail).
        encoded_tail: dict[int, tuple] = {}
        _per_file_tail_s: dict[int, float] = {}
        with torch.inference_mode():
            for fi, (_, tail_win, _) in enumerate(per_file_wins):
                if tail_win is None:
                    continue
                W_t = int(tail_win.shape[1])
                if _context_tokens is not None:
                    nc_t = 0 if _context_tokens == 0 else min(_context_tokens, W_t - 1)
                elif _mask_ratio >= 1.0:
                    nc_t = 0
                else:
                    nc_t = W_t - max(1, min(int(round(W_t * _mask_ratio)), W_t - 1))
                nm_t = W_t - nc_t
                _t0 = timing_now()
                results_t = _ac_encode_window_batch_tf(
                    model=model, batch=[tail_win],
                    bos_token_id=bos_token_id,
                    num_context=nc_t, num_masked=nm_t,
                    batch_size=batch_size, ac_total=ac_total, use_rans=use_rans,
                    device=device, collect_stats=_collect_stats,
                )
                _per_file_tail_s[fi] = measure_elapsed_seconds(_t0)
                encoded_tail[fi] = (results_t[0], nm_t)

        # Phase 5: assemble per-file (window_data, stats, timings) from encoded results
        _per_file_tf = []
        _total_full_wins = max(len(global_wins), 1)
        for fi, (full_wins, tail_win, ntok_total) in enumerate(per_file_wins):
            wd: list[ACWindowData] = []
            f_bits_:  list[float] = []
            f_ranks_: list[int]   = []
            f_pos_:   list[float] = []
            f_tids_:  list[int]   = []

            for wi in range(len(full_wins)):
                ac_bytes, ctx_ids, bits, ranks, pos, tids = encoded_full[(fi, wi)]
                wd.append(ACWindowData(num_tokens=_nm, ac_bytes=ac_bytes, context_token_ids=ctx_ids))
                if _collect_stats and bits:
                    f_bits_.extend(bits);  f_ranks_.extend(ranks)
                    f_pos_.extend(pos);    f_tids_.extend(tids)

            n_masked_total = len(full_wins) * _nm
            if fi in encoded_tail:
                (ac_bytes_t, ctx_ids_t, bits_t, ranks_t, pos_t, tids_t), nm_t = encoded_tail[fi]
                wd.append(ACWindowData(num_tokens=nm_t, ac_bytes=ac_bytes_t, context_token_ids=ctx_ids_t))
                n_masked_total += nm_t
                if _collect_stats and bits_t:
                    f_bits_.extend(bits_t);  f_ranks_.extend(ranks_t)
                    f_pos_.extend(pos_t);    f_tids_.extend(tids_t)

            _per_file_tf.append((wd, f_bits_, f_ranks_, f_pos_, f_tids_, n_masked_total, ntok_total))

            # Per-file timing: proportional share of global inference + tail
            _n_full_i = len(full_wins)
            _infer_share = _global_infer_s * (_n_full_i / _total_full_wins)
            _infer_share += _per_file_tail_s.get(fi, 0.0)
            _per_file_timings.append({
                "tokenization_seconds": per_file_tok_s[fi],
                "inference_and_encoding_seconds": _infer_share,
            })

    # ------------------------------------------------------------------
    # Per-file payload construction
    # KV path: run _ac_encode_file per file (with progress bar)
    # TF path: use pre-computed _per_file_tf (fast, bar already shown above)
    # ------------------------------------------------------------------
    if _show_progress and _use_kv:
        args.show_progress = False  # suppress per-window bars; outer bar tracks files

    for i, (fpath, text) in tqdm(
        enumerate(zip(all_files, all_texts)),
        total=n_files,
        desc="Compressing",
        unit="file",
        disable=not _show_progress or not _use_kv,
    ):
        if _use_kv:
            logging.info("[%d/%d] AC encoding (KV): %s", i + 1, n_files, fpath)
            window_data, f_timings = _ac_encode_file(
                model, tokenizer, text, args, device, bos_token_id, use_kv_cache=True,
            )
            num_tokens       = f_timings.get("num_tokens", 0)
            num_tokens_total = f_timings.get("num_tokens_total", num_tokens)
            f_bits:  list[float] = []
            f_ranks: list[int]   = []
            f_pos:   list[float] = []
            f_tids:  list[int]   = []
            if _collect_stats:
                _result_ac = f_timings.get("_result_ac_bytes", [])
                f_bits  = [b   for r in _result_ac for b   in (r[3] or [])]
                f_ranks = [rk  for r in _result_ac for rk  in (r[4] or [])]
                f_pos   = [pos for r in _result_ac for pos in (r[5] or [])]
                f_tids  = [tid for r in _result_ac for tid in (r[6] or [])]
            _per_file_timings.append({
                "tokenization_seconds": f_timings.get("tokenization_seconds", 0.0),
                "inference_and_encoding_seconds": f_timings.get("encoding_seconds", 0.0),
            })
        else:
            window_data, f_bits, f_ranks, f_pos, f_tids, num_tokens, num_tokens_total = _per_file_tf[i]

        # Build file payload: serialize with seek table, strip outer header + CRC32.
        # seek_table + window_records is what the decompressor needs for random access.
        # Approach: serialize twice to locate seek_table_start precisely:
        #   blob_v3[seek_table_start:-4] = seek_table + window_records (no outer header, no CRC)
        dummy_header_with_seek = ACHeader(
            model_name=args.model_name,
            tokenizer_name=args.tokenizer_name,
            dtype=args.dtype,
            window_size=getattr(args, "window_size", 512),
            num_tokens_total=num_tokens_total,
            mask_ratio=_header_mask_ratio,
            ac_total=ac_total,
            batch_size=batch_size,
            coder_type="rans" if use_rans else "range",
            has_seek_table=True,
            lora_bytes=None,
        )

        blob_v3, header_end_v3 = serialize_ac_file(dummy_header_with_seek, window_data)
        _seek_table_size = sum(
            len(encode_varint(len(_serialize_ac_window_record(win))))
            for win in window_data
        )
        _seek_table_start = header_end_v3 - _seek_table_size
        file_payload = blob_v3[_seek_table_start:-4]
        file_payloads.append(file_payload)

        rel_path = str(fpath.relative_to(input_dir))
        text_bytes = text.encode("utf-8")
        index_entries.append(FileIndexEntry(
            path=rel_path,
            original_bytes=len(text_bytes),
            original_chars=len(text),
            num_tokens=num_tokens,
            num_windows=len(window_data),
        ))

        if getattr(args, "save_results", False):
            _ft = _per_file_timings[i]
            _csv_pending.append(dict(
                rel_path=rel_path,
                internal_timings={
                    "num_tokens": num_tokens,
                    "num_tokens_total": num_tokens_total,
                    "lora_adapter_bytes": _lora_adapter_bytes,
                    "lora_used": _lora_bytes is not None,
                    "tokenization_seconds": _ft["tokenization_seconds"],
                    "inference_and_encoding_seconds": _ft["inference_and_encoding_seconds"],
                    "num_windows": len(window_data),
                    "num_chars": len(text),
                },
                input_size_bytes=len(text_bytes),
                output_size_bytes=len(file_payload),
            ))

        if _collect_stats and f_bits:
            _f_args = copy.copy(args)
            _f_args.input_path = fpath
            _save_ac_stats(
                f_bits, f_ranks, f_pos, f_tids,
                _f_args, num_tokens_total, tokenizer, text,
                output_size_bytes=len(file_payload),
                input_text_bytes=len(text_bytes),
            )
            _agg_bits.extend(f_bits)
            _agg_ranks.extend(f_ranks)
            _agg_pos.extend(f_pos)
            _agg_tids.extend(f_tids)
            _agg_ntok += num_tokens_total

    if _show_progress and _use_kv:
        args.show_progress = True  # restore

    # ------------------------------------------------------------------
    # Serialize and write archive
    # ------------------------------------------------------------------
    archive_blob = serialize_archive(
        shared_header_bytes=shared_header_bytes,
        lora_bytes=_lora_bytes,
        entries=index_entries,
        file_payloads=file_payloads,
    )
    output_path.write_bytes(archive_blob)

    total_seconds = measure_elapsed_seconds(run_start)

    # Flush deferred CSV rows now that total_seconds and archive_blob are known
    for _row in _csv_pending:
        save_archive_csvs(
            args=args,
            run_id=run_id,
            archive_path=str(output_path),
            rel_path=_row["rel_path"],
            pipeline="ac_archive",
            internal_timings=_row["internal_timings"],
            input_size_bytes=_row["input_size_bytes"],
            output_size_bytes=_row["output_size_bytes"],
            total_external_seconds=total_seconds,
        )

    _payload_bytes = len(archive_blob) - _lora_adapter_bytes
    logging.info(
        "AC Archive written: %s (%d bytes total, %d payload, %d LoRA adapter, %d files, %.2fs)",
        output_path, len(archive_blob), _payload_bytes, _lora_adapter_bytes, len(all_files), total_seconds,
    )

    # --- Aggregate stats across all files (--stats, only when >1 file) ---
    if _collect_stats and n_files > 1 and _agg_bits:
        _agg_args = copy.copy(args)
        _agg_args.input_path = input_dir
        _save_ac_stats(
            _agg_bits, _agg_ranks, _agg_pos, _agg_tids,
            _agg_args, _agg_ntok, tokenizer, text=None,
            output_size_bytes=len(archive_blob),
            input_text_bytes=sum(len(t.encode("utf-8")) for t in all_texts),
        )

    return True, {
        "archive_path": str(output_path),
        "num_files": len(all_files),
        "archive_bytes": len(archive_blob),
        "payload_bytes": _payload_bytes,
        "lora_adapter_bytes": _lora_adapter_bytes,
        "total_seconds": total_seconds,
        "run_id": run_id,
    }
