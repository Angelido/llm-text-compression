"""lora_utils.py — LoRA adapter training, serialization, and loading."""
from __future__ import annotations

import logging

import torch


def train_lora_adapter(model, tokenizer, text: str, args) -> object:
    """
    Fine-tune a LoRA adapter on *text* using next-token prediction.

    Only the adapter parameters are updated; the base model remains frozen.
    Returns the model wrapped with the trained adapter (in eval mode).

    Parameters
    ----------
    model       : PreTrainedModel already on its target device.
    tokenizer   : matching tokenizer.
    text        : raw input text (same content being compressed).
    args        : CLI namespace; reads lora_r, lora_epochs, lora_lr, lora_targets.
    """
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError(
            "The 'peft' package is required for LoRA fine-tuning. "
            "Install it with: pip install peft"
        )

    r         = getattr(args, "lora_r", 4)
    epochs    = getattr(args, "lora_epochs", 1)
    lr        = getattr(args, "lora_lr", 5e-4)
    targets   = [t.strip() for t in getattr(args, "lora_targets", "q_proj,v_proj").split(",")]

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=r * 2,
        target_modules=targets,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    input_ids = inputs["input_ids"].to(device)

    # Window the input so GPU memory stays bounded during training.
    window_size = getattr(args, "window_size", 512) or 512
    windows = [
        input_ids[:, i : i + window_size]
        for i in range(0, input_ids.shape[1], window_size)
    ]

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
    )

    total_steps = 0
    for epoch in range(epochs):
        epoch_loss = 0.0
        for chunk in windows:
            if chunk.shape[1] < 2:
                continue
            optimizer.zero_grad()
            out = model(chunk, labels=chunk)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), 1.0
            )
            optimizer.step()
            epoch_loss += out.loss.item()
            total_steps += 1
        logging.debug(
            "LoRA training epoch %d/%d — avg loss %.4f over %d windows",
            epoch + 1, epochs, epoch_loss / max(len(windows), 1), len(windows),
        )

    logging.debug("LoRA training complete: %d steps, r=%d, targets=%s", total_steps, r, targets)
    model.eval()
    return model


def serialize_lora_adapter(model) -> bytes:
    """
    Extract the LoRA adapter weights and return them as a zstd-compressed zip archive.

    Layout: zip(adapter_model.safetensors, adapter_config.json) → zstd → bytes.
    """
    import io
    import tempfile
    import zipfile
    import zstandard as zstd

    with tempfile.TemporaryDirectory() as tmpdir:
        model.save_pretrained(tmpdir)

        # Collect exactly the files peft writes (adapter weights + config).
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
            import os
            for fname in os.listdir(tmpdir):
                fpath = os.path.join(tmpdir, fname)
                if os.path.isfile(fpath):
                    zf.write(fpath, arcname=fname)
        raw_zip = zip_buf.getvalue()

    compressed = zstd.ZstdCompressor(level=22).compress(raw_zip)
    logging.debug(
        "LoRA adapter serialized: zip=%d bytes → zstd=%d bytes (%.1f%%)",
        len(raw_zip), len(compressed), 100 * len(compressed) / max(len(raw_zip), 1),
    )
    return compressed


def load_lora_adapter(model, source) -> object:
    """
    Load a LoRA adapter onto *model* from either a bytes blob or a directory path.

    Parameters
    ----------
    model  : base PreTrainedModel (already on device, in eval mode).
    source : bytes  — zstd-compressed zip produced by serialize_lora_adapter(), or
             str / Path — directory path produced by peft's save_pretrained().

    Returns the model wrapped with the loaded adapter (eval mode).
    """
    try:
        from peft import PeftModel
    except ImportError:
        raise ImportError(
            "The 'peft' package is required to load a LoRA adapter. "
            "Install it with: pip install peft"
        )

    from pathlib import Path as _Path

    if isinstance(source, (str, _Path)):
        adapter_dir = str(source)
        logging.debug("Loading LoRA adapter from path: %s", adapter_dir)
        model = PeftModel.from_pretrained(model, adapter_dir)
    else:
        import io
        import tempfile
        import zipfile
        import zstandard as zstd
        import os

        raw_zip = zstd.ZstdDecompressor().decompress(source)
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
                zf.extractall(tmpdir)
            model = PeftModel.from_pretrained(model, tmpdir)
        logging.debug(
            "LoRA adapter loaded from bytes: zstd=%d → zip=%d bytes",
            len(source), len(raw_zip),
        )

    model.eval()
    return model


def _resolve_lora_train_text(text: str, args) -> str:
    """
    Return the text to use for LoRA training, applying --lora-train-file
    and --lora-sample if present.
    """
    from pathlib import Path as _Path

    train_file = getattr(args, "lora_train_file", None)
    if train_file is not None:
        encoding = getattr(args, "encoding", "utf-8") or "utf-8"
        train_text = _Path(train_file).read_text(encoding=encoding)
        logging.debug("LoRA training text loaded from %s (%d chars)", train_file, len(train_text))
    else:
        train_text = text

    sample = getattr(args, "lora_sample", None)
    if sample is not None:
        try:
            sample_f = float(sample)
        except (TypeError, ValueError):
            raise ValueError(f"--lora-sample must be a number, got: {sample!r}")
        if 0 < sample_f <= 1.0 and "." in str(sample):
            n_chars = max(1, int(len(train_text) * sample_f))
        else:
            n_chars = max(1, int(sample_f))
        train_text = train_text[:n_chars]
        logging.debug("LoRA training text truncated to %d chars (--lora-sample %s)", n_chars, sample)

    return train_text


def _lora_mode(args) -> str | None:
    """Compute the lora_mode string from args for CSV logging."""
    if getattr(args, "lora_path", None):
        return "load_path"
    if not getattr(args, "lora_train", False):
        return None
    has_file   = bool(getattr(args, "lora_train_file", None))
    has_sample = getattr(args, "lora_sample", None) is not None
    if has_file and has_sample:
        return "train_file_sample"
    if has_file:
        return "train_file"
    if has_sample:
        return "train_sample"
    return "train_full"


def prepare_lora(model, tokenizer, text: str | None, args) -> tuple[object, bytes | None, dict]:
    """
    Unified entry point for compress.py / ac_compress.py.

    - If --lora-train: trains adapter on *text* (or --lora-train-file, --lora-sample),
      serializes to bytes.
    - If --lora-path: loads adapter from path, serializes to bytes for embedding.
    - Otherwise: returns (model, None, {}).

    Returns (model_with_adapter, adapter_bytes_or_None, lora_stats).
    lora_stats keys: lora_train_chars (int or None).
    """
    lora_train = getattr(args, "lora_train", False)
    lora_path  = getattr(args, "lora_path", None)
    lora_save  = getattr(args, "lora_save", None)
    lora_stats: dict = {}

    if not lora_train and not lora_path:
        return model, None, lora_stats

    if lora_train and lora_path:
        raise ValueError("--lora-train and --lora-path are mutually exclusive.")

    if lora_train:
        if text is None:
            raise ValueError("--lora-train requires the input text.")
        train_text = _resolve_lora_train_text(text, args)
        lora_stats["lora_train_chars"] = len(train_text)
        model = train_lora_adapter(model, tokenizer, train_text, args)
    else:
        model = load_lora_adapter(model, lora_path)

    adapter_bytes = serialize_lora_adapter(model)

    if lora_save:
        from pathlib import Path as _Path
        save_path = _Path(lora_save)
        save_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_path))
        logging.debug("LoRA adapter also saved to %s", save_path)

    if getattr(args, "lora_only", False) and not lora_save:
        import warnings
        warnings.warn(
            "--lora-only specified without --lora-save: the adapter will not be "
            "persisted anywhere. Add --lora-save PATH to save the adapter to disk.",
            UserWarning,
            stacklevel=2,
        )

    return model, adapter_bytes, lora_stats
