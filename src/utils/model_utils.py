"""model_utils.py — Device selection, model loading, and timing utilities."""
from __future__ import annotations

import logging
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ====================================================
# Model optimisation helpers
# ====================================================

def apply_model_optimizations(model, args):
    """Apply torch.compile if --compile was requested. Returns the (possibly wrapped) model."""
    if getattr(args, "compile", False):
        model = torch.compile(model, mode="reduce-overhead")
        logging.debug("torch.compile applied (mode='reduce-overhead').")
    return model


# ====================================================
# Device selection
# ====================================================

def auto_device() -> str:
    """Return the best available device: "cuda", then "mps", then "cpu"."""
    if torch.cuda.is_available():
        return "cuda"
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


def select_device(device_arg: str | None) -> str | None:
    """
    Select the device to use for computation.

    Parameters
    ----------
    device_arg : str | None
        Device requested by the user: "auto", "cpu", "cuda", or "mps".
        None (option not given) is the same as "auto".

    Returns
    -------
    str | None
        The selected device, or None if the requested device is unavailable.
    """
    if device_arg is None or device_arg == "auto":
        device = auto_device()
        logging.debug("Auto-selected device: %s", device)
        return device

    if device_arg == "cuda":
        if not torch.cuda.is_available():
            logging.error("CUDA is not available on this system.")
            return None
        return "cuda"

    if device_arg == "mps":
        if not torch.backends.mps.is_available():
            logging.error("MPS is not available on this system.")
            return None
        return "mps"

    if device_arg == "cpu":
        return "cpu"

    logging.error("Unsupported device requested: %s", device_arg)
    return None


# ====================================================
# Model and tokenizer loading
# ====================================================

def select_tokenizer_and_model(
    tokenizer_name: str,
    model_name: str,
    dtype_name: str | None = None,
    quantization: str = "none",
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
):
    """
    Load a HuggingFace tokeniser and causal-LM.

    Parameters
    ----------
    tokenizer_name : str
        HuggingFace tokeniser ID or local path.
    model_name : str
        HuggingFace model ID or local path. For AWQ/GPTQ this must be a
        pre-quantised checkpoint.
    dtype_name : str | None
        ``"float16"``, ``"bfloat16"``, or ``"float32"``. Ignored for AWQ/GPTQ.
    quantization : str
        ``"none"`` | ``"4bit"`` | ``"8bit"`` (bitsandbytes) | ``"awq"`` | ``"gptq"``.
    trust_remote_code : bool
        Passed directly to ``from_pretrained``; required by some community models.
    attn_implementation : str | None
        Attention backend passed to ``from_pretrained``: ``"eager"``,
        ``"sdpa"``, or ``"flash_attention_2"``.  Pass ``"eager"`` for the AC
        pipeline to guarantee bit-exact logits across separate compress and
        decompress processes — Flash Attention 2 is non-deterministic between
        full-sequence and KV-cache forward passes, which breaks range decoding.
        ``None`` defers to HuggingFace defaults (may auto-select Flash Attention
        if the package is installed).

    Returns
    -------
    tuple[tokenizer, model]
    """
    logging.debug("Loading tokenizer: %s", tokenizer_name)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=trust_remote_code,
    )

    dtype_map = {
        "float16":  torch.float16,
        "bfloat16": torch.bfloat16,
        "float32":  torch.float32,
        "auto":     "auto",
    }

    if quantization == "awq":
        model = _load_awq_model(model_name, trust_remote_code=trust_remote_code)

    elif quantization == "gptq":
        model = _load_gptq_model(model_name, dtype_name, trust_remote_code=trust_remote_code)

    elif quantization in ("4bit", "8bit"):
        model = _load_bnb_model(model_name, dtype_name, quantization, trust_remote_code=trust_remote_code)

    else:
        # Standard loading
        torch_dtype = None
        if dtype_name is not None:
            if dtype_name not in dtype_map:
                raise ValueError(
                    f"Unsupported dtype_name: '{dtype_name}'. "
                    "Supported values: float16, bfloat16, float32, auto."
                )
            torch_dtype = dtype_map[dtype_name]

        model_kwargs: dict = {"trust_remote_code": trust_remote_code}
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        logging.debug(
            "Loading model: %s%s%s",
            model_name,
            f" with torch_dtype={dtype_name}" if dtype_name else "",
            f" attn={attn_implementation}" if attn_implementation else "",
        )
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    return tokenizer, model


def _load_awq_model(model_name: str, trust_remote_code: bool = False):
    """Load an AWQ-quantized model via the autoawq library."""
    try:
        from awq import AutoAWQForCausalLM
    except ImportError as exc:
        raise ImportError(
            "The 'autoawq' package is required for AWQ quantization. "
            "Install it with: pip install autoawq"
        ) from exc

    logging.debug("Loading AWQ model: %s", model_name)
    model = AutoAWQForCausalLM.from_quantized(
        model_name,
        trust_remote_code=trust_remote_code,
        fuse_layers=False,
    )
    return model


def _load_gptq_model(model_name: str, dtype_name: str | None, trust_remote_code: bool = False):
    """Load a GPTQ-quantized model via the auto-gptq library."""
    try:
        from auto_gptq import AutoGPTQForCausalLM
    except ImportError as exc:
        raise ImportError(
            "The 'auto-gptq' package is required for GPTQ quantization. "
            "Install it with: pip install auto-gptq"
        ) from exc

    logging.debug("Loading GPTQ model: %s", model_name)

    dtype_map = {
        "float16":  torch.float16,
        "bfloat16": torch.bfloat16,
        "float32":  torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name or "float16", torch.float16)

    model = AutoGPTQForCausalLM.from_quantized(
        model_name,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch_dtype,
        use_safetensors=True,
    )
    return model


def _load_bnb_model(model_name: str, dtype_name: str | None, quantization: str, trust_remote_code: bool = False):
    """Load a model with bitsandbytes 4-bit or 8-bit quantization."""
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError(
            "The 'bitsandbytes' package is required for 4-bit/8-bit quantization. "
            "Install it with: pip install bitsandbytes"
        ) from exc

    logging.debug("Loading %s BitsAndBytes model: %s", quantization, model_name)

    if quantization == "4bit":
        compute_dtype = torch.bfloat16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        trust_remote_code=trust_remote_code,
    )
    return model


def get_bos_token_id(tokenizer) -> int:
    """
    Return the BOS token ID required for full-window compression.

    Raises
    ------
    ValueError
        If the tokenizer does not define a valid BOS token ID.
    """
    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    if bos_token_id is None:
        raise ValueError(
            "The selected tokenizer does not define bos_token_id. "
            "Full compression with mask_ratio = 1 requires a BOS token."
        )
    if not isinstance(bos_token_id, int) or bos_token_id < 0:
        raise ValueError(
            f"Invalid bos_token_id: {bos_token_id}. "
            "A non-negative integer BOS token ID is required."
        )
    return bos_token_id


# ====================================================
# Time utilities
# ====================================================

_sync_enabled: bool = False


def set_sync_enabled(enabled: bool) -> None:
    """Enable or disable device synchronization for precise timing measurements."""
    global _sync_enabled
    _sync_enabled = enabled


def synchronize_device_if_needed(device) -> None:
    """
    Synchronize the active accelerator before/after timing for accuracy.

    Required because CUDA and MPS execute kernels asynchronously.
    No-op unless --precise-timing is active (set via set_sync_enabled).
    """
    if not _sync_enabled or device is None:
        return
    device_str = str(device)
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_str == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.synchronize()
            except AttributeError:
                pass


def timing_now() -> float:
    return time.perf_counter()


def measure_elapsed_seconds(
    start_time: float,
    end_time: float | None = None,
) -> float:
    if end_time is None:
        end_time = time.perf_counter()
    return end_time - start_time
