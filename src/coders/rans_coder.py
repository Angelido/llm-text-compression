"""
rans_coder.py — rANS (range Asymmetric Numeral Systems) coder via constriction.

Drop-in companion to range_coder.py for the AC pipeline.
Library: https://github.com/bamler-lab/constriction  (pip install constriction)

Key structural difference from the range coder
-----------------------------------------------
rANS is a LIFO (stack) coder: the decoder reads symbols in the OPPOSITE order
from the encoder.  To keep the decoder forward (left-to-right, required for
autoregressive LLM decoding), the encoder must process symbols in REVERSE.

constriction's AnsCoder.encode_reverse() handles this transparently: symbols
and per-symbol probability matrices are passed in FORWARD order, and the
library reverses internally so that AnsCoder.decode() returns them in the
same forward order.

Encoding therefore proceeds in two phases:
  1. Forward (LLM-driven): accumulate (probs_np, token_id) pairs via push().
  2. Batch encode: flush() stacks all probs into [N, vocab] and calls
     encode_reverse in one shot, then returns the compressed bytes.

Decoding is autoregressive and forward:
  RansDecoder.decode(probs_np) is called one step at a time, exactly like
  RangeDecoder.decode(), and returns one token ID per call.

Interface
---------
  RansEncoder
      push(probs_np, token_id)  — accumulate one step during LLM forward pass
      flush() -> bytes          — batch encode in reverse; return compressed bytes

  RansDecoder(data)
      decode(probs_np) -> int   — decode one token (forward order)

Memory note
-----------
RansEncoder stores all (probs_np, token_id) pairs for a window before encoding.
With vocab_size=32k and window_size=512, stacking in flush() allocates at most
512 × 32k × 8 bytes ≈ 128 MB momentarily (float64). The stored float32 arrays
are cast to float64 inside flush() as required by constriction.
"""

from __future__ import annotations

import numpy as np

# Constriction uses float64 internally; no separate precision constant needed.
# The model family is always Categorical(perfect=False) for both encode and decode.


def _require_constriction():
    """Import constriction or raise a descriptive error if not installed."""
    try:
        import constriction  # noqa: PLC0415
        return constriction
    except ImportError as exc:
        raise ImportError(
            "The 'constriction' library is required for rANS coding.\n"
            "Install it with:  pip install constriction\n"
            "GitHub: https://github.com/bamler-lab/constriction"
        ) from exc


class RansEncoder:
    """
    rANS encoder.

    Accumulates (probs_np, token_id) pairs during the LLM forward pass, then
    encodes them all at once in reverse order when flush() is called.
    """

    def __init__(self) -> None:
        self._probs: list[np.ndarray] = []   # float32 probs, one per step
        self._tids:  list[int]        = []   # token IDs, one per step

    def push(self, probs_np: np.ndarray, token_id: int) -> None:
        """
        Accumulate one encoding step.

        Parameters
        ----------
        probs_np:
            1-D float array of shape [vocab_size] summing to ~1 (post-softmax).
            Stored by reference — do not modify the array after calling push().
        token_id:
            Index of the token to encode.
        """
        self._probs.append(probs_np)
        self._tids.append(token_id)

    def flush(self) -> bytes:
        """
        Batch-encode all accumulated symbols and return compressed bytes.

        Stacks all probs into a [N, vocab] float64 matrix and calls
        encode_reverse in a single constriction call.  Returns an empty
        bytes object if no symbols were accumulated.
        """
        if not self._tids:
            return b""
        constriction = _require_constriction()

        symbols      = np.array(self._tids, dtype=np.int32)
        probs_matrix = np.stack(self._probs, axis=0).astype(np.float64)

        model_family = constriction.stream.model.Categorical(perfect=False)
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(symbols, model_family, probs_matrix)

        return coder.get_compressed().astype("<u4").tobytes()

    def flush_from_batch(
        self,
        probs_matrix: np.ndarray,
        symbols: np.ndarray,
    ) -> bytes:
        """
        Encode directly from a pre-built probability matrix, bypassing push().

        Intended for the teacher-forcing batch path where all logits are
        computed in one GPU forward pass and transferred to CPU at once.
        Produces a bitstream identical to calling push() N times then flush().

        Parameters
        ----------
        probs_matrix:
            float64 array of shape [N, vocab_size] — one row per masked token,
            already softmax-normalised and cast to float64.
        symbols:
            int32 array of shape [N] — the token IDs to encode.
        """
        if len(symbols) == 0:
            return b""
        constriction = _require_constriction()
        model_family = constriction.stream.model.Categorical(perfect=False)
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(symbols, model_family, probs_matrix)
        return coder.get_compressed().astype("<u4").tobytes()


class RansDecoder:
    """
    rANS decoder.

    Decodes one token at a time in forward (left-to-right) order, matching
    the encode_reverse guarantee of constriction's AnsCoder.
    """

    def __init__(self, data: bytes | bytearray) -> None:
        constriction = _require_constriction()
        if len(data) == 0:
            self._coder = constriction.stream.stack.AnsCoder(
                np.array([], dtype="<u4")
            )
        else:
            arr = np.frombuffer(data, dtype="<u4").copy()
            self._coder = constriction.stream.stack.AnsCoder(arr)
        self._constriction = constriction

    def decode(self, probs_np: np.ndarray) -> int:
        """
        Decode one token.

        Parameters
        ----------
        probs_np:
            Must be the identical probability array that was passed to the
            corresponding RansEncoder.push() call (same LLM forward pass,
            same batch_size, same attn_implementation).

        Returns
        -------
        int
            Decoded token ID.
        """
        model = self._constriction.stream.model.Categorical(
            probs_np.astype(np.float64), perfect=False
        )
        return int(self._coder.decode(model))
