"""
test_interval_capture.py — Unit tests for GPU interval capture in ac_compress.

Verifies that _quantize_intervals_gpu produces bit-exact (low, high) intervals
matching the CPU quantize_probs + make_cumsum + gather computation for the same
float32 input probabilities.

Correctness is critical: any mismatch causes silent corruption during decompression
(the decompressor uses CPU quantize_probs and must agree with the compressor).
"""
from __future__ import annotations

import math
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from coders.range_coder import DEFAULT_TOTAL, make_cumsum, quantize_probs
from pipeline.ac_compress import _quantize_intervals_gpu


def _cpu_intervals(probs_f32: np.ndarray, tid: int, total: int) -> tuple[int, int]:
    """Reference CPU computation."""
    counts = quantize_probs(probs_f32, total, is_probs=True)
    cs     = make_cumsum(counts)
    return int(cs[tid]), int(cs[tid + 1])


def _gpu_intervals(probs_f32: np.ndarray, tid: int, total: int, device) -> tuple[int, int]:
    """GPU computation via _quantize_intervals_gpu, batch=1, nm=1."""
    t = torch.tensor(probs_f32, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
    t_id = torch.tensor([[tid]], dtype=torch.long, device=device)
    lows, highs = _quantize_intervals_gpu(t, t_id, total)
    return int(lows[0, 0].item()), int(highs[0, 0].item())


@pytest.fixture(scope="module")
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return "cuda"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def random_probs(vocab: int, rng: np.random.Generator) -> np.ndarray:
    raw = rng.random(vocab).astype(np.float32)
    return (raw / raw.sum()).astype(np.float32)


def peaked_probs(vocab: int, peak_prob: float, rng: np.random.Generator) -> np.ndarray:
    probs = np.full(vocab, (1.0 - peak_prob) / (vocab - 1), dtype=np.float64)
    peak_idx = rng.integers(vocab)
    probs[peak_idx] = peak_prob
    probs = (probs / probs.sum()).astype(np.float32)
    return probs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestQuantizeIntervalsGPU:

    def test_random_small_vocab(self, cuda_device):
        rng   = np.random.default_rng(0)
        vocab = 1000
        total = DEFAULT_TOTAL
        for _ in range(200):
            probs = random_probs(vocab, rng)
            tid   = int(rng.integers(vocab))
            cpu   = _cpu_intervals(probs, tid, total)
            gpu   = _gpu_intervals(probs, tid, total, cuda_device)
            assert cpu == gpu, f"Mismatch: cpu={cpu}, gpu={gpu}, tid={tid}"

    def test_random_llama_vocab(self, cuda_device):
        rng   = np.random.default_rng(1)
        vocab = 32000
        total = DEFAULT_TOTAL
        for _ in range(100):
            probs = random_probs(vocab, rng)
            tid   = int(rng.integers(vocab))
            cpu   = _cpu_intervals(probs, tid, total)
            gpu   = _gpu_intervals(probs, tid, total, cuda_device)
            assert cpu == gpu, f"Mismatch: cpu={cpu}, gpu={gpu}, tid={tid}"

    @pytest.mark.parametrize("vocab", [32000, 128256])
    @pytest.mark.parametrize("peak_prob", [0.90, 0.95, 0.98, 0.99, 0.999])
    def test_peaked_deficit_negative(self, cuda_device, vocab, peak_prob):
        """Peaked distributions trigger deficit < 0 (many tokens clamped to count=1)."""
        rng   = np.random.default_rng(42)
        total = DEFAULT_TOTAL
        for _ in range(20):
            probs = peaked_probs(vocab, peak_prob, rng)
            # Test the peak token (highest prob → lowest interval → most numerically sensitive)
            peak_idx = int(np.argmax(probs))
            cpu = _cpu_intervals(probs, peak_idx, total)
            gpu = _gpu_intervals(probs, peak_idx, total, cuda_device)
            assert cpu == gpu, (
                f"Peaked mismatch: vocab={vocab}, peak_prob={peak_prob}, "
                f"cpu={cpu}, gpu={gpu}"
            )
            # Also test a non-peak token
            other_idx = int((peak_idx + 1) % vocab)
            cpu2 = _cpu_intervals(probs, other_idx, total)
            gpu2 = _gpu_intervals(probs, other_idx, total, cuda_device)
            assert cpu2 == gpu2, (
                f"Peaked non-peak mismatch: vocab={vocab}, peak_prob={peak_prob}, "
                f"cpu={cpu2}, gpu={gpu2}"
            )

    def test_uniform_distribution(self, cuda_device):
        """Uniform distributions maximise deficit > 0."""
        for vocab in [1000, 32000]:
            total = DEFAULT_TOTAL
            probs = np.ones(vocab, dtype=np.float32) / vocab
            for tid in [0, vocab // 2, vocab - 1]:
                cpu = _cpu_intervals(probs, tid, total)
                gpu = _gpu_intervals(probs, tid, total, cuda_device)
                assert cpu == gpu, f"Uniform mismatch: vocab={vocab}, tid={tid}, cpu={cpu}, gpu={gpu}"

    def test_batch_mode(self, cuda_device):
        """Test with B>1, nm>1 to verify batched computation."""
        rng   = np.random.default_rng(7)
        B, nm, vocab = 4, 16, 32000
        total = DEFAULT_TOTAL

        probs_batch = np.stack([
            np.stack([random_probs(vocab, rng) for _ in range(nm)])
            for _ in range(B)
        ])  # [B, nm, vocab]

        tids = rng.integers(0, vocab, size=(B, nm))

        t_probs = torch.tensor(probs_batch, dtype=torch.float32, device=cuda_device)
        t_tids  = torch.tensor(tids, dtype=torch.long, device=cuda_device)
        lows_gpu, highs_gpu = _quantize_intervals_gpu(t_probs, t_tids, total)

        for b in range(B):
            for s in range(nm):
                cpu_lo, cpu_hi = _cpu_intervals(probs_batch[b, s], int(tids[b, s]), total)
                assert int(lows_gpu[b, s].item())  == cpu_lo, \
                    f"Batch low mismatch at b={b}, s={s}"
                assert int(highs_gpu[b, s].item()) == cpu_hi, \
                    f"Batch high mismatch at b={b}, s={s}"

    def test_interval_ordering(self, cuda_device):
        """low < high must always hold."""
        rng   = np.random.default_rng(99)
        vocab = 32000
        total = DEFAULT_TOTAL
        for _ in range(50):
            probs = random_probs(vocab, rng)
            tid   = int(rng.integers(vocab))
            lo, hi = _gpu_intervals(probs, tid, total, cuda_device)
            assert lo < hi, f"low >= high: lo={lo}, hi={hi}"

    def test_interval_within_total(self, cuda_device):
        """0 <= low < high <= total must hold."""
        rng   = np.random.default_rng(13)
        vocab = 32000
        total = DEFAULT_TOTAL
        for _ in range(50):
            probs = random_probs(vocab, rng)
            tid   = int(rng.integers(vocab))
            lo, hi = _gpu_intervals(probs, tid, total, cuda_device)
            assert 0 <= lo < hi <= total, f"Out of range: lo={lo}, hi={hi}, total={total}"

    def test_sum_invariant(self, cuda_device):
        """Verify counts sum to total for all positions (via CDF endpoint == total)."""
        rng   = np.random.default_rng(55)
        B, nm, vocab = 2, 8, 32000
        total = DEFAULT_TOTAL
        probs = np.stack([
            np.stack([random_probs(vocab, rng) for _ in range(nm)])
            for _ in range(B)
        ])
        # tid = vocab-1 to check the CDF endpoint = total
        tids = np.full((B, nm), vocab - 1)
        t_probs = torch.tensor(probs, dtype=torch.float32, device=cuda_device)
        t_tids  = torch.tensor(tids, dtype=torch.long, device=cuda_device)
        _, highs = _quantize_intervals_gpu(t_probs, t_tids, total)
        # highs[b,s] = CDF[vocab] = total for all (b,s)
        assert highs.max().item() == total and highs.min().item() == total, \
            "CDF endpoint != total"

    def test_bfloat16_style_large_vocab(self, cuda_device):
        """
        Reproduce the real Llama bfloat16→float32 scenario:
        vocab=128256, most probs are tiny (many identical near-zero values),
        one or two tokens have most of the probability mass.
        This causes a large deficit < 0 (many tokens clamped to count=1),
        which previously exposed a sort tie-breaking divergence between
        GPU (unstable sort) and CPU (unstable argpartition).
        """
        rng   = np.random.default_rng(2024)
        vocab = 128256
        total = DEFAULT_TOTAL

        for trial in range(5):
            # Simulate bfloat16→float32: a few dominant tokens, rest near-zero
            probs = np.full(vocab, 1e-7, dtype=np.float32)
            # Give a few tokens large probability
            n_hot = rng.integers(1, 10)
            hot_idx = rng.choice(vocab, size=n_hot, replace=False)
            hot_vals = rng.exponential(1.0, size=n_hot).astype(np.float32)
            probs[hot_idx] = hot_vals
            probs = (probs / probs.sum()).astype(np.float32)

            tid = int(hot_idx[0])  # test a high-prob token (CDF most affected)
            cpu = _cpu_intervals(probs, tid, total)
            gpu = _gpu_intervals(probs, tid, total, cuda_device)
            assert cpu == gpu, (
                f"bfloat16-style mismatch trial={trial}: tid={tid}, cpu={cpu}, gpu={gpu}"
            )

            # Also test a low-prob (near-zero) token
            low_tid = int(rng.choice([i for i in range(vocab) if i not in hot_idx]))
            cpu2 = _cpu_intervals(probs, low_tid, total)
            gpu2 = _gpu_intervals(probs, low_tid, total, cuda_device)
            assert cpu2 == gpu2, (
                f"bfloat16-style low-prob mismatch trial={trial}: tid={low_tid}, "
                f"cpu={cpu2}, gpu={gpu2}"
            )

    def test_identical_counts_tie_breaking(self, cuda_device):
        """
        When many tokens have count=1 after clamping, the deficit<0 path
        must remove from tokens in a consistent order (stable descending sort).
        Verify that GPU and CPU agree on which exact tokens get reduced.
        """
        vocab = 32000
        total = DEFAULT_TOTAL

        # Construct probs where ~30000 tokens have the same tiny prob
        # (all map to count=1 after clamp), forcing a large negative deficit.
        probs = np.full(vocab, 5e-7, dtype=np.float32)
        probs[0] = 0.9  # one dominant token
        probs = (probs / probs.sum()).astype(np.float32)

        for tid in [0, 1, 500, vocab - 1]:
            cpu = _cpu_intervals(probs, tid, total)
            gpu = _gpu_intervals(probs, tid, total, cuda_device)
            assert cpu == gpu, (
                f"Tie-breaking mismatch: tid={tid}, cpu={cpu}, gpu={gpu}"
            )
