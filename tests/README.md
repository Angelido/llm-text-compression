# Tests

The test suite checks that every compression path is **lossless** and that the binary
formats, coders and CLI behave as documented. The full suite runs on CPU in about two minutes.

## Running the tests

From the repository root:

```bash
uv run --extra rans --extra lora pytest      # full suite (all optional extras)
uv run pytest tests/test_core_math.py -q     # a single file
uv run pytest -k roundtrip                   # tests whose name matches a pattern
```

To run only the lightweight tests (encoders, formats, configuration, command-line parser)
without installing PyTorch, use an isolated environment that ignores the project:

```bash
uv run --no-project --isolated \
    --with pytest --with zstandard --with tqdm --with numpy \
    pytest -rs
```

`-rs` prints why each test was skipped.

## Requirements and what happens when they are missing

`torch` and `transformers` are required dependencies, so `uv run pytest` always installs them.
The optional dependencies in `pyproject.toml` (`lora`, `rans`, ...) are *extras*, installed
only with `--extra <name>`.

| Requirement | Tests | When missing |
|---|---|---|
| `peft` (`--extra lora`) | LoRA round-trips in `test_archive_roundtrip.py` | skipped |
| `constriction` (`--extra rans`) | rANS tests (`test_rans_batch_encode.py`) | **fail** with `ImportError` |
| CUDA GPU | `test_interval_capture.py` | skipped (`CUDA not available`) |
| Download of `sshleifer/tiny-gpt2` (~7 MB, CPU) | `test_rank_roundtrip.py`, model-based tests in `test_archive_roundtrip.py` | **fail** if the model is unreachable; it is downloaded once, then cached |

Any other missing third-party package (e.g. `torch` in the isolated environment above) makes
`tests/conftest.py` report the affected tests as skipped instead of failed; a missing
module of this project (`src/`) is still an error. The rANS coder is the exception because it
raises an explicit `ImportError` that tells you to install `constriction`.

The model used by the tests can be changed with `TEST_RANK_MODEL` (`test_rank_roundtrip.py`)
and `TEST_ARCHIVE_MODEL` (`test_archive_roundtrip.py`); the default is `sshleifer/tiny-gpt2`.

## Organisation

| Area | Files |
|---|---|
| Core math (masking, rank computation) | `test_core_math.py`, `test_rebuild_scheduled_windows.py` |
| Rank encoders | `test_delta_encoder.py`, `test_dense_encoder.py`, `test_dense_generalized.py`, `test_dense_cli.py`, `test_egk_encoder.py`, `test_zeta_encoder.py` |
| Arithmetic coding (range coder, rANS, GPU intervals) | `test_rans_batch_encode.py`, `test_interval_capture.py`, `test_ac_attn_sdpa_roundtrip.py` |
| File formats and seek tables | `test_format_v8.py`, `test_seek_table_llm_format.py`, `test_seek_table_ac_format.py`, `test_archive_file_format.py` |
| Compression / decompression helpers | `test_compress_helpers.py`, `test_compress_phase6.py`, `test_compress_seek_table.py`, `test_ac_compress_seek_table.py`, `test_decompress_blob.py`, `test_decompress_seek_table.py`, `test_ac_decompress_seek_table.py` |
| Configuration and command-line options | `test_cli_parser.py`, `test_config_compressor.py`, `test_config_new_encoders.py`, `test_config_seek_table.py`, `test_compressor_optional.py` |
| End-to-end round-trips (compress → decompress → byte-exact check) | `test_rank_roundtrip.py`, `test_archive_roundtrip.py` |

`conftest.py` adds `src/` to the import path, so tests import modules directly
(e.g. `from pipeline.compress import ...`).
