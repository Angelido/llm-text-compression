# Experiment scripts

Shell scripts to run the experiments of the paper: compression grid searches, full
compress → decompress round trips, two lossless correctness suites and a cross-GPU
portability test. They are thin wrappers around `src/main.py` and are run from the
**repository root**.

| Script | What it does | Used for |
|---|---|---|
| `experiments_env.sh` | dataset and model variables, helpers `gs`, `rt`, `bgrun` | every experiment (`source` it first) |
| `grid_search.sh` | compression only, over a grid of parameters | compression ratios and compression times |
| `roundtrip_search.sh` | compression + decompression + byte-exact check, optional partial decoding | decompression times, random access, lossless proof |
| `sanity_check.sh` | fixed suite of 51 lossless checks | run after every change to the codec |
| `sanity_check_archive.sh` | fixed suite of 14 lossless checks on `.llma` archives | run after every change to the archive code |
| `xgpu_test.sh` | compress on one GPU, decompress on others | bit-exact portability across GPUs |
| `xgpu_check.sh` | decompress given files on one GPU and compare | helper of `xgpu_test.sh`, also usable alone |

## Before you start: set your paths

> [!IMPORTANT]
> The default paths in the scripts are **examples**. Before running anything, point the
> scripts to **your** input files, output directories and result CSVs, either by editing
> the `CONFIGURE` block at the top of each script or, preferably, on the command line.

| What | Command-line option | Default (relative to the repository root) |
|---|---|---|
| Input text | `--input FILE` (`--inputs "f1 f2"` for several) | `corpus/text/enwik8_1Mb` |
| Model | `--model NAME` | `meta-llama/Llama-3.2-1B` |
| Compressed files | `--out-dir DIR` | `outputs/grid`, `outputs/roundtrip`, `outputs/sanity`, `outputs/sanity_archive` |
| Logs | `--log-dir DIR` | `results/logs/grid`, `results/logs/roundtrip`, `results/logs/sanity`, `results/logs/sanity_archive` |
| Result CSVs | `--results-dir DIR` | `results/csv/grid_search`, `results/csv/roundtrip`, `results/csv/sanity`, `results/csv/sanity_archive` |
| Statistics | `--stats-dir DIR` | `results/stats` |
| GPU | `--gpu ID` | `0` |

`experiments_env.sh` reads three more variables, which you can set before sourcing it:

- `DATA`: root of the datasets (default: `corpus/`, the layout built by
  [`corpus/README.md`](../corpus/README.md));
- `BASE`: where `gs` and `rt` write logs (default: `results/`, ignored by git);
- `OUTPUTS`: where `gs` and `rt` write compressed and decompressed files (default: `outputs/`,
  ignored by git, the same default as `src/main.py`). Compressed outputs can be large, so
  point it to a disk with free space.

Result CSVs are **appended to**, not overwritten: use a different `--results-dir` (or
`--experiment` label) to keep runs apart.

## Quick start

```bash
source scripts/experiments_env.sh          # defines $E10, $C10, $S10, $M1B, ... and gs / rt / bgrun

# compression-only grid search on the 10 MiB enwik8 file with Llama-3.2-1B
gs 0 my_grid w1024 "$E10" --model "$M1B" --pipelines "rank ac" --window-sizes 1024

# full round trip (compress, decompress, cmp) on the 1 MiB file
rt 0 my_roundtrip w512 "$E1" --model "$M1B" --pipelines ac --window-sizes 512

# the same, in the background with nohup (single quotes: variables expand in the inner shell)
GPU=0
bgrun my_roundtrip 'rt $GPU my_roundtrip w512 "$E1" --model "$M1B" --pipelines ac'
```

The models are gated on Hugging Face: accept the Llama license on the model page and
log in once with `uv run hf auth login`.

---

## `experiments_env.sh`

Load it with `source` (not `bash`) from the repository root. It defines:

| Variables | Meaning |
|---|---|
| `E1`, `E10`, `E100` | enwik8: 1 MiB, 10 MiB, full file |
| `C1`, `C10`, `C100` | source code: 1 MB, 10 MB, 100 MB |
| `S1`, `S10`, `S100` | structured data: 1 MB, 10 MB, 100 MB |
| `M1B`, `M3B`, `M8B` | `meta-llama/Llama-3.2-1B`, `Llama-3.2-3B`, `Llama-3.1-8B` |

The 100 MB code and structured files exist only if the corpus was built with `--full`.

Helpers:

- `gs <gpu> <experiment> <tag> <input> [grid_search.sh options]`
- `rt <gpu> <experiment> <tag> <input> [roundtrip_search.sh options]`
- `bgrun <log-name> '<commands>'` runs the commands under `nohup`, logging to `results/logs/<log-name>.log`.

`gs` and `rt` write each run to `$OUTPUTS/<experiment>/<tag>` and
`$BASE/logs/<experiment>/<tag>`, so several runs (one per GPU) can go in parallel without
overwriting each other. Their result CSVs go to the scripts' default `--results-dir` unless
you pass one.

## `grid_search.sh`

Compression only: sweeps every combination of the given values and writes one row per run
to `results.csv` and `timings.csv`. This is the source of the compression tables.

```bash
bash scripts/grid_search.sh --gpu 0 --input corpus/text/enwik8_10Mb \
    --model meta-llama/Llama-3.2-1B --pipelines "rank ac" \
    --window-sizes "512 1024" --batch-sizes "32 64" --rank-encodings "expgolomb zeta" \
    --compressors "none zstd" --results-dir results/csv/my_grid
```

Main options (all lists are space-separated and swept):

| Group | Options |
|---|---|
| Pipelines | `--pipelines "rank ac"` |
| Windows and batches | `--window-sizes`, `--batch-sizes` (rank), `--ac-batch-sizes` (AC) |
| Masking | `--mask-ratios`, `--context-tokens` |
| Rank encodings | `--rank-encodings`, `--rice-ks`, `--egk-ks`, `--zeta-ks`, `--dense-ks`, `--max-ranks` |
| Outer compressor | `--compressors "none zstd lzma ..."`, `--compressor-level` |
| AC coder | `--ac-coders "range rans"`, `--ac-total` |
| LoRA | `--loras "none r8"`, `--lora-epochs`, `--lora-lr`, `--lora-train-file`, ... |
| Inference | `--kv`, `--dtype`, `--quantization`, `--compile` |
| Labels | `--experiment NAME` (written to the `experiment` CSV column) |

The full list is in the header of the script. Run names follow
`rank_w{W}_b{B}_{enc}_{mask}_{maxrank}[_k{K}][_{comp}][_lora_r{N}]` and
`ac_w{W}_b{B}_{coder}_{mask}[_lora_r{N}]`.

## `roundtrip_search.sh`

Same grid and options as `grid_search.sh`, but every run is a full round trip: compress,
decompress, then `cmp` against the input. Use it for decompression times, for random
access, and to show that every configuration is lossless.

```bash
bash scripts/roundtrip_search.sh --gpu 0 --inputs "corpus/text/enwik8_1Mb" \
    --model meta-llama/Llama-3.2-1B --pipelines ac --ac-coders "range rans" \
    --modes "tf kv" --seek-table --partial-windows "0-1 1-3" \
    --results-dir results/csv/my_roundtrip
```

Extra options: `--inputs` (several files), `--modes "tf kv"` (teacher forcing and KV
cache), `--seek-table`, `--partial-windows "A-B ..."` (decode only those windows; needs
`--seek-table` and no outer compressor), `--keep-dec`, `--stop-on-fail`.

Outputs in `--results-dir`: `results.csv` and `timings.csv` (one row per compression and
decompression), `roundtrip.csv` (one row per round trip with sizes, times and the lossless
verdict; join with `results.csv` on `output_path`) and `partial.csv` (one row per partial
decode).

## `sanity_check.sh`

Lossless correctness suite with **51 checks**: 47 compress → decompress → byte-exact `diff`
runs, 3 partial (random-access) decompressions and 1 `--dry-run` check. It covers all rank
encodings, outer compressors, both mask modes, KV cache, LoRA, `--max-rank auto`, and the AC
pipeline with both the range coder and rANS. The exit code is non-zero if any check fails.

```bash
bash scripts/sanity_check.sh --gpu 0 --input corpus/text/enwik8_1Mb --model "$M1B"
bash scripts/sanity_check.sh --gpu 0 --stop-on-fail            # stop at the first failure
```

Options: `--input`, `--model`, `--dtype`, `-w/--window-size`, `-b/--batch-size`, the four
directory options, `--with-stats`, `--progress`, `--stop-on-fail`. A small input (e.g.
~100 KB) makes the suite faster.

## `sanity_check_archive.sh`

Lossless correctness suite for multi-file archives (`.llma`), with **14 checks**. It splits
the input into a 3-file and a 10-file test corpus (written under `--out-dir`) and checks,
for both rank coding and AC:

- full compress → decompress round trips, with byte-exact `diff` of every file;
- `--list` and single-file extraction with `--extract-file`, by name and by index;
- archives with `--kv` and with `--lora-train` (needs `--extra lora`);
- cross-file batching: a small batch size (`CF_BS=4` in the `CONFIGURE` block) so that each
  batch mixes windows from different files, followed by extraction of the first, a middle
  and the last file.

```bash
bash scripts/sanity_check_archive.sh --gpu 0 --input corpus/text/enwik8_1Mb --model "$M1B"
bash scripts/sanity_check_archive.sh --gpu 0 --stop-on-fail    # stop at the first failure
```

Options: `--input`, `--model`, `--tokenizer`, `--dtype`, `-w/--window-size`,
`-b/--batch-size`, `--out-dir`, `--log-dir`, `--results-dir`, `--progress`, `--stop-on-fail`.
The exit code is non-zero if any check fails.

## `xgpu_test.sh` and `xgpu_check.sh`

Arithmetic coding is lossless only if the decoder sees exactly the same probabilities as
the encoder. `xgpu_test.sh` checks that a file compressed on one GPU decompresses
bit-exactly on others:

```bash
bash scripts/xgpu_test.sh rank --compress-gpu 0 --decompress-gpus "0 1 2"
bash scripts/xgpu_test.sh ac   --compress-gpu 0 --decompress-gpus "0 1 2"
```

Without `--input` it uses the first 128 KiB of `$E10`; without `--decompress-gpus` it uses
every GPU listed by `nvidia-smi`. It prints `OK`, `MISMATCH` or `FAILED` for each
decompression GPU.

`xgpu_check.sh` is the step that decompresses and compares; it can be used on its own with
files compressed elsewhere:

```bash
bash scripts/xgpu_check.sh <gpu> <original file> <compressed file> [more compressed files ...]
```

The pipeline is inferred from the extension (`.llmac` = AC).
