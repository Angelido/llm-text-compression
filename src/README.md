# Command-line reference

All options of `src/main.py`, the entry point of the compressor. For installation, the choice
of pipeline and basic examples, see the [main README](../README.md#usage).

```bash
uv run src/main.py -C [options]   # compress
uv run src/main.py -D [options]   # decompress
uv run src/main.py -L [options]   # list the contents of an archive
uv run src/main.py --help         # this list, from the command line
```

**Contents:** [Input and output](#input-and-output) · [Logging and results](#logging-and-results) ·
[Options](#options) · [Encoding options](#encoding-options) · [More information](#more-information) ·
[Code map](#code-map)

## Input and output

| Option | Meaning | Default |
|---|---|---|
| `--base-dir DIR` | folder that contains the input | `.` |
| `--input-file NAME` | input file (or folder, for archives), **relative to `--base-dir`**; absolute paths and paths that leave `--base-dir` are rejected | required |
| `-e`, `--encoding` | character encoding of the input text | `utf-8` |
| `--output-dir DIR` | where the output is written (created if missing) | `./outputs` |
| `--output-file NAME` | output name, relative to `--output-dir`; when compressing, the extension is added automatically | input name without its extension |
| `-fo`, `--force-overwrite-output` | overwrite the output if it exists | off |
| `-r`, `--remove-input` | delete the input after a successful run | off |
| `-n`, `--dry-run` | run the whole pipeline but do not write the output | off |

## Logging and results

| Option | Meaning | Default |
|---|---|---|
| `-v`, `--verbose 0\|1\|2` | errors only, info, debug | 1 |
| `-l`, `--log-file PATH` | also write the log to this file; `-f` overwrites it, `-a` appends | console only |
| `--progress` | show progress bars | off |
| `-s`, `--save-results` | append sizes and timings to `results.csv` and `timings.csv` | off |
| `--save-results-base-dir DIR` | folder for those CSV files | `./results` |
| `--experiment LABEL` | label written in the `experiment` column of the CSV files | empty |
| `--stats` | save rank or probability statistics (compression only) | off |
| `--stats-dir DIR` | folder for the statistics | `./results/stats` |

## Options

Options marked † are used only at compression time: at decompression they are read from the
file header.

**Mode and model**

| Option | Meaning | Default |
|---|---|---|
| `-C` / `-D` / `-L`, `--list` | compress / decompress / list the contents of a `.llma` archive | required |
| `--ac` | use the arithmetic-coding pipeline (also needed with `-D`) | off |
| `--model-name` † | any Hugging Face causal LM, or a local path ([Models](../README.md#models)) | `meta-llama/Llama-3.2-1B` |
| `--tokenizer-name` † | tokenizer, only if it differs from the model | same as `--model-name` |
| `--dtype` † | `bfloat16`, `float16`, `float32` | `bfloat16` |
| `-q`, `--quantization` † | `none`, `4bit`, `8bit` (`--extra bnb`), `awq`, `gptq` | `none` |
| `-d`, `--device` † | `cuda`, `mps`, `cpu`, `auto` | automatic |
| `--trust-remote-code` | allow custom model code from the Hub | off |

**Chunks and context** ([details](#chunk-size-and-batch-size))

| Option | Meaning | Default |
|---|---|---|
| `--chunk-size`, `-w` † | tokens per chunk (`--windows-size` is an alias) | 512 |
| `-b`, `--batch-size` † | chunks processed together on the GPU | 32 |
| `-p`, `--mask-ratio R` † | fraction of each chunk that is compressed | 1.0 |
| `--context-tokens N` † | number of raw context tokens per chunk (instead of `--mask-ratio`) | not set |
| `--kv` † | KV-cache inference instead of teacher forcing: faster round trip, slower compression | off |

**Random access**

| Option | Meaning | Default |
|---|---|---|
| `-ra`, `--random-access` † | add a seek table to jump to any chunk (no outer compressor) | off |
| `--window-start A`, `--window-end B` | with `-D`, decode only chunks A to B | whole file |

**LoRA fine-tuning** ([details](#online-compression-fine-tuning-with-lora), needs `--extra lora`)

| Option | Meaning | Default |
|---|---|---|
| `--lora-train` † | train an adapter on the input before compressing | off |
| `--lora-train-file PATH` † | train on another file instead of the input | input |
| `--lora-sample N` † | train on the first N characters, or on a fraction if N ≤ 1 | whole text |
| `--lora-r`, `--lora-epochs`, `--lora-lr` † | rank, epochs and learning rate of the adapter | 4, 1, 5e-4 |
| `--lora-targets` † | modules the adapter is applied to | `q_proj,v_proj` |
| `--lora-save PATH` / `--lora-path PATH` † | save the trained adapter / reuse a saved one | not set |
| `--lora-only` | train (and save) the adapter, then exit without compressing | off |

## Encoding options

All used only at compression time.

**Rank coding**

| Option | Meaning | Default |
|---|---|---|
| `--rank-encoding` | `expgolomb`, `egk`, `rice`, `zeta`, `dense`, `varint`, `delta`, `rle`, `twostream`, `unary`, `gamma` | `expgolomb` |
| `--eg-k`, `--rice-k`, `--zeta-k` | parameter of the chosen code (`auto` picks the best) | 0, 0, 2 |
| `--sc-k`, `--sc-s`, `--sc-c` | parameters of the `dense` (s,c)-code | 8, auto, not set |
| `--max-rank K\|auto` | ranks above K become an escape symbol plus an overflow list | not set |
| `--compressor` | outer compressor: `zstd`, `lzma`, `bzip2`, `gzip`, `none` | `zstd` for `varint`/`dense`, none otherwise |
| `--level` | level of the outer compressor | compressor default |
| `--multi-compress` | write one output per built-in outer compressor, with a single inference pass | off |
| `--masked-tokens-block-size` | positions ranked at once (memory vs speed) | 512 |

**Arithmetic coding**

| Option | Meaning | Default |
|---|---|---|
| `--ac-coder` | `rans` (`--extra rans`) or `range` | `rans` |
| `--ac-total M` | total probability mass of the coder (≥ vocabulary size) | 2²³ |

## More information

### Chunk size and batch size

The text is tokenised and split into **chunks** of `--chunk-size` tokens. The model predicts
every chunk on its own, starting again from an empty context, so chunks can be processed in
parallel and decoded independently (which is also what makes random access possible). Larger
chunks give the model more context and usually a better ratio, but need more memory and time,
and must fit the model's maximum context length.

`-b` sets how many chunks go through the GPU together. It changes speed and memory, not the
meaning of the computation; it is stored in the header because the decoder must use the same
batch shape to get bit-identical probabilities. Lower `-b` if you run out of GPU memory.

### Initial context: mask ratio and context tokens

Inside a chunk, the first tokens can be kept as **raw context**: they are stored as plain token
IDs, not predicted, and give the model something to condition on for the rest of the chunk.
The other tokens are compressed.

- `-p`, `--mask-ratio R` sets the **fraction** of each chunk that is compressed. With the default
  `1.0` every token is compressed and only the BOS token acts as context; with `0.85` the first
  15% of each chunk is stored raw.
- `--context-tokens N` sets the **number** of raw context tokens instead (0 ≤ N < chunk size);
  `--context-tokens 0` is the same as `--mask-ratio 1.0`.

The two options are mutually exclusive: `--mask-ratio` scales with the chunk size, while
`--context-tokens` keeps the same context whatever the chunk size. More context improves the
predictions of the compressed tokens, but the raw tokens cost more bits.

### Online compression: fine-tuning with LoRA

With `--lora-train` a small LoRA adapter is trained on the input itself just before
compression; the base model stays frozen. **The adapter weights are stored inside the compressed
file** (zstd-compressed), so decompression needs nothing else and no flag. The adapter adds to the
file size, so it pays off on large inputs. `--lora-sample` shortens training on large files,
`--lora-train-file` adapts to a separate domain corpus, and `--lora-save` / `--lora-path` let you
train an adapter once and reuse it.

## Code map

| Folder | Contents |
|---|---|
| `main.py` | command-line entry point: parses the options and calls the right pipeline |
| `cli/` | `parser.py` (all options) and `validator.py` (checks on their combinations) |
| `pipeline/` | single-file pipelines: `compress.py` / `decompress.py` (rank coding), `ac_compress.py` / `ac_decompress.py` (arithmetic coding) |
| `archive/` | the same pipelines for folders (`.llma` archives) |
| `coders/` | `rank_coders.py` (integer codes for ranks), `range_coder.py`, `rans_coder.py` |
| `formats/` | binary file formats and headers: `.llm`, `.llmac`, `.llma`, seek tables |
| `utils/` | model loading and device selection, LoRA, statistics, CSV logging, text I/O |
| `config.py`, `utility.py` | logging setup and re-exports kept for backward-compatible imports |
