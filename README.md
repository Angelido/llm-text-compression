<div align="center">

# llm-text-compression

**Lossless text compression with large language models**

[![Tests](https://github.com/Angelido/llm-text-compression/actions/workflows/tests.yml/badge.svg)](https://github.com/Angelido/llm-text-compression/actions/workflows/tests.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![uv](https://img.shields.io/badge/env-uv-DE5FE9?logo=uv&logoColor=white)](https://github.com/astral-sh/uv)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/models?pipeline_tag=text-generation)
[![Cite](https://img.shields.io/badge/cite-CITATION.cff-blue)](CITATION.cff)

</div>

A language model trained to predict the next token is also a probability model of text, and
a good probability model is a good compressor. This repository turns any causal language
model from the Hugging Face Hub into a **lossless** text compressor, with two pipelines:

- **Rank coding**: for each token, store its *rank* in the model's sorted prediction
  (0 = the most likely token) with a variable-length integer code (Exp-Golomb, Rice, zeta,
  dense codes, ...), optionally followed by a classic compressor (zstd, lzma, ...).
- **Arithmetic coding (AC)**: code each token against the model's full probability
  distribution with a range coder or rANS, approaching the model's cross-entropy.

Both pipelines decode the original bytes exactly, store every setting in the file header, and
support batched GPU inference, a KV-cache mode, seek tables for random access, LoRA adaptation
and multi-file archives.

## Contents

[Which pipeline?](#which-pipeline-should-i-use) · [Installation](#installation) · [Usage](#usage) · [Models](#models) ·
[Repository structure](#repository-structure) · [Running experiments](#running-experiments) ·
[Tests](#tests) · [Citation](#citation) · [License and disclaimer](#license-and-disclaimer)

## Which pipeline should I use?

It depends on what matters most to you: the size of the compressed file, the time to compress,
or the time for a full round trip (compress and later decompress).

| You want | Use | Command |
|---|---|---|
| the smallest file | arithmetic coding (statistical pipeline) | `-C --ac` |
| a fast full round trip | rank coding with the KV cache | `-C --kv` |
| the fastest compression, decompression rarely needed | rank coding with teacher forcing (default) | `-C` |

**Size.** Both pipelines compress text, source code and structured data much better than
classic compressors. Arithmetic coding gives the smallest files; rank coding is a little
behind. A larger model compresses better, but is slower and needs more GPU memory.

<p align="center">
  <img src="assets/compression_ratio.png" alt="Compression ratio of classic compressors and of the LLM pipelines on text, source code and structured data" width="100%">
</p>

**Speed.** With teacher forcing (the default) the model reads a whole chunk in one pass, so
compression is very fast, but decompression rebuilds each chunk token by token and is much
slower. With the KV cache (`--kv`) both sides reuse the model's cached states, so compression
and decompression take about the same time and the round trip is the fastest. Arithmetic coding is much slower than rank coding in both modes.
Absolute times depend on the model and the GPU.

<p align="center">
  <img src="assets/pipeline_speed.png" alt="Compression and decompression time per MiB for rank, rANS and range coding, with teacher forcing and with the KV cache" width="85%">
</p>

## Installation

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Angelido/llm-text-compression.git
cd llm-text-compression
uv sync --extra rans        # the rANS coder is the default for arithmetic coding
```

`uv.lock` pins every dependency, so `uv sync` recreates the same environment used for the paper.

| Extra | Installs | Needed for |
|---|---|---|
| `rans` | `constriction` | arithmetic coding with rANS (default AC coder) |
| `lora` | `peft` | LoRA adaptation (`--lora-train`, `--lora-path`) |
| `bnb` | `bitsandbytes`, `accelerate` | 4-bit / 8-bit quantised models |
| `awq`, `gptq` | `autoawq`, `auto-gptq` | AWQ / GPTQ quantised models |
| `plot` | `matplotlib`, `pandas`, `pillow` | plotting |

**Without uv.** `requirements.txt` is exported from `uv.lock` (same pinned versions, with the
`rans` extra) and also points pip to the PyTorch CUDA 11.8 index:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install "peft>=0.14.0"      # optional extras, e.g. for LoRA
```

Then replace `uv run` with `python` in the commands below.

### Hardware

- **GPU:** an NVIDIA GPU with a driver that supports **CUDA 11.8** (the PyTorch build pinned on
  Linux). CPU and Apple `mps` also work, but are much slower.
- **GPU memory:** at least enough to hold the model weights, plus activations and KV cache.
  As a rough estimate, a model takes about 2 bytes per parameter in bfloat16 (about 16 GB for an
  8B model); smaller chunks and batches, or `--quantization`, reduce the requirement.
- **Same hardware for compression and decompression.** Arithmetic coding is lossless only if the
  decoder computes exactly the same probabilities as the encoder, so decompress with the same model,
  dtype and GPU type. [`scripts/xgpu_test.sh`](scripts/xgpu_test.sh) checks portability between GPUs.

## Usage

Everything goes through `src/main.py`, run from the repository root with `uv run`.
`uv run src/main.py --help` lists every option.

### Choosing the pipeline: rank coding or arithmetic coding

The pipeline is chosen at compression time:

- **Rank coding** (default, no flag): the model sorts the vocabulary by probability and the
  compressor stores the *rank* of each true token. Most ranks are 0 or very small, so a
  variable-length integer code stores them in few bits ([encoding options](#encoding-options)).
  Output: `.llm` (plus the outer compressor's extension, if any, e.g. `.llm.zst`).
- **Arithmetic coding** (`--ac`), the statistical pipeline: each token is coded against the
  model's whole probability distribution, which gets closer to the model's cross-entropy and
  gives the best ratio, at a higher cost in time. Choose the coder with `--ac-coder rans`
  (default, needs `--extra rans`) or `range`. Output: `.llmac`.

### Input and output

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

### Logging and results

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

### Compress

```bash
# rank coding
uv run src/main.py -C --base-dir data --input-file text.txt --model-name meta-llama/Llama-3.2-1B
# arithmetic coding
uv run src/main.py -C --ac --base-dir data --input-file text.txt --model-name meta-llama/Llama-3.2-1B
```

These write `outputs/text.llm` and `outputs/text.llmac`.

### Decompress

```bash
uv run src/main.py -D --base-dir outputs --input-file text.llm
uv run src/main.py -D --ac --base-dir outputs --input-file text.llmac
```

These write `outputs/text`. **No compression settings are needed**: the file header stores
the model and tokenizer names, dtype, quantisation, chunk and batch size, context, rank encoding
or AC coder, the LoRA adapter, and everything else needed to decode. Only `--ac` must be
repeated, to select the AC decoder for `.llmac` files. The decoder downloads (or loads from
cache) the same model.

### Archives: compress a folder

If `--input-file` is a folder, all its files are compressed into one `.llma` archive (rank
coding, or AC with `--ac`). An archive can be listed, decompressed, or used to extract one file:

```bash
uv run src/main.py -C --base-dir data --input-file my_folder
uv run src/main.py -L --base-dir outputs --input-file my_folder.llma
uv run src/main.py -D --base-dir outputs --input-file my_folder.llma --extract-file notes.txt
```

### Options

Options marked † are used only at compression time: at decompression they are read from the
file header.

**Mode and model**

| Option | Meaning | Default |
|---|---|---|
| `-C` / `-D` / `-L`, `--list` | compress / decompress / list the contents of a `.llma` archive | required |
| `--ac` | use the arithmetic-coding pipeline (also needed with `-D`) | off |
| `--model-name`, `--tokenizer-name` † | any Hugging Face causal LM, or a local path ([Models](#models)) | `meta-llama/Llama-3.2-1B` |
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

### Encoding options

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

### More information

#### Chunk size and batch size

The text is tokenised and split into **chunks** of `--chunk-size` tokens. The model predicts
every chunk on its own, starting again from an empty context, so chunks can be processed in
parallel and decoded independently (which is also what makes random access possible). Larger
chunks give the model more context and usually a better ratio, but need more memory and time,
and must fit the model's maximum context length.

`-b` sets how many chunks go through the GPU together. It changes speed and memory, not the
meaning of the computation; it is stored in the header because the decoder must use the same
batch shape to get bit-identical probabilities. Lower `-b` if you run out of GPU memory.

#### Initial context: mask ratio and context tokens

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

#### Online compression: fine-tuning with LoRA

With `--lora-train` a small LoRA adapter is trained on the input itself just before
compression; the base model stays frozen. **The adapter weights are stored inside the compressed
file** (zstd-compressed), so decompression needs nothing else and no flag. The adapter adds to the
file size, so it pays off on large inputs. `--lora-sample` shortens training on large files,
`--lora-train-file` adapts to a separate domain corpus, and `--lora-save` / `--lora-path` let you
train an adapter once and reuse it.

## Models

The pipelines load models with `AutoModelForCausalLM` and `AutoTokenizer`, so **any causal
(decoder-only) language model downloadable from the
[Hugging Face Hub](https://huggingface.co/models?pipeline_tag=text-generation) should work**, as
well as a local checkpoint. The only requirement is a tokenizer that defines a BOS token, which is used as
the first context token of every chunk. The experiments use
[Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B),
[Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) and
[Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B).

Some models, including Llama, are *gated*: accept the license on the model page, then log in once:

```bash
uv run hf auth login
```

## Repository structure

```
llm-text-compression/
├── src/                     the compressor
│   ├── main.py              command-line entry point (-C compress, -D decompress, -L list)
│   ├── config.py            logging setup and re-exports of the CLI helpers
│   ├── utility.py           re-exports of shared helpers, for backward-compatible imports
│   ├── pipeline/            single-file pipelines: rank and arithmetic coding, compress and decompress
│   ├── coders/              rank codes, range coder, rANS
│   ├── formats/             binary file formats (.llm, .llmac, .llma) and seek tables
│   ├── archive/             multi-file archives (.llma)
│   ├── cli/                 argument parser and validation
│   └── utils/               model loading, LoRA, statistics, CSV logging
├── tests/                   unit and round-trip tests (see tests/README.md)
├── corpus/                  scripts to rebuild the datasets (see corpus/README.md)
├── scripts/                 experiment scripts: grid search, round trips, sanity check (see scripts/README.md)
├── assets/                  figures used in this README
├── .github/workflows/       continuous integration
├── pyproject.toml, uv.lock  dependencies (requirements.txt for pip)
└── CITATION.cff             citation metadata
```

Generated files are not tracked by git: compressed files go to `outputs/`; logs, CSVs and
statistics go to `results/`.

## Running experiments

1. **Build the datasets** (enwik8, source code and structured data from The Stack):
   see [`corpus/README.md`](corpus/README.md).
2. **Run the experiments** with the scripts in [`scripts/`](scripts/README.md): `grid_search.sh`
   for compression ratios and times, `roundtrip_search.sh` for decompression times and random
   access, `sanity_check.sh` to verify that every configuration is lossless.

```bash
source scripts/experiments_env.sh
gs 0 my_grid w512 "$E10" --model "$M1B" --pipelines "rank ac" --window-sizes 512
```

Set your own input, output and result paths before running (see [`scripts/README.md`](scripts/README.md)).

## Tests

```bash
uv run --extra rans --extra lora pytest      # full suite
```

Tests that need a GPU, a model download or an optional package are skipped when these are not
available. The CI runs the CPU-only subset on every push; see [`tests/README.md`](tests/README.md).

## Citation

If you use this software, please cite it. GitHub's **"Cite this repository"** button (from
[`CITATION.cff`](CITATION.cff)) gives the reference in APA and BibTeX:

```bibtex
@software{nardone_llm_text_compression,
  author  = {Nardone, Angelo},
  title   = {llm-text-compression: Lossless Text Compression with Large Language Models},
  url     = {https://github.com/Angelido/llm-text-compression},
  version = {0.1.0},
  license = {MIT}
}
```

The reference of the accompanying paper will be added here once it is published.

## License and disclaimer

The code is released under the [MIT License](LICENSE).

The software is provided **"as is", without warranty of any kind**. The author accepts **no
responsibility or liability** for any loss of data, damage or other consequence arising from its
use. Models and datasets are not part of this repository and remain subject to their own
licenses and terms of use, in particular the Llama model licenses and the terms of The Stack
(see [`corpus/README.md`](corpus/README.md)).
