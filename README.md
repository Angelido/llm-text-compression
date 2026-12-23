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
[![DOI](https://zenodo.org/badge/github/1498435167.svg)](https://doi.org/10.5281/zenodo.25380429)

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
`uv run src/main.py --help` lists every option; [`src/README.md`](src/README.md) describes them all.

### Choosing the pipeline: rank coding or arithmetic coding

The pipeline is chosen at compression time:

- **Rank coding** (default, no flag): the model sorts the vocabulary by probability and the
  compressor stores the *rank* of each true token. Most ranks are 0 or very small, so a
  variable-length integer code stores them in few bits ([encoding options](src/README.md#encoding-options)).
  Output: `.llm` (plus the outer compressor's extension, if any, e.g. `.llm.zst`).
- **Arithmetic coding** (`--ac`), the statistical pipeline: each token is coded against the
  model's whole probability distribution, which gets closer to the model's cross-entropy and
  gives the best ratio, at a higher cost in time. Choose the coder with `--ac-coder rans`
  (default, needs `--extra rans`) or `range`. Output: `.llmac`.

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

### Essential options

| Option | Meaning | Default |
|---|---|---|
| `-C` / `-D` / `-L` | compress / decompress / list an archive | required |
| `--base-dir DIR`, `--input-file NAME` | input folder, and input file (or folder) relative to it | `.`, required |
| `--output-dir DIR`, `--output-file NAME` | where the output is written, and its name | `./outputs`, input name |
| `--ac` | arithmetic coding instead of rank coding (also needed with `-D`) | off |
| `--kv` | KV-cache inference (see [Which pipeline](#which-pipeline-should-i-use)) | off |
| `--model-name` | any Hugging Face causal LM, or a local path | `meta-llama/Llama-3.2-1B` |
| `--tokenizer-name` | the model's tokenizer, only if it differs from the model | same as `--model-name` |
| `--chunk-size`, `-w` | tokens per chunk; each chunk is predicted independently | 512 |
| `-b`, `--batch-size` | chunks processed together on the GPU | 32 |
| `-p`, `--mask-ratio` / `--context-tokens` | how much of each chunk is kept as raw context | 1.0 (none) |
| `--lora-train` | fine-tune a LoRA adapter on the input; it is stored in the file | off |
| `-l`, `--log-file PATH` | also write the log to a file | console only |
| `-s`, `--save-results` | append sizes and timings to CSV files in `./results` | off |

The **full option reference**, with every rank code and AC parameter, random access, LoRA
settings, and more details on chunks, context and LoRA, is in [`src/README.md`](src/README.md).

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
├── src/                     the compressor (option reference in src/README.md)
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
├── scripts/                 experiment scripts: grid search, round trips, sanity checks (see scripts/README.md)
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
   access, `sanity_check.sh` and `sanity_check_archive.sh` to verify that every configuration, and every
   archive operation, is lossless.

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
[`CITATION.cff`](CITATION.cff)) gives the reference in APA and BibTeX. Every release is archived on
Zenodo: [10.5281/zenodo.25380429](https://doi.org/10.5281/zenodo.25380429) always points to the
latest version, and each version has its own DOI on the Zenodo page.

```bibtex
@software{nardone_llm_text_compression,
  author  = {Nardone, Angelo},
  title   = {llm-text-compression: Lossless Text Compression with Large Language Models},
  url     = {https://github.com/Angelido/llm-text-compression},
  version = {0.1.1},
  doi     = {10.5281/zenodo.25380429},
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
