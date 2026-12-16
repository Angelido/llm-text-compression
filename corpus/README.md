# Corpora

Everything you need to **rebuild, byte for byte, the input files used in the paper**:
English text (enwik8), source code and structured data (both from The Stack).

The data itself is **not tracked by git**. In `corpus/` the repository contains only
this README and four Python scripts; everything else under `corpus/` is ignored by
`.gitignore` and is regenerated locally:

| Script | What it does |
|---|---|
| `build_code_corpus.py` | builds the source-code corpus from The Stack (smol) |
| `build_structured_corpus.py` | builds the structured-data corpus from The Stack |
| `make_subset.py` | extracts the ~1 MB test subsets used in the round-trip experiments |
| `make_disjoint_train.py` | writes LoRA training text that does not overlap the test subsets |

The SHA-256 values at the end tell you whether your rebuild is identical to ours.
All commands are run from the **repository root**.

## At a glance

| Corpus | File | Size | Source |
|---|---|---|---|
| Natural language | `corpus/text/enwik8` | 100,000,000 bytes | enwik8 (English Wikipedia) |
| Source code | `corpus/code/concat/source_code_mixed_100Mb.txt` | 104,580,299 bytes | The Stack (smol), 10 languages |
| Structured data | `corpus/structured/concat/structured_data_mixed_100Mb.txt` | 104,593,513 bytes | The Stack, 10 formats |

Smaller versions of each corpus are also used:

- **10 MiB versions** (`enwik8_10Mb`, `source_code_mixed.txt`, `structured_data_mixed.txt`)
  to speed up the experiments that sweep many configurations, such as the grid search;
- **~1 MiB versions** (`*_1Mb`) to check full compress → decompress round trips, which are much
  slower than compression alone.

Sections 1 to 3 explain how to build each of them. The file names match the `input_file`
column of the result CSVs.

### Composition of the code and structured-data corpora

Each corpus has ten languages or formats of about the same size.

**100 MiB versions**

| Language | Files | Size (MiB) | Avg. (KiB) | | Format | Files | Size (MiB) | Avg. (KiB) |
|---|--:|--:|--:|---|---|--:|--:|--:|
| Python | 1692 | 9.99 | 6.05 | | JSON | 3423 | 10.00 | 2.99 |
| C | 1291 | 10.00 | 7.93 | | YAML | 4194 | 9.99 | 2.44 |
| C++ | 1140 | 10.00 | 8.98 | | XML | 2617 | 9.98 | 3.90 |
| C# | 2149 | 10.00 | 4.76 | | CSV | 1238 | 9.97 | 8.25 |
| Java | 1928 | 9.99 | 5.31 | | TOML | 7299 | 10.00 | 1.40 |
| JavaScript | 2340 | 10.00 | 4.37 | | INI | 3424 | 9.99 | 2.99 |
| TypeScript | 2648 | 9.99 | 3.86 | | SQL | 2518 | 9.98 | 4.06 |
| Rust | 1315 | 9.95 | 7.75 | | Protocol Buffers | 2349 | 9.99 | 4.36 |
| Shell | 4276 | 9.97 | 2.39 | | HCL | 4629 | 10.00 | 2.21 |
| Go | 1690 | 9.98 | 6.05 | | GraphQL | 4525 | 10.00 | 2.26 |
| **Total** | **20469** | **99.87** | **5.00** | | **Total** | **36216** | **99.90** | **2.82** |

<details>
<summary><b>10 MiB versions</b></summary>

| Language | Files | Size (MiB) | Avg. (KiB) | | Format | Files | Size (MiB) | Avg. (KiB) |
|---|--:|--:|--:|---|---|--:|--:|--:|
| Python | 163 | 1.00 | 6.26 | | JSON | 317 | 0.97 | 3.12 |
| C | 151 | 0.98 | 6.65 | | YAML | 341 | 0.99 | 2.99 |
| C++ | 122 | 0.93 | 7.76 | | XML | 243 | 1.00 | 4.20 |
| C# | 218 | 0.98 | 4.60 | | CSV | 127 | 0.98 | 7.92 |
| Java | 209 | 1.00 | 4.87 | | TOML | 692 | 1.00 | 1.48 |
| JavaScript | 267 | 0.97 | 3.73 | | INI | 310 | 1.00 | 3.30 |
| TypeScript | 221 | 0.94 | 4.35 | | SQL | 277 | 0.99 | 3.66 |
| Rust | 148 | 1.00 | 6.90 | | Protocol Buffers | 228 | 0.99 | 4.46 |
| Shell | 418 | 1.00 | 2.44 | | HCL | 513 | 1.00 | 1.99 |
| Go | 165 | 1.00 | 6.18 | | GraphQL | 436 | 1.00 | 2.35 |
| **Total** | **2082** | **9.80** | **4.81** | | **Total** | **3484** | **9.92** | **2.92** |

</details>

## Quick start

```bash
# 1. English text: enwik8 (no account needed)
mkdir -p corpus/text
curl -L -o corpus/text/enwik8.zip http://mattmahoney.net/dc/enwik8.zip
unzip -o corpus/text/enwik8.zip -d corpus/text
head -c 10485760 corpus/text/enwik8 > corpus/text/enwik8_10Mb

# 2. Code and structured data: The Stack (Hugging Face account + accepted terms, see section 2)
#    --full writes the 100 MiB corpora as well as the 10 MiB ones
uv run hf auth login
uv run corpus/build_code_corpus.py       --revision 4a6938ce94446f324c6629e7de00ac591710044b --full
uv run corpus/build_structured_corpus.py --revision 153f6301d232928d7f90d09b37fceb4fadc2c950 --full

# 3. ~1 MB test subsets for the round-trip experiments (LoRA training text: see section 3)
head -c 1048576 corpus/text/enwik8 > corpus/text/enwik8_1Mb
python3 corpus/make_subset.py corpus/code/concat/source_code_mixed.txt \
    corpus/code/concat/source_code_mixed_1Mb.txt
python3 corpus/make_subset.py corpus/structured/concat/structured_data_mixed.txt \
    corpus/structured/concat/structured_data_mixed_1Mb.txt
```

The sections below explain each step and how to check the result.

---

## 1. Natural language: enwik8

[enwik8](http://mattmahoney.net/dc/text.html) is the first 10^8 bytes of an English
Wikipedia XML dump (March 2006). It is the standard input of the
[Large Text Compression Benchmark](http://mattmahoney.net/dc/text.html) and of the
Hutter Prize, so results on it are directly comparable with classic compressors.
It is freely downloadable, with no account or token.

### Download and take the first 10 MiB

The 10 MiB version is the **first 10 MiB** of enwik8, i.e. 10 × 1024 × 1024 = 10,485,760 bytes;
`head -c` copies an exact number of bytes from the start of the file:

```bash
mkdir -p corpus/text
curl -L -o corpus/text/enwik8.zip http://mattmahoney.net/dc/enwik8.zip
unzip -o corpus/text/enwik8.zip -d corpus/text                   # corpus/text/enwik8 (100,000,000 bytes)
head -c 10485760 corpus/text/enwik8 > corpus/text/enwik8_10Mb   # first 10 MiB
```

### Check

```bash
wc -c corpus/text/enwik8 corpus/text/enwik8_10Mb
# expected: 100000000, 10485760
cmp -n 10485760 corpus/text/enwik8 corpus/text/enwik8_10Mb && echo "same first 10 MiB"
python3 -c "print(len(open('corpus/text/enwik8_10Mb', encoding='utf-8').read()))"   # expected: 10436646
```

---

## 2. Source code and structured data: The Stack

Both corpora are sampled from [The Stack](https://huggingface.co/datasets/bigcode/the-stack)
(BigCode), a large collection of permissively licensed files from GitHub. The files are
streamed from the Hugging Face Hub: the datasets are never downloaded in full.

### What you need

1. **A Hugging Face account** (free): https://huggingface.co/join
2. **Accept the terms of use of both datasets.** They are *gated*: open each page while
   logged in and accept the conditions.
   - https://huggingface.co/datasets/bigcode/the-stack-smol (source code)
   - https://huggingface.co/datasets/bigcode/the-stack (structured data)
3. **An access token with read permission**, created at https://huggingface.co/settings/tokens
4. **Log in from the terminal** once; the token is stored locally and reused:

   ```bash
   uv run hf auth login       # paste the token
   uv run hf auth whoami      # should print your username
   ```

5. **Internet access** for the whole build. Both scripts can check that access works
   before building anything:

   ```bash
   uv run corpus/build_code_corpus.py --check         # reads one sample per language
   uv run corpus/build_structured_corpus.py --check   # reads one sample per format
   ```

By accepting the terms you agree that any use of the files follows their original licenses
(including attribution) and that anyone who re-hosts the data includes the same terms. This is
why the corpora are rebuilt by script and not redistributed with this repository.

### Source code corpus

Built by `build_code_corpus.py` from `bigcode/the-stack-smol` (a ~0.1% sample of The Stack,
10,000 random files per language) in **10 languages**.

```bash
uv run corpus/build_code_corpus.py --revision 4a6938ce94446f324c6629e7de00ac591710044b          # 10 MiB
uv run corpus/build_code_corpus.py --revision 4a6938ce94446f324c6629e7de00ac591710044b --full   # 10 and 100 MiB
```

- **Output:** `corpus/code/concat/source_code_mixed.txt` (10 MiB version, all languages), plus
  `corpus/code/<lang>/` (individual files), `corpus/code/concat/<lang>.txt`
  (~1 MB per language), `corpus/code/archive/` and `corpus/code/metadata.json`.
- **Revision:** `4a6938ce…` (2023-05-02), the latest commit of `the-stack-smol`; its data files
  are unchanged since 2022-10-12.
- **`--full`:** keeps streaming up to ~10 MB per language (`--full-mb`) and also writes
  **`concat/source_code_mixed_100Mb.txt`**, the 100 MiB version. The 10 MiB file is a prefix
  of the same stream, so it is identical with and without `--full`.

### Structured-data corpus

Built by `build_structured_corpus.py` from `bigcode/the-stack` in 10 formats (see the composition
table above).

```bash
uv run corpus/build_structured_corpus.py --revision 153f6301d232928d7f90d09b37fceb4fadc2c950          # 10 MiB
uv run corpus/build_structured_corpus.py --revision 153f6301d232928d7f90d09b37fceb4fadc2c950 --full   # 10 and 100 MiB
```

- **Output:** `corpus/structured/concat/structured_data_mixed.txt` (10 MiB version, the ten
  formats in random order), plus the same layout as the code corpus under
  `corpus/structured/`.
- **Revision:** `153f6301…` is the head of `bigcode/the-stack` on 2026-11-17.
- **Extension filter:** only each format's own extensions are kept (e.g. `.yml`/`.yaml` for YAML,
  `.hcl`/`.tf` for HCL). The Stack groups other extensions under some formats (e.g. `.lock` under
  JSON, `.properties` under INI); they are discarded unless `--no-ext-filter` is given.
- **`--full`:** as for the code corpus, also writes **`concat/structured_data_mixed_100Mb.txt`**,
  the 100 MiB version.

### Filters (both corpora)

- Permissive licenses only: MIT, Apache-2.0, BSD-2/3/4-Clause, ISC, Unlicense, 0BSD, WTFPL,
  CC0-1.0, Artistic-2.0.
- 200 to 100,000 characters per file (50,000 for structured data), at least 5 lines,
  line density ≥ 0.005.
- No auto-generated markers in the first 2,000 characters.
- Random sampling with **seed 42**.

---

## 3. Derived files: test subsets and LoRA training text

Two small scripts derive further inputs from the 10 MB files, without downloading anything:

- **`make_subset.py`** builds the **~1 MB test subsets**. Full compress → decompress round trips
  with arithmetic coding are slow, so they run on ~1 MB instead of 10 MB. The code and
  structured files are concatenations of ten blocks (one per language or format), so taking the
  first megabyte would keep a single language. The script instead takes **ten equal slices spread
  evenly over the file**, each starting at a line boundary, so every language or format is
  represented. It is deterministic; the output is close to, not exactly, 1,048,576 bytes because
  slices are cut at line boundaries.
- **`make_disjoint_train.py`** builds the **training text for the LoRA experiments**. It
  recomputes the slices of `make_subset.py`, checks that they reproduce the test subset byte for
  byte, and writes **the rest of the file** (~90%) as training text, so training and test never
  overlap. `--max-bytes N` caps the size while keeping every block represented.

For enwik8 no script is needed: the 1 MiB test file is its first 1,048,576 bytes.

The subsets are built in the Quick start (step 3). The LoRA training text is built with:

```bash
# LoRA training text, disjoint from the test subset (same for structured data)
python3 corpus/make_disjoint_train.py corpus/code/concat/source_code_mixed.txt \
    corpus/code/concat/source_code_mixed_1Mb.txt  corpus/code/concat/source_code_train.txt
```

| Derived file | Size |
|---|---|
| `corpus/text/enwik8_1Mb` | 1,048,576 bytes |
| `corpus/code/concat/source_code_mixed_1Mb.txt` | 1,048,900 bytes |
| `corpus/structured/concat/structured_data_mixed_1Mb.txt` | 1,048,944 bytes |

---

## Verifying a rebuild

```bash
sha256sum corpus/code/concat/*.txt corpus/structured/concat/*.txt   # on macOS: shasum -a 256
```

Expected values:

```
f1c887267d4de04a13c9e150d010400da89da13787755d79d89805da6f0af2c3  corpus/code/concat/source_code_mixed.txt
71d70f7ec5adabccc7b604f9d55bb9f44d07f7b11692742fdc5ad247d6c4b244  corpus/code/concat/source_code_mixed_1Mb.txt
b8fd2aeff34649e1a4d84d523eaf46c37365b6c98269dc87bb2eb53d9e87192b  corpus/code/concat/source_code_mixed_100Mb.txt
9cd248e1bd48d4f51050aa501eb2eb181a8fd3478a5a4347590df61ddb5b0567  corpus/structured/concat/structured_data_mixed.txt
26f9a9f1fde96f310f774d1615dc9b3865174c1ee091db6185c9bc5a54be8f48  corpus/structured/concat/structured_data_mixed_1Mb.txt
36188eed661f8248eb799b2b05d353372e0fe3c13910ef1f50879ee81c3d4c3b  corpus/structured/concat/structured_data_mixed_100Mb.txt
```

The 1 MB subsets are derived from the 10 MB files, so check those first.

## Advanced

### Pinning a dataset revision

The Stack is updated to honor removal requests, so a revision should always be pinned and
reported. The scripts write the revision they used to `metadata.json`.

```bash
# current head of a dataset
uv run python -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('bigcode/the-stack').sha)"

# commit history with dates, to find the commit that was current on a given day
uv run python -c "from huggingface_hub import HfApi; [print(c.commit_id, c.created_at, c.title) for c in HfApi().list_repo_commits('bigcode/the-stack-smol', repo_type='dataset')]"
```

### Build script options

The two scripts share the same options (`--check`, `--revision`, `--target-mb`, `--concat-mb`,
`--archive-mb`, `--seed`, `--max-chars`, `--shuffle-buffer`, `--allow-generated`,
`--[no-]license-filter`, `--[no-]ext-filter`, `--full`, `--full-mb`, `--skip-existing`,
`--archive-only`, `--list-langs`), filters and output layout. Only the dataset and the defaults
differ, and the defaults are those used in the paper:

| | `build_code_corpus.py` | `build_structured_corpus.py` |
|---|---|---|
| Dataset | `bigcode/the-stack-smol` (`data/<lang>/data.json`) | `bigcode/the-stack` (`data/<fmt>`) |
| `--max-chars` | 100,000 | 50,000 |
| `--shuffle-buffer` | 10,000 | 1,000 |
| `--ext-filter` | off | on |

### Known harmless warning

At the end of a run both scripts may print:

```
UserWarning: resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown
```

It can be ignored. Streaming with `datasets` may leave background threads alive, so the scripts
exit right after writing all files, which are already complete and closed at that point.

## Licenses and citation

The code and structured-data files keep the licenses of their original repositories (permissive
licenses only, see the filters above). If you use these corpora, please cite The Stack and enwik8:

- D. Kocetkov et al., *The Stack: 3 TB of permissively licensed source code*, arXiv:2211.15533, 2022.
- M. Mahoney, *Large Text Compression Benchmark*, http://mattmahoney.net/dc/text.html.
