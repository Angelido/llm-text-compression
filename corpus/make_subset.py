#!/usr/bin/env python3
"""Build a small, representative subset of a mixed corpus file.

source_code_mixed.txt and structured_data_mixed.txt are concatenations of ten
per-language / per-format blocks (~1 MB each, random order), so ``head -c 1M``
would contain a single language. This script instead takes ``--parts`` equal
slices spread evenly over the file (each starting at a line boundary) and
concatenates them: the default (10 parts x 100 KB) gives ~1 MB with a sample
from every block.

    python3 corpus/make_subset.py corpus/code/concat/source_code_mixed.txt \
        corpus/code/concat/source_code_mixed_1Mb.txt
    python3 corpus/make_subset.py <in> <out> --size 1048576 --parts 10

Deterministic (no randomness). The output size is close to, not exactly,
--size because slices are cut at line boundaries. For enwik8 (plain text)
``head -c 1048576`` is fine.
"""
import argparse, hashlib, sys

ap = argparse.ArgumentParser()
ap.add_argument("input"); ap.add_argument("output")
ap.add_argument("--size", type=int, default=1 << 20, help="target bytes (default 1 MiB)")
ap.add_argument("--parts", type=int, default=10, help="number of slices (default 10)")
a = ap.parse_args()

data = open(a.input, "rb").read()
n, per = len(data), a.size // a.parts
out = bytearray()
for i in range(a.parts):
    start = i * (n // a.parts)
    if start:                              # snap start to the next line start
        nl = data.find(b"\n", start)
        start = nl + 1 if nl != -1 else start
    end = start + per
    nl = data.find(b"\n", end)             # extend end to end of line
    end = nl + 1 if nl != -1 else min(end, n)
    out += data[start:end]
open(a.output, "wb").write(out)
text = bytes(out).decode("utf-8")          # fails loudly if a char was cut
print(f"{a.output}: {len(out)} bytes, {len(text)} chars, "
      f"sha256={hashlib.sha256(out).hexdigest()}")
