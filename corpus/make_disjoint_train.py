#!/usr/bin/env python3
"""Training text for LoRA domain adaptation, disjoint from a 1 MB test subset built by make_subset.py.

The 1 MB subsets are ``--parts`` slices taken at the start of each block of the 10 MB file, so a prefix split does
not work.  This script recomputes the same slices (same arithmetic as make_subset.py), checks that they reproduce the
subset byte for byte, and writes the REST of the file (the other ~90% of every block, in file order) as training text.

    python3 corpus/make_disjoint_train.py corpus/code/concat/source_code_mixed.txt \
        corpus/code/concat/source_code_mixed_1Mb.txt  OUT_train.txt  [--max-bytes 8000000]

--max-bytes keeps the same fraction of every block (so all languages / formats stay represented), cutting at line ends.
Also reports how many long lines (>= 40 chars) of the test subset occur verbatim in the training text (boilerplate
duplicates are normal in code; the number is there to be reported).
"""
import argparse, sys

ap = argparse.ArgumentParser()
ap.add_argument("full"); ap.add_argument("subset"); ap.add_argument("out")
ap.add_argument("--size", type=int, default=1 << 20); ap.add_argument("--parts", type=int, default=10)
ap.add_argument("--max-bytes", type=int, default=0)
a = ap.parse_args()

data = open(a.full, "rb").read(); n = len(data); per = a.size // a.parts
ranges = []
for i in range(a.parts):                                   # identical to make_subset.py
    start = i * (n // a.parts)
    if start:
        nl = data.find(b"\n", start); start = nl + 1 if nl != -1 else start
    end = start + per
    nl = data.find(b"\n", end); end = nl + 1 if nl != -1 else min(end, n)
    ranges.append((start, end))
test = open(a.subset, "rb").read()
if b"".join(data[s:e] for s, e in ranges) != test:
    sys.exit(f"ERROR: the slices of {a.full} do not reproduce {a.subset} (different --size/--parts or a different file)")

rest, prev = [], 0
for s, e in ranges:
    if s > prev: rest.append((prev, s))
    prev = e
if prev < n: rest.append((prev, n))
total = sum(e - s for s, e in rest)
frac = min(1.0, a.max_bytes / total) if a.max_bytes else 1.0
out = bytearray()
for s, e in rest:
    cut = s + int((e - s) * frac)
    if cut < e:
        nl = data.find(b"\n", cut); cut = nl + 1 if nl != -1 and nl < e else e
    out += data[s:cut]
open(a.out, "wb").write(out)
tl = {l for l in bytes(out).split(b"\n") if len(l) >= 40}
sl = [l for l in test.split(b"\n") if len(l) >= 40]
dup = sum(l in tl for l in sl)
print(f"verified: slices reproduce {a.subset}")
print(f"{a.out}: {len(out)} bytes ({100*len(out)/n:.1f}% of {a.full}); test subset {len(test)} bytes; overlap in bytes: 0")
print(f"long lines of the test subset found verbatim in the training text: {dup}/{len(sl)} ({100*dup/max(1,len(sl)):.1f}%)")
