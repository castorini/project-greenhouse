"""Independent check of the containment join on real data (ct1 + ct2 + ct3), sharing no code with the pipeline.

Takes a few real ClimbMix shards and a sample of real CPT pieces: random pieces, pieces the join paired with these
shards, and pieces with a high any-document share but no single document >= T. The reference recomputes every
(piece, document) overlap from raw word 5-gram tuples (re + lower + split, Python sets, no hashing, no prefix
filter) and must reproduce the join's pairs and counts exactly.

    python verify_ct_real.py --shards 17,3100,6000 --n 300
"""

import argparse
import json
import os
import random
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cm_common import load_manifest
from ct1_cpt_units import load_prepare_data
from ct_common import CT_DIR, ct_paths

_W = re.compile(r"[^a-z0-9]+")


def grams(t):
    w = _W.sub(" ", t.lower()).split()
    return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="directory holding manifest.json (default: --ct-dir)")
    ap.add_argument("--ct-dir", default=CT_DIR)
    ap.add_argument("--shards", default="17,3100,6000")
    ap.add_argument("--n", type=int, default=300, help="pieces per sampling stratum")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    rng = random.Random(args.seed)
    man = load_manifest(args.out_dir or args.ct_dir)
    by_num = {s["num"]: s for s in man["shards"]}
    nums = [int(x) for x in args.shards.split(",")]
    units = pq.read_table(os.path.join(p["results"], "units.parquet"),
                          columns=["source", "row", "n_grams", "best_all", "union_all"]).to_pandas()
    joined = {n: np.load(os.path.join(p["join"], f"shard_{n:05d}.npy")) for n in nums}
    paired = sorted({int(u) for n in nums for u in joined[n][:, 0]})
    near = units.index[(units.best_all == 0) & (units.union_all >= 0.8) & (units.n_grams >= 10)].tolist()
    sample = set(rng.sample(range(len(units)), args.n))
    sample |= set(rng.sample(paired, min(args.n, len(paired))))
    sample |= set(rng.sample(near, min(args.n, len(near))))
    sample = sorted(sample)

    P = load_prepare_data()
    cache = json.load(open(os.path.join(p["cpt"], "units_meta.json")))["cache_dir"]
    cols = {}
    texts = {}
    for u in sample:
        s = units.source[u]
        if s not in cols:
            cols[s] = P.open_arrow(os.path.join(cache, "corpus", f"{s.split(':')[0]}.arrow")).column("text")
        t = cols[s][int(units.row[u])].as_py()
        texts[u] = t.split("\n\n", 1)[1] if s.endswith(":passage-only") and "\n\n" in t else t
    pg = {u: grams(t) for u, t in texts.items()}
    post = {}
    for u, g in pg.items():
        for x in g:
            post.setdefault(x, []).append(u)

    errors = 0
    for u in sample:
        if len(pg[u]) != units.n_grams[u]:
            print(f"piece {u}: n_grams {units.n_grams[u]} vs reference {len(pg[u])}")
            errors += 1
    want = set(sample)
    n_ref_pairs = n_docs = 0
    for n in nums:
        docs = pq.read_table(by_num[n]["path"], columns=["text"]).column("text").to_pylist()
        ref = {}
        for r, t in enumerate(docs):
            cnt = {}
            for x in grams(t or ""):
                for u in post.get(x, ()):
                    cnt[u] = cnt.get(u, 0) + 1
            for u, c in cnt.items():
                if 2 * c >= len(pg[u]):
                    ref[(u, r)] = c
        n_docs += len(docs)
        got = {(int(a), int(b)): int(c) for a, b, c in joined[n] if int(a) in want}
        n_ref_pairs += len(ref)
        for k in ref.keys() - got.keys():
            print(f"shard {n}: missing pair piece {k[0]} row {k[1]} (reference count {ref[k]})")
            errors += 1
        for k in got.keys() - ref.keys():
            print(f"shard {n}: extra pair piece {k[0]} row {k[1]} (join count {got[k]})")
            errors += 1
        for k in ref.keys() & got.keys():
            if ref[k] != got[k]:
                print(f"shard {n}: piece {k[0]} row {k[1]} count {got[k]} vs reference {ref[k]}")
                errors += 1
    report = {"shards": nums, "documents": n_docs, "pieces": len(sample), "reference_pairs": n_ref_pairs,
              "errors": errors}
    print(json.dumps(report))
    with open(os.path.join(p["results"], "verify_real.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    if errors:
        raise SystemExit("FAILED")
    print("OK: the join matches the no-hashing reference on every sampled (piece, document) pair")


if __name__ == "__main__":
    main()
