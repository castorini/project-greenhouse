"""CPT stage 2b -- where each CPT 5-gram occurs in ClimbMix.

Reads the hit lists of ct2 and writes (cpt/):
  df.npy        uint32[len(G)]: number of ClimbMix documents containing the 5-gram
  present.npy   uint8[len(G)]: bit 0 = in some ClimbMix document; bit 1 = in a shard the 3B trained on;
                bit 2 = in a shard the 0.6B trained on (shard < SEEN_PQ_IDX[model])
  hits_stats.json  totals over all shards
"""

import argparse
import json
import os
import time

import numpy as np
from numba import njit

from cm_common import atomic_save, load_manifest, log
from ct_common import CT_DIR, SEEN_PQ_IDX, ct_paths


@njit(cache=True)
def _accumulate(idx, df, present, bits):
    for k in range(idx.shape[0]):
        g = idx[k]
        df[g] += 1
        present[g] |= bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="directory holding manifest.json (default: --ct-dir)")
    ap.add_argument("--ct-dir", default=CT_DIR)
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    man = load_manifest(args.out_dir or args.ct_dir)
    M = np.load(os.path.join(p["cpt"], "G.npy"), mmap_mode="r").shape[0]
    df = np.zeros(M, np.uint32)
    present = np.zeros(M, np.uint8)
    tot = {"shards": 0, "rows": 0, "no_grams": 0, "grams": 0, "hits": 0, "docs_with_hits": 0, "seconds": 0.0}
    t0 = time.time()
    for s in man["shards"]:
        num = s["num"]
        base = os.path.join(p["hits"], f"shard_{num:05d}")
        st = json.load(open(base + ".json"))
        if st["rows"] != s["n_rows"]:
            raise SystemExit(f"shard {num}: {st['rows']} rows in hits, {s['n_rows']} in the manifest")
        bits = np.uint8(1 | (2 if num < SEEN_PQ_IDX["3b"] else 0) | (4 if num < SEEN_PQ_IDX["0.6b"] else 0))
        _accumulate(np.load(base + ".idx.npy"), df, present, bits)
        tot["shards"] += 1
        for k in ("rows", "no_grams", "grams", "hits", "docs_with_hits", "seconds"):
            tot[k] += st[k]
        if tot["shards"] % 500 == 0:
            log(f"  {tot['shards']}/{len(man['shards'])} shards ({time.time() - t0:.0f}s)")
    atomic_save(os.path.join(p["cpt"], "df.npy"), df)
    atomic_save(os.path.join(p["cpt"], "present.npy"), present)
    tot["distinct_cpt_grams"] = int(M)
    tot["cpt_grams_in_climbmix"] = int((present & 1).sum())
    with open(os.path.join(p["cpt"], "hits_stats.json"), "w") as fh:
        json.dump(tot, fh, indent=2)
    log(f"ct2b done ({time.time() - t0:.0f}s): {json.dumps(tot)}")


if __name__ == "__main__":
    main()
