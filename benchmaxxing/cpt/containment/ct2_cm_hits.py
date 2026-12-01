"""CPT stage 2 -- one pass over ClimbMix: each document's 5-grams that occur in the CPT corpus.

Per shard: read the text (dropped from the page cache after reading), shingle every document with cm_common.shingles
(the same hashing as the CPT side), and keep the 5-grams present in G (ct1). Every document is scanned, exact-
duplicate copies included, so copy counts come out directly. Writes, positionally (row i of the shard is doc id
shard_NNNNN_{i:05d}):

  hits/shard_NNNNN.offs.npy   uint32[n_rows + 1]
  hits/shard_NNNNN.idx.npy    uint32: G-indices, sorted within each document
  hits/shard_NNNNN.json       rows, documents with no 5-gram, total 5-grams, hits, seconds
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from cm_common import atomic_save, load_manifest, log, shingles
from ct_common import CT_DIR, SHIFT, ct_paths, lookup_sorted, read_texts

_G = _START = None


def _init(cpt):
    global _G, _START
    try:
        os.nice(19)
    except OSError:
        pass
    _G = np.load(os.path.join(cpt, "G.npy"), mmap_mode="r")
    _START = np.load(os.path.join(cpt, "gstart.npy"), mmap_mode="r")


def process_shard(task):
    num, path, hdir = task
    base = os.path.join(hdir, f"shard_{num:05d}")
    if os.path.exists(base + ".json"):
        return num, None
    t0 = time.time()
    texts = read_texts(path)
    n = len(texts)
    offs = np.zeros(n + 1, np.uint32)
    parts = []
    buf = np.empty(1 << 16, np.int64)
    n_empty = 0
    n_grams = 0
    pos = 0
    for i, t in enumerate(texts):
        sh = shingles(t or "")
        if sh.shape[0] == 0:
            n_empty += 1
        n_grams += sh.shape[0]
        if sh.shape[0] > buf.shape[0]:
            buf = np.empty(sh.shape[0], np.int64)
        k = lookup_sorted(sh, _G, _START, SHIFT, buf)
        if k:
            parts.append(buf[:k].astype(np.uint32))
            pos += k
        offs[i + 1] = pos
    idx = np.concatenate(parts) if parts else np.empty(0, np.uint32)
    atomic_save(base + ".offs.npy", offs)
    atomic_save(base + ".idx.npy", idx)
    st = {"shard": num, "rows": n, "no_grams": n_empty, "grams": int(n_grams), "hits": int(pos),
          "docs_with_hits": int((np.diff(offs) > 0).sum()), "seconds": round(time.time() - t0, 2)}
    tmp = base + ".json.tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh)
    os.replace(tmp, base + ".json")
    return num, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="directory holding manifest.json (default: --ct-dir)")
    ap.add_argument("--ct-dir", default=CT_DIR)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shards", default="", help="comma list or a-b range of shard numbers (default: all)")
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    os.makedirs(p["hits"], exist_ok=True)
    man = load_manifest(args.out_dir or args.ct_dir)
    shards = [(s["num"], s["path"], p["hits"]) for s in man["shards"]]
    if args.shards:
        want = set()
        for part in args.shards.split(","):
            if "-" in part:
                a, b = map(int, part.split("-"))
                want.update(range(a, b + 1))
            else:
                want.add(int(part))
        shards = [s for s in shards if s[0] in want]

    log(f"ct2: {len(shards)} shards, {args.workers} workers")
    t0 = time.time()
    done = cached = rows = hits = grams = 0
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(p["cpt"],)) as ex:
        futs = [ex.submit(process_shard, s) for s in shards]
        for fut in as_completed(futs):
            num, st = fut.result()
            done += 1
            if st is None:
                cached += 1
            else:
                rows += st["rows"]
                hits += st["hits"]
                grams += st["grams"]
            if done % 20 == 0 or done == len(shards):
                el = time.time() - t0
                rate = (done - cached) / el if el else 0
                log(f"  {done}/{len(shards)} shards ({cached} cached) {rate * 60:.1f}/min "
                    f"eta {(len(shards) - done) / rate / 60 if rate else 0:.0f}m; hits/5-gram "
                    f"{hits / max(grams, 1):.4f}, {hits * 4 / max(rows, 1):.0f} B/doc")
    log(f"ct2 done in {(time.time() - t0) / 60:.1f}m")


if __name__ == "__main__":
    main()
