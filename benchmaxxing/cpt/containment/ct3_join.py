"""CPT stage 3 -- exact containment join over the saved hits (no ClimbMix text is re-read).

  --stage index  prefix index (cpt/): need.npy (uint32 per piece: the count that reaches T), poffs.npy, pu.npy
                 (postings: pieces under each 5-gram of their prefix), prefix_stats.json (incl. the number of
                 candidate generations the join will make, known before it runs)
  --stage join   per ClimbMix shard, every (piece, document) pair with C >= T:
                 join/shard_NNNNN.npy uint32[k, 3] = (piece, row, shared 5-grams); join/shard_NNNNN.json

See ct_common's docstring for why the prefix filter cannot miss a pair at or above T.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from cm_common import atomic_save, load_manifest, log
from ct_common import CT_DIR, T_DEN, T_NUM, ct_paths, join_docs, prefix_count, prefix_fill

CAP = 1 << 22

_S = {}


def build_index(cpt):
    t0 = time.time()
    uoffs = np.load(os.path.join(cpt, "unit_offs.npy"))
    ugidx = np.load(os.path.join(cpt, "unit_gidx.npy"), mmap_mode="r")
    df = np.load(os.path.join(cpt, "df.npy"))
    n_units, M = uoffs.shape[0] - 1, df.shape[0]
    need = np.zeros(n_units, np.uint32)
    pcount = np.zeros(M, np.uint32)
    postings, cost, hopeless = prefix_count(uoffs, ugidx, df, T_NUM, T_DEN, need, pcount)
    log(f"  prefix pass 1 ({time.time() - t0:.0f}s): {postings:,} postings, {cost:,} candidate generations, "
        f"{hopeless:,} pieces whose prefix is absent from ClimbMix")
    odt = np.uint32 if postings < 2 ** 32 else np.uint64
    poffs = np.zeros(M + 1, odt)
    np.cumsum(pcount, out=poffs[1:], dtype=odt)
    pcount[:] = 0
    pu = np.empty(postings, np.uint32)
    prefix_fill(uoffs, ugidx, df, T_NUM, T_DEN, poffs, pcount, pu)
    atomic_save(os.path.join(cpt, "need.npy"), need)
    atomic_save(os.path.join(cpt, "poffs.npy"), poffs)
    atomic_save(os.path.join(cpt, "pu.npy"), pu)
    st = {"T": T_NUM / T_DEN, "pieces": int(n_units), "postings": int(postings),
          "candidate_generations": int(cost), "pieces_prefix_absent": int(hopeless),
          "pieces_no_grams": int((need == 0).sum()), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(cpt, "prefix_stats.json"), "w") as fh:
        json.dump(st, fh, indent=2)
    log(f"ct3 index done: {json.dumps(st)}")


def _init(cpt):
    try:
        os.nice(19)
    except OSError:
        pass
    for k in ("unit_offs", "unit_gidx", "need", "poffs", "pu"):
        _S[k] = np.load(os.path.join(cpt, f"{k}.npy"), mmap_mode="r")
    n_units = _S["need"].shape[0]
    _S["mark"] = np.full(n_units, -1, np.int64)
    _S["cand"] = np.empty(n_units, np.uint32)
    _S["out"] = [np.empty(CAP, np.uint32) for _ in range(3)]


def join_shard(task):
    num, base_doc, hdir, jdir = task
    dst = os.path.join(jdir, f"shard_{num:05d}")
    if os.path.exists(dst + ".json"):
        return num, None
    t0 = time.time()
    hoffs = np.load(os.path.join(hdir, f"shard_{num:05d}.offs.npy"))
    hidx = np.load(os.path.join(hdir, f"shard_{num:05d}.idx.npy"))
    n_docs = hoffs.shape[0] - 1
    ou, orow, oc = _S["out"]
    chunks, d = [], 0
    while d < n_docs:
        n, nd = join_docs(d, base_doc, hoffs, hidx, _S["unit_offs"], _S["unit_gidx"], _S["need"], _S["poffs"],
                          _S["pu"], _S["mark"], _S["cand"], ou, orow, oc)
        if n == 0 and nd == d:
            raise RuntimeError(f"shard {num} doc {d}: more than {CAP} candidates in one document")
        chunks.append(np.stack([ou[:n], orow[:n], oc[:n]], axis=1).copy())
        d = nd
    res = np.concatenate(chunks) if chunks else np.empty((0, 3), np.uint32)
    atomic_save(dst + ".npy", res)
    st = {"shard": num, "pairs": int(res.shape[0]), "pieces": int(np.unique(res[:, 0]).shape[0]),
          "seconds": round(time.time() - t0, 2)}
    with open(dst + ".json.tmp", "w") as fh:
        json.dump(st, fh)
    os.replace(dst + ".json.tmp", dst + ".json")
    return num, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["index", "join"], required=True)
    ap.add_argument("--out-dir", default=None, help="directory holding manifest.json (default: --ct-dir)")
    ap.add_argument("--ct-dir", default=CT_DIR)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shards", default="", help="a-b range of shard numbers (default: all)")
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    if args.stage == "index":
        build_index(p["cpt"])
        return
    os.makedirs(p["join"], exist_ok=True)
    man = load_manifest(args.out_dir or args.ct_dir)
    tasks = [(s["num"], int(man["offsets"][i]), p["hits"], p["join"]) for i, s in enumerate(man["shards"])]
    if args.shards:
        a, b = map(int, args.shards.split("-"))
        tasks = [t for t in tasks if a <= t[0] <= b]
    log(f"ct3 join: {len(tasks)} shards, {args.workers} workers")
    t0 = time.time()
    done = cached = pairs = 0
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(p["cpt"],)) as ex:
        futs = [ex.submit(join_shard, t) for t in tasks]
        for fut in as_completed(futs):
            num, st = fut.result()
            done += 1
            if st is None:
                cached += 1
            else:
                pairs += st["pairs"]
            if done % 50 == 0 or done == len(tasks):
                el = time.time() - t0
                rate = (done - cached) / el if el else 0
                log(f"  {done}/{len(tasks)} shards ({cached} cached) {rate * 60:.1f}/min "
                    f"eta {(len(tasks) - done) / rate / 60 if rate else 0:.0f}m; {pairs:,} pairs")
    log(f"ct3 join done in {(time.time() - t0) / 60:.1f}m")


if __name__ == "__main__":
    main()
