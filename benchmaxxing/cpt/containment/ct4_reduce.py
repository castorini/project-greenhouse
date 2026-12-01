"""CPT stage 4 -- per-piece containment and the per-source tables.

For each CPT piece, three views of ClimbMix: all of it; the shards the 3B trained on; the shards the 0.6B trained
on (ct_common.SEEN_PQ_IDX). Per view:
  best      max over ClimbMix documents of C(u, d), exact when >= T (else "< T")
  best_doc  a document reaching it (lowest global position on ties)
  n100/n90  how many ClimbMix documents contain the piece at 100% / >= 90%
  union     share of the piece's 5-grams found in some ClimbMix document (any document, not one)

Writes results/units.parquet (one row per piece), results/summary.json, results/summary_<view>.csv,
results/best_pairs.npy (piece, view, global doc) for ct5.
"""

import argparse
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from cm_common import DOC_ID_LEN, DocIdFormatter, load_manifest, log
from ct_common import CT_DIR, SEEN_PQ_IDX, T_DEN, T_NUM, ct_paths

VIEWS = ("all", "3b", "0.6b")
BUCKETS = ("100%", "[90,100)", f"[{100 * T_NUM // T_DEN},90)", f"<{100 * T_NUM // T_DEN}", "no 5-grams")


@njit(cache=True)
def _union(uoffs, ugidx, present, out):
    for u in range(uoffs.shape[0] - 1):
        s = np.int64(uoffs[u])
        e = np.int64(uoffs[u + 1])
        for k in range(s, e):
            p = present[ugidx[k]]
            if p & 1:
                out[u, 0] += 1
            if p & 2:
                out[u, 1] += 1
            if p & 4:
                out[u, 2] += 1


@njit(cache=True)
def _scatter(res, base, in3, in06, n_grams, best, best_doc, n100, n90):
    for k in range(res.shape[0]):
        u = res[k, 0]
        doc = base + np.int64(res[k, 1])
        c = res[k, 2]
        n = n_grams[u]
        for v in range(3):
            if v == 1 and not in3:
                continue
            if v == 2 and not in06:
                continue
            if c > best[u, v] or (c == best[u, v] and (best_doc[u, v] < 0 or doc < best_doc[u, v])):
                best[u, v] = c
                best_doc[u, v] = doc
            if c == n:
                n100[u, v] += 1
            if np.int64(c) * 10 >= np.int64(n) * 9:
                n90[u, v] += 1


def doc_ids(gdoc, fmt):
    """Global positions -> doc ids (shard_NNNNN_RRRRR), "" where no document reaches T."""
    out = np.full(gdoc.shape[0], b"", dtype=f"|S{DOC_ID_LEN}")
    ok = gdoc >= 0
    out[ok] = fmt.fixed_width(gdoc[ok])
    return pa.array(out.astype(str))


def bucket_of(best, n):
    b = np.full(n.shape[0], 3, np.int8)                       # < T
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(n > 0, best / np.maximum(n, 1), 0.0)
    b[best * T_DEN >= n * T_NUM] = 2
    b[np.int64(10) * best >= np.int64(9) * n] = 1
    b[best == n] = 0
    b[best == 0] = 3
    b[n == 0] = 4
    return b, frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="directory holding manifest.json (default: --ct-dir)")
    ap.add_argument("--ct-dir", default=CT_DIR)
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    os.makedirs(p["results"], exist_ok=True)
    t0 = time.time()
    man = load_manifest(args.out_dir or args.ct_dir)
    fmt = DocIdFormatter(man)
    U = dict(np.load(os.path.join(p["cpt"], "units.npz")))
    meta = json.load(open(os.path.join(p["cpt"], "units_meta.json")))
    names = meta["source_names"]
    uoffs = np.load(os.path.join(p["cpt"], "unit_offs.npy"))
    ugidx = np.load(os.path.join(p["cpt"], "unit_gidx.npy"), mmap_mode="r")
    present = np.load(os.path.join(p["cpt"], "present.npy"), mmap_mode="r")
    n_units = uoffs.shape[0] - 1
    n_grams = np.diff(uoffs).astype(np.int64)
    assert np.array_equal(n_grams, U["n_grams"].astype(np.int64))

    uni = np.zeros((n_units, 3), np.int64)
    _union(uoffs, ugidx, present, uni)
    best = np.zeros((n_units, 3), np.int64)
    best_doc = np.full((n_units, 3), -1, np.int64)
    n100 = np.zeros((n_units, 3), np.int64)
    n90 = np.zeros((n_units, 3), np.int64)
    pairs = 0
    for i, s in enumerate(man["shards"]):
        num = s["num"]
        res = np.load(os.path.join(p["join"], f"shard_{num:05d}.npy"))
        pairs += res.shape[0]
        _scatter(res, np.int64(man["offsets"][i]), num < SEEN_PQ_IDX["3b"], num < SEEN_PQ_IDX["0.6b"],
                 n_grams, best, best_doc, n100, n90)
    log(f"  scattered {pairs:,} pairs ({time.time() - t0:.0f}s)")

    cols = {"source": pa.array(np.array(names)[U["source"]]), "row": U["row"], "n_tokens": U["n_tokens"],
            "cpt_count": U["cpt_count"], "heldout": U["heldout"], "n_grams": n_grams}
    best_pairs = []
    for v, view in enumerate(VIEWS):
        b, frac = bucket_of(best[:, v], n_grams)
        cols[f"best_{view}"] = np.round(frac, 6)
        cols[f"bucket_{view}"] = pa.array(np.array(BUCKETS)[b])
        cols[f"best_doc_{view}"] = doc_ids(best_doc[:, v], fmt)
        cols[f"n100_{view}"] = n100[:, v]
        cols[f"n90_{view}"] = n90[:, v]
        with np.errstate(divide="ignore", invalid="ignore"):
            cols[f"union_{view}"] = np.round(np.where(n_grams > 0, uni[:, v] / np.maximum(n_grams, 1), np.nan), 6)
        sel = np.nonzero(b <= 1)[0]
        best_pairs.append(np.stack([sel, np.full(sel.shape[0], v), best_doc[sel, v]], axis=1))
    pq.write_table(pa.table(cols), os.path.join(p["results"], "units.parquet"))
    np.save(os.path.join(p["results"], "best_pairs.npy"), np.concatenate(best_pairs).astype(np.int64))

    # per-source tables: pieces, tokens, and CPT training tokens (tokens x times trained) per bucket
    summary = {"T": T_NUM / T_DEN, "seen_pq_idx": SEEN_PQ_IDX, "pairs": int(pairs), "views": {}}
    src = U["source"]
    tok = U["n_tokens"].astype(np.int64)
    cpt_tok = tok * U["cpt_count"].astype(np.int64)
    trained = U["cpt_count"] > 0
    for v, view in enumerate(VIEWS):
        b, _ = bucket_of(best[:, v], n_grams)
        rows = []
        derived = [i for i, n in enumerate(names) if n in meta.get("derived_sources", [])]
        groups = [(n, src == i) for i, n in enumerate(names)] + [("ALL", ~np.isin(src, derived))]
        for gname, gmask in groups:
            for part, pmask in (("trained", trained), ("heldout", U["heldout"])):
                m = gmask & pmask
                if not m.any():
                    continue
                row = {"source": gname, "part": part, "pieces": int(m.sum()), "tokens": int(tok[m].sum()),
                       "cpt_tokens": int(cpt_tok[m].sum())}
                for k, name in enumerate(BUCKETS):
                    mk = m & (b == k)
                    row[f"pieces {name}"] = int(mk.sum())
                    row[f"tokens {name}"] = int(tok[mk].sum())
                    row[f"cpt_tokens {name}"] = int(cpt_tok[mk].sum())
                with np.errstate(invalid="ignore"):
                    row["union_mean_token_weighted"] = float(
                        np.nansum(cols[f"union_{view}"][m] * tok[m]) / max(tok[m & (n_grams > 0)].sum(), 1))
                rows.append(row)
        summary["views"][view] = rows
        keys = list(rows[0])
        with open(os.path.join(p["results"], f"summary_{view.replace('.', '')}.csv"), "w") as fh:
            fh.write(",".join(f'"{k}"' for k in keys) + "\n")
            for r in rows:
                fh.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(p["results"], "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    log(f"ct4 done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
