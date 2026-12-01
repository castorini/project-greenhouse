"""CPT stage 5 -- is the piece one contiguous copy inside its best ClimbMix document?

100% 5-gram containment means every 5-gram of the piece occurs in the document, not necessarily in one run. For every
(piece, view) whose best document is at >= 90% (results/best_pairs.npy from ct4), re-read both texts and test:
  word_contiguous  the piece's word sequence (the 5-gram tokenisation: lower(), [^a-z0-9]+ separators) occurs as one
                   consecutive run of the document's words
  text_contiguous  the piece occurs as a substring after casefolding and collapsing whitespace -- punctuation kept,
                   as in greenhouse-corpus-auditing's overlap.compare() "normalized" check

Writes results/contiguous.npy (piece, view, global doc, word_contiguous, text_contiguous), adds
contiguous_<view> columns ("word", "text", "no" or "") to results/units.parquet, and writes the per-source counts to
results/contiguous_summary.csv (also alone, from existing outputs, with --summary-only).
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cm_common import load_manifest, log
from ct_common import CT_DIR, ct_paths, read_texts
from ct1_cpt_units import load_prepare_data, strip_title
from ct4_reduce import VIEWS

_NON = re.compile(r"[^a-z0-9]+")
_S = {}


def words(t):
    return " " + " ".join(_NON.sub(" ", t.lower()).split()) + " "


def casefold_ws(t):
    return " ".join(t.casefold().split())


def _init(ct_dir):
    try:
        os.nice(19)
    except OSError:
        pass
    P = load_prepare_data()
    p = ct_paths(ct_dir)
    meta = json.load(open(os.path.join(p["cpt"], "units_meta.json")))
    U = np.load(os.path.join(p["cpt"], "units.npz"))
    _S["source"], _S["row"] = U["source"], U["row"]
    _S["cols"] = [P.open_arrow(os.path.join(meta["cache_dir"], "corpus", f"{n.split(':')[0]}.arrow")).column("text")
                  for n in meta["source_names"]]
    _S["strip"] = [n in meta.get("derived_sources", []) for n in meta["source_names"]]


def piece_text(u):
    s = int(_S["source"][u])
    t = _S["cols"][s][int(_S["row"][u])].as_py()
    return strip_title(t) if _S["strip"][s] else t


def check_shard(task):
    num, path, pairs = task          # pairs: int64[k, 3] (piece, view, row in shard)
    rows = np.unique(pairs[:, 2])
    texts = dict(zip(rows.tolist(), read_texts(path, rows)))
    out = np.zeros((pairs.shape[0], 2), np.uint8)
    cache = {}
    for k, (u, _, r) in enumerate(pairs.tolist()):
        if u not in cache:
            t = piece_text(u)
            cache[u] = (words(t), casefold_ws(t))
        pw, pc = cache[u]
        d = texts[r]
        out[k, 0] = pw in words(d)
        out[k, 1] = bool(pc) and pc in casefold_ws(d)
    return num, out


def summarize(p):
    """results/contiguous_summary.csv: per source, part (trained / heldout), view and level (100%, [90,100)), how many
    pieces are a contiguous copy in their best document -- with punctuation ("text"), as words only ("word") -- or
    not ("no"), by pieces and by CPT training tokens (tokens x times trained)."""
    meta = json.load(open(os.path.join(p["cpt"], "units_meta.json")))
    U = np.load(os.path.join(p["cpt"], "units.npz"))
    names = meta["source_names"]
    tbl = pq.read_table(os.path.join(p["results"], "units.parquet"),
                        columns=[f"{k}_{v}" for v in VIEWS for k in ("bucket", "contiguous")]).to_pandas()
    tok = U["n_tokens"].astype(np.int64)
    cpt_tok = tok * U["cpt_count"].astype(np.int64)
    parts = (("trained", U["cpt_count"] > 0), ("heldout", U["heldout"].astype(bool)))
    rows = []
    for view in VIEWS:
        bucket = tbl[f"bucket_{view}"].to_numpy()
        contig = tbl[f"contiguous_{view}"].to_numpy()
        for si, name in enumerate(names):
            for part, pmask in parts:
                for level in ("100%", "[90,100)"):
                    m = (U["source"] == si) & pmask & (bucket == level)
                    if not m.any():
                        continue
                    r = {"view": view, "source": name, "part": part, "level": level, "pieces": int(m.sum()),
                         "cpt_tokens": int(cpt_tok[m].sum())}
                    for verdict in ("text", "word", "no"):
                        mv = m & (contig == verdict)
                        r[f"pieces {verdict}"] = int(mv.sum())
                        r[f"cpt_tokens {verdict}"] = int(cpt_tok[mv].sum())
                    rows.append(r)
    import csv
    with open(os.path.join(p["results"], "contiguous_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["view"])
        w.writeheader()
        w.writerows(rows)
    log(f"contiguous_summary.csv: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="directory holding manifest.json (default: --ct-dir)")
    ap.add_argument("--ct-dir", default=CT_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--summary-only", action="store_true", help="only rewrite contiguous_summary.csv")
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    if args.summary_only:
        summarize(p)
        return
    t0 = time.time()
    man = load_manifest(args.out_dir or args.ct_dir)
    bp = np.load(os.path.join(p["results"], "best_pairs.npy"))          # piece, view, global doc
    shard_i = np.searchsorted(man["offsets"], bp[:, 2], side="right") - 1
    row = bp[:, 2] - man["offsets"][shard_i]
    order = np.argsort(shard_i, kind="stable")
    bounds = np.searchsorted(shard_i[order], np.arange(len(man["shards"]) + 1))
    tasks = []
    for i, s in enumerate(man["shards"]):
        sel = order[bounds[i]:bounds[i + 1]]
        if sel.shape[0]:
            tasks.append((s["num"], s["path"], np.stack([bp[sel, 0], bp[sel, 1], row[sel]], axis=1), sel))
    log(f"ct5: {bp.shape[0]:,} (piece, view) pairs in {len(tasks)} shards, {args.workers} workers")
    flags = np.zeros((bp.shape[0], 2), np.uint8)
    done = 0
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.ct_dir,)) as ex:
        futs = {ex.submit(check_shard, t[:3]): t[3] for t in tasks}
        for fut in as_completed(futs):
            _, out = fut.result()
            flags[futs[fut]] = out
            done += 1
            if done % 500 == 0 or done == len(tasks):
                log(f"  {done}/{len(tasks)} shards ({time.time() - t0:.0f}s)")
    np.save(os.path.join(p["results"], "contiguous.npy"), np.concatenate([bp, flags.astype(np.int64)], axis=1))

    tbl = pq.read_table(os.path.join(p["results"], "units.parquet"))
    n = tbl.num_rows
    for v, view in enumerate(VIEWS):
        col = np.full(n, "", dtype=object)
        m = bp[:, 1] == v
        verdict = np.where(flags[m, 1] == 1, "text", np.where(flags[m, 0] == 1, "word", "no"))
        col[bp[m, 0]] = verdict
        name = f"contiguous_{view}"
        if name in tbl.column_names:
            tbl = tbl.drop([name])
        tbl = tbl.append_column(name, pa.array(col.astype(str)))
    pq.write_table(tbl, os.path.join(p["results"], "units.parquet"))
    summarize(p)
    log(f"ct5 done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
