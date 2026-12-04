"""Select CPT pieces least likely to be in ClimbMix and most repeated in CPT, per CPT group, with held-out pieces.

Inputs: the containment audit's per-piece table (<ct-dir>/results/units.parquet, ../containment/) and the CPT caches
(<cache-dir>/corpus/<source>.arrow, from ../prepare_data.py --stage corpus).

Per group (msmarco-v1, msmarco-v2, beir):
  pool      trained pieces at the group's highest repeat count: MS MARCO v1 2x, MS MARCO v2 1x, BEIR 4x (TREC-COVID,
            NFCorpus, FiQA, SciDocs, SciFact; Robust04 and TREC-News are 1x). No single ClimbMix document holds 50% or
            more of the piece (bucket_all "<50", over all of ClimbMix), and the piece has at least 20 distinct 5-grams.
  rank      union_all: the share of the piece's 5-grams found anywhere in ClimbMix. For MS MARCO v1, trained as
            title + passage, the larger of that and the passage alone (whose bucket must also be "<50").
  least     the pool's bottom 10% by rank (per source for BEIR).
  trained   1,000 pieces drawn at random from "least" (BEIR: 200 per source).
  heldout   every held-out piece (never trained) of the same sources that passes the same filters and threshold.

Writes <work-dir>/pieces.parquet (with the text: keep it private, see the README) and results/selection.json.

    python analysis/select_pieces.py        # from benchmaxxing/cpt/
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
CPT = os.path.dirname(HERE)
GROUPS = {"msmarco-v1": ["msmarco-v1"], "msmarco-v2": ["msmarco-v2"],
          "beir": ["trec-covid", "nfcorpus", "fiqa", "scidocs", "scifact"]}
N_TRAINED = 1000
FRACTION = 0.10
MIN_GRAMS = 20
SEED = 20261204


def read_rows(path, rows):
    """Texts of the given rows of an Arrow IPC file, batch by batch (no take over a > 2 GB string column)."""
    rd = pa.ipc.open_file(pa.memory_map(path))
    want = np.unique(rows)
    got, start = {}, 0
    for b in range(rd.num_record_batches):
        batch = rd.get_batch(b)
        end = start + batch.num_rows
        sel = want[(want >= start) & (want < end)]
        if sel.size:
            col = batch.column(batch.schema.get_field_index("text"))
            for r in sel.tolist():
                got[r] = col[r - start].as_py()
        start = end
    return [got[r] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-dir", default=os.path.join(CPT, "work", "containment"), help="the containment audit's dir")
    ap.add_argument("--cache-dir", default=None, help="the CPT caches (default: the audit's units_meta.json, "
                                                      "else work/ir)")
    ap.add_argument("--work-dir", default=os.path.join(CPT, "work", "analysis"))
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.ct_dir, "cpt", "units_meta.json")))
    cache_dir = args.cache_dir or meta.get("cache_dir") or os.path.join(CPT, "work", "ir")
    rng = np.random.default_rng(SEED)
    t = pq.read_table(os.path.join(args.ct_dir, "results", "units.parquet"),
                      columns=["source", "row", "cpt_count", "heldout", "n_grams", "n_tokens", "bucket_all",
                               "union_all"]).to_pandas()
    v1 = (t.source == "msmarco-v1").values
    twin = t[t.source == "msmarco-v1:passage-only"]          # the passage alone, same rows in the same order
    assert (twin.row.values == t.row.values[v1]).all()
    t["rank"] = t.union_all
    t["ok"] = (t.bucket_all == "<50") & (t.n_grams >= MIN_GRAMS)
    t.loc[v1, "rank"] = np.fmax(t.union_all.values[v1], twin.union_all.values)
    t.loc[v1, "ok"] = t.ok.values[v1] & (twin.bucket_all.values == "<50")

    picks, info = [], {"seed": SEED, "fraction": FRACTION, "min_grams": MIN_GRAMS, "groups": {}}
    for g, sources in GROUPS.items():
        units = [sources] if g != "beir" else [[s] for s in sources]
        per_unit = N_TRAINED // len(units)
        gi = info["groups"][g] = {}
        for us in units:
            s = t[t.source.isin(us)]
            mx = int(s.cpt_count.max())
            pool = s[(s.cpt_count == mx) & s.ok]
            thr = float(np.quantile(pool["rank"], FRACTION))
            least = pool[pool["rank"] <= thr]
            tr = least.iloc[np.sort(rng.choice(len(least), per_unit, replace=False))]
            ho = s[s.heldout & s.ok & (s["rank"] <= thr)]
            picks += [tr.assign(group=g, part="trained"), ho.assign(group=g, part="heldout")]
            gi[us[0]] = {"times_trained": mx, "pool": len(pool), "threshold": round(thr, 4), "least": len(least),
                         "trained": len(tr), "heldout": len(ho)}
            print(g, us[0], gi[us[0]], flush=True)
    d = pd.concat(picks, ignore_index=True)
    texts = [pd.Series(read_rows(os.path.join(cache_dir, "corpus", f"{src}.arrow"), sub.row.values), index=sub.index)
             for src, sub in d.groupby("source", sort=False)]
    d["text"] = pd.concat(texts)
    d["piece"] = d.source + ":" + d.row.astype(str)
    assert d.piece.is_unique and d.text.notna().all()
    os.makedirs(args.work_dir, exist_ok=True)
    cols = ["piece", "group", "source", "row", "part", "cpt_count", "n_tokens", "n_grams", "union_all", "rank", "text"]
    pq.write_table(pa.Table.from_pandas(d[cols], preserve_index=False), os.path.join(args.work_dir, "pieces.parquet"))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "selection.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(d.groupby(["group", "part"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
