"""Perplexity before and after CPT on the selected pieces (select_pieces.py + ppl.py outputs).

Per group (msmarco-v1, msmarco-v2, beir; BEIR also per source), part (trained / heldout) and model size:
  ppl_before, ppl_after   exp(total NLL / total predicted tokens)
  change                  ppl_after / ppl_before - 1
  d_loss                  mean over pieces of (loss per token after - before), nats
  lower                   share of pieces whose loss per token fell
  p_paired                paired t-test of the per-piece change against 0
and trained against held-out: the difference in mean per-piece change (Welch t-test), per group for MS MARCO and per
source for BEIR (where the held-out pieces' sources differ from the trained sample's), for sources with >= 10 held-out
pieces.

Writes results/pieces.csv (per piece, no text), results/perplexity.csv and results/trained_vs_heldout.csv.

    python analysis/analyze.py        # from benchmaxxing/cpt/
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CPT = os.path.dirname(HERE)
SIZES = {"3B": ("3b_base", "3b_cpt"), "0.6B": ("06b_base", "06b_cpt")}
MIN_HELDOUT = 10


def change(s, before, after):
    return (s[f"nll_{after}"] - s[f"nll_{before}"]) / s.n_pred


def summarize(s, before, after):
    lb, la, n = s[f"nll_{before}"].sum(), s[f"nll_{after}"].sum(), s.n_pred.sum()
    d = change(s, before, after)
    return {"pieces": len(s), "tokens": int(n), "ppl_before": float(np.exp(lb / n)), "ppl_after": float(np.exp(la / n)),
            "change": float(np.exp((la - lb) / n) - 1), "d_loss": float(d.mean()), "lower": float((d < 0).mean()),
            "p_paired": float(stats.ttest_1samp(d, 0.0).pvalue) if len(s) > 1 else float("nan")}


def contrast(size, group, source, tr, ho, before, after):
    a, b = change(tr, before, after), change(ho, before, after)
    return {"size": size, "group": group, "source": source, "trained": len(a), "heldout": len(b),
            "d_loss_trained": float(a.mean()), "d_loss_heldout": float(b.mean()),
            "trained_minus_heldout": float(a.mean() - b.mean()),
            "p_welch": float(stats.ttest_ind(a, b, equal_var=False).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(CPT, "work", "analysis"))
    args = ap.parse_args()
    d = pd.read_parquet(os.path.join(args.work_dir, "pieces.parquet")).drop(columns=["text"])
    d = d.merge(pd.read_parquet(os.path.join(args.work_dir, "nll.parquet")), on="piece", validate="1:1")
    # the mix builder counted tokens + BOS with the tokenizer's Hugging Face export; nanochat's tokenizer must agree
    bad = int((d.n_pred + 1 != d.n_tokens).sum())
    print(f"pieces whose token count differs from the mix builder's: {bad} of {len(d)}")
    rows, tvh = [], []
    for size, (before, after) in SIZES.items():
        for g, sg in d.groupby("group", sort=False):
            for part, s in sg.groupby("part", sort=False):
                rows.append({"size": size, "group": g, "source": "all", "part": part, **summarize(s, before, after)})
            tr, ho = sg[sg.part == "trained"], sg[sg.part == "heldout"]
            if g != "beir":
                tvh.append(contrast(size, g, "all", tr, ho, before, after))
                continue
            for src, s in tr.groupby("source", sort=False):
                rows.append({"size": size, "group": g, "source": src, "part": "trained", **summarize(s, before, after)})
                h = ho[ho.source == src]
                if len(h) >= MIN_HELDOUT:
                    tvh.append(contrast(size, g, src, s, h, before, after))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    d.to_csv(os.path.join(HERE, "results", "pieces.csv"), index=False, float_format="%.6f")
    r, t = pd.DataFrame(rows), pd.DataFrame(tvh)
    r.to_csv(os.path.join(HERE, "results", "perplexity.csv"), index=False, float_format="%.6g")
    t.to_csv(os.path.join(HERE, "results", "trained_vs_heldout.csv"), index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))
    print()
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
