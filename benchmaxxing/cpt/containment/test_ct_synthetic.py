"""End-to-end test of the containment stages (ct1 tables, ct2, ct2b, ct3, ct4, ct5) on a planted corpus.

Planted CPT pieces: a verbatim copy, a copy with ~5% of words edited, halves in two different documents, absent,
too short for a 5-gram, a copy differing only in punctuation/case, copies only in a shard the 0.6B saw but the 3B
did not, several copies (n100), and a small-vocabulary stress set where 5-grams are heavily shared (to exercise the
prefix filter). Every result is compared with a reference that shares no code with the pipeline: raw word 5-gram
tuples in Python sets, no hashing, brute force over every (piece, document) pair.

    python test_ct_synthetic.py
"""

import json
import os
import random
import re
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ct1_cpt_units import build_tables  # noqa: E402
from ct_common import SEEN_PQ_IDX  # noqa: E402

PY = sys.executable
SHARD_NUMS = [0, 100, 5960, 6542]        # 5960: trained by the 0.6B only; 6542: validation shard (neither)


def ref_grams(t):
    w = re.sub(r"[^a-z0-9]+", " ", t.lower()).split()
    return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}


def make_corpus(rng):
    vocab = [f"w{i}" for i in range(5000)]
    small = [f"s{i}" for i in range(6)]

    def sent(n, v=vocab):
        return " ".join(rng.choice(v) for _ in range(n))

    docs = {num: [sent(rng.randint(30, 400)) for _ in range(60)] for num in SHARD_NUMS}
    pieces, notes = [], []

    def plant(num, i, text, where="append"):
        docs[num][i] = (docs[num][i] + " " + text) if where == "append" else (text + " " + docs[num][i])

    p = sent(80); pieces.append(p); notes.append("verbatim"); plant(0, 3, p)
    p = sent(120); w = p.split()
    for k in rng.sample(range(len(w)), 6):
        w[k] = "edited" + str(k)
    pieces.append(p); notes.append("edited 5%"); plant(100, 7, " ".join(w))
    p = sent(100); w = p.split()
    pieces.append(p); notes.append("halves"); plant(0, 10, " ".join(w[:60])); plant(100, 11, " ".join(w[60:]))
    pieces.append(sent(90)); notes.append("absent")
    pieces.append("too short here"); notes.append("short")
    p = sent(60); pieces.append(p.replace(" ", ", ", 5).title()); notes.append("punctuation"); plant(0, 20, p)
    p = sent(70); pieces.append(p); notes.append("0.6B only"); plant(5960, 4, p); plant(6542, 5, p)
    p = sent(50); pieces.append(p); notes.append("4 copies")
    for num, i in ((0, 30), (100, 31), (5960, 32), (6542, 33)):
        plant(num, i, p)
    for _ in range(150):                                     # stress: heavily shared 5-grams
        pieces.append(sent(rng.randint(5, 40), small)); notes.append("stress")
    for num in SHARD_NUMS:
        for i in range(40, 60):
            docs[num][i] = sent(rng.randint(5, 200), small)
    for _ in range(300):                                     # stress: windows of shared-vocabulary documents, mutated
        w = docs[rng.choice(SHARD_NUMS)][rng.randint(40, 59)].split()
        a = rng.randint(0, max(0, len(w) - 5))
        w = w[a:a + rng.randint(5, 40)]
        for k in rng.sample(range(len(w)), min(len(w), rng.randint(0, 3))):
            w[k] = rng.choice(small + ["x1", "x2"])
        pieces.append(" ".join(w)); notes.append("stress")
    return docs, pieces, notes


def run(*args):
    r = subprocess.run([PY, *args], cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"FAILED: {' '.join(args)}")


def main():
    rng = random.Random(20261129)
    docs, pieces, notes = make_corpus(rng)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir, ct = os.path.join(tmp, "out"), os.path.join(tmp, "ct")
        cdir = os.path.join(tmp, "corpus")
        for d in (out_dir, cdir, os.path.join(ct, "cpt"), os.path.join(ct, "work", "corpus")):
            os.makedirs(d, exist_ok=True)
        shards = []
        for num in SHARD_NUMS:
            path = os.path.join(cdir, f"shard_{num:05d}.parquet")
            pq.write_table(pa.table({"text": docs[num]}), path, row_group_size=16)
            shards.append({"num": num, "path": path, "n_rows": len(docs[num]), "n_row_groups": 4})
        json.dump({"shards": shards}, open(os.path.join(out_dir, "manifest.json"), "w"))

        # CPT side: one fake source cache (what prepare_data writes) + the tables
        src_path = os.path.join(ct, "work", "corpus", "synth.arrow")
        tbl = pa.table({"text": pieces, "n_tokens": pa.array([len(p.split()) for p in pieces], pa.int32())})
        with pa.OSFile(src_path, "wb") as f, pa.ipc.new_file(f, tbl.schema) as w:
            w.write_table(tbl)
        n = len(pieces)
        counts = build_tables([("texts", pieces[:100]), ("texts", pieces[100:])], os.path.join(ct, "cpt"), 2)
        np.savez(os.path.join(ct, "cpt", "units.npz"), source=np.zeros(n, np.uint8), row=np.arange(n, dtype=np.uint32),
                 n_tokens=tbl.column("n_tokens").to_numpy(), cpt_count=np.ones(n, np.uint16),
                 heldout=np.zeros(n, bool), n_grams=counts)
        json.dump({"source_names": ["synth"], "cache_dir": os.path.join(ct, "work")},
                  open(os.path.join(ct, "cpt", "units_meta.json"), "w"))

        common = ["--out-dir", out_dir, "--ct-dir", ct]
        run("ct2_cm_hits.py", *common, "--workers", "2")
        run("ct2b_df.py", *common)
        run("ct3_join.py", "--stage", "index", "--ct-dir", ct)
        run("ct3_join.py", "--stage", "join", *common, "--workers", "2")
        run("ct4_reduce.py", *common)
        run("ct5_contiguous.py", *common, "--workers", "2")
        res = pq.read_table(os.path.join(ct, "results", "units.parquet")).to_pandas()
        import pandas as pd
        summ = pd.read_csv(os.path.join(ct, "results", "contiguous_summary.csv"))

    # reference
    doc_list = [(num, i, ref_grams(t), t) for num in SHARD_NUMS for i, t in enumerate(docs[num])]
    views = {"all": lambda num: True, "3b": lambda num: num < SEEN_PQ_IDX["3b"],
             "0.6b": lambda num: num < SEEN_PQ_IDX["0.6b"]}
    errors = 0
    for u, text in enumerate(pieces):
        g = ref_grams(text)
        if len(g) != res.n_grams[u]:
            print(f"piece {u}: n_grams {res.n_grams[u]} vs ref {len(g)}"); errors += 1
        for view, ok in views.items():
            inter = [(len(g & dg), num, i) for num, i, dg, _ in doc_list if ok(num)]
            best = max((c for c, _, _ in inter), default=0)
            union = set().union(*(g & dg for num, i, dg, _ in doc_list if ok(num))) if g else set()
            exp_best = best / len(g) if g and best * 2 >= len(g) else 0.0
            got = res[f"best_{view}"][u]
            if not np.isclose(got, round(exp_best, 6)):
                print(f"piece {u} ({notes[u]}) {view}: best {got} vs ref {exp_best}"); errors += 1
            n100 = sum(1 for c, _, _ in inter if g and c == len(g))
            n90 = sum(1 for c, _, _ in inter if g and 10 * c >= 9 * len(g))
            if n100 != res[f"n100_{view}"][u] or n90 != res[f"n90_{view}"][u]:
                print(f"piece {u} ({notes[u]}) {view}: n100/n90 {res[f'n100_{view}'][u]}/{res[f'n90_{view}'][u]} "
                      f"vs ref {n100}/{n90}"); errors += 1
            if g and not np.isclose(res[f"union_{view}"][u], round(len(union) / len(g), 6)):
                print(f"piece {u} ({notes[u]}) {view}: union {res[f'union_{view}'][u]} vs ref "
                      f"{len(union) / len(g)}"); errors += 1
    expect = {"verbatim": ("100%", "text"), "edited 5%": ("[50,90)", ""), "halves": ("[50,90)", ""),
              "absent": ("<50", ""), "short": ("no 5-grams", ""), "punctuation": ("100%", "word"),
              "4 copies": ("100%", "text")}
    for u, note in enumerate(notes):
        if note in expect:
            b, c = expect[note]
            if res.bucket_all[u] != b or res.contiguous_all[u] != c:
                print(f"{note}: bucket {res.bucket_all[u]} contiguous {res.contiguous_all[u]!r}, expected {b} {c!r}")
                errors += 1
        if note == "0.6B only" and not (res.best_all[u] == 1 and res["best_0.6b"][u] == 1 and res.best_3b[u] == 0):
            print(f"0.6B only: all {res.best_all[u]} 0.6b {res['best_0.6b'][u]} 3b {res.best_3b[u]}"); errors += 1
        if note == "4 copies" and not (res.n100_all[u] == 4 and res.n100_3b[u] == 2 and res["n100_0.6b"][u] == 3):
            print(f"4 copies: n100 {res.n100_all[u]}/{res.n100_3b[u]}/{res['n100_0.6b'][u]}"); errors += 1
    for view in ("all", "3b", "0.6b"):                       # the contiguity summary agrees with the per-piece table
        for level in ("100%", "[90,100)"):
            s = summ[(summ.view == view) & (summ.level == level)]
            m = res[f"bucket_{view}"] == level
            got = [int(s[f"pieces {v}"].sum()) for v in ("text", "word", "no")]
            exp = [int((m & (res[f"contiguous_{view}"] == v)).sum()) for v in ("text", "word", "no")]
            if int(s.pieces.sum()) != int(m.sum()) or got != exp:
                print(f"contiguous_summary {view} {level}: {int(s.pieces.sum())} {got} vs {int(m.sum())} {exp}")
                errors += 1
    stress = [u for u, nt in enumerate(notes) if nt == "stress"]
    print(f"{len(pieces)} pieces x {len(doc_list)} documents; stress pieces at >= 50%: "
          f"{int((res.best_all[stress] > 0).sum())}/{len(stress)} (at 100%: {int((res.best_all[stress] == 1).sum())}, "
          f"in [0.5, 0.6): {int(((res.best_all[stress] >= 0.5) & (res.best_all[stress] < 0.6)).sum())}); at 100%: "
          f"{int((res.bucket_all == '100%').sum())}")
    if errors:
        raise SystemExit(f"FAILED: {errors} mismatches")
    print("OK: every piece matches the brute-force reference in all three views")


if __name__ == "__main__":
    main()
