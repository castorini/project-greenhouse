"""Check the supervised CPT data against the build this folder was written from (expected.json).

1. The prompt sources (work/rlhn/rlhn_{true,false}.jsonl.gz): their statistics, and the SHA-256 of each file's
   uncompressed content.
2. The mix (data/rlhn_mix): the manifest's totals and source counts.
3. The training shards: every prompt document arrived whole (Query / Passage / Relevant: true|false) with the label of
   the file it came from, the trues 4 times and the falses once, and no held-out prompt document is among them.

    python supervised/check_mix.py        # from benchmaxxing/cpt/; exits non-zero on any mismatch

Shard SHA-256s are compared too, but only reported: they depend on the pyarrow version that wrote the shards
(expected.json records the one used). Sections missing from expected.json are skipped; the checks of step 3 that need
no reference (every prompt whole and correctly labelled, passes x documents, no held-out prompt trained on) always run.
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

CPT = Path(__file__).resolve().parent.parent
PROMPT = re.compile(r"\AQuery: .*\nPassage: .*\nRelevant: (true|false)\Z", re.S)
LABELS = ("true", "false")


def h(t):
    return hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()


def texts(path):
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-dir", default=str(CPT / "work" / "rlhn"))
    ap.add_argument("--mix", default=str(CPT / "data" / "rlhn_mix"))
    ap.add_argument("--expected", default=str(Path(__file__).resolve().parent / "expected.json"))
    args = ap.parse_args()
    exp = json.load(open(args.expected))
    bad = []

    def check(name, got, want):
        ok = got == want
        print(f"{'OK ' if ok else 'BAD'} {name}: {got}" + ("" if ok else f" (expected {want})"))
        if not ok:
            bad.append(name)

    # 1. the prompt sources
    pdir = Path(args.prompts_dir)
    stats = json.load(open(pdir / "rlhn_prompts.stats.json"))
    for k, v in exp["prompts"]["stats"].items():
        check(f"prompts {k}", stats.get(k), v)
    label_of = {}                                       # prompt hash -> the file it came from
    for lab in LABELS:
        sha = hashlib.sha256()
        with gzip.open(pdir / f"rlhn_{lab}.jsonl.gz", "rb") as f:
            for line in f:
                sha.update(line)
                label_of[h(json.loads(line)["text"])] = lab
        check(f"prompts rlhn_{lab} content sha256", sha.hexdigest(), exp["prompts"]["content_sha256"][lab])

    # 2. the manifest
    mix = Path(args.mix)
    m = json.load(open(mix / "manifest.json"))
    ref = exp.get("manifest", {})
    for k, v in ref.get("totals", {}).items():
        check(f"manifest totals.{k}", m["totals"].get(k), v)
    for src, want in ref.get("sources", {}).items():
        for k, v in want.items():
            check(f"manifest sources.{src}.{k}", m["sources"][src].get(k), v)

    # 3. the shards
    held = {h(t) for f in sorted((mix / "heldout_corpus").glob("shard_*.parquet")) for t in texts(f)}
    c = Counter()
    for e in m["train"]:
        for t in texts(mix / "train" / e["file"]):
            k = h(t)
            lab = label_of.get(k)
            if lab is None:
                c["replay"] += 1
                continue
            mt = PROMPT.match(t)
            c[f"prompt {lab}" if mt and mt.group(1) == lab else "prompt MALFORMED or WRONG LABEL"] += 1
            c["held-out prompts found in training shards"] += k in held
    c["heldout prompt"] = sum(1 for k in held if k in label_of)
    for k, v in exp.get("shards", {}).items():
        check(f"shards {k}", c.get(k, 0), v)
    check("shards prompt MALFORMED or WRONG LABEL", c.get("prompt MALFORMED or WRONG LABEL", 0), 0)
    check("shards held-out prompts found in training shards", c.get("held-out prompts found in training shards", 0), 0)
    for lab, src in (("true", "rlhn-true"), ("false", "rlhn-false")):
        s = m["sources"][src]
        check(f"shards prompt {lab} = passes x documents", c[f"prompt {lab}"],
              round(s["passes"] * s["train_docs"]))

    if "sha256" in ref:
        same = sum(m["sha256"].get(k) == v for k, v in ref["sha256"].items())
        print(f"(info) shard sha256 equal to the reference build: {same} of {len(ref['sha256'])} "
              f"(reference written with pyarrow {exp['pyarrow']})")
    print(f"num-iterations for one pass at 2^20 tokens per step: {m['totals']['num_iterations_one_pass_at_2^20']}")
    if bad:
        sys.exit(f"{len(bad)} check(s) failed: {', '.join(bad)}")
    print("all checks passed")


if __name__ == "__main__":
    main()
