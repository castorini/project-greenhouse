"""Check the supervised CPT data against the build this folder was written from (expected.json).

1. The prompt source (work/rlhn/rlhn_prompts.jsonl.gz): its statistics, and the SHA-256 of its uncompressed content.
2. The mix (data/rlhn_mix): the manifest's totals and source counts.
3. The training shards: every prompt document arrived whole (Query / Passage / Relevant: true|false), the labels are
   balanced, and no held-out prompt document is among them.

    python supervised/check_mix.py        # from benchmaxxing/cpt/; exits non-zero on any mismatch

Shard SHA-256s are compared too, but only reported: they depend on the pyarrow version that wrote the shards
(expected.json records the one used).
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


def h(t):
    return hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(CPT / "work" / "rlhn" / "rlhn_prompts.jsonl.gz"))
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

    # 1. the prompt source
    stats = json.load(open(args.prompts.replace(".jsonl.gz", ".stats.json")))
    for k, v in exp["prompts"]["stats"].items():
        check(f"prompts {k}", stats.get(k), v)
    sha, prompts = hashlib.sha256(), set()
    with gzip.open(args.prompts, "rb") as f:
        for line in f:
            sha.update(line)
            prompts.add(h(json.loads(line)["text"]))
    check("prompts content sha256", sha.hexdigest(), exp["prompts"]["content_sha256"])

    # 2. the manifest
    mix = Path(args.mix)
    m = json.load(open(mix / "manifest.json"))
    for k, v in exp["manifest"]["totals"].items():
        check(f"manifest totals.{k}", m["totals"].get(k), v)
    for k, v in exp["manifest"]["source"].items():
        check(f"manifest sources.rlhn-prompts.{k}", m["sources"]["rlhn-prompts"].get(k), v)

    # 3. the shards
    c = Counter()
    for e in m["train"]:
        for t in pq.read_table(mix / "train" / e["file"], columns=["text"]).column("text").to_pylist():
            if h(t) not in prompts:
                c["replay"] += 1
                continue
            mt = PROMPT.match(t)
            c["prompt " + (mt.group(1) if mt else "MALFORMED")] += 1
    held = [t for f in sorted((mix / "heldout_corpus").glob("shard_*.parquet"))
            for t in pq.read_table(f, columns=["text"]).column("text").to_pylist()]
    c["heldout prompt"] = sum(1 for t in held if PROMPT.match(t))
    for k, v in exp["shards"].items():
        check(f"shards {k}", c.get(k, 0), v)
    train_hashes = set()
    for e in m["train"]:
        train_hashes.update(h(t) for t in pq.read_table(mix / "train" / e["file"], columns=["text"]).column("text").to_pylist())
    check("held-out prompts found in training shards", sum(h(t) in train_hashes for t in held), 0)

    same = sum(m["sha256"].get(k) == v for k, v in exp["manifest"]["sha256"].items())
    print(f"(info) shard sha256 equal to the reference build: {same} of {len(exp['manifest']['sha256'])} "
          f"(reference written with pyarrow {exp['pyarrow']})")
    if bad:
        sys.exit(f"{len(bad)} check(s) failed: {', '.join(bad)}")
    print("all checks passed")


if __name__ == "__main__":
    main()
