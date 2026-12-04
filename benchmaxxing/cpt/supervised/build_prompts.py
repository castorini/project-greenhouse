"""CPT documents in the reranker's own prompt format, from the RLHN-680K queries that are not in RLHN-250K.

Each document is the reranker's input followed by its answer, as the fine-tuned reranker reads it
(reranker/src/prompt_builder_nc.py, prompt "nochat"; nanochat's data loader prepends <|bos|>):

    Query: {query}
    Passage: {passage}
    Relevant: true          (a positive; "false" for a negative)

- Queries: RLHN-680K rows whose (subset, query_id) and whose normalised query text are both absent from RLHN-250K, the
  fine-tuning set.
- Balanced: per query, all its positives and as many negatives drawn at random from its hard negatives. A query with
  fewer negatives than positives keeps that many positives, drawn at random; one with no positive or no negative is
  skipped.
- Truncation as in fine-tuning: the query to 128 tokens and the passage to 512, cut at a token boundary.

Writes a JSON-lines source for ../prepare_data.py (configs/data.yaml), gzipped byte for byte reproducibly, and its
statistics next to it.

    python supervised/build_prompts.py        # from benchmaxxing/cpt/
"""

import argparse
import gzip
import io
import json
import os
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

CPT = Path(__file__).resolve().parent.parent
DATA = CPT.parent.parent / "reranker" / "data"
TOKENIZER = {"repo": "castorini/gaggle-nanochat-pretrained-climbmix-20260924", "file": "tokenizer.json"}


def norm(q):
    return " ".join(q.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlhn680k", default=str(DATA / "rlhn680k_prepared_climbmix_lens" / "train.parquet"))
    ap.add_argument("--rlhn250k", default=str(DATA / "rlhn250k_prepared_climbmix_lens" / "train.parquet"))
    ap.add_argument("--out", default=str(CPT / "work" / "rlhn" / "rlhn_prompts.jsonl.gz"))
    ap.add_argument("--max-query-len", type=int, default=128)
    ap.add_argument("--max-doc-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(TOKENIZER["repo"], TOKENIZER["file"]))

    def cut(text, n):
        enc = tok.encode(text, add_special_tokens=False)
        return text if len(enc.ids) <= n else text[:enc.offsets[n - 1][1]]

    old = pq.read_table(args.rlhn250k, columns=["subset", "query_id", "query"]).to_pydict()
    old_ids = set(zip(old["subset"], old["query_id"]))
    old_q = {norm(q) for q in old["query"]}
    rng = random.Random(args.seed)
    stats = Counter()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    # gzip with no file name and mtime 0, so the same content gives the same bytes
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8") as out:
        pf = pq.ParquetFile(args.rlhn680k)
        for batch in pf.iter_batches(columns=["subset", "query_id", "query", "pos_texts", "neg_texts"],
                                     batch_size=4096):
            d = batch.to_pydict()
            for s, qid, q, pos, neg in zip(d["subset"], d["query_id"], d["query"], d["pos_texts"], d["neg_texts"]):
                stats["rows_680k"] += 1
                if (s, qid) in old_ids or norm(q) in old_q:
                    continue
                k = min(len(pos), len(neg))
                if k == 0:
                    stats["skipped_no_pos_or_neg"] += 1
                    continue
                stats["queries"] += 1
                stats[f"queries:{s}"] += 1
                pos = rng.sample(pos, k) if len(pos) > k else pos
                neg = rng.sample(neg, k)
                qt = cut(q.strip(), args.max_query_len)
                for label, texts in (("true", pos), ("false", neg)):
                    for i, p in enumerate(texts):
                        doc = f"Query: {qt}\nPassage: {cut(p.strip(), args.max_doc_len)}\nRelevant: {label}"
                        out.write(json.dumps({"_id": f"{s}:{qid}:{label}:{i}", "text": doc}) + "\n")
                        stats[f"docs:{label}"] += 1
                        stats[f"docs:{s}:{label}"] += 1
    os.replace(tmp, args.out)
    stats = dict(sorted(stats.items()))
    with open(args.out.replace(".jsonl.gz", ".stats.json"), "w") as fh:
        json.dump({"seed": args.seed, "max_query_len": args.max_query_len, "max_doc_len": args.max_doc_len,
                   **stats}, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
