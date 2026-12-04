"""CPT documents in the reranker's own prompt format, from the RLHN-680K queries that are not in RLHN-250K.

Each document is the reranker's input followed by its answer, as the fine-tuned reranker reads it
(reranker/src/prompt_builder_nc.py, prompt "nochat"; nanochat's data loader prepends <|bos|>):

    Query: {query}
    Passage: {passage}
    Relevant: true          (a positive; "false" for a negative)

- Queries: RLHN-680K rows whose (subset, query_id) and whose normalised query text are both absent from RLHN-250K, the
  fine-tuning set. A query with no positive or no negative is skipped.
- Trues: every positive of every query. configs/data.yaml trains them for 4 passes.
- Falses: per query, 4 negatives per positive (--neg-per-pos), drawn at random from its hard negatives, or all of them
  if it has fewer. Each is trained once, so a query's falses roughly match its trues as trained.
- Truncation as in fine-tuning: the query to 128 tokens and the passage to 512, cut at a token boundary.

Writes two JSON-lines sources for ../prepare_data.py (configs/data.yaml), rlhn_true.jsonl.gz and rlhn_false.jsonl.gz,
gzipped byte for byte reproducibly, and their statistics in rlhn_prompts.stats.json.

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


def gz_writer(path):
    """A text writer whose gzip has no file name and mtime 0, so the same content gives the same bytes."""
    raw = open(path, "wb")
    gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    return raw, io.TextIOWrapper(gz, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlhn680k", default=str(DATA / "rlhn680k_prepared_climbmix_lens" / "train.parquet"))
    ap.add_argument("--rlhn250k", default=str(DATA / "rlhn250k_prepared_climbmix_lens" / "train.parquet"))
    ap.add_argument("--out-dir", default=str(CPT / "work" / "rlhn"))
    ap.add_argument("--neg-per-pos", type=int, default=4)
    ap.add_argument("--max-query-len", type=int, default=128)
    ap.add_argument("--max-doc-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(TOKENIZER["repo"], TOKENIZER["file"]))

    def cut(texts, n):
        """Each text cut to its first n tokens, at a token boundary."""
        return [t if len(e.ids) <= n else t[:e.offsets[n - 1][1]]
                for t, e in zip(texts, tok.encode_batch(texts, add_special_tokens=False))]

    old = pq.read_table(args.rlhn250k, columns=["subset", "query_id", "query"]).to_pydict()
    old_ids = set(zip(old["subset"], old["query_id"]))
    old_q = {norm(q) for q in old["query"]}
    rng = random.Random(args.seed)
    stats = Counter()
    os.makedirs(args.out_dir, exist_ok=True)
    paths = {lab: os.path.join(args.out_dir, f"rlhn_{lab}.jsonl.gz") for lab in ("true", "false")}
    files = {lab: gz_writer(p + ".tmp") for lab, p in paths.items()}
    pf = pq.ParquetFile(args.rlhn680k)
    for batch in pf.iter_batches(columns=["subset", "query_id", "query", "pos_texts", "neg_texts"], batch_size=4096):
        d = batch.to_pydict()
        rows = []                                    # (subset, query_id, query, label, passages)
        for s, qid, q, pos, neg in zip(d["subset"], d["query_id"], d["query"], d["pos_texts"], d["neg_texts"]):
            stats["rows_680k"] += 1
            if (s, qid) in old_ids or norm(q) in old_q:
                continue
            if not pos or not neg:
                stats["skipped_no_pos_or_neg"] += 1
                continue
            stats["queries"] += 1
            stats[f"queries:{s}"] += 1
            neg = rng.sample(neg, min(len(neg), args.neg_per_pos * len(pos)))
            rows += [(s, qid, q, "true", pos), (s, qid, q, "false", neg)]
        queries = cut([r[2].strip() for r in rows], args.max_query_len)
        passages = cut([p.strip() for r in rows for p in r[4]], args.max_doc_len)
        j = 0
        for (s, qid, _, label, texts), qt in zip(rows, queries):
            out = files[label][1]
            for i in range(len(texts)):
                doc = f"Query: {qt}\nPassage: {passages[j]}\nRelevant: {label}"
                out.write(json.dumps({"_id": f"{s}:{qid}:{label}:{i}", "text": doc}) + "\n")
                j += 1
                stats[f"docs:{label}"] += 1
                stats[f"docs:{s}:{label}"] += 1
    for lab, (raw, out) in files.items():
        out.close()
        raw.close()
        os.replace(paths[lab] + ".tmp", paths[lab])
    stats = dict(sorted(stats.items()))
    with open(os.path.join(args.out_dir, "rlhn_prompts.stats.json"), "w") as fh:
        json.dump({"seed": args.seed, "neg_per_pos": args.neg_per_pos, "max_query_len": args.max_query_len,
                   "max_doc_len": args.max_doc_len, **stats}, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
