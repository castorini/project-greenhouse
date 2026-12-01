"""Optional: build the CPT corpus caches with MS MARCO v2 read from a local copy of the official release.

`prepare_data.py configs/data.yaml --stage corpus` builds the same caches, but downloads MS MARCO v2 (about 20 GB)
through ir_datasets. This script runs prepare_data.py's own corpus stage for the named sources with one substitution:
msmarco-v2 is read from the 70 msmarco_passage_NN.gz files of msmarco_v2_passage.tar in a local directory. Each line
goes through ir_datasets' own `parse_msmarco_passage`, the record is the same (doc_id, "", text) that
prepare_data.read_source yields for ir_datasets sources, and the passage count is checked against the official
138,364,198. Everything else (format, 3,500-character pieces, hash buckets, deduplication, held-out draw, token counts)
is prepare_data.py's code, called unmodified. The caches go to the config's work_dir (work/ir), as prepare_data's do.

    python containment/build_corpus.py --msmarco-v2-dir DIR msmarco-v2
    python containment/build_corpus.py msmarco-v1 trec-covid nfcorpus fiqa scidocs scifact robust04 trec-news
"""
import argparse
import gzip
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # benchmaxxing/cpt
sys.path.insert(0, str(HERE))
import prepare_data as P  # noqa: E402

V2_DIR = None                                          # --msmarco-v2-dir
V2_FILES = 70
V2_PASSAGES = 138_364_198

_orig_read_source = P.read_source


def _local_v2(src, limit=0):
    from ir_datasets.datasets.msmarco_passage_v2 import parse_msmarco_passage
    files = sorted(Path(V2_DIR).glob("msmarco_passage_*.gz"))
    assert len(files) == V2_FILES, f"expected {V2_FILES} files under {V2_DIR}, found {len(files)}"
    n = 0
    for path in files:
        with gzip.open(path) as fh:
            for line in fh:
                doc = parse_msmarco_passage(line)
                yield doc.doc_id, getattr(doc, "title", "") or "", getattr(doc, "text", "") or ""
                n += 1
                if limit and n >= limit:
                    return
    if not limit:
        assert n == V2_PASSAGES, f"msmarco-v2: read {n:,} passages, expected {V2_PASSAGES:,}"
    P.log(f"msmarco-v2: read {n:,} passages from {len(files)} local files (official count {V2_PASSAGES:,})")


def read_source(src, limit=0):
    if V2_DIR and src.get("type") == "ir_datasets" and src.get("id") == "msmarco-passage-v2":
        return _local_v2(src, limit)
    return _orig_read_source(src, limit)


P.read_source = read_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--config", default=str(HERE / "configs" / "data.yaml"))
    ap.add_argument("--work-dir", default=None, help="default: the config's work_dir")
    ap.add_argument("--msmarco-v2-dir", default=None, help="local msmarco_v2_passage/ (else ir_datasets downloads it)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    global V2_DIR
    V2_DIR = a.msmarco_v2_dir
    cfg = P.load_config(a.config, [f"work_dir={a.work_dir}"] if a.work_dir else [])
    work = Path(a.work_dir) if a.work_dir else HERE / cfg["work_dir"]
    if a.limit:
        work = work / f"limit{a.limit}"
    specs = {s["name"]: s for s in P.enabled_sources(cfg)}
    unknown = set(a.sources) - set(specs)
    assert not unknown, f"unknown sources {sorted(unknown)}"
    counter = P.Counter(P.tokenizer_file(cfg))
    for name in a.sources:
        P.build_corpus_source(specs[name], cfg, counter, work, a.limit)


if __name__ == "__main__":
    main()
