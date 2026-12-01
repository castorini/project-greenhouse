# Was the CPT corpus already in ClimbMix? (2026-11-30)

**Question.** Continued pretraining (CPT) on the evaluation corpora did not improve the reranker at either model size
(§1). One explanation would be that the CPT text was already in ClimbMix, the pre-training corpus, so the models had
seen it. This audit measures, for every piece of the CPT mix, how much of it a single ClimbMix document contains.

**Answer: mostly not.** Of the CPT training tokens, **24.5%** are in pieces at least half contained in one ClimbMix
document from a shard the 3B model trained on; **12.2%** at 90% or more, **6.3%** fully. MS MARCO is the most contained
(v1 39.8% of tokens at ≥ 50%, v2 28.4%), the BEIR group the least (5.3%; Robust04 0.4%, TREC-News 3.6%).

## 1. CPT did not help the reranker

The CPT runs follow [PLAN.md](PLAN.md); each reranker is trained with its baseline's config, seed and exact batches,
and every number after CPT is **corpus-aware** (nDCG@10, BM25 top-100).

| Model | Reranker | DL mean | BEIR mean | Test |
|---|---|---:|---:|---|
| 3B | the paper's four runs of the run-1 recipe | 0.6400 ± 0.0014 | 0.5441 ± 0.0014 | |
| 3B | after CPT | 0.6384 | 0.5476 | new observation vs. the four runs (t, 3 df): DL p = 0.37, BEIR p = 0.11 |
| 0.6B | released (`castorini/gaggle-reranker-0.6b-20261122`) | 0.6338 | 0.5334 | |
| 0.6B | after CPT | 0.6326 | 0.5335 | paired per query (sign flip): DL p = 0.60, BEIR p = 0.98 |

- **Both means are noise at both sizes**, also by the plan's rule (a difference under 0.005 on a mean is noise).
- **Per collection:** at 3B, TREC-News (+0.014, p = 0.017) and SciFact (+0.0065, p = 0.022) are above the four runs;
  2 of 12 tests at p < 0.05, where 0.6 are expected by chance, uncorrected. At 0.6B none is (all p ≥ 0.19; every
  |difference| ≤ 0.0063).
- **The 3B base model did not change:** CORE 0.4502 → 0.4498 (p = 0.93), MMLU 0.4927 → 0.4899 (p = 0.64), MMLU-Pro
  0.1776 → 0.1718 (p = 0.24).
- **Caveat:** the 0.6B CPT moved the weights about ten times less than the 3B CPT (relative L2 0.32% vs. 3–4%).

## 2. How containment is measured

- **Pieces.** The mix is rebuilt from this folder's `prepare_data.py` and `configs/data.yaml` with its own planning
  functions and seed: **26,881,332 trained pieces** (3 groups × 1,090,482,648 tokens; MS MARCO v2 at 0.133 of a pass)
  and 7,728 held-out ones. A piece is one training document: `title\n\ntext`, cut at 3,500 characters. MS MARCO v1
  was trained as `title\n\npassage`: `configs/data.yaml` names no title field, but `prepare_data.py`'s JSON-lines reader
  falls back to a `title` field, which the Tevatron corpus has. So v1 is also audited without it (own row, not in totals).
- **Word 5-grams.** Lowercase the text; every run of characters other than a–z and 0–9 separates words; every 5
  consecutive words form a 5-gram. Each text is reduced to its *set* of distinct 5-grams (a 100-word passage has 96).
- **Hashing.** Each word is hashed with xxh64 (64 bits); a 5-gram's hash is the splitmix64 finalizer of
  Σ h(wᵢ)·P^(4−i) mod 2^64, P = 0x100000001B3 — the function used to deduplicate ClimbMix, applied to both sides. With
  1.35B distinct CPT 5-grams against 267B (document, 5-gram) pairs in ClimbMix, about 20 chance collisions are
  expected, against 45 billion real matches.
- **Containment** of piece u in ClimbMix document d: C(u, d) = |S(u) ∩ S(d)| / |S(u)|, the share of the piece's
  5-grams found in that one document. Extra text in d does not lower it; order is not required (§3 checks contiguity).
  A piece's score is its maximum over all 553,240,576 ClimbMix documents, exact at or above 50%, else "< 50%".
- **Narrowing the search to the rarest 5-grams (prefix filter).** First count, for every CPT 5-gram, how many ClimbMix
  documents contain it. A document holding ≥ 50% of a piece's n 5-grams misses at most ⌊n/2⌋ of them, so it must
  contain at least one of *any* ⌊n/2⌋ + 1 of them. Each piece is therefore indexed only under its **⌊n/2⌋ + 1 rarest
  5-grams** (in the fewest ClimbMix documents; a 96-gram piece under its 49 rarest). Only documents containing one of
  those become candidates, and each candidate's overlap is counted exactly by merging the two sorted 5-gram lists.
  No document at ≥ 50% can be missed. This made 10.6B candidate checks instead of 2 × 10^16 piece–document pairs; 15.0M
  of the 35.7M audited pieces needed none, because their rarest ⌊n/2⌋ + 1 5-grams occur nowhere in ClimbMix.
- **Shards each model saw**, from the data-loader state of the released checkpoints: 3B shards 0–5,948, 0.6B 0–6,028,
  of 6,543 (the boundary shard counted as unseen; 6,542 is the validation shard).
- **Checks.** A planted corpus (458 pieces, all three views) matches a brute-force reference. On real data, 900 pieces
  (random; paired by the join; and near misses, ≥ 80% of 5-grams somewhere in ClimbMix but no document at 50%) were
  recounted against all 252,928 documents of three shards with raw word tuples, no hashing and no filter: 979 pairs,
  **0 differences**.

## 3. Results

Share of CPT training pieces whose best ClimbMix document (in a shard the 3B trained on) contains them at each level.
Cumulative columns; the last column weights by tokens × times trained in the CPT run.

| Source | Pieces trained | 100% | ≥ 90% | ≥ 50% | ≥ 50%, CPT tokens |
|---|---:|---:|---:|---:|---:|
| MS MARCO v1 (title + passage, as trained) | 8,838,616 | 5.3% | 17.8% | 41.1% | 39.8% |
| MS MARCO v1, passage only | 8,838,616 | 16.9% | 23.6% | 42.2% | 40.9% |
| MS MARCO v2 | 16,178,487 | 15.7% | 18.3% | 29.6% | 28.4% |
| TREC-COVID | 170,877 | 5.5% | 14.4% | 21.3% | 17.1% |
| NFCorpus | 3,607 | 1.5% | 26.5% | 38.5% | 36.5% |
| FiQA | 58,236 | 2.3% | 3.0% | 4.6% | 5.7% |
| SciDocs | 25,977 | 1.5% | 13.9% | 21.5% | 19.7% |
| SciFact | 5,207 | 1.0% | 17.3% | 23.9% | 21.0% |
| Robust04 | 737,180 | 0.1% | 0.2% | 0.4% | 0.4% |
| TREC-News | 863,145 | 0.4% | 1.7% | 3.9% | 3.6% |
| **CPT mix** (v1 as trained) | **26,881,332** | **11.3%** | **17.0%** | **31.6%** | **24.5%** |

- **CPT tokens, whole mix:** 6.3% fully contained, 12.2% at ≥ 90%, 24.5% at ≥ 50%. Pieces count higher than tokens
  because the contained pieces are mostly short MS MARCO passages.
- **The 0.6B's shards** give numbers within 0.2 points of these. All of ClimbMix, seen or not, adds 0.7 points to the
  mix's tokens at ≥ 50% (at most 1.4 points, on NFCorpus).
- **Held-out pieces** (never trained) score like trained ones: within 1.0 point at ≥ 50% in the four sources with over
  1,000 of them.
- **Contiguous copies.** Of the mix's 3,025,433 fully contained pieces, 99.4% occur in their document as one unbroken
  run of words (45.4% character for character, up to case and spacing); 0.6% have every 5-gram there but scattered.
  Pieces at 90–99% are, by definition, not whole copies: an unbroken copy would score 100%.
- **Union:** across *any* number of documents in the 3B's shards, 50.3% of a piece's 5-grams occur somewhere
  (token-weighted).

**Reading.** Most of the CPT text was new to both models: 75.5% of the CPT training tokens are in pieces no single
ClimbMix document contains even half of. Prior exposure accounts for at most about a quarter of the CPT data, so it is
not, on its own, why CPT did not help; this audit does not say what is.

## 4. Code and reproduction

[`containment/`](containment/) holds the audit; per-source tables and run statistics are in
[`containment/results/`](containment/results/). From this folder, with `containment/requirements.txt`:

```bash
python prepare_data.py configs/data.yaml --stage corpus           # CPT caches (or containment/build_corpus.py)
python containment/ct0_manifest.py --climbmix-dir /path/to/climbmix-400b-shuffle
python containment/ct1_cpt_units.py        # pieces of the mix + their 5-gram tables       (~30 min, 21 GB)
python containment/ct2_cm_hits.py          # one pass over ClimbMix: 5-grams shared with the CPT set (~7 h on 16 cores, 171 GB)
python containment/ct2b_df.py              # ClimbMix document frequency of every CPT 5-gram  (~2.5 h)
python containment/ct3_join.py --stage index && python containment/ct3_join.py --stage join   # prefix filter + exact join (~40 min)
python containment/ct4_reduce.py           # per-piece best document, per-source tables    (~35 min)
python containment/ct5_contiguous.py       # contiguous-copy check of pieces at >= 90%      (~1.5 h)
python containment/verify_ct_real.py       # recount on three real shards, no hashing
python containment/test_ct_synthetic.py    # CPU test on a planted corpus (about a minute)
```

Stages 1–3 resume where they stopped. The CPT caches in `work/ir/` hold Robust04 and TREC-News text and stay private,
as for `prepare_data.py`; the audit's outputs (`work/containment/`, git-ignored, and `containment/results/`) hold only
hashes, counts and document ids.
