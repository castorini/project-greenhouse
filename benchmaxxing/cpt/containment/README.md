# Was the CPT corpus already in ClimbMix?

A containment audit of the continued-pretraining (CPT) mix of [`benchmaxxing/cpt`](../), run on 2026-11-30.

**Question.** CPT on the raw evaluation corpora did not improve the reranker at either model size (§1). One possible
explanation is that the CPT text was already in ClimbMix, the pre-training corpus, so the models had seen it before.
This audit measures, for every piece of the CPT mix, how much of it a single ClimbMix document contains.

**Answer: mostly not.** 24.5% of the CPT training tokens are in pieces that one ClimbMix document from the 3B model's
training shards contains at least half of; 12.2% are at 90% or more and 6.3% are fully contained. The 0.6B model's
training shards give the same figures within 0.2 points. MS MARCO is the most contained (v1 39.8% of tokens at 50% or
more, v2 28.4%) and the BEIR group the least (5.3%; Robust04 0.4%, TREC-News 3.6%).

## 1. CPT did not help

Each base model was continued on the plan's mix ([PLAN.md](../PLAN.md)), then fine-tuned into a reranker exactly as its
baseline was: same config, seed and batches, with only the starting weights changed. Reranker scores are nDCG@10 over
the BM25 top 100; the rerankers trained after CPT are corpus-aware.

**Rerankers.**

| Model | DL mean, baseline | DL mean, after CPT | p | BEIR mean, baseline | BEIR mean, after CPT | p |
|---|---:|---:|---:|---:|---:|---:|
| 3B | 0.6400 ± 0.0014 | 0.6384 | 0.37 | 0.5441 ± 0.0014 | 0.5476 | 0.11 |
| 0.6B | 0.6338 | 0.6326 | 0.60 | 0.5334 | 0.5335 | 0.98 |

- **Baselines.** At 3B, the mean ± standard deviation of the paper's four runs of its run-1 recipe (run 1 is
  `castorini/gaggle-reranker-run1-20260926`). At 0.6B, the released reranker
  ([`castorini/gaggle-reranker-0.6b-20261122`](https://huggingface.co/castorini/gaggle-reranker-0.6b-20261122)), the
  only run of its recipe.
- **Tests.** At 3B, the CPT reranker is tested as one new run against the four (t-test, 3 degrees of freedom). At
  0.6B, with a single baseline run, the two rerankers are compared query by query (paired sign-flip test). No mean
  difference is significant, and every one is below the plan's noise threshold of 0.005.
- **Per collection.** At 3B, two of the twelve collections are above the four runs, TREC-News (+0.014, p = 0.017) and
  SciFact (+0.0065, p = 0.022), where 0.6 would be expected by chance (no multiple-comparison correction). At 0.6B, no
  collection moves by more than 0.0063 and none is significant (all p ≥ 0.19).

**Base models.** Both base models were evaluated before and after CPT with the same code: CORE (22 tasks, nanochat's
`base_eval`, every example) and MMLU (14,042 questions) and MMLU-Pro (12,032 questions) through lm-eval 0.4.9.

| Benchmark | 3B, before CPT | 3B, after CPT | p | 0.6B, before CPT | 0.6B, after CPT | p |
|---|---:|---:|---:|---:|---:|---:|
| CORE | 0.4502 | 0.4498 | 0.93 | 0.3326 | 0.3315 | 0.82 |
| MMLU | 0.4927 | 0.4899 | 0.64 | 0.3531 | 0.3365 | 0.003 |
| MMLU-Pro | 0.1776 | 0.1718 | 0.24 | 0.1243 | 0.1257 | 0.76 |

- **Tests.** CORE: paired t-test over the 22 tasks' centered accuracies. MMLU and MMLU-Pro: two-proportion z-test on
  accuracy. It ignores that both models answer the same questions, so its p-values are, if anything, too large. The
  CORE runs before and after CPT used different GPU models (3B: H200, then RTX 6000 Ada; 0.6B: H200, then RTX PRO
  6000 Blackwell).
- **Result.** The one significant change is the 0.6B model's MMLU, down 1.7 points. Its CORE and MMLU-Pro do not
  move, and neither does any 3B benchmark.

The two CPT runs also differ in how far they moved the weights: the relative L2 distance from the base model is 3–4%
for the 3B model and 0.32% for the 0.6B model, about ten times less.

## 2. What is measured

- **The CPT mix.** Rebuilt with `../prepare_data.py`'s own planning code and seed from `../configs/data.yaml`, so the
  pieces, and how many times each is trained, follow the plan exactly: 26,881,332 trained pieces in three groups of
  1,090,482,648 tokens (MS MARCO v2 at 0.133 of a pass), plus 7,728 held-out pieces that were never trained. The CPT
  run's own data manifest was not available, so the audit assumes the run used the plan's defaults.
- **A piece** is one training document of the mix: `title\n\ntext`, with documents over 3,500 characters split.
- **MS MARCO v1 titles.** v1 was trained as `title\n\npassage`: `configs/data.yaml` gives the source no title field,
  but `prepare_data.py`'s JSON-lines reader falls back to a field named `title`, which the Tevatron corpus has. A title
  that is not next to the passage in a ClimbMix document lowers the passage's score, so v1 is also audited with the
  title removed, in a separate row that is not part of the totals.
- **Word 5-grams.** Lowercase the text; every run of characters other than a–z and 0–9 separates two words; every five
  consecutive words form a 5-gram. A text is reduced to its *set* of distinct 5-grams (a 100-word passage has 96).
- **Hashing.** Each word is hashed with xxh64 (64 bits), and a 5-gram's hash is the splitmix64 finalizer of
  Σ h(wᵢ)·P^(4−i) mod 2^64, with P = 0x100000001B3. This is the hashing used to deduplicate ClimbMix, applied
  unchanged to both sides.
- **Containment** of piece u in ClimbMix document d: C(u, d) = |S(u) ∩ S(d)| / |S(u)|, the share of the piece's
  5-grams found in that one document. Extra text in the document does not lower it, and order is not required (§4
  checks which pieces are unbroken copies). A piece's score is its highest containment over all 553,240,576 ClimbMix
  documents: exact from 50% up, reported as "below 50%" otherwise.
- **The shards each model saw**, from the data-loader state saved with the released checkpoints: shards 0–5,948 for
  the 3B model and 0–6,028 for the 0.6B model, out of 6,543. The shard each loader stopped in is counted as unseen;
  shard 6,542 is ClimbMix's validation shard.

## 3. The algorithm

ClimbMix's text is read once; after that, everything compares 64-bit numbers. Each piece keeps its **full** 5-gram
set, which the exact count needs. Only its lookup **keys** are its rarest 5-grams, and because rarity is measured in
ClimbMix, ClimbMix is scanned before the keys are chosen.

1. **The CPT table** (`ct1_cpt_units.py`). The distinct 5-gram hashes of all pieces form one sorted table, **G**:
   1.35B numbers, 10.8 GB. Each piece is stored as the sorted list of its 5-grams' positions in G (2.28B in all).
2. **One pass over ClimbMix** (`ct2_cm_hits.py`). Every document is reduced to its 5-gram hashes with the same function,
   and each hash is looked up in G (a table over the hash's top 28 bits jumps to a short slice of G). Only the hashes
   found in G are kept, as the document's sorted list of positions in G: its **hits**. Dropping the rest loses nothing,
   since a 5-gram that is in no CPT piece cannot count toward any piece.
   - Summed over all documents, ClimbMix has 267B 5-grams (a 5-gram in 1,000 documents counts 1,000 times). 45B of
     them (17%) are hits. Most are common phrases such as "one of the most", so this share is not containment.
   - Stored as 4-byte positions, the hits take 171 GB. This is the only time ClimbMix's text is read, apart from the
     contiguity check, which reopens each piece's best document.
3. **Rarity** (`ct2b_df.py`). From the hits, the number of ClimbMix documents that contain each CPT 5-gram. 568M of the
   1.35B occur in at least one document.
4. **Keys and index** (`ct3_join.py --stage index`). A piece with n 5-grams takes its **⌊n/2⌋ + 1 rarest** as keys;
   a piece with 96 5-grams, for example, takes its 49 rarest. The index maps each key to the pieces that use it (344M
   entries). Keys found in no ClimbMix document are left out, since they can match nothing. A piece none of whose keys
   occur in ClimbMix is below 50% in every document: 15.0M of the 35.7M audited pieces are settled this way.
5. **The join, document by document** (`ct3_join.py --stage join`). Walk the document's hits and look each one up in
   the index; every piece reached becomes a **candidate**, once per document. For each candidate, count the exact
   overlap by merging the piece's full sorted list with the document's sorted hits (both are positions in G, so this
   is one linear pass), and record the piece, document and count if the count reaches n − ⌊n/2⌋, that is, 50%. Over
   ClimbMix this made 10.6B candidates and recorded 1.17B pairs, in 20 minutes on 16 cores, where comparing every piece
   with every document would take 2 × 10^16 comparisons.
6. **The best document** (`ct4_reduce.py`). A piece's score is its highest count / n over its recorded pairs, computed
   three times: over all shards, the 3B model's shards and the 0.6B model's shards. `ct5_contiguous.py` then checks
   whether each piece at 90% or more is one unbroken copy in that document.

**Why the result is exact.**
- **Counting against the hits is counting against the document.** Every 5-gram of a piece is in G, so every 5-gram the
  piece shares with a document survives step 2.
- **No document at 50% or more is missed.** Such a document lacks at most ⌊n/2⌋ of the piece's 5-grams, so it cannot
  lack all ⌊n/2⌋ + 1 keys: it holds at least one and becomes a candidate. For n = 10 there are 6 keys; a document
  needs 5 of the 10 5-grams, so it lacks at most 5 of them and holds at least one key.
- **Choosing the rarest keys only changes the cost.** Any ⌊n/2⌋ + 1 of a piece's 5-grams would find the same pairs,
  but a common key, found in millions of documents, would make all of them candidates; a rare key makes a handful.
- **Hash collisions are negligible.** 1.35B CPT hashes against 267B document 5-grams give about 20 chance matches,
  against 45B real ones.

**Checks.**
- **A planted corpus** (458 pieces, all three views) matches a brute-force reference (`test_ct_synthetic.py`).
- **Real data** (`verify_ct_real.py`). 900 pieces were recounted against all 252,928 documents of three ClimbMix shards
  from raw word tuples, with no hashing, no table and no keys. They were 300 random pieces, 300 that the join paired
  with these shards, and 300 near misses (80% or more of their 5-grams somewhere in ClimbMix, but no document at 50%).
  The recount found the same 979 pairs with the same counts: **no differences**.

**Reusing it for another CPT corpus.** The hits are positions in *this* corpus's table, and ClimbMix's own 5-gram
hashes are not stored (267B × 8 bytes ≈ 2.1 TB). A different CPT corpus therefore needs step 2 again (about 7 hours on
16 cores, reading ClimbMix's 600 GB of text), unless all its pieces are among the 35.7M audited here. In that case the
saved hits could be remapped to its table (not implemented) and only steps 3–6 rerun. Several candidate corpora can
share one pass by using the union of their 5-grams as G.

## 4. Results

The share of CPT training pieces whose best ClimbMix document, among the 3B model's training shards, contains them at
each level. The columns are cumulative; the last one weights each piece by its tokens times the number of times it was
trained in the CPT run.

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

- **By tokens.** Across the mix, 6.3% of the CPT training tokens are fully contained, 12.2% at 90% or more and 24.5% at
  50% or more. The shares of pieces are higher because almost all contained pieces are short MS MARCO passages.
- **Other views.** The 0.6B model's training shards change every figure by at most 0.2 points. Counting all of
  ClimbMix, including the shards neither model trained on, adds 0.7 points to the mix's token share at 50% or more, and
  at most 1.4 points to any figure (NFCorpus).
- **Held-out pieces**, never trained, score like the trained ones: within 1.0 point at 50% or more in each of the four
  sources with over 1,000 held-out pieces.
- **Contiguous copies.** Of the mix's 3,025,433 fully contained pieces, 99.4% occur in their document as one unbroken
  run of words, and 45.4% match character for character, apart from case and spacing; the other 0.6% have every 5-gram
  in the document, but not in one run. Pieces at 90–99% cannot be whole copies, since a whole copy would score 100%.
- **Spread over many documents.** Allowing any number of documents from the 3B model's shards, 50.3% of a piece's
  5-grams occur somewhere in ClimbMix (token-weighted mean).

**Reading.** Most of the CPT text was new to both models: 75.5% of the CPT training tokens are in pieces that no single
ClimbMix document contains even half of. Prior exposure in pre-training therefore accounts for at most about a quarter
of the CPT data and is not, on its own, the reason CPT did not help. This audit does not show what the reason is.

## 5. Files and how to run

| File | What it does | Time |
|---|---|---|
| `ct0_manifest.py` | lists ClimbMix's shards and their row counts | seconds |
| `ct1_cpt_units.py` | step 1: the mix's pieces and the CPT table G | 30 min |
| `ct2_cm_hits.py` | step 2: the pass over ClimbMix | 7 h on 16 cores |
| `ct2b_df.py` | step 3: rarity | 2.5 h (one process) |
| `ct3_join.py` | steps 4–5: keys and index (`--stage index`), then the join (`--stage join`) | 40 min |
| `ct4_reduce.py` | step 6: each piece's best document; the per-source tables | 35 min |
| `ct5_contiguous.py` | the contiguity check | 1.5 h |
| `verify_ct_real.py` | the recount on three real shards | 5 min |
| `test_ct_synthetic.py` | the end-to-end test on a planted corpus | 1 min |
| `cm_common.py`, `ct_common.py` | hashing, the ClimbMix manifest, lookup, index and join kernels | |
| `build_corpus.py` | optional: the CPT caches with MS MARCO v2 read from a local copy instead of downloaded | |
| `results/` | the per-source tables for each view (`summary_3b.csv`, `summary_06b.csv`, `summary_all.csv`), the contiguity counts (`contiguous_summary.csv`) and run statistics | |

From `benchmaxxing/cpt/`, with the data-preparation environment of the [README](../README.md) plus `requirements.txt`:

```bash
python prepare_data.py configs/data.yaml --stage corpus      # the CPT caches, as for the CPT run
python containment/ct0_manifest.py --climbmix-dir /path/to/climbmix-400b-shuffle
python containment/ct1_cpt_units.py
python containment/ct2_cm_hits.py
python containment/ct2b_df.py
python containment/ct3_join.py --stage index
python containment/ct3_join.py --stage join
python containment/ct4_reduce.py
python containment/ct5_contiguous.py
python containment/verify_ct_real.py
```

The audit writes about 220 GB to `work/containment/` (git-ignored); its workers share the 10.8 GB table through memory
mapping. Steps 1, 2 and 5 resume where they stopped. The CPT caches in `work/ir/` hold Robust04 and TREC-News text,
which is licensed and must stay private; the audit's outputs hold only hashes, counts and document ids.
