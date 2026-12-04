# Perplexity before and after CPT

**Question.** Did continued pretraining (CPT) change the base models on the corpus text? After CPT the rerankers did
not improve, and most of the CPT text was not already in ClimbMix ([containment/README.md](../containment/README.md),
§1 and §4). This analysis measures each base model's perplexity before and after CPT at both sizes. It uses two kinds
of CPT pieces:
- **Trained:** pieces least likely to be in ClimbMix that CPT repeated most.
- **Held out:** pieces of the same corpora, chosen the same way, that CPT never trained on.

**Answer: yes.** At both sizes, CPT lowered the perplexity of the trained pieces by 12–44%, depending on the group, and
by the same relative amount at both sizes. Held-out pieces fell almost as much. A drop beyond the held-out pieces' is
clear only for MS MARCO v1.

## 1. Pieces

`select_pieces.py` starts from the containment audit's per-piece table and works per CPT group:

- **Most repeated.** Each group's highest repeat count in the CPT mix:
  - MS MARCO v1: twice, which covers 3.6M of its 8.8M pieces.
  - MS MARCO v2: once. It gets 0.13 of a pass, so no piece repeats.
  - BEIR: four times, for TREC-COVID, NFCorpus, FiQA, SciDocs and SciFact. Robust04 and TREC-News are trained once.
- **Not in ClimbMix.** No single ClimbMix document holds 50% or more of the piece, over all of ClimbMix (not only the
  shards the models trained on). The piece must also have at least 20 distinct 5-grams.
- **Least contained.** The bottom 10% of those by the share of the piece's 5-grams found anywhere in ClimbMix.
  MS MARCO v1 was trained as title + passage, so for it the share is the larger of the piece's and the passage alone's.
- **Trained sample.** 1,000 pieces per group, drawn at random from the bottom 10%; for BEIR, 200 per source.
- **Held out.** Every held-out piece of the same sources that passes the same filters and threshold. These are pieces
  the mix set aside and never trained on.

| Group | Times trained | Threshold: share of 5-grams anywhere in ClimbMix | Trained pieces (median share) | Held-out pieces (median share) |
|---|---:|---|---|---|
| MS MARCO v1 | 2 | 19.5% | 1,000 (12.5%) | 117 (14.0%) |
| MS MARCO v2 | 1 | 17.0% | 1,000 (10.7%) | 142 (11.7%) |
| BEIR | 4 | 21.5–28.5%, by source | 1,000 (20.2%) | 40 (17.0%): 27 TREC-COVID, 10 FiQA, 2 SciFact, 1 NFCorpus |

The scored text is the text as trained: with BOS, its token counts match the mix builder's for all 3,299 pieces.

## 2. Scoring

- **Models.** The base models and their CPT continuations, the checkpoints of the containment report's §1:
  - 3B: [`castorini/gaggle-nanochat-pretrained-climbmix-20260924`](https://huggingface.co/castorini/gaggle-nanochat-pretrained-climbmix-20260924),
    step 227,158.
  - 0.6B: [`castorini/gaggle-nanochat-0.6b-pretrained-climbmix-20261121`](https://huggingface.co/castorini/gaggle-nanochat-0.6b-pretrained-climbmix-20261121),
    step 229,067.
- **Input.** Each piece is scored as it was trained: `[BOS]` + its tokens, with the loss on every token after BOS. One
  piece goes through each forward pass, so there is no padding.
- **Code and hardware.** bf16, with nanochat as patched by [`pretrain/continue/`](../../../pretrain/continue/). All four
  models ran on one GPU (an RTX PRO 6000 Blackwell).
- **Perplexity.** exp(total NLL / total tokens) over a set of pieces. All four models share one tokenizer, so the
  per-token perplexities are comparable.

## 3. Results

**Perplexity per token, before and after CPT.**

| Group | Pieces | 3B, before | 3B, after | Change | 0.6B, before | 0.6B, after | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| MS MARCO v1, trained 2× | 1,000 | 18.46 | 10.42 | −44% | 24.12 | 13.77 | −43% |
| MS MARCO v1, held out | 117 | 15.74 | 10.08 | −36% | 20.52 | 13.23 | −36% |
| MS MARCO v2, trained 1× | 1,000 | 21.10 | 15.75 | −25% | 27.74 | 20.89 | −25% |
| MS MARCO v2, held out | 142 | 24.07 | 18.01 | −25% | 31.99 | 23.97 | −25% |
| BEIR, trained 4× | 1,000 | 9.70 | 8.42 | −13% | 12.53 | 11.03 | −12% |
| BEIR, held out | 40 | 9.29 | 8.32 | −10% | 12.73 | 11.19 | −12% |

- **Per piece.** The loss per token fell on 98–100% of trained pieces and on 92–98% of held-out pieces. The paired
  t-test of the per-piece change gives p < 10⁻⁵ for every row.
- **BEIR by source, trained.** FiQA −25% (3B) and −22% (0.6B); TREC-COVID −16% and −16%; SciDocs −13% and −10%;
  NFCorpus −10% and −8%; SciFact −9% and −8%.

**Trained minus held out.** This is the difference between the trained and held-out pieces in the mean per-piece
change in loss per token, in nats; negative means the trained pieces fell more. The p-values are from a Welch t-test.
For BEIR the comparison is made within a source, because the held-out pieces' sources differ from the trained
sample's. Only sources with at least 10 held-out pieces are included.

| Group | Pieces, trained / held out | 3B | p | 0.6B | p |
|---|---|---:|---:|---:|---:|
| MS MARCO v1 | 1,000 / 117 | −0.132 | 0.002 | −0.123 | 0.003 |
| MS MARCO v2 | 1,000 / 142 | −0.016 | 0.57 | −0.013 | 0.65 |
| BEIR: TREC-COVID | 200 / 27 | −0.023 | 0.55 | −0.012 | 0.70 |
| BEIR: FiQA | 200 / 10 | −0.119 | 0.006 | −0.057 | 0.17 |

## 4. Reading

- **CPT changed both base models on the corpus text.** Perplexity fell on nearly every piece, so the lack of a reranker
  gain did not come from CPT leaving the models unchanged on these corpora.
- **The two sizes moved by the same relative amount.** This holds even though CPT changed the 0.6B model's weights about
  ten times less than the 3B model's (containment report, §1).
- **Most of the drop is not specific to the trained pieces.** Held-out pieces of the same corpora fell almost as much.
- **A trained-only drop is clear for MS MARCO v1 (2×) only.** It is about 0.12–0.13 nats per token at both sizes. None
  is detected for MS MARCO v2 (1×). For BEIR (4×) the held-out pieces are too few to tell: there is no difference on
  TREC-COVID, and a larger drop on FiQA, with 10 held-out pieces.

## 5. Limits

- **Trained and held-out labels come from the plan.** Which pieces were trained, and how often, follows the plan's mix
  as rebuilt for the containment audit, because the CPT runs' own data manifests were not available. The before/after
  change does not depend on this, but the trained-versus-held-out comparison does. The effect would be largest for
  MS MARCO v2, whose trained pieces are a 13% sample of the corpus.
- **The held-out set is small.** It has 7,728 pieces in all, of which 299 pass the filters here. That is enough for
  MS MARCO but not for BEIR.
- **The pieces are the least contained.** Results for typical pieces may differ.

## 6. Files and how to run

| File | What it does |
|---|---|
| `select_pieces.py` | selects the pieces from the containment audit's outputs and the CPT caches; writes `work/analysis/pieces.parquet`, with the text, and `results/selection.json` |
| `ppl.py` | scores every piece under each model, one piece per forward pass, on one GPU; writes `work/analysis/nll.parquet` |
| `analyze.py` | the tables above; writes `results/` |
| `results/selection.json` | thresholds and counts per source |
| `results/pieces.csv` | every piece: source, row in the CPT cache, times trained, containment, tokens and summed NLL under each model; no text |
| `results/perplexity.csv` | perplexity before and after, per group, part and size, with BEIR per source |
| `results/trained_vs_heldout.csv` | the trained-minus-held-out table |

From `benchmaxxing/cpt/`, after the containment audit (`containment/README.md`, §5) and with the CPT checkpoints in
place:

```bash
python analysis/select_pieces.py              # the containment audit's environment
source ../../pretrain/continue/third_party/nanochat/.venv/bin/activate
NANOCHAT_ATTN=sdpa PYTHONPATH=../../pretrain/continue/third_party/nanochat python analysis/ppl.py \
  --model 3b_base=../../reranker/models/gaggle-nanochat-pretrained-climbmix-20260924 \
  --model 3b_cpt=work/nanochat_base/base_checkpoints/gaggle3b_ir_mix \
  --model 06b_base=../../reranker/models/gaggle-nanochat-0.6b-pretrained-climbmix-20261121 \
  --model 06b_cpt=work/nanochat_base/base_checkpoints/gaggle06b_ir_mix
python analysis/analyze.py                    # numpy, pandas, pyarrow, scipy
```

- **Run time.** Scoring takes about 4 minutes on one GPU and needs about 10 GB of host memory.
- **Text.** The selected pieces are MS MARCO and open BEIR corpora; neither Robust04 nor TREC-News is among them.
  Their text stays in the git-ignored `work/`, and the committed results hold only ids, counts and losses.
