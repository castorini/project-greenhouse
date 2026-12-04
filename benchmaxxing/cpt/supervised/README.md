# Supervised CPT: the reranker's prompts as CPT data

## Why this experiment

The first CPT ([`../README.md`](../README.md)) continued the base models on the raw text of the evaluation corpora.
That CPT changed the base models: their perplexity on the corpus text fell by 12–44% ([`../analysis/`](../analysis/)).
Yet the rerankers fine-tuned from them did not improve, at either size ([`../containment/README.md`](../containment/README.md),
§1).

This experiment keeps the same recipe but replaces the corpus text with labelled relevance examples. Each example is
written in the reranker's own input format and followed by its answer, so CPT trains the task the reranker is later
fine-tuned for.

This folder is a self-contained handoff. Build and check the data (§3), train both base models (§4), evaluate them
(§5), fine-tune and evaluate their rerankers (§6), and send back what §7 lists. Run every command from
`benchmaxxing/cpt/` unless it says otherwise; paths in the configs are relative to that folder.

## 1. The data

**Queries.** These are the RLHN-680K queries that are not in RLHN-250K, the reranker's fine-tuning set. A query is
excluded if 250K contains its `(subset, query_id)` or its query text (lowercased, whitespace collapsed). That leaves
401,984 queries:
- MS MARCO: 319,772;
- HotpotQA: 54,408;
- NQ: 27,804.

Every other RLHN-680K subset is already entirely in RLHN-250K.

**Balance.** Each query contributes all its positives and the same number of negatives, drawn at random (seed 17)
from its RLHN hard negatives. That gives 1,106,089 positives and 1,106,089 negatives.

**Format.** Each document is exactly the input of the paper's rerankers (prompt `nochat` in
[`reranker/src/prompt_builder_nc.py`](../../../reranker/src/prompt_builder_nc.py)) followed by the answer:

```
Query: {query}
Passage: {passage}
Relevant: true
```

- **Answer.** `true` for a positive, `false` for a negative. The reranker's score is logit(" true") − logit(" false")
  read after `Relevant:`.
- **Nothing else.** nanochat's loader prepends `<|bos|>`. There is no instruction, no chat markers and no thinking
  section, because the reranker's prompt has none.
- **Passage text.** RLHN's text as fine-tuning reads it: `title\ntext` when there is a title. Passages are not
  cleaned, so web-page residue such as "Contents: … › Technology ›" stays.
- **Truncation.** The query is cut to 128 tokens and the passage to 512, the fine-tuning limits, at a token boundary.
- **Loss.** The trainer's ordinary next-token loss on every token. The trainer is not changed.
- **Tokenization.** The reranker tokenizes the prompt in pieces, while the trainer tokenizes each document whole. A
  word right after `Query: ` or `Passage: ` can therefore split differently. The answer token is the same.

**The mix** (`configs/data.yaml`). This is `../configs/data.yaml` with its corpus replaced by this one source:

| | |
|---|---|
| prompt documents trained | 2,209,566 (612 exact duplicates dropped, 2,000 held out) |
| prompt tokens | 251,264,029 |
| ClimbMix replay tokens | 83,759,376 (25% of training tokens, as in the corpus CPT; 2 shards) |
| training tokens | 335,023,405, in 4 shards plus nanochat's validation shard |
| one pass | 303 steps of 2^20 tokens (the corpus CPT: 3,960) |

- **Same as `../configs/data.yaml`:** the seed, held-out rules and shard layout.
- **No splitting.** Documents are never split, so every prompt arrives whole.

**What the data contains.** It uses only RLHN training queries with their judged passages (MS MARCO, HotpotQA and NQ),
plus ClimbMix. It contains no evaluation queries or judgements, and no BEIR corpus text. The MS MARCO passages come
from the MS MARCO v1 collection, which is the DL19/DL20 corpus; the fine-tuning data uses the same collection.

## 2. Set up

As in [`../README.md`](../README.md) §1:
- the data environment (`.venv-data`);
- the trainer and its environment (`pretrain/continue/setup.sh --env`);
- the base model you will train (`fetch_models.sh gaggle` and/or `gaggle-0.6b`).

You also need the two RLHN files, from the repository root:

```bash
(cd reranker && bash data_prep/prepare_data.sh rlhn250k rlhn680k)
```

Both must report `matches the paper's file`. The builder reads
`reranker/data/rlhn{250,680}k_prepared_climbmix_lens/train.parquet`.

## 3. Build and check the data

```bash
.venv-data/bin/python supervised/build_prompts.py                    # -> work/rlhn/rlhn_prompts.jsonl.gz
.venv-data/bin/python prepare_data.py supervised/configs/data.yaml   # -> data/rlhn_mix
.venv-data/bin/python supervised/check_mix.py                        # must end with "all checks passed"
```

- **`build_prompts.py`** takes about 20 minutes on one CPU and writes about 340 MB. It also writes
  `work/rlhn/rlhn_prompts.stats.json`.
- **`prepare_data.py`** takes about 5 minutes. It downloads two ClimbMix shards for the replay and writes
  `data/rlhn_mix/`: `train/`, `heldout_corpus/` (the 2,000 held-out prompts), `seen_corpus/`, `heldout_replay/` and
  `manifest.json`. At the end it prints `num-iterations: 303`.
- **`check_mix.py`** compares the build with [`expected.json`](expected.json), the reference build. It checks:
  - every count;
  - the SHA-256 of the prompt file's uncompressed content;
  - the manifest's totals;
  - that every prompt document in the training shards is whole and labelled, and that the labels are balanced
    (1,104,483 true and 1,105,083 false after deduplication and the held-out split);
  - that no held-out prompt was trained on.

  It also reports whether the shard SHA-256s match the reference build. They do only with the same pyarrow version,
  26.0.1. If a check fails, stop and report it; do not train on a mix that differs.

## 4. Train

`configs/train.yaml` (3B) and `configs/train_0.6b.yaml` (0.6B) are the corpus-CPT configs with six lines changed, each
marked `CHANGED`:
- the data directory (`data/rlhn_mix/train`);
- the model tag;
- `num-iterations: 303`, one pass;
- `warmup-steps: 3`, which keeps the corpus CPT's 1% warmup;
- `eval-every: 50` and `save-every: 100`, to suit the shorter run.

Everything else is as in the corpus CPT: the starting checkpoint, a fresh optimizer, 0.1× the original peak learning
rates, linear decay to 0 over the second half, Muon weight decay, a batch of 2^20 tokens and FP8.

```bash
source ../../pretrain/continue/third_party/nanochat/.venv/bin/activate
NANOCHAT_BASE_DIR=work/nanochat_base PYTHONPATH=../../pretrain/continue/third_party/nanochat \
  torchrun --standalone --nproc_per_node=8 -m scripts.base_train --config supervised/configs/train_0.6b.yaml
NANOCHAT_BASE_DIR=work/nanochat_base PYTHONPATH=../../pretrain/continue/third_party/nanochat \
  torchrun --standalone --nproc_per_node=8 -m scripts.base_train --config supervised/configs/train.yaml
```

- **Order.** Train the 0.6B first; it is the cheaper of the two.
- **Checkpoints.** They go to `work/nanochat_base/base_checkpoints/gaggle06b_rlhn_mix/` and `.../gaggle3b_rlhn_mix/`,
  with the model's tokenizer. Rerunning the same command resumes the run.
- **Fewer GPUs.** On fewer than 8 GPUs, keep `total-batch-size`: the trainer makes up the difference with gradient
  accumulation. If memory requires it, lower only `device-batch-size`.
- **Changes.** Change nothing else. If you must, record what and why (§7).

## 5. Evaluate the language model

As in [`../README.md`](../README.md) §4, before and after CPT, on this mix's evaluation sets. For the 0.6B model:

```bash
export PYTHONPATH=../../pretrain/continue/third_party/nanochat
for ckpt in ../../reranker/models/gaggle-nanochat-0.6b-pretrained-climbmix-20261121 \
            work/nanochat_base/base_checkpoints/gaggle06b_rlhn_mix; do
  for set in heldout_corpus seen_corpus heldout_replay; do
    NANOCHAT_DATA_DIR=data/rlhn_mix/$set python -m scripts.base_eval --eval bpb --checkpoint-dir $ckpt \
      --device-batch-size 8 --split-tokens 98304
  done
  NANOCHAT_BASE_DIR=work/nanochat_base python -m scripts.base_eval --eval core --checkpoint-dir $ckpt
done
```

For the 3B model, use `../../reranker/models/gaggle-nanochat-pretrained-climbmix-20260924` and
`work/nanochat_base/base_checkpoints/gaggle3b_rlhn_mix`.

- **One GPU, `--split-tokens 98304`.** The held-out prompt sets are small, about 113,000 tokens per shard, so this is
  6 steps of 16,384 tokens. The parent README's 524,288 would loop over them.
- **Reading the bpb.**
  - `heldout_corpus` is held-out prompts: it should fall.
  - `seen_corpus` is trained prompts: it falls by more, the more the model memorized them.
  - `heldout_replay` is ClimbMix never trained on: a rise means forgetting.
- **More benchmarks.** If you can, also run MMLU and MMLU-Pro as for the corpus CPT; see the containment report, §1.

## 6. Fine-tune and evaluate the reranker

Use exactly the baselines' recipes, with only the backbone changed. From the repository root:

```bash
cd reranker
# 3B: the paper's run-1 recipe
bash launch/train.sh configs/sft/run1_seed17.yaml 2 \
  --override model_name=../benchmaxxing/cpt/work/nanochat_base/base_checkpoints/gaggle3b_rlhn_mix \
  output_dir=checkpoints/cpt_gaggle3b_rlhn_mix wandb_run_name=cpt_gaggle3b_rlhn_mix
# 0.6B: the released 0.6B reranker's recipe (one GPU with at least 141 GB; see ../README.md §5)
bash launch/train.sh configs/experiments/gaggle06b_lce.yaml 1 \
  --override model_name=../benchmaxxing/cpt/work/nanochat_base/base_checkpoints/gaggle06b_rlhn_mix \
  output_dir=checkpoints/cpt_gaggle06b_rlhn_mix wandb_run_name=cpt_gaggle06b_rlhn_mix
cd ..
for tag in cpt_gaggle3b_rlhn_mix cpt_gaggle06b_rlhn_mix; do
  bash eval/run_eval.sh ours reranker/checkpoints/$tag/ckpt_final.pt $tag
  python eval/report.py $tag
done
```

Evaluate only the final checkpoint; pick nothing by test score.

**What to compare with.** The figures are nDCG@10 means: DL is TREC DL19–23, BEIR is the paper's seven collections.

| Reranker | DL mean | BEIR mean |
|---|---:|---:|
| 3B baseline: run-1 recipe, mean ± sd of four runs | 0.6400 ± 0.0014 | 0.5441 ± 0.0014 |
| 3B after the corpus CPT | 0.6384 | 0.5476 |
| 3B fine-tuned on all of RLHN-680K instead of 250K (the paper's data row, one run) | 0.6459 | 0.5447 |
| 0.6B baseline: `castorini/gaggle-reranker-0.6b-20261122` | 0.6338 | 0.5334 |
| 0.6B after the corpus CPT | 0.6326 | 0.5335 |

The RLHN-680K row matters most. This CPT shows the model 402,000 labelled queries that the baselines never see, and
fine-tuning on them directly gives that row's numbers. A gain from this CPT should be read against it, not only
against the baseline. Judge every difference against the run-to-run noise in [`CLAUDE.md`](../../../CLAUDE.md): about
0.001 on benchmark means and 0.003 on single collections.

## 7. Send back

The first CPT's config, logs and data manifest never came back, so some of its settings could not be checked. For
this run, return all of the following:

- **The data:** `data/rlhn_mix/manifest.json`, and the full output of `check_mix.py`.
- **For each size:**
  - the training config as run and the exact command line, with the number and type of GPUs and any change from
    §4 and why;
  - the full training log: loss, learning rate and validation bpb per step;
  - the final checkpoint directory (`model_000303.pt`, `meta_000303.json` and the tokenizer);
  - the §5 outputs: bpb on the three sets and CORE, before and after (plus MMLU and MMLU-Pro if run);
  - the reranker fine-tuning log, its final checkpoint (stripped with `reranker/tools/strip_optimizer.py`), and
    `eval/results/<tag>*.json` with the run files.

## Files

| File | What it is |
|---|---|
| `build_prompts.py` | builds the prompt documents from the RLHN files |
| `configs/data.yaml` | the mix: `../configs/data.yaml` with the prompt source as its corpus |
| `configs/train.yaml`, `configs/train_0.6b.yaml` | the CPT runs: the corpus-CPT configs with the data and length changed |
| `check_mix.py` | checks a build against `expected.json` |
| `expected.json` | counts, content hash, manifest totals and shard hashes of the reference build |

`work/` and `data/` are git-ignored; never commit a built mix.
