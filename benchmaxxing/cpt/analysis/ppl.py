"""Per-piece negative log-likelihood of the selected CPT pieces under nanochat checkpoints.

Each piece is scored as it was trained, [BOS] + its tokens, predicting every token after BOS, one piece per forward
pass (no padding). All models run in one process, so they share the code, tokenizer, dtype and GPU.

From benchmaxxing/cpt/, in the trainer's environment (../../pretrain/continue/setup.sh --env):

    NANOCHAT_ATTN=sdpa PYTHONPATH=../../pretrain/continue/third_party/nanochat python analysis/ppl.py \
        --model 3b_base=../../reranker/models/gaggle-nanochat-pretrained-climbmix-20260924 \
        --model 3b_cpt=work/nanochat_base/base_checkpoints/gaggle3b_ir_mix \
        --model 06b_base=../../reranker/models/gaggle-nanochat-0.6b-pretrained-climbmix-20261121 \
        --model 06b_cpt=work/nanochat_base/base_checkpoints/gaggle06b_ir_mix

A model is name=checkpoint_dir[:step] (default: the newest step). Writes <work-dir>/nll.parquet: piece, n_pred (tokens
predicted), n_bytes, nll_<name> (summed, nats).
"""

import argparse
import gc
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat import checkpoint_manager
from nanochat.checkpoint_manager import build_model, find_last_step
from nanochat.tokenizer import RustBPETokenizer

CPT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{"mmap": True, **k})   # memory-mapped checkpoints: low host memory


@torch.inference_mode()
def score(model, ids, device):
    s = torch.tensor(ids, dtype=torch.long, device=device)
    loss = model(s[None, :-1], s[None, 1:], loss_reduction="none")
    return float(loss.double().sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=checkpoint_dir[:step]")
    ap.add_argument("--tokenizer-dir", default=None, help="default: <first model's dir>/tokenizer")
    ap.add_argument("--work-dir", default=os.path.join(CPT, "work", "analysis"))
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    specs = []
    for spec in args.model:
        name, ckdir = spec.split("=", 1)
        step = None
        if ":" in ckdir and ckdir.rsplit(":", 1)[1].isdigit():
            ckdir, step = ckdir.rsplit(":", 1)
        specs.append((name, ckdir, int(step) if step is not None else find_last_step(ckdir)))
    tok = RustBPETokenizer.from_directory(args.tokenizer_dir or os.path.join(specs[0][1], "tokenizer"))
    checkpoint_manager.get_tokenizer = lambda: tok          # every model is checked against this one tokenizer

    t = pq.read_table(os.path.join(args.work_dir, "pieces.parquet"), columns=["piece", "text"]).to_pydict()
    ids = tok.encode(t["text"], prepend=tok.get_bos_token_id())
    too_long = sum(len(r) > args.max_len for r in ids)
    assert too_long == 0, f"{too_long} pieces exceed {args.max_len} tokens"
    lens = np.array([len(r) for r in ids])
    out = {"piece": t["piece"], "n_pred": (lens - 1).tolist(), "n_bytes": [len(s.encode("utf-8")) for s in t["text"]]}
    print(f"{len(ids)} pieces, {int(lens.sum() - len(ids)):,} predicted tokens", flush=True)

    for name, ckdir, step in specs:
        t0 = time.time()
        model, _, _ = build_model(ckdir, step, device, "eval")
        nll = np.array([score(model, r, device) for r in ids])
        longest = int(np.argmax(lens))
        print(f"{name} (step {step}): mean loss/token {nll.sum() / (lens - 1).sum():.4f}; longest piece rescored "
              f"{nll[longest]:.6f} -> {score(model, ids[longest], device):.6f} ({time.time() - t0:.0f}s)", flush=True)
        out[f"nll_{name}"] = nll.tolist()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    pq.write_table(pa.table(out), os.path.join(args.work_dir, "nll.parquet"))
    print("wrote", os.path.join(args.work_dir, "nll.parquet"), flush=True)


if __name__ == "__main__":
    main()
