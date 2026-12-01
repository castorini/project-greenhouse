"""CPT stage 1 -- the CPT pieces and their 5-gram tables.

Pieces come from the per-source caches of this folder's prepare_data.py (`prepare_data.py configs/data.yaml
--stage corpus`, or build_corpus.py).
Which pieces were trained, and how often, is decided exactly as prepare_data.mix() decides it: the same
plan_passes() over the same available tokens, and pass_segments() with the same per-source seed. A piece is in
the audit if it was trained at least once, or if it is one of the source's held-out pieces (flagged; never trained).
Replay is not audited: it is ClimbMix by construction.

Outputs (cpt/):
  units.npz        per piece: source (uint8), row (uint32, row in the source cache), n_tokens (int32),
                   cpt_count (uint16, times trained in the CPT run), heldout (bool), n_grams (uint32)
  units_meta.json  source names, the mix plan (passes, tokens, groups), totals
  G.npy            every distinct 5-gram hash of the CPT pieces, sorted (uint64)
  gstart.npy       lookup table over G's top 28 bits (uint32)
  unit_offs.npy    uint64[n_units + 1]; unit_gidx.npy uint32: each piece's sorted 5-grams as indices into G
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cm_common import CPT_DIR, atomic_save, log, shingles
from ct_common import CT_DIR, SHIFT, bucket_table, ct_paths, lookup_all

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = CPT_DIR
CHUNK = 250_000
DERIVED_PASSAGE_ONLY = ("msmarco-v1",)


def _nice():
    try:
        os.nice(19)
    except OSError:
        pass


# --------------------------------------------------------------------------------------------- which pieces

def load_prepare_data():
    sys.path.insert(0, BUILD)
    import prepare_data as P
    return P


def plan_units(config, work):
    """Replicates prepare_data.mix()'s choice of pieces. Returns (per-source dicts, plan info)."""
    P = load_prepare_data()
    cfg = P.load_config(config, [f"work_dir={work}"])
    sources = P.enabled_sources(cfg)
    excluded = set(cfg.get("exclude_sources") or [])
    corpus = os.path.join(work, "corpus")
    loaded = {}
    for s in sources:
        t = P.open_arrow(os.path.join(corpus, f"{s['name']}.arrow"))
        ntok = np.asarray(t.column("n_tokens").to_numpy(), np.int64)
        held = np.zeros(len(ntok), bool)
        held[np.load(os.path.join(corpus, f"{s['name']}.heldout.npy"))] = True
        loaded[s["name"]] = (ntok, held, np.nonzero(~held)[0])
        del t
    passes, group_info = P.plan_passes(cfg, {n: int(v[0][v[2]].sum()) for n, v in loaded.items()})
    out, info = [], {"groups": group_info, "sources": {}}
    for s in sources:
        name = s["name"]
        ntok, held, idx = loaded[name]
        src_info = json.load(open(os.path.join(corpus, f"{name}.json")))
        if name in excluded:
            info["sources"][name] = {"excluded": True}
            continue
        rng = np.random.default_rng([cfg["seed"], P.h64(name) % 2 ** 32])
        segs, tokens = P.pass_segments(idx, ntok, passes[name], rng)
        count = np.zeros(len(ntok), np.uint16)
        for seg in segs:
            count[seg] += 1
        rows = np.nonzero((count > 0) | held)[0]
        trained = count > 0
        info["sources"][name] = {
            **src_info, "group": s.get("group", name), "passes": round(float(passes[name]), 4),
            "tokens_in_mix": int(tokens), "pieces_trained": int(trained.sum()),
            "tokens_trained_once": int(ntok[trained].sum()),
            "tokens_trained_with_repeats": int((ntok * count).sum()),
            "pieces_heldout": int(held.sum()), "pieces_in_cache": int(len(ntok)),
        }
        assert int((ntok * count).sum()) == int(tokens), (name, int((ntok * count).sum()), tokens)
        out.append({"name": name, "path": os.path.join(corpus, f"{name}.arrow"), "rows": rows.astype(np.uint32),
                    "n_tokens": ntok[rows].astype(np.int32), "cpt_count": count[rows],
                    "heldout": held[rows], "strip_title": False})
        if name in DERIVED_PASSAGE_ONLY:
            # The Tevatron MS MARCO v1 source carries a title, so every trained piece is `title\n\npassage`. The
            # passage alone is audited as well, as a separate derived set (reported apart, never in the totals).
            out.append({**out[-1], "name": f"{name}:passage-only", "strip_title": True})
        log(f"plan: {name}: {passes[name]:.3f} passes, {tokens:,} tokens in the mix, "
            f"{int(trained.sum()):,} pieces trained, {int(held.sum()):,} held out")
    for g, gi in group_info.items():
        log(f"plan: group {g}: {gi['budget_tokens']:,} of {gi['capacity_tokens']:,} tokens (x{gi['scale']:.3f})")
    return out, info


# ------------------------------------------------------------------------------------------- 5-gram tables

def _texts(spec):
    kind = spec[0]
    if kind == "texts":
        return spec[1]
    _, path, rows, strip = spec
    import pyarrow as pa
    P = load_prepare_data()
    col = P.open_arrow(path).column("text")
    texts = take_rows(col, rows)
    return [strip_title(t) for t in texts] if strip else texts


def take_rows(col, rows):
    """col[rows] as a list, taken per record batch: ChunkedArray.take concatenates the chunks first, which overflows
    32-bit string offsets once the column passes 2 GB (msmarco-v1/v2)."""
    import pyarrow as pa
    rows = np.asarray(rows, np.int64)
    bounds = np.cumsum([0] + [len(c) for c in col.chunks], dtype=np.int64)
    ci = np.searchsorted(bounds, rows, side="right") - 1
    out = [None] * rows.shape[0]
    for c in np.unique(ci).tolist():
        sel = np.nonzero(ci == c)[0]
        vals = col.chunk(c).take(pa.array(rows[sel] - bounds[c])).to_pylist()
        for k, v in zip(sel.tolist(), vals):
            out[k] = v
    return out


def strip_title(t):
    """`title\n\ntext` -> text (prepare_data's format with title_separator "\n\n")."""
    return t.split("\n\n", 1)[1] if "\n\n" in t else t


def shingle_chunk(task):
    """Phase A: shingle one chunk of pieces. Writes counts, concatenated per-piece sorted 5-grams, and the chunk's
    distinct 5-grams (sorted)."""
    cid, spec, cdir = task
    base = os.path.join(cdir, f"c{cid:05d}")
    if os.path.exists(base + ".uniq.npy"):
        return cid, -1
    texts = _texts(spec)
    counts = np.empty(len(texts), np.uint32)
    parts = []
    for i, t in enumerate(texts):
        sh = shingles(t or "")
        counts[i] = sh.shape[0]
        parts.append(sh)
    grams = np.concatenate(parts) if parts else np.empty(0, np.uint64)
    atomic_save(base + ".counts.npy", counts)
    atomic_save(base + ".grams.npy", grams)
    atomic_save(base + ".uniq.npy", np.unique(grams))
    return cid, len(texts)


def index_chunk(task):
    """Phase D: map a chunk's 5-grams to G-indices (every one must be present)."""
    cid, cdir, cpt = task
    base = os.path.join(cdir, f"c{cid:05d}")
    if os.path.exists(base + ".gidx.npy"):
        return cid, 0
    G = np.load(os.path.join(cpt, "G.npy"), mmap_mode="r")
    start = np.load(os.path.join(cpt, "gstart.npy"), mmap_mode="r")
    grams = np.load(base + ".grams.npy")
    out = np.empty(grams.shape[0], np.int64)
    missing = lookup_all(grams, G, start, SHIFT, out)
    if missing:
        raise RuntimeError(f"chunk {cid}: {missing} 5-grams missing from G")
    atomic_save(base + ".gidx.npy", out.astype(np.uint32))
    return cid, 0


def build_tables(chunks, cpt, workers):
    """chunks: list of specs, ("texts", [str]) or ("arrow", path, rows), in piece order."""
    cdir = os.path.join(cpt, "chunks")
    os.makedirs(cdir, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_nice) as ex:
        done = 0
        for cid, n in ex.map(shingle_chunk, [(i, c, cdir) for i, c in enumerate(chunks)]):
            done += 1
            if done % 10 == 0 or done == len(chunks):
                log(f"  shingled {done}/{len(chunks)} chunks ({time.time() - t0:.0f}s)")

    # Phase B: global distinct 5-grams, one top-byte partition at a time (bounded memory)
    uniq = [np.load(os.path.join(cdir, f"c{i:05d}.uniq.npy"), mmap_mode="r") for i in range(len(chunks))]
    pdir = os.path.join(cpt, "gparts")
    os.makedirs(pdir, exist_ok=True)
    sizes = []
    for p in range(256):
        lo, hi = np.uint64(p) << np.uint64(56), (np.uint64(p + 1) << np.uint64(56)) if p < 255 else None
        sl = []
        for u in uniq:
            a = np.searchsorted(u, lo)
            b = np.searchsorted(u, hi) if hi is not None else u.shape[0]
            sl.append(np.asarray(u[a:b]))
        part = np.unique(np.concatenate(sl)) if sl else np.empty(0, np.uint64)
        np.save(os.path.join(pdir, f"p{p:03d}.npy"), part)
        sizes.append(part.shape[0])
    total = int(sum(sizes))
    log(f"  {total:,} distinct 5-grams over {len(chunks)} chunks ({time.time() - t0:.0f}s)")
    G = np.lib.format.open_memmap(os.path.join(cpt, "G.npy.tmp"), mode="w+", dtype=np.uint64, shape=(total,))
    pos = 0
    for p in range(256):
        part = np.load(os.path.join(pdir, f"p{p:03d}.npy"))
        G[pos:pos + part.shape[0]] = part
        pos += part.shape[0]
    G.flush()
    del G
    os.replace(os.path.join(cpt, "G.npy.tmp"), os.path.join(cpt, "G.npy"))
    G = np.load(os.path.join(cpt, "G.npy"), mmap_mode="r")
    assert total == 0 or bool(np.all(G[1:] > G[:-1])), "G is not strictly increasing"
    atomic_save(os.path.join(cpt, "gstart.npy"), bucket_table(G))
    del G

    # Phase D: piece 5-grams as G-indices
    with ProcessPoolExecutor(workers, initializer=_nice) as ex:
        list(ex.map(index_chunk, [(i, cdir, cpt) for i in range(len(chunks))]))

    # Phase E: concatenate in piece order
    counts = np.concatenate([np.load(os.path.join(cdir, f"c{i:05d}.counts.npy")) for i in range(len(chunks))])
    offs = np.zeros(counts.shape[0] + 1, np.uint64)
    np.cumsum(counts, out=offs[1:])
    gidx = np.lib.format.open_memmap(os.path.join(cpt, "unit_gidx.npy.tmp"), mode="w+", dtype=np.uint32,
                                     shape=(int(offs[-1]),))
    pos = 0
    for i in range(len(chunks)):
        g = np.load(os.path.join(cdir, f"c{i:05d}.gidx.npy"))
        gidx[pos:pos + g.shape[0]] = g
        pos += g.shape[0]
    assert pos == int(offs[-1])
    gidx.flush()
    del gidx
    os.replace(os.path.join(cpt, "unit_gidx.npy.tmp"), os.path.join(cpt, "unit_gidx.npy"))
    atomic_save(os.path.join(cpt, "unit_offs.npy"), offs)
    shutil.rmtree(cdir)
    shutil.rmtree(pdir)
    log(f"  tables done: {counts.shape[0]:,} pieces, {int(offs[-1]):,} piece 5-grams, {total:,} distinct "
        f"({time.time() - t0:.0f}s)")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-dir", default=CT_DIR)
    ap.add_argument("--config", default=os.path.join(BUILD, "configs", "data.yaml"))
    ap.add_argument("--cache-dir", default=None,
                    help="prepare_data's work_dir holding corpus/<source>.arrow (default: the config's work_dir)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    p = ct_paths(args.ct_dir)
    os.makedirs(p["cpt"], exist_ok=True)
    cache = args.cache_dir or os.path.join(BUILD, load_prepare_data().load_config(args.config, [])["work_dir"])
    cache = os.path.abspath(cache)

    srcs, info = plan_units(args.config, cache)
    names = [s["name"] for s in srcs]
    chunks, cols = [], {k: [] for k in ("source", "row", "n_tokens", "cpt_count", "heldout")}
    for si, s in enumerate(srcs):
        for a in range(0, len(s["rows"]), CHUNK):
            chunks.append(("arrow", s["path"], s["rows"][a:a + CHUNK], s["strip_title"]))
        cols["source"].append(np.full(len(s["rows"]), si, np.uint8))
        cols["row"].append(s["rows"])
        cols["n_tokens"].append(s["n_tokens"])
        cols["cpt_count"].append(s["cpt_count"])
        cols["heldout"].append(s["heldout"])
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    log(f"ct1: {len(cols['row']):,} pieces from {len(srcs)} sources in {len(chunks)} chunks, {args.workers} workers")

    counts = build_tables(chunks, p["cpt"], args.workers)
    cols["n_grams"] = counts
    np.savez(os.path.join(p["cpt"], "units.npz"), **cols)
    info.update(cache_dir=cache, source_names=names, derived_sources=[s["name"] for s in srcs if s["strip_title"]],
                n_units=int(len(counts)), n_unit_grams=int(counts.sum()),
                n_distinct_grams=int(np.load(os.path.join(p["cpt"], "G.npy"), mmap_mode="r").shape[0]),
                no_grams=int((counts == 0).sum()))
    with open(os.path.join(p["cpt"], "units_meta.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    log(f"ct1 done: {json.dumps({k: info[k] for k in ('n_units', 'n_unit_grams', 'n_distinct_grams', 'no_grams')})}")


if __name__ == "__main__":
    main()
