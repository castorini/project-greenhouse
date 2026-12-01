"""Shared machinery for the CPT-corpus containment audit (the ct* stages).

Question: was the benchmaxxing-CPT corpus (this folder's configs/data.yaml) already in ClimbMix? The unit of the CPT
corpus is a *piece*: a training document of the CPT mix (`title\\n\\ntext`, split at 3,500 characters,
deduplicated), as prepare_data.py builds it.

For a piece u and a ClimbMix document d, containment is

    C(u, d) = |S(u) & S(d)| / |S(u)|

where S(.) is the set of hashed word 5-grams from ``cm_common.shingles`` -- the hashing used to deduplicate
ClimbMix, applied to both sides, so the CPT side and the ClimbMix side are hashed identically. For every piece the
audit finds max_d C(u, d) EXACTLY whenever it is >= T, and the documents that reach it; below T it reports "< T". It
also reports the share of S(u) found anywhere in ClimbMix (in any document).

Why T can be handled exactly (prefix filtering): if C(u, d) >= T then d misses at most floor((1 - T)|S(u)|) of u's
5-grams, so d must contain at least one of ANY floor((1 - T)|S(u)|) + 1 of them. Each piece is therefore indexed
only under that many of its 5-grams -- the ones in the fewest ClimbMix documents -- and every ClimbMix document that
contains one of them is counted exactly. No document at or above T can be missed.

Stages
  ct0_manifest.py    the ClimbMix shards and their row counts
  ct1_cpt_units.py   CPT pieces from prepare_data's caches + its own mix plan; 5-gram tables (global sorted 5-gram
                     array G, per-piece sorted indices into G)
  ct2_cm_hits.py     one pass over ClimbMix: each document's 5-grams that occur in G (positional, per shard)
  ct2b_df.py         ClimbMix document frequency of every 5-gram in G, and where it occurs (any / trained shards)
  ct3_join.py        prefix index + exact containment join over the saved hits (no text re-read)
  ct4_reduce.py      per-piece results and per-source tables
  ct5_contiguous.py  contiguous-copy check of each piece against its best ClimbMix document
"""

import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from cm_common import DEFAULT_CT_DIR

CT_DIR = DEFAULT_CT_DIR

# reporting floor: containment below T is reported as "< T"
T_NUM, T_DEN = 1, 2          # T = 0.5, kept rational so prefix lengths are exact integers

BUCKET_BITS = 28             # lookup table over the top 28 bits of a 5-gram hash
SHIFT = np.uint64(64 - BUCKET_BITS)

# dataloader_state_dict in the meta json of the released base checkpoints (epoch 1): shards < pq_idx were fully
# trained on.
#   3B   step 227,158: {'pq_idx': 5949, 'rg_idx': 56, 'epoch': 1}
#   0.6B step 229,067: {'pq_idx': 6029, 'rg_idx': 56, 'epoch': 1}
# The boundary shard (partly read) is counted as NOT trained on. Shard 6542 is ClimbMix's validation shard.
SEEN_PQ_IDX = {"3b": 5949, "0.6b": 6029}
VAL_SHARD = 6542


def ct_paths(ct_dir=CT_DIR):
    p = {k: os.path.join(ct_dir, k) for k in ("work", "cpt", "hits", "join", "results", "logs")}
    p["root"] = ct_dir
    return p


def read_texts(path, rows=None):
    """Read a parquet shard's text column without leaving it in the page cache (a shared machine's cache serves other
    jobs too): read the bytes, drop them from the cache, parse from memory."""
    with open(path, "rb") as fh:
        buf = fh.read()
        try:
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
    col = pq.read_table(pa.BufferReader(buf), columns=["text"]).column("text")
    if rows is not None:
        col = col.take(pa.array(np.asarray(rows, dtype=np.int64)))
    return col.to_pylist()


# ----------------------------------------------------------------------------------------------- 5-gram lookup

def bucket_table(G, chunk=1 << 27):
    """start[b] = first index of G whose top BUCKET_BITS bits are >= b; start[2**BUCKET_BITS] = len(G).
    G must be sorted and shorter than 2**32 (indices are stored as uint32)."""
    if G.shape[0] >= 2 ** 32:
        raise ValueError(f"{G.shape[0]:,} distinct 5-grams do not fit uint32 indices")
    counts = np.zeros(2 ** BUCKET_BITS, dtype=np.int64)
    for i in range(0, G.shape[0], chunk):
        counts += np.bincount((G[i:i + chunk] >> SHIFT).astype(np.int64), minlength=2 ** BUCKET_BITS)
    start = np.zeros(2 ** BUCKET_BITS + 1, dtype=np.uint32)
    start[1:] = np.cumsum(counts).astype(np.uint32)
    return start


@njit(cache=True, nogil=True)
def lookup_sorted(h, G, start, shift, out):
    """For sorted unique hashes h, write the G-indices of those present in G (ascending) to out; return how many."""
    n = 0
    for i in range(h.shape[0]):
        x = h[i]
        b = np.int64(x >> shift)
        j = np.int64(start[b])
        hi = np.int64(start[b + 1])
        while j < hi:
            g = G[j]
            if g == x:
                out[n] = j
                n += 1
                break
            if g > x:
                break
            j += 1
    return n


@njit(cache=True, nogil=True)
def lookup_all(h, G, start, shift, out):
    """G-index of every hash in h (any order); -1 if absent. Returns the number absent."""
    missing = 0
    for i in range(h.shape[0]):
        x = h[i]
        b = np.int64(x >> shift)
        j = np.int64(start[b])
        hi = np.int64(start[b + 1])
        out[i] = -1
        while j < hi:
            g = G[j]
            if g == x:
                out[i] = j
                break
            if g > x:
                break
            j += 1
        if out[i] < 0:
            missing += 1
    return missing


# --------------------------------------------------------------------------------------------- prefix index

@njit(cache=True)
def prefix_len(n, t_num, t_den):
    """floor((1 - T) n) + 1 with T = t_num / t_den."""
    return (n * (t_den - t_num)) // t_den + 1


@njit(cache=True)
def prefix_count(uoffs, ugidx, df, t_num, t_den, need, pcount):
    """Pass 1 of the prefix index. For every piece: need[u] = the smallest count that reaches T
    (|S(u)| - floor((1-T)|S(u)|)), and its prefix = the floor((1-T)|S(u)|)+1 grams with the lowest ClimbMix document
    frequency (ties: lower G-index). pcount[g] += 1 for every prefix gram present in ClimbMix (df > 0).
    Returns (number of postings, sum of df over postings = candidate generations before per-document dedup,
    pieces that cannot reach T because their prefix is entirely absent from ClimbMix)."""
    n_units = uoffs.shape[0] - 1
    postings = 0
    cost = 0
    hopeless = 0
    for u in range(n_units):
        s = np.int64(uoffs[u])
        e = np.int64(uoffs[u + 1])
        n = e - s
        if n == 0:
            need[u] = 0
            continue
        m = prefix_len(n, t_num, t_den)
        need[u] = n - (m - 1)
        g = ugidx[s:e]
        d = df[g]
        order = np.argsort(d, kind="mergesort")
        live = 0
        for k in range(m):
            gi = g[order[k]]
            if df[gi] > 0:
                pcount[gi] += 1
                postings += 1
                cost += df[gi]
                live += 1
        if live == 0:
            hopeless += 1
    return postings, cost, hopeless


@njit(cache=True)
def prefix_fill(uoffs, ugidx, df, t_num, t_den, poffs, fillpos, pu):
    """Pass 2: postings pu[poffs[g]:poffs[g+1]] = pieces whose prefix holds g (ascending piece id)."""
    n_units = uoffs.shape[0] - 1
    for u in range(n_units):
        s = np.int64(uoffs[u])
        e = np.int64(uoffs[u + 1])
        n = e - s
        if n == 0:
            continue
        m = prefix_len(n, t_num, t_den)
        g = ugidx[s:e]
        d = df[g]
        order = np.argsort(d, kind="mergesort")
        for k in range(m):
            gi = g[order[k]]
            if df[gi] > 0:
                pu[np.int64(poffs[gi]) + np.int64(fillpos[gi])] = u
                fillpos[gi] += 1


# ------------------------------------------------------------------------------------------------ the join

@njit(cache=True, nogil=True)
def join_docs(d0, base, hoffs, hidx, uoffs, ugidx, need, poffs, pu, mark, cand, out_u, out_r, out_c):
    """Exact containment for the documents d0.. of one ClimbMix shard.

    hoffs/hidx: each document's 5-grams present in G, as sorted G-indices. Candidates of a document are the pieces
    posted under any of its hits; each is counted exactly by a merge of the two sorted index lists. A pair is
    emitted when its count reaches need[u]. `mark` holds, per piece, the global number (base + d) of the last
    document that proposed it, so a piece is counted once per document.

    Stops early, before a document whose output would not fit, and returns (n_out, next_doc); next_doc ==
    number of documents when the shard is done. That document's marks are rolled back so it can be redone."""
    n_docs = hoffs.shape[0] - 1
    cap = out_u.shape[0]
    n_out = 0
    for d in range(d0, n_docs):
        a = np.int64(hoffs[d])
        b = np.int64(hoffs[d + 1])
        if b == a:
            continue
        gd = base + d
        nc = 0
        for k in range(a, b):
            g = np.int64(hidx[k])
            for p in range(np.int64(poffs[g]), np.int64(poffs[g + 1])):
                u = pu[p]
                if mark[u] != gd:
                    mark[u] = gd
                    cand[nc] = u
                    nc += 1
        if n_out + nc > cap:
            for ci in range(nc):
                mark[cand[ci]] = -1
            return n_out, d
        for ci in range(nc):
            u = cand[ci]
            i = np.int64(uoffs[u])
            ie = np.int64(uoffs[u + 1])
            j = a
            c = 0
            while i < ie and j < b:
                x = ugidx[i]
                y = hidx[j]
                if x == y:
                    c += 1
                    i += 1
                    j += 1
                elif x < y:
                    i += 1
                else:
                    j += 1
            if c >= need[u]:
                out_u[n_out] = u
                out_r[n_out] = d
                out_c[n_out] = c
                n_out += 1
    return n_out, n_docs
