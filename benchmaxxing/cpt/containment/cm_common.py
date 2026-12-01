"""ClimbMix side of the containment audit: the shard manifest, document ids, word 5-gram hashing, small file helpers.

The 5-gram hashing is the one used to deduplicate ClimbMix, applied unchanged to both sides (CPT pieces and ClimbMix
documents), so a 5-gram hashes to the same value wherever it occurs:
  - lowercase the text; every run of characters outside a-z and 0-9 separates words;
  - hash each word with xxh64 (64 bits);
  - a 5-gram w1..w5 hashes to mix64(h(w1) P^4 + h(w2) P^3 + h(w3) P^2 + h(w4) P + h(w5)) mod 2^64, P = 0x100000001B3,
    where mix64 is the splitmix64 finalizer;
  - a text's 5-gram set is the sorted, deduplicated array of these hashes (empty under 5 words).

A ClimbMix document is named by its shard and row: shard_NNNNN_RRRRR (row RRRRR of shard_NNNNN.parquet).
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xxhash
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
CPT_DIR = os.path.dirname(HERE)                                     # benchmaxxing/cpt
DEFAULT_CT_DIR = os.path.join(CPT_DIR, "work", "containment")       # git-ignored, like the rest of work/

SHARD_RE = re.compile(r"^shard_(\d{5})\.parquet$")
DOC_ID_LEN = 17                                                     # len("shard_00188_76292")

# ------------------------------------------------------------------------------------------------ 5-grams

K = 5
_NON = re.compile(r"[^a-z0-9]+")
_P = np.uint64(0x100000001B3)
_COEF = np.array([_P ** np.uint64(K - 1 - i) for i in range(K)], dtype=np.uint64)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _mix64(x):
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= _M1
    x ^= x >> np.uint64(27)
    x *= _M2
    x ^= x >> np.uint64(31)
    return x


def shingles(text):
    """Normalised word-5-gram hash set, sorted and deduplicated (uint64)."""
    w = _NON.sub(" ", text.lower()).split()
    if len(w) < K:
        return np.empty(0, dtype=np.uint64)
    wh = np.fromiter((xxhash.xxh64_intdigest(x) for x in w), dtype=np.uint64, count=len(w))
    return np.unique(_mix64((sliding_window_view(wh, K) * _COEF).sum(axis=1)))


# ------------------------------------------------------------------------------------------------ manifest

def build_manifest(climbmix_dir, threads=16):
    """[{num, path, n_rows}] for every shard_NNNNN.parquet, ordered by the number in the file name (never by
    directory order, so a missing shard cannot renumber the documents after it). Row counts come from the footers."""
    import pyarrow.parquet as pq
    shards = sorted((int(m.group(1)), os.path.join(climbmix_dir, n))
                    for n in os.listdir(climbmix_dir) if (m := SHARD_RE.match(n)))
    if not shards:
        raise SystemExit(f"no shard_NNNNN.parquet files under {climbmix_dir}")

    def probe(item):
        num, path = item
        return {"num": num, "path": path, "n_rows": pq.ParquetFile(path).metadata.num_rows}

    with ThreadPoolExecutor(threads) as ex:
        rows = list(ex.map(probe, shards))
    if max(r["n_rows"] for r in rows) > 99_999:
        raise SystemExit("a shard has more than 99,999 rows: the 5-digit row field of the document id would overflow")
    return {"climbmix_dir": climbmix_dir, "n_shards": len(rows), "total_rows": sum(r["n_rows"] for r in rows),
            "doc_id_format": "shard_{shard:05d}_{row:05d}", "shards": rows}


def load_manifest(manifest_dir):
    with open(os.path.join(manifest_dir, "manifest.json")) as fh:
        man = json.load(fh)
    man["shard_nums"] = np.array([s["num"] for s in man["shards"]], dtype=np.int64)
    man["n_rows"] = np.array([s["n_rows"] for s in man["shards"]], dtype=np.int64)
    man["offsets"] = np.concatenate([[0], np.cumsum(man["n_rows"])])     # global position of each shard's row 0
    return man


def _digit_table(n, width):
    tbl = np.empty((n, width), dtype=np.uint8)
    vals = np.arange(n, dtype=np.int64)
    for pos in range(width - 1, -1, -1):
        tbl[:, pos] = (vals % 10) + 48
        vals //= 10
    if vals.any():
        raise ValueError(f"{n - 1} does not fit in {width} digits")
    return tbl


class DocIdFormatter:
    """Global document positions -> shard_NNNNN_RRRRR ids, vectorised."""

    def __init__(self, manifest):
        self.offsets = manifest["offsets"]
        self.shard_nums = manifest["shard_nums"]
        self.shard_digits = _digit_table(int(manifest["shard_nums"].max()) + 1, 5)
        self.row_digits = _digit_table(int(manifest["n_rows"].max()), 5)

    def fixed_width(self, gidx):
        """numpy |S17 array of document ids."""
        shard_idx = np.searchsorted(self.offsets, gidx, side="right") - 1
        row = gidx - self.offsets[shard_idx]
        buf = np.empty((gidx.shape[0], DOC_ID_LEN), dtype=np.uint8)
        buf[:, :6] = np.frombuffer(b"shard_", dtype=np.uint8)
        buf[:, 6:11] = self.shard_digits[self.shard_nums[shard_idx]]
        buf[:, 11] = ord("_")
        buf[:, 12:17] = self.row_digits[row]
        return np.ascontiguousarray(buf).view(f"|S{DOC_ID_LEN}").ravel()


# ------------------------------------------------------------------------------------------------ helpers

def atomic_save(path, arr):
    """np.save through a .tmp file and a rename, so a partial write never looks finished to the resume logic."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, arr, allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def log(msg):
    import datetime
    import sys
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True, file=sys.stderr)
