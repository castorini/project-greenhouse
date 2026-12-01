"""Stage 0 -- list the ClimbMix shards and their row counts (manifest.json in the audit directory).

    python containment/ct0_manifest.py --climbmix-dir /path/to/climbmix-400b-shuffle

The directory holds the release's shard_NNNNN.parquet files (6,543 of them, with a `text` column). Every later
stage reads the manifest, so a document id always resolves the same way.
"""

import argparse
import json
import os

from cm_common import DEFAULT_CT_DIR, build_manifest, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--climbmix-dir", required=True)
    ap.add_argument("--ct-dir", default=DEFAULT_CT_DIR)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    man = build_manifest(args.climbmix_dir, args.threads)
    os.makedirs(args.ct_dir, exist_ok=True)
    with open(os.path.join(args.ct_dir, "manifest.json"), "w") as fh:
        json.dump(man, fh)
    log(f"ct0: {man['n_shards']:,} shards, {man['total_rows']:,} documents")


if __name__ == "__main__":
    main()
