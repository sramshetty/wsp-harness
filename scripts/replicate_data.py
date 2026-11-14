"""Recreate the frozen arithmetic data (version v1, seed 0) and check it against the pinned SHA-256.

    python scripts/replicate_data.py [--out results/synth]

If the version already exists in --out it is only checked, never overwritten. The generator is deterministic (standard
library, fixed seed), so a correct run prints OK for every file."""

import argparse
import os
import sys

from wsp.synth import data as synth_data

VERSION = "v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default=synth_data.ROOT, help="folder that holds the data versions (default: results/synth)"
    )
    args = parser.parse_args()
    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.exists(os.path.join(out, VERSION)):
        print(f"{VERSION} already exists in {out}: checking it")
    else:
        synth_data.freeze(VERSION, seed=0, root=out, notes="replicated")
        print(f"froze {VERSION} (seed 0) into {out}")
    try:
        synth_data.check_frozen(VERSION, out)
    except ValueError as error:
        sys.exit(f"MISMATCH: {error}")
    for name, digest in synth_data.FROZEN_SHA256[VERSION].items():
        print(f"OK  {name}  {digest}")


if __name__ == "__main__":
    main()
