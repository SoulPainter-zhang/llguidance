#!/usr/bin/env python3
"""Generate P7--P10 test artifacts with the unmodified mixed-tokenizer builder."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ.get(
    "MIXED_TOKENIZER_ROOT",
    "/home/administrator/Constrained-Decoding2/mixed-tokenizer",
))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from fixtures import profile_tables  # noqa: E402
from mixed_tokenizer.build import build_bundle  # noqa: E402
from mixed_tokenizer.permutation import BytePermutation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", default="P7,P8,P9,P10")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "artifacts" / "t03" / "source-qwen38-27b"
    records = {}
    for profile in args.profiles.split(","):
        bundle = output / profile / "trusted-bundle"
        artifact = bundle / "runtime" / "mixed_tokenizer.json"
        mapping = bundle / "trusted" / "byte_permutation.json"
        build_seconds = None
        if not artifact.is_file() or not mapping.is_file():
            bundle.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            build_bundle(
                source,
                bundle,
                permutation=BytePermutation(profile_tables()[profile]),
            )
            build_seconds = time.perf_counter() - started
        records[profile] = {
            "artifact": str(artifact),
            "artifact_bytes": artifact.stat().st_size,
            "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "build_seconds": build_seconds,
            "permutation": str(mapping),
        }
        print(f"{profile}: {artifact.stat().st_size} bytes", flush=True)
    manifest = output / "generation.json"
    manifest.write_text(
        json.dumps(records, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="ascii",
    )
    print(f"wrote {manifest}", flush=True)


if __name__ == "__main__":
    main()
