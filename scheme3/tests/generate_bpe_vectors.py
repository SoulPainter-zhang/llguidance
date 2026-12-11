#!/usr/bin/env python3
"""Generate independent Scheme-3 BPE vectors with the existing mixed-tokenizer runtime."""

import base64
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(os.environ.get(
    "MIXED_TOKENIZER_ROOT",
    "/home/administrator/Constrained-Decoding2/mixed-tokenizer",
))
OUT = Path(__file__).with_name("bpe_vectors.json")
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.runtime import MixedTokenizer  # noqa: E402


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def main() -> None:
    result = {"format": "scheme3-bpe-vectors-v1", "profiles": {}}
    extra_root = os.environ.get("SCHEME3_EXTRA_ARTIFACTS")
    profiles = ["P4", "P6"]
    if extra_root:
        profiles.extend(("P7", "P8", "P9", "P10"))
    for profile_index, profile in enumerate(profiles):
        if profile in ("P4", "P6"):
            path = ROOT / "artifacts" / "t03" / "e2e" / profile / "service" / "tokenizer" / "mixed_tokenizer.json"
        else:
            path = Path(extra_root) / profile / "trusted-bundle" / "runtime" / "mixed_tokenizer.json"
        runtime = MixedTokenizer.from_file(path)
        singles = []
        single_ids = []
        for byte in range(256):
            data = bytes([byte])
            ids = runtime.encode_segment(data)
            assert len(ids) == 1
            singles.append(b64(data))
            single_ids.append(ids[0])

        pair_counts = []
        pair_ids = []
        for left in range(256):
            for right in range(256):
                ids = runtime.encode_segment(bytes([left, right]))
                pair_counts.append(len(ids))
                pair_ids.extend(ids)

        rng = random.Random(0x5C3E3 + profile_index)
        lengths = [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 255, 256]
        lengths += [rng.randrange(0, 257) for _ in range(128)]
        random_cases = []
        for length in lengths:
            data = bytes(rng.randrange(256) for _ in range(length))
            random_cases.append({"bytes": b64(data), "ids": runtime.encode_segment(data)})

        added_cases = []
        for token_id in sorted(runtime.added_ids):
            data = runtime.token_bytes(token_id)
            ids = runtime.encode_segment(data)
            assert token_id not in ids
            added_cases.append({"id": token_id, "bytes": b64(data), "ids": ids})

        result["profiles"][profile] = {
            "artifact_sha256": runtime.artifact_digest,
            "single_bytes": singles,
            "single_ids": single_ids,
            "pair_counts": pair_counts,
            "pair_ids": pair_ids,
            "random_cases": random_cases,
            "added_cases": added_cases,
        }
        print(f"{profile}: 256 singles, 65536 pairs, {len(random_cases)} random, {len(added_cases)} added")

    OUT.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n", encoding="ascii")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
