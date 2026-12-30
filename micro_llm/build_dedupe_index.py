"""Build a compact prebuilt training hash index for clean-clone execution dedupe.

Reads ``data/hf_cache/dataset_manifest.json`` along with the hydrated splits
(``train.jsonl``, ``val.jsonl``, ``heldout_test.jsonl``), ``frozen_eval.json``,
and ``raw/*`` artifacts, normalizes every SQL and question string using the
exact helpers from :mod:`micro_llm.execution_eval`, and writes a sorted,
deduplicated gzipped JSONL index containing 16-hex-character SHA-256 prefixes:

    {"k":"sql","h":"0123456789abcdef"}
    {"k":"q","h":"fedcba9876543210"}

Usage:
    py -3.12 -m micro_llm.build_dedupe_index \\
        --manifest data/hf_cache/dataset_manifest.json \\
        --output data/hf_cache/train_hash_index.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

from micro_llm.execution_eval import (
    DEFAULT_MANIFEST_PATH,
    PREBUILT_DEDUPE_INDEX_NAME,
    load_manifest_dedupe_index,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "hf_cache" / PREBUILT_DEDUPE_INDEX_NAME


def build_dedupe_index(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Build ``train_hash_index.jsonl.gz`` from hydrated manifest artifacts."""
    mpath = Path(manifest_path)
    out_path = Path(output_path)

    idx = load_manifest_dedupe_index(mpath, use_prebuilt_index=False)
    if idx.skipped_sources and not allow_partial:
        skipped_preview = "; ".join(idx.skipped_sources[:6])
        more = f" (+{len(idx.skipped_sources) - 6} more)" if len(idx.skipped_sources) > 6 else ""
        raise RuntimeError(
            f"Refusing to build partial dedupe index: {len(idx.skipped_sources)} source(s) skipped: "
            f"{skipped_preview}{more}. Hydrate data/hf_cache/ and ensure pyarrow is installed "
            "(or pass --allow-partial to override)."
        )

    sql_prefixes = sorted({h[:16] for h in idx.sql_hashes if h})
    q_prefixes = sorted({h[:16] for h in idx.question_hashes if h})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=9) as fh:
        for h in q_prefixes:
            fh.write(json.dumps({"k": "q", "h": h}, separators=(",", ":")) + "\n")
        for h in sql_prefixes:
            fh.write(json.dumps({"k": "sql", "h": h}, separators=(",", ":")) + "\n")

    size_bytes = out_path.stat().st_size
    return {
        "output_path": str(out_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "sql_hashes": len(sql_prefixes),
        "question_hashes": len(q_prefixes),
        "total_entries": len(sql_prefixes) + len(q_prefixes),
        "sources_indexed": list(idx.sources_indexed),
        "skipped_sources": list(idx.skipped_sources),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build compact gzipped SHA-256 prefix index for clean-clone execution dedupe."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Path to dataset_manifest.json")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output .jsonl.gz path")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow writing the index even if some manifest sources were skipped.",
    )
    args = parser.parse_args(argv)

    try:
        summary = build_dedupe_index(
            manifest_path=args.manifest,
            output_path=args.output,
            allow_partial=args.allow_partial,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
