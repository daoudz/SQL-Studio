"""CLI pipeline to generate, execution-verify, deduplicate, and export synthetic SQL training data."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from data_gen.dedupe import EvalLeakageFilter, schema_fingerprint
from data_gen.schemas import DOMAINS, create_domain_fixture_db
from data_gen.templates import generate_candidates
from data_gen.verifier import verify_sql_execution

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "generated" / "synthetic_verified_v1.jsonl"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "generated" / "manifest.json"
DEFAULT_COMPLEXITY_WEIGHTS: dict[str, float] = {
    "basic": 0.20,
    "join": 0.30,
    "date": 0.25,
    "analytic": 0.25,
}


def _compute_quotas(target_count: int, weights: dict[str, float]) -> dict[str, int]:
    total_w = sum(weights.values())
    if total_w <= 0:
        raise ValueError("Complexity weights must sum to > 0.")
    quotas: dict[str, int] = {}
    assigned = 0
    keys = list(weights.keys())
    for k in keys[:-1]:
        q = int(round(target_count * (weights[k] / total_w)))
        quotas[k] = q
        assigned += q
    quotas[keys[-1]] = max(0, target_count - assigned)
    return quotas


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_generation_pipeline(
    *,
    target_count: int = 20_000,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    seed: int = 42,
    complexity_weights: dict[str, float] | None = None,
    domains: tuple[str, ...] = DOMAINS,
    repo_root: str | Path = REPO_ROOT,
    max_attempts_multiplier: int = 25,
) -> dict[str, Any]:
    """Generate a complexity-stratified, execution-verified, leak-free JSONL training dataset + manifest."""
    t0 = time.perf_counter()
    weights = dict(complexity_weights or DEFAULT_COMPLEXITY_WEIGHTS)
    quotas = _compute_quotas(target_count, weights)

    out_p = Path(output_path)
    man_p = Path(manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.parent.mkdir(parents=True, exist_ok=True)

    leak_filter = EvalLeakageFilter.from_repo(repo_root=repo_root)
    conns = {d: create_domain_fixture_db(d, db_path=":memory:", seed=seed) for d in domains}

    rejected_counts: Counter[str] = Counter()
    by_dialect: Counter[str] = Counter()
    by_domain: Counter[str] = Counter()
    by_complexity: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    by_method: Counter[str] = Counter()

    kept_total = 0
    attempts_total = 0
    written_rows = 0

    try:
        with out_p.open("w", encoding="utf-8") as fh:
            for complexity, quota in quotas.items():
                if quota <= 0:
                    continue
                kept_bucket = 0
                attempts_bucket = 0
                max_attempts = max(quota * max_attempts_multiplier, 500)
                stream = generate_candidates(complexity, seed=seed, domains=domains)

                while kept_bucket < quota and attempts_bucket < max_attempts:
                    cand = next(stream)
                    attempts_bucket += 1
                    attempts_total += 1

                    leak = leak_filter.check_candidate(
                        dialect=cand.dialect,
                        question=cand.question,
                        sql=cand.gold_sql,
                        schema_tables=cand.schema_tables,
                        register_self=False,
                    )
                    if leak.leaked:
                        rejected_counts[leak.reason] += 1
                        continue

                    ver = verify_sql_execution(
                        cand.gold_sql,
                        cand.dialect,
                        cand.schema_tables,
                        conns[cand.domain],
                        sqlite_override_sql=cand.sqlite_override_sql,
                    )
                    if not ver.passed:
                        rejected_counts[ver.reason] += 1
                        continue

                    # Register only after execution verification passes so rejected drafts don't poison dedupe
                    leak_after = leak_filter.check_candidate(
                        dialect=cand.dialect,
                        question=cand.question,
                        sql=cand.gold_sql,
                        schema_tables=cand.schema_tables,
                        register_self=True,
                    )
                    if leak_after.leaked:
                        rejected_counts[leak_after.reason] += 1
                        continue

                    kept_bucket += 1
                    kept_total += 1
                    rec_id = f"syn_v1_{cand.domain[:3]}_{cand.complexity[:3]}_{kept_total:06d}"
                    record = {
                        "id": rec_id,
                        "source": "synthetic_exec_verified_v1",
                        "split": "train",
                        "domain": cand.domain,
                        "dialect": cand.dialect,
                        "complexity": cand.complexity,
                        "category": cand.category,
                        "question": cand.question,
                        "schema_tables": cand.schema_tables,
                        "schema_fingerprint": schema_fingerprint(cand.schema_tables),
                        "schema_metadata": cand.schema_metadata,
                        "gold_sql": cand.gold_sql,
                        "sqlite_sql": ver.sqlite_sql,
                        "verification": ver.to_dict(),
                        "provenance": {
                            "generator": "data_gen.templates",
                            "template_id": cand.template_id,
                            "paraphrase_idx": cand.paraphrase_idx,
                            "seed": seed,
                            "licence": "Apache-2.0 (original synthetic)",
                        },
                    }
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                    written_rows += 1

                    by_dialect[cand.dialect] += 1
                    by_domain[cand.domain] += 1
                    by_complexity[cand.complexity] += 1
                    by_category[cand.category] += 1
                    by_method[ver.method] += 1
    finally:
        for conn in conns.values():
            conn.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    output_sha256 = _sha256_file(out_p)
    output_bytes = out_p.stat().st_size

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_name": "synthetic_verified_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "licence": "Apache-2.0 (100% synthetic, zero external training text)",
        "seed": seed,
        "target_count": target_count,
        "quotas": quotas,
        "kept_count": kept_total,
        "written_rows": written_rows,
        "attempts_total": attempts_total,
        "accept_rate": round(kept_total / attempts_total, 4) if attempts_total else 0.0,
        "elapsed_seconds": elapsed_s,
        "output_path": out_p.name,
        "output_bytes": output_bytes,
        "output_mb": round(output_bytes / (1024 * 1024), 2),
        "output_sha256": output_sha256,
        "rejected_by_reason": dict(sorted(rejected_counts.items())),
        "by_dialect": dict(sorted(by_dialect.items())),
        "by_domain": dict(sorted(by_domain.items())),
        "by_complexity": dict(sorted(by_complexity.items())),
        "by_category": dict(sorted(by_category.items())),
        "by_verification_method": dict(sorted(by_method.items())),
        "eval_leakage_index": leak_filter.summary(),
    }
    man_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_gen.pipeline",
        description="Generate execution-verified, leak-free synthetic SQL training data (Prompt 8).",
    )
    parser.add_argument("--target", type=int, default=20_000, help="Target number of verified examples")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output JSONL path")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Output manifest JSON path")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    manifest = run_generation_pipeline(
        target_count=args.target,
        output_path=args.output,
        manifest_path=args.manifest,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    if manifest["kept_count"] < args.target:
        print(
            f"WARNING: Generated {manifest['kept_count']} < target {args.target}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
