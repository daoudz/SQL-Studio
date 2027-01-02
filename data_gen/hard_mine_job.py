"""Weekly Hard-Example Mining Job (Phase 2 / Prompt 12).

Converts opt-in local failure/repair/abstention/correction JSONL events into
Prompt-8 schema execution-verified, leak-free training cases with complexity and
failure-class tags, plus a failure-class trend dashboard.

Usage:
    python -m data_gen.hard_mine_job --events data/hard_mining/events.jsonl \
        --output data/generated/hard_mined_verified_v1.jsonl \
        --manifest data/generated/hard_mined_manifest.json \
        --dashboard data/generated/hard_mining_dashboard.md
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

from data_gen.dedupe import EvalLeakageFilter, schema_fingerprint
from data_gen.verifier import verify_sql_execution
from micro_llm.hard_mining import (
    build_failure_dashboard,
    classify_failure_classes,
    format_failure_dashboard_markdown,
    infer_complexity_tag,
    load_events,
)
from micro_llm.repair import run_repair_loop
from sql_engine.validator import validate_sql

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVENTS_PATH = REPO_ROOT / "data" / "hard_mining" / "events.jsonl"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "generated" / "hard_mined_verified_v1.jsonl"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "generated" / "hard_mined_manifest.json"

_DATE_VALUES: tuple[str, ...] = (
    "2020-06-15",
    "2021-03-10",
    "2022-07-22",
    "2023-11-05",
    "2024-02-29",
    "2025-01-15",
    "2025-04-20",
    "2025-09-12",
)
_STATUS_VALUES: tuple[str, ...] = ("completed", "active", "pending", "closed", "completed", "active", "open", "completed")
_REGION_VALUES: tuple[str, ...] = ("EMEA", "NA", "APAC", "LATAM", "EMEA", "NA", "APAC", "EMEA")
_GENERIC_TEXT: tuple[str, ...] = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")


def _infer_sqlite_type_and_values(col_name: str) -> tuple[str, list[Any]]:
    cl = col_name.lower()
    if cl == "id" or cl.endswith("_id") or cl.endswith("id") or cl.endswith("_key") or cl.endswith("_num"):
        return "INTEGER", list(range(1, 9))
    if any(k in cl for k in ("date", "_at", "timestamp", "_dt", "_time")):
        return "TEXT", list(_DATE_VALUES)
    if any(k in cl for k in ("amount", "revenue", "sales", "price", "cost", "salary", "balance", "total", "score", "rate", "pct", "fee", "value")):
        return "REAL", [round(100.0 * (i + 1), 2) for i in range(8)]
    if any(k in cl for k in ("qty", "quantity", "count", "units", "age", "rank", "year", "month", "day", "duration")):
        return "INTEGER", [10 * (i + 1) for i in range(8)]
    if "status" in cl or "state" in cl:
        return "TEXT", list(_STATUS_VALUES)
    if "region" in cl or "country" in cl or "area" in cl:
        return "TEXT", list(_REGION_VALUES)
    return "TEXT", list(_GENERIC_TEXT)


def create_ephemeral_sqlite_for_schema(
    schema_tables: dict[str, list[str]],
    *,
    num_rows: int = 8,
) -> sqlite3.Connection:
    """Create a typed in-memory SQLite DB with realistic rows so custom offline schemas can be verified."""
    conn = sqlite3.connect(":memory:")
    for raw_tbl, cols in schema_tables.items():
        short_tbl = raw_tbl.split(".")[-1].strip().strip('"`[]')
        if not short_tbl or not cols:
            continue
        safe_tbl = short_tbl.replace('"', '""')
        col_defs: list[str] = []
        col_vals: list[list[Any]] = []
        for col in cols:
            c_clean = str(col).strip().strip('"`[]')
            if not c_clean:
                continue
            ctype, vals = _infer_sqlite_type_and_values(c_clean)
            safe_col = c_clean.replace('"', '""')
            col_defs.append(f'"{safe_col}" {ctype}')
            col_vals.append([vals[i % len(vals)] for i in range(num_rows)])
        if not col_defs:
            continue
        conn.execute(f'CREATE TABLE IF NOT EXISTS "{safe_tbl}" ({", ".join(col_defs)})')
        placeholders = ", ".join("?" for _ in col_defs)
        rows = [tuple(col_vals[c_idx][r_idx] for c_idx in range(len(col_defs))) for r_idx in range(num_rows)]
        conn.executemany(f'INSERT INTO "{safe_tbl}" VALUES ({placeholders})', rows)
    conn.commit()
    return conn


def _resolve_candidate_gold(event: dict[str, Any]) -> tuple[str | None, str]:
    """Resolve candidate gold SQL from a logged event without fabricating SQL."""
    corrected = str(event.get("corrected_sql") or "").strip()
    if corrected:
        return corrected, "event_corrected_sql"

    failed = str(event.get("failed_sql") or "").strip()
    dialect = str(event.get("dialect") or "sqlite").lower().strip()
    schema_tables = event.get("schema_tables") or {}
    if not failed or not schema_tables:
        return None, "missing_corrected_sql"

    repaired_sql, validation, _log = run_repair_loop(
        failed,
        dialect=dialect,
        schema_tables=schema_tables,
        max_rounds=2,
    )
    if validation.get("valid") and repaired_sql.strip():
        v_strict = validate_sql(repaired_sql, dialect=dialect, schema_tables=schema_tables, strict_schema=True)
        if v_strict.valid:
            return repaired_sql.strip(), "deterministic_repair"
    return None, "unrepaired_failure"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_hard_mining_job(
    *,
    events_path: str | Path = DEFAULT_EVENTS_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    dashboard_path: str | Path | None = None,
    since_days: int | None = None,
    sqlite_db_path: str | Path | None = None,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Convert logged hard-mining failures into verified, leak-free Prompt-8 JSONL training cases."""
    t0 = time.perf_counter()
    events = load_events(events_path, since_days=since_days)
    dashboard = build_failure_dashboard(events)
    leak_filter = EvalLeakageFilter.from_repo(repo_root=repo_root)

    external_conn: sqlite3.Connection | None = None
    if sqlite_db_path is not None:
        dbp = Path(sqlite_db_path).resolve()
        external_conn = sqlite3.connect(dbp.as_uri() + "?mode=ro", uri=True)
        external_conn.execute("PRAGMA query_only = ON;")

    out_p = Path(output_path)
    man_p = Path(manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.parent.mkdir(parents=True, exist_ok=True)

    rejected_counts: Counter[str] = Counter()
    by_complexity: Counter[str] = Counter()
    by_dialect: Counter[str] = Counter()
    by_failure_class: Counter[str] = Counter()
    kept_records: list[dict[str, Any]] = []

    try:
        with out_p.open("w", encoding="utf-8") as fh:
            for ev in events:
                question = str(ev.get("question") or "").strip()
                dialect = str(ev.get("dialect") or "sqlite").lower().strip()
                schema_tables = dict(ev.get("schema_tables") or {})
                if not question or not schema_tables:
                    rejected_counts["missing_question_or_schema"] += 1
                    continue

                gold_sql, gold_origin = _resolve_candidate_gold(ev)
                if not gold_sql:
                    rejected_counts[gold_origin] += 1
                    continue

                leak = leak_filter.check_candidate(
                    dialect=dialect,
                    question=question,
                    sql=gold_sql,
                    schema_tables=schema_tables,
                    register_self=False,
                )
                if leak.leaked:
                    rejected_counts[leak.reason] += 1
                    continue

                # Verify read-only against caller-supplied SQLite DB or ephemeral typed schema DB
                temp_conn: sqlite3.Connection | None = None
                try:
                    if external_conn is not None:
                        conn = external_conn
                    else:
                        temp_conn = create_ephemeral_sqlite_for_schema(schema_tables)
                        conn = temp_conn
                    ver = verify_sql_execution(gold_sql, dialect, schema_tables, conn)
                finally:
                    if temp_conn is not None:
                        temp_conn.close()

                if not ver.passed:
                    rejected_counts[ver.reason] += 1
                    continue

                leak_after = leak_filter.check_candidate(
                    dialect=dialect,
                    question=question,
                    sql=gold_sql,
                    schema_tables=schema_tables,
                    register_self=True,
                )
                if leak_after.leaked:
                    rejected_counts[leak_after.reason] += 1
                    continue

                f_classes = ev.get("failure_classes") or classify_failure_classes(
                    question=question,
                    sql=f"{ev.get('failed_sql') or ''} {gold_sql}".strip(),
                    dialect=dialect,
                    validator_codes=ev.get("validator_codes") or (),
                    abstain_reason=ev.get("abstain_reason"),
                    repair_log=ev.get("repair_log") or (),
                    exec_error=ev.get("exec_error"),
                    schema_tables=schema_tables,
                )
                complexity = infer_complexity_tag(
                    question=question,
                    sql=gold_sql,
                    failure_classes=f_classes,
                )

                rec_id = f"hm_v1_{len(kept_records) + 1:06d}"
                record = {
                    "id": rec_id,
                    "source": "hard_mined_verified_v1",
                    "split": "train",
                    "domain": "team_hard_mining",
                    "dialect": dialect,
                    "complexity": complexity,
                    "category": f"hard_mined_{ev.get('event_type', 'unknown')}",
                    "question": question,
                    "schema_tables": schema_tables,
                    "schema_fingerprint": schema_fingerprint(schema_tables),
                    "gold_sql": gold_sql,
                    "sqlite_sql": ver.sqlite_sql,
                    "verification": ver.to_dict(),
                    "failure_classes": list(f_classes),
                    "provenance": {
                        "generator": "data_gen.hard_mine_job",
                        "parent_event_id": ev.get("event_id"),
                        "event_type": ev.get("event_type"),
                        "week_bucket": ev.get("week_bucket"),
                        "gold_origin": gold_origin,
                        "licence": "Internal / local-only (never auto-published)",
                    },
                }
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                kept_records.append(record)
                by_complexity[complexity] += 1
                by_dialect[dialect] += 1
                for fc in f_classes:
                    by_failure_class[fc] += 1
    finally:
        if external_conn is not None:
            external_conn.close()

    if dashboard_path is not None:
        dp = Path(dashboard_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        if dp.suffix.lower() == ".md":
            dp.write_text(format_failure_dashboard_markdown(dashboard), encoding="utf-8")
        else:
            dp.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8")

    elapsed_s = round(time.perf_counter() - t0, 2)
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_name": "hard_mined_verified_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "events_path": str(events_path),
        "since_days": since_days,
        "events_seen": len(events),
        "kept_count": len(kept_records),
        "rejected_by_reason": dict(sorted(rejected_counts.items())),
        "by_complexity": dict(sorted(by_complexity.items())),
        "by_dialect": dict(sorted(by_dialect.items())),
        "by_failure_class": dict(sorted(by_failure_class.items())),
        "output_path": str(out_p),
        "output_sha256": _sha256_file(out_p) if out_p.is_file() else None,
        "elapsed_seconds": elapsed_s,
        "dashboard": dashboard,
    }
    man_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_gen.hard_mine_job",
        description="Convert opt-in local hard-mining logs into Prompt-8 verified training cases (Prompt 12).",
    )
    parser.add_argument("--events", default=str(DEFAULT_EVENTS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--dashboard", default=None, help="Optional output path (.md or .json) for failure dashboard.")
    parser.add_argument("--since-days", type=int, default=None, help="Only process events from the last N days.")
    parser.add_argument("--weekly", action="store_true", help="Shorthand for --since-days 7.")
    parser.add_argument("--sqlite-db", default=None, help="Optional read-only SQLite DB path for execution verification.")
    args = parser.parse_args(argv)

    since_days = 7 if (args.weekly and args.since_days is None) else args.since_days
    manifest = run_hard_mining_job(
        events_path=args.events,
        output_path=args.output,
        manifest_path=args.manifest,
        dashboard_path=args.dashboard,
        since_days=since_days,
        sqlite_db_path=args.sqlite_db,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
