"""Rejection sampling (k=8 temperature sweep + hybrid) and preference-pair builder (Phase 2 / Prompt 10).

For each executable training question:
1. Sample k=8 candidate SQL queries (1 hybrid + 7 neural temperature sweep, or k neural).
2. Execute each candidate read-only against the training SQLite DB and label against gold result set.
3. Build:
   (a) RFT set: verified-correct candidates (deduplicated, capped per question, preferring diverse SQL).
   (b) Preference pairs: (chosen_correct, rejected_plausible_wrong) focusing on the dangerous class
       where SQL parses/executes cleanly but returns the wrong result set.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_gen.schemas import create_domain_fixture_db
from micro_llm.execution_eval import (
    ExecutionResult,
    build_schema_hint_for_question,
    execute_sqlite_query,
    has_top_level_order_by,
    normalize_cell,
    normalized_sql_hash,
    results_match,
)
from micro_llm.sdk import MicroSQLClient
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REAL_TRAIN_JSONL = REPO_ROOT / "data" / "generated" / "real_train_verified_v1.jsonl"
DEFAULT_SYN_TRAIN_JSONL = REPO_ROOT / "data" / "generated" / "synthetic_verified_v1.jsonl"
DEFAULT_COSQL_DB_DIR = REPO_ROOT / "data" / "real_cache" / "cosql" / "database"
DEFAULT_RFT_OUT = REPO_ROOT / "data" / "generated" / "rft_correct_v1.jsonl"
DEFAULT_PAIRS_OUT = REPO_ROOT / "data" / "generated" / "preference_pairs_v1.jsonl"
DEFAULT_MANIFEST_OUT = REPO_ROOT / "data" / "generated" / "rft_manifest.json"
DEFAULT_TEMPERATURES: tuple[float, ...] = (0.0, 0.25, 0.45, 0.65, 0.80, 0.95, 1.15)


@dataclass(frozen=True)
class CandidateOutcome:
    sql: str
    origin: str  # "hybrid" or "neural_t{temp}"
    label: str  # "correct" | "plausible_exec_wrong" | "plausible_parse_wrong" | "invalid"
    valid_parse: bool
    valid_execution: bool
    result_match: bool
    error: str | None = None


def _execute_on_conn(
    conn: sqlite3.Connection,
    sql: str,
    *,
    ordered: bool,
    timeout_seconds: float = 2.0,
    max_rows: int = 50_000,
) -> ExecutionResult:
    """Execute read-only SQL on an already-open SQLite connection with timeout & row cap."""
    cleaned = (sql or "").strip()
    if not cleaned:
        return ExecutionResult(ok=False, ordered=ordered, error="empty_sql")
    t0 = time.perf_counter()
    deadline = time.monotonic() + timeout_seconds

    def _timeout_cb() -> int:
        return 1 if time.monotonic() > deadline else 0

    try:
        conn.set_progress_handler(_timeout_cb, 50_000)
        cur = conn.execute(cleaned)
        rows_ordered: list[tuple[Any, ...]] | None = [] if ordered else None
        rows_multiset: Counter[tuple[Any, ...]] | None = None if ordered else Counter()
        total = 0
        while True:
            batch = cur.fetchmany(1000)
            if not batch:
                break
            total += len(batch)
            if total > max_rows:
                return ExecutionResult(
                    ok=False,
                    ordered=ordered,
                    row_count=total,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=f"row_limit_exceeded (>{max_rows})",
                )
            norm_batch = [tuple(normalize_cell(c) for c in row) for row in batch]
            if ordered and rows_ordered is not None:
                rows_ordered.extend(norm_batch)
            elif rows_multiset is not None:
                rows_multiset.update(norm_batch)
        return ExecutionResult(
            ok=True,
            ordered=ordered,
            row_count=total,
            rows_ordered=rows_ordered,
            rows_multiset=rows_multiset,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except Exception as exc:
        return ExecutionResult(
            ok=False,
            ordered=ordered,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        conn.set_progress_handler(None, 0)


def evaluate_candidate_against_gold(
    pred_sql: str,
    gold_sql: str,
    dialect: str,
    origin: str,
    *,
    gold_res: ExecutionResult | None = None,
    sqlite_conn: sqlite3.Connection | None = None,
    db_path: Path | None = None,
    ordered: bool | None = None,
    timeout_seconds: float = 2.0,
) -> CandidateOutcome:
    """Validate, execute, and label a single candidate SQL against the gold execution result."""
    cleaned = (pred_sql or "").strip()
    if not cleaned:
        return CandidateOutcome(cleaned, origin, "invalid", False, False, False, "empty_sql")

    v = validate_sql(cleaned, dialect=dialect)
    valid_parse = v.valid

    is_ordered = has_top_level_order_by(gold_sql) if ordered is None else ordered
    sqlite_pred = (
        cleaned
        if dialect.lower() == "sqlite"
        else transpile_sql(cleaned, source_dialect=dialect, target_dialect="sqlite", pretty=False).translated_sql.strip()
    )

    if sqlite_conn is not None:
        if gold_res is None:
            gold_res = _execute_on_conn(sqlite_conn, gold_sql, ordered=is_ordered, timeout_seconds=max(timeout_seconds, 5.0))
        pred_res = _execute_on_conn(sqlite_conn, sqlite_pred, ordered=is_ordered, timeout_seconds=timeout_seconds)
    elif db_path is not None:
        if gold_res is None:
            gold_res = execute_sqlite_query(db_path, gold_sql, ordered=is_ordered, timeout_seconds=max(timeout_seconds, 5.0))
        pred_res = execute_sqlite_query(db_path, sqlite_pred, ordered=is_ordered, timeout_seconds=timeout_seconds)
    else:
        raise ValueError("Provide either sqlite_conn or db_path.")

    if pred_res.ok and gold_res.ok and results_match(pred_res, gold_res):
        return CandidateOutcome(cleaned, origin, "correct", valid_parse, True, True, None)
    if pred_res.ok:
        return CandidateOutcome(cleaned, origin, "plausible_exec_wrong", True, True, False, "wrong_result_set")
    err_low = (pred_res.error or "").lower()
    if "syntax error" in err_low or "incomplete input" in err_low or "empty_sql" in err_low:
        return CandidateOutcome(cleaned, origin, "invalid", False, False, False, pred_res.error)
    if valid_parse:
        return CandidateOutcome(cleaned, origin, "plausible_parse_wrong", True, False, False, pred_res.error)
    return CandidateOutcome(cleaned, origin, "invalid", False, False, False, pred_res.error)


def sample_candidates_for_question(
    question: str,
    dialect: str,
    schema_tables: dict[str, list[str]],
    client: MicroSQLClient,
    *,
    k: int = 8,
    include_hybrid: bool = True,
    max_new_tokens: int = 80,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Sample k candidates: optionally 1 hybrid candidate + remaining neural temperature sweep."""
    candidates: list[tuple[str, str]] = []
    if include_hybrid and k >= 1:
        hyb = client.generate(
            question,
            dialect=dialect,
            schema_tables=schema_tables,
            allow_abstain=False,
        )
        candidates.append((str(hyb.get("sql") or "").strip(), "hybrid"))

    remaining = max(0, k - len(candidates))
    if remaining <= 0:
        return candidates

    engine = client.engine
    max_prompt_tokens = max(64, engine.cfg.max_seq_len - max_new_tokens)
    schema_hint, eff_q = build_schema_hint_for_question(
        schema_tables,
        question,
        engine.tokenizer,
        dialect=dialect,
        max_prompt_tokens=max_prompt_tokens,
    )
    prompt = engine.tokenizer.format_prompt("generate", dialect, eff_q, schema_hint=schema_hint)

    for i in range(remaining):
        temp = DEFAULT_TEMPERATURES[i % len(DEFAULT_TEMPERATURES)]
        gen = engine.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_p=0.92,
            seed=seed + i * 31 if temp > 0 else None,
        )
        origin = f"neural_t{temp:.2f}"
        candidates.append((str(gen.get("text") or "").strip(), origin))
    return candidates


def is_sql_schema_grounded(
    sql: str,
    schema_tables: dict[str, list[str]],
    schema_hint: str,
) -> bool:
    """Return True iff every schema table and column appearing in ``sql`` is present in ``schema_hint``."""
    if not sql or not schema_tables or not schema_hint:
        return False
    hint_tables: set[str] = set()
    hint_cols: set[str] = set()
    for part in schema_hint.split(";"):
        part = part.strip()
        if "(" not in part or not part.endswith(")"):
            continue
        tbl_name, col_str = part[:-1].split("(", 1)
        tbl_low = tbl_name.strip().split(".")[-1].lower()
        if tbl_low:
            hint_tables.add(tbl_low)
        for col in col_str.split(","):
            col_low = col.strip().lower()
            if col_low:
                hint_cols.add(col_low)
    if not hint_tables:
        return False

    sql_low = sql.lower()
    used_tables = [
        tbl
        for tbl in schema_tables
        if re.search(rf"\b{re.escape(tbl.split('.')[-1].lower())}\b", sql_low)
    ]
    if not used_tables:
        return False
    if not all(tbl.split(".")[-1].lower() in hint_tables for tbl in used_tables):
        return False

    used_cols: list[str] = []
    for tbl in used_tables:
        for col in schema_tables[tbl]:
            cl = col.lower()
            if re.search(rf"\b{re.escape(cl)}\b", sql_low):
                used_cols.append(cl)
    if used_cols and not all(c in hint_cols for c in used_cols):
        return False
    return True


def _diversity_sort_key(sql: str) -> tuple[int, int, str]:
    su = sql.upper()
    has_alias = 1 if (" AS " in su or " T1" in su) else 0
    return (has_alias, len(sql), normalized_sql_hash(sql))


def _rft_dedupe_key(sql: str) -> str:
    """Stricter SQL normalization for RFT dedupe (collapses spacing around operators too)."""
    from micro_llm.execution_eval import normalize_sql

    ns = normalize_sql(sql)
    ns = re.sub(r"\s*(=|<>|!=|<=|>=|<|>)\s*", r"\1", ns)
    return hashlib.sha256(ns.encode("utf-8")).hexdigest()


def select_rft_and_pairs(
    outcomes: list[CandidateOutcome],
    gold_sql: str,
    *,
    max_rft_per_question: int = 3,
    max_pairs_per_question: int = 3,
) -> tuple[list[CandidateOutcome], list[tuple[str, str, str, str]]]:
    """Select diverse deduplicated RFT winners and (chosen, rejected, chosen_src, rejected_label) pairs."""
    seen_correct: set[str] = set()
    correct_unique: list[CandidateOutcome] = []
    for o in outcomes:
        if o.label == "correct":
            h = _rft_dedupe_key(o.sql)
            if h not in seen_correct:
                seen_correct.add(h)
                correct_unique.append(o)
    # Prefer distinct diverse SQL forms (shortest clean + varied structure up to cap)
    correct_unique.sort(key=lambda o: _diversity_sort_key(o.sql))
    rft_selected = correct_unique[:max_rft_per_question]

    # Plausible-wrong: prioritize valid-execution wrong-result BEFORE valid-parse runtime-error
    seen_wrong: set[str] = set()
    exec_wrong: list[CandidateOutcome] = []
    parse_wrong: list[CandidateOutcome] = []
    gold_h = _rft_dedupe_key(gold_sql)
    for o in outcomes:
        if o.label not in ("plausible_exec_wrong", "plausible_parse_wrong"):
            continue
        h = _rft_dedupe_key(o.sql)
        if h == gold_h or h in seen_wrong or h in seen_correct:
            continue
        seen_wrong.add(h)
        if o.label == "plausible_exec_wrong":
            exec_wrong.append(o)
        else:
            parse_wrong.append(o)

    ordered_wrong = (exec_wrong + parse_wrong)[:max_pairs_per_question]
    chosen_sql = rft_selected[0].sql if rft_selected else gold_sql
    chosen_src = rft_selected[0].origin if rft_selected else "gold_sql"
    pairs = [(chosen_sql, w.sql, chosen_src, w.label) for w in ordered_wrong]
    return rft_selected, pairs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_rft_and_preference_datasets(
    *,
    model_dir: str | Path | None = None,
    real_train_path: str | Path = DEFAULT_REAL_TRAIN_JSONL,
    synthetic_train_path: str | Path = DEFAULT_SYN_TRAIN_JSONL,
    cosql_db_dir: str | Path = DEFAULT_COSQL_DB_DIR,
    rft_output_path: str | Path = DEFAULT_RFT_OUT,
    pairs_output_path: str | Path = DEFAULT_PAIRS_OUT,
    manifest_output_path: str | Path = DEFAULT_MANIFEST_OUT,
    max_questions: int = 500,
    real_share: float = 0.64,
    k: int = 8,
    max_rft_per_question: int = 3,
    max_pairs_per_question: int = 3,
    grounded_only: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run rejection sampling over verified train questions and write RFT + preference-pair JSONLs + manifest."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    client = MicroSQLClient(model_dir=model_dir, mode="hybrid")
    tok = client.engine.tokenizer

    def _row_grounded(row: dict[str, Any]) -> bool:
        if not grounded_only:
            return True
        hint, _ = build_schema_hint_for_question(
            dict(row["schema_tables"]),
            str(row["question"]),
            tok,
            dialect=str(row.get("dialect", "sqlite")),
            max_prompt_tokens=160,
        )
        return is_sql_schema_grounded(str(row["gold_sql"]), dict(row["schema_tables"]), hint)

    real_target = int(round(max_questions * real_share))
    syn_target = max(0, max_questions - real_target)

    # 1. Load real executable Spider/CoSQL training pool
    real_pool: list[dict[str, Any]] = []
    rp = Path(real_train_path)
    db_root = Path(cosql_db_dir)
    if rp.is_file() and db_root.is_dir():
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("verification", {}).get("method") != "native_sqlite_db":
                    continue
                db_id = str(r.get("domain") or "")
                db_file = db_root / db_id / f"{db_id}.sqlite"
                if db_file.is_file() and len(r.get("gold_sql", "")) <= 240 and _row_grounded(r):
                    real_pool.append(r)
    rng.shuffle(real_pool)
    selected_real = real_pool[:real_target]

    # 2. Load synthetic executable pool (banking/telecom/retail, skip CONNECT BY without sqlite_sql)
    syn_pool: list[dict[str, Any]] = []
    sp = Path(synthetic_train_path)
    if sp.is_file():
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("category") == "connect_by":
                    continue
                if len(r.get("gold_sql", "")) <= 260 and _row_grounded(r):
                    syn_pool.append(r)
    rng.shuffle(syn_pool)
    selected_syn = syn_pool[:syn_target]

    selected = selected_real + selected_syn

    # Open read-only synthetic domain SQLite DBs once
    syn_conns = {d: create_domain_fixture_db(d, db_path=":memory:", seed=42) for d in ("banking", "telecom", "retail")}

    rft_out = Path(rft_output_path)
    pairs_out = Path(pairs_output_path)
    man_out = Path(manifest_output_path)
    rft_out.parent.mkdir(parents=True, exist_ok=True)
    pairs_out.parent.mkdir(parents=True, exist_ok=True)
    man_out.parent.mkdir(parents=True, exist_ok=True)

    cand_labels: Counter[str] = Counter()
    rft_origins: Counter[str] = Counter()
    pair_reject_labels: Counter[str] = Counter()
    pair_chosen_sources: Counter[str] = Counter()
    questions_with_correct = 0
    questions_with_pairs = 0
    rft_total = 0
    pairs_total = 0
    total_candidates = 0

    try:
        with rft_out.open("w", encoding="utf-8") as f_rft, pairs_out.open("w", encoding="utf-8") as f_pairs:
            for q_idx, row in enumerate(selected):
                dialect = str(row["dialect"])
                question = str(row["question"])
                gold_sql = str(row["gold_sql"])
                sqlite_gold = str(row.get("sqlite_sql") or gold_sql)
                schema_tables = dict(row["schema_tables"])
                is_syn = row.get("source") == "synthetic_exec_verified_v1"

                ordered = has_top_level_order_by(sqlite_gold)
                if is_syn:
                    conn = syn_conns[str(row["domain"])]
                    gold_res = _execute_on_conn(conn, sqlite_gold, ordered=ordered, timeout_seconds=4.0)
                    db_path = None
                else:
                    conn = None
                    db_id = str(row["domain"])
                    db_path = db_root / db_id / f"{db_id}.sqlite"
                    gold_res = execute_sqlite_query(db_path, sqlite_gold, ordered=ordered, timeout_seconds=4.0)

                if not gold_res.ok:
                    continue

                raw_cands = sample_candidates_for_question(
                    question,
                    dialect,
                    schema_tables,
                    client,
                    k=k,
                    include_hybrid=True,
                    max_new_tokens=80,
                    seed=seed + q_idx * 101,
                )
                outcomes: list[CandidateOutcome] = []
                for c_sql, origin in raw_cands:
                    out = evaluate_candidate_against_gold(
                        c_sql,
                        sqlite_gold,
                        dialect,
                        origin,
                        gold_res=gold_res,
                        sqlite_conn=conn,
                        db_path=db_path,
                        ordered=ordered,
                    )
                    outcomes.append(out)
                    cand_labels[out.label] += 1
                    total_candidates += 1

                rft_list, pair_list = select_rft_and_pairs(
                    outcomes,
                    gold_sql,
                    max_rft_per_question=max_rft_per_question,
                    max_pairs_per_question=max_pairs_per_question,
                )
                if rft_list:
                    questions_with_correct += 1
                if pair_list:
                    questions_with_pairs += 1

                for r_idx, rc in enumerate(rft_list):
                    rft_total += 1
                    rft_origins[rc.origin] += 1
                    f_rft.write(
                        json.dumps(
                            {
                                "id": f"rft_{row['id']}_{r_idx}",
                                "source": "rft_correct_v1",
                                "parent_source": row["source"],
                                "domain": row["domain"],
                                "dialect": dialect,
                                "complexity": row["complexity"],
                                "question": question,
                                "schema_tables": schema_tables,
                                "sql": rc.sql,
                                "origin": rc.origin,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )

                for p_idx, (chosen_sql, rejected_sql, chosen_src, rej_lbl) in enumerate(pair_list):
                    pairs_total += 1
                    pair_chosen_sources[chosen_src] += 1
                    pair_reject_labels[rej_lbl] += 1
                    f_pairs.write(
                        json.dumps(
                            {
                                "id": f"pref_{row['id']}_{p_idx}",
                                "source": "preference_pairs_v1",
                                "parent_source": row["source"],
                                "domain": row["domain"],
                                "dialect": dialect,
                                "complexity": row["complexity"],
                                "question": question,
                                "schema_tables": schema_tables,
                                "chosen_sql": chosen_sql,
                                "rejected_sql": rejected_sql,
                                "chosen_source": chosen_src,
                                "rejected_label": rej_lbl,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
    finally:
        for conn in syn_conns.values():
            conn.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "k_per_question": k,
        "questions_selected_real": len(selected_real),
        "questions_selected_synthetic": len(selected_syn),
        "questions_total": len(selected),
        "questions_with_correct_candidate": questions_with_correct,
        "questions_with_preference_pairs": questions_with_pairs,
        "total_candidates_evaluated": total_candidates,
        "candidate_labels": dict(sorted(cand_labels.items())),
        "rft_rows": rft_total,
        "rft_origins": dict(sorted(rft_origins.items())),
        "rft_sha256": _sha256_file(rft_out),
        "preference_pairs": pairs_total,
        "pair_chosen_sources": dict(sorted(pair_chosen_sources.items())),
        "pair_rejected_labels": dict(sorted(pair_reject_labels.items())),
        "pairs_sha256": _sha256_file(pairs_out),
        "elapsed_seconds": elapsed_s,
    }
    man_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_gen.rejection_sample",
        description="Run k=8 rejection sampling & build RFT + plausible-wrong preference pairs (Prompt 10).",
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--max-questions", type=int, default=500)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grounded-only", action="store_true", default=False)
    parser.add_argument("--rft-out", default=str(DEFAULT_RFT_OUT))
    parser.add_argument("--pairs-out", default=str(DEFAULT_PAIRS_OUT))
    parser.add_argument("--manifest-out", default=str(DEFAULT_MANIFEST_OUT))
    args = parser.parse_args(argv)

    manifest = build_rft_and_preference_datasets(
        model_dir=args.model_dir,
        max_questions=args.max_questions,
        k=args.k,
        grounded_only=args.grounded_only,
        seed=args.seed,
        rft_output_path=args.rft_out,
        pairs_output_path=args.pairs_out,
        manifest_output_path=args.manifest_out,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
