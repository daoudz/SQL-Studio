"""Real-data ingestion (BIRD train, Spider train, CoSQL train) with hard-fail dev/test guard and licence manifest.

Strictly enforces training-splits-only ingestion:
- Hard-fails (`DevTestSplitViolationError`) if any dev/val/test/eval file or eval DB is present.
- Outputs the exact same JSONL schema as Prompt 8 (`data_gen/pipeline.py`).
- Verifies SQL read-only against real SQLite DBs when available (Spider train, CoSQL train,
  optional BIRD train DBs), or via in-memory SQLite DDL + EXPLAIN QUERY PLAN for BIRD train.
- Deduplicates against ALL eval sets via `EvalLeakageFilter.from_repo()`.
- Writes machine-readable `data/generated/real_manifest.json` and human-readable `data/MANIFEST.md`.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from data_gen.dedupe import EvalLeakageFilter, schema_fingerprint
from data_gen.verifier import is_non_trivial_result
from micro_llm.public_datasets import (
    _clean_spider_sql,
    _parse_spider_pipe_schema,
    parse_ddl_to_schema,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIRD_TRAIN_PATH = REPO_ROOT / "data" / "hf_cache" / "raw" / "bird_sql_train.parquet"
DEFAULT_SPIDER_TRAIN_PATH = REPO_ROOT / "data" / "hf_cache" / "raw" / "spider_context_train.json"
DEFAULT_SPIDER_VAL_PATH = REPO_ROOT / "data" / "hf_cache" / "raw" / "spider_context_val.json"
DEFAULT_COSQL_CACHE_DIR = REPO_ROOT / "data" / "real_cache" / "cosql"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "generated" / "real_train_verified_v1.jsonl"
DEFAULT_MANIFEST_JSON = REPO_ROOT / "data" / "generated" / "real_manifest.json"
DEFAULT_MANIFEST_MD = REPO_ROOT / "data" / "MANIFEST.md"
DEFAULT_SYNTHETIC_MANIFEST = REPO_ROOT / "data" / "generated" / "manifest.json"

COSQL_HF_REPO = "avandar2024/cosql"

_FORBIDDEN_SPLIT_TOKENS: frozenset[str] = frozenset(
    {
        "dev", "val", "validation", "valid", "test", "minidev",
        "eval", "heldout", "benchmark",
    }
)
_FORBIDDEN_COMPOUND_RE = re.compile(
    r"(?:^|[_\-./\\])(?:mini_dev|dev_gold|test_gold|frozen_eval|heldout_test|bird_dev|spider_dev|cosql_dev)(?:$|[_\-./\\])",
    re.IGNORECASE,
)

_DISALLOWED_SQL_START_RE = re.compile(
    r"^\s*(?:CREATE|INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|EXPLAIN|GRANT|REVOKE|MERGE|PRAGMA|SHOW|DESCRIBE|ATTACH|DETACH|VACUUM)\b",
    re.IGNORECASE,
)

LICENCE_INFO: dict[str, dict[str, str]] = {
    "bird_train": {
        "source": "xu3kev/BIRD-SQL-data-train",
        "split": "train",
        "licence": "CC BY-SA 4.0",
        "attribution": "Li et al. (NeurIPS 2023), 'Can LLM Already Serve as A Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQLs' (BIRD-SQL).",
    },
    "spider_train": {
        "source": "richardr1126/spider-context-instruct",
        "split": "train",
        "licence": "CC BY-SA 4.0 (conservative; verify mirror terms)",
        "attribution": "Yu et al. (EMNLP 2018), 'Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task'.",
    },
    "cosql_train": {
        "source": "avandar2024/cosql (sql_state_tracking/cosql_train.json)",
        "split": "train",
        "licence": "CC BY-SA 4.0",
        "attribution": "Yu et al. (EMNLP 2019), 'CoSQL: A Conversational Text-to-SQL Challenge Towards Cross-Domain Natural Language Interfaces to Databases'.",
    },
}


class DevTestSplitViolationError(RuntimeError):
    """Raised immediately whenever a dev, validation, test, or eval split file/DB is detected."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_result_hash(rows: list[tuple[Any, ...]]) -> str:
    norm_rows = [
        [round(cell, 4) if isinstance(cell, float) else cell for cell in row]
        for row in rows
    ]
    return hashlib.sha256(json.dumps(norm_rows, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def _collect_known_eval_dbs(repo_root: Path) -> set[str]:
    eval_dbs: set[str] = set()
    bird_mini = repo_root / "data" / "eval_cache" / "bird_mini_dev" / "mini_dev_sqlite.jsonl"
    if bird_mini.is_file():
        with bird_mini.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    db_id = str(json.loads(line).get("db_id") or "").strip().lower()
                    if db_id:
                        eval_dbs.add(db_id)
    spider_val = repo_root / "data" / "hf_cache" / "raw" / "spider_context_val.json"
    if spider_val.is_file():
        rows = json.loads(spider_val.read_text(encoding="utf-8"))
        if isinstance(rows, list):
            for r in rows:
                db_id = str(r.get("db_id") or "").strip().lower()
                if db_id:
                    eval_dbs.add(db_id)
    kag_dir = repo_root / "data" / "eval_cache" / "kaggledbqa" / "examples"
    if kag_dir.is_dir():
        for jf in kag_dir.glob("*_test.json"):
            eval_dbs.add(jf.stem.replace("_test", "").lower())
    return eval_dbs


def _is_forbidden_split_name(name: str) -> bool:
    if _FORBIDDEN_COMPOUND_RE.search(name):
        return True
    stem = Path(name).stem.lower()
    tokens = {t for t in re.split(r"[_\-\s.]+", stem) if t}
    return bool(tokens & _FORBIDDEN_SPLIT_TOKENS)


def assert_no_dev_test_files(
    paths: list[str | Path],
    *,
    db_dirs: list[str | Path] | None = None,
    repo_root: str | Path = REPO_ROOT,
    extra_eval_dbs: set[str] | None = None,
) -> None:
    """Hard-fail immediately if any input file, scanned directory, or DB matches a dev/test/eval split."""
    offending: list[str] = []
    root = Path(repo_root)
    eval_dbs = _collect_known_eval_dbs(root)
    if extra_eval_dbs:
        eval_dbs |= {d.lower() for d in extra_eval_dbs}

    for item in paths:
        if item is None:
            continue
        p = Path(item)
        if _is_forbidden_split_name(p.name):
            offending.append(f"forbidden_split_filename: {p}")
            continue
        if p.exists() and p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and _is_forbidden_split_name(child.name):
                    offending.append(f"forbidden_split_in_dir: {child}")

    for d_item in db_dirs or []:
        if d_item is None:
            continue
        dp = Path(d_item)
        if not dp.exists() or not dp.is_dir():
            continue
        for child in sorted(dp.rglob("*")):
            if not child.is_file():
                continue
            if _is_forbidden_split_name(child.name):
                offending.append(f"forbidden_split_in_db_dir: {child}")
            elif child.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
                if child.stem.lower() in eval_dbs:
                    offending.append(f"eval_database_in_train_dir: {child} (db_id={child.stem})")

    if offending:
        preview = "\n  - ".join(offending[:15])
        more = f"\n  (+{len(offending) - 15} more)" if len(offending) > 15 else ""
        raise DevTestSplitViolationError(
            f"Hard-fail: detected {len(offending)} dev/val/test/eval artifact(s) in training ingestion pipeline:\n  - {preview}{more}"
        )


def classify_sql_complexity(sql: str) -> str:
    """Classify SQL into Prompt 8/evals complexity buckets: analytic | date | join | basic."""
    su = (sql or "").upper()
    if any(k in su for k in ("OVER (", "OVER(", "QUALIFY ", "CONNECT BY", "WITH RECURSIVE", "WITH ")):
        return "analytic"
    if any(k in su for k in ("STRFTIME", "DATE_FORMAT", "TRUNC(", "EXTRACT(", "DATE '", "BETWEEN ", "_DATE")):
        return "date"
    if "JOIN " in su or "EXISTS (" in su or "EXISTS(" in su:
        return "join"
    return "basic"


def _read_sqlite_schema(conn: sqlite3.Connection) -> dict[str, list[str]]:
    schema: dict[str, list[str]] = {}
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    for tbl in tables:
        safe = tbl.replace('"', '""')
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{safe}")').fetchall()]
        if cols:
            schema[tbl] = cols
    return schema


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _verify_on_sqlite_conn(
    conn: sqlite3.Connection,
    sql: str,
    *,
    max_rows: int = 200,
) -> tuple[bool, str, int, str | None]:
    if not sql or _DISALLOWED_SQL_START_RE.match(sql):
        return False, "unsupported_sql", 0, None
    try:
        # Guard against slow runaway cross-joins inside real DBs using progress handler (~1.5s budget)
        deadline = time.monotonic() + 1.5

        def _check_timeout() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_check_timeout, 50_000)
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows)
        conn.set_progress_handler(None, 0)
    except sqlite3.Error:
        conn.set_progress_handler(None, 0)
        return False, "execution_failed", 0, None

    ok, triv_reason = is_non_trivial_result(rows)
    if not ok:
        return False, "trivial_result", len(rows), None
    return True, "ok", len(rows), _canonical_result_hash(rows)


def _verify_ddl_explain(ddl_text: str, sql: str) -> tuple[bool, str]:
    """Compile BIRD row's CREATE TABLE DDL in an in-memory SQLite DB and verify EXPLAIN QUERY PLAN resolves."""
    if not sql or _DISALLOWED_SQL_START_RE.match(sql):
        return False, "unsupported_sql"
    if not ddl_text or not ddl_text.strip():
        return False, "validation_failed"
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(ddl_text)
        conn.execute("PRAGMA query_only = ON;")
        plan = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        if not plan:
            return False, "execution_failed"
        return True, "ok"
    except sqlite3.Error:
        return False, "execution_failed"
    finally:
        conn.close()


def download_cosql_train_only(
    *,
    cache_dir: Path = DEFAULT_COSQL_CACHE_DIR,
    spider_train_path: Path = DEFAULT_SPIDER_TRAIN_PATH,
    spider_val_path: Path = DEFAULT_SPIDER_VAL_PATH,
    download_dbs: bool = True,
) -> dict[str, Any]:
    """Download ONLY CoSQL train JSON, tables.json, and the 140 train-split SQLite DBs (never dev/test)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)

    # Fetch cosql_train.json and tables.json explicitly
    tr_cached = Path(
        hf_hub_download(COSQL_HF_REPO, "sql_state_tracking/cosql_train.json", repo_type="dataset")
    )
    tbl_cached = Path(
        hf_hub_download(COSQL_HF_REPO, "tables.json", repo_type="dataset")
    )
    tr_dst = cache_dir / "cosql_train.json"
    tbl_dst = cache_dir / "tables.json"
    shutil.copy2(tr_cached, tr_dst)
    shutil.copy2(tbl_cached, tbl_dst)

    cosql_rows = json.loads(tr_dst.read_text(encoding="utf-8"))
    train_dbs = {str(d["database_id"]).strip() for d in cosql_rows if d.get("database_id")}

    # Verify zero overlap with Spider dev DBs before downloading any SQLite database
    if spider_val_path.is_file():
        sp_val = json.loads(spider_val_path.read_text(encoding="utf-8"))
        val_dbs = {str(r.get("db_id") or "").strip() for r in sp_val if r.get("db_id")}
        overlap = train_dbs & val_dbs
        if overlap:
            raise DevTestSplitViolationError(
                f"CoSQL train DBs overlap with Spider dev DBs: {sorted(overlap)}"
            )

    if spider_train_path.is_file():
        sp_tr = json.loads(spider_train_path.read_text(encoding="utf-8"))
        sp_tr_dbs = {str(r.get("db_id") or "").strip() for r in sp_tr if r.get("db_id")}
        train_dbs |= sp_tr_dbs

    # Exclude ANY DB present in ANY eval benchmark (Spider dev, BIRD mini-dev, KaggleDBQA)
    known_eval_dbs = _collect_known_eval_dbs(REPO_ROOT)
    excluded_eval_dbs = sorted(d for d in train_dbs if d.lower() in known_eval_dbs)
    train_dbs = {d for d in train_dbs if d.lower() not in known_eval_dbs}

    # Remove previously downloaded eval-overlapping DB directories if present
    db_dir = cache_dir / "database"
    for bad_db in excluded_eval_dbs:
        bad_dir = db_dir / bad_db
        if bad_dir.is_dir():
            shutil.rmtree(bad_dir)

    downloaded_dbs = 0
    if download_dbs:
        allow_patterns = [f"database/{db_id}/{db_id}.sqlite" for db_id in sorted(train_dbs)]
        snapshot_download(
            repo_id=COSQL_HF_REPO,
            repo_type="dataset",
            local_dir=str(cache_dir),
            allow_patterns=allow_patterns,
        )
        downloaded_dbs = len(list(db_dir.rglob("*.sqlite"))) if db_dir.is_dir() else 0

    return {
        "cosql_train_path": str(tr_dst),
        "tables_json_path": str(tbl_dst),
        "db_dir": str(db_dir),
        "train_db_count": len(train_dbs),
        "excluded_eval_dbs": excluded_eval_dbs,
        "downloaded_sqlite_count": downloaded_dbs,
    }


def _load_bird_rows(bird_path: Path) -> list[dict[str, Any]]:
    suf = bird_path.suffix.lower()
    if suf == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(bird_path)
        return tbl.to_pylist()
    if suf == ".jsonl":
        return [json.loads(ln) for ln in bird_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if suf == ".json":
        data = json.loads(bird_path.read_text(encoding="utf-8"))
        return list(data) if isinstance(data, list) else []
    raise ValueError(f"Unsupported BIRD train file format: {bird_path}")


def _extract_spider_row(row: dict[str, Any]) -> tuple[str, str, dict[str, list[str]], str] | None:
    db_id = str(row.get("db_id") or "").strip()
    if "question" in row and ("query" in row or "sql" in row or "ground_truth" in row):
        q = str(row.get("question") or "").strip()
        sql_raw = str(row.get("query") or row.get("sql") or row.get("ground_truth") or "").strip()
        schema = row.get("schema_tables") if isinstance(row.get("schema_tables"), dict) else {}
        return (db_id, q, schema, _clean_spider_sql(sql_raw)) if (q and sql_raw) else None

    text = str(row.get("text") or "")
    m = re.search(r"Convert text to sql:\s*([\s\S]*?)###\s*Response:\s*([\s\S]+)$", text, re.IGNORECASE)
    if not m:
        return None
    inst_body = m.group(1).strip()
    sql_raw = _clean_spider_sql(m.group(2).strip())
    pipe_parts = inst_body.split("|")
    if len(pipe_parts) < 2:
        return None
    question = pipe_parts[0].strip()
    schema = _parse_spider_pipe_schema(pipe_parts[1:])
    if not question or not sql_raw:
        return None
    return db_id, question, schema, sql_raw


def _check_leak_dual(
    leak_filter: EvalLeakageFilter,
    *,
    dialect: str,
    raw_question: str,
    full_question: str,
    sql: str,
    schema_tables: dict[str, list[str]],
    register_self: bool,
) -> tuple[bool, str, str | None]:
    res_full = leak_filter.check_candidate(
        dialect=dialect,
        question=full_question,
        sql=sql,
        schema_tables=schema_tables,
        register_self=False,
    )
    if res_full.leaked:
        return True, res_full.reason, res_full.matched_source
    if raw_question != full_question:
        res_raw = leak_filter.check_candidate(
            dialect=dialect,
            question=raw_question,
            sql=sql,
            schema_tables=schema_tables,
            register_self=False,
        )
        if res_raw.leaked:
            return True, res_raw.reason, res_raw.matched_source
    if register_self:
        leak_filter.check_candidate(
            dialect=dialect,
            question=full_question,
            sql=sql,
            schema_tables=schema_tables,
            register_self=True,
        )
    return False, "ok", None


def write_manifest_markdown(manifest: dict[str, Any], md_path: Path, synthetic_manifest_path: Path | None = None) -> None:
    """Write human-readable data/MANIFEST.md with sources, splits, licences, attribution, SHA-256, and overlap audit."""
    lines: list[str] = [
        "# Data Manifest & Licence Registry (MicroSQL-LLM Phase 2)",
        "",
        f"*Generated: `{manifest['generated_at_utc']}`*",
        "",
        "## Licence & Redistribution Policy",
        "",
        "- **Code licence:** Apache-2.0 (`LICENSE`).",
        "- **Real training corpora (`BIRD train`, `Spider train`, `CoSQL train`):** Licensed under **CC BY-SA 4.0** (attribution + share-alike for redistributed derived datasets). Training on CC BY-SA data is permitted; derived JSONL files and downloaded SQLite caches are **gitignored** (`data/generated/*.jsonl`, `data/real_cache/`) and kept out of the Apache-2.0 code release.",
        "- **Synthetic v1 corpus:** 100% original synthetic SQL + templates generated by `data_gen/` under **Apache-2.0** (zero external training text).",
        "- **Hard-fail split guard:** `data_gen/real_ingest.py` (`assert_no_dev_test_files`) hard-fails if any dev, validation, test, mini-dev, or eval database file appears in training inputs.",
        "- **Model card rule:** Every trained checkpoint must record which datasets trained its weights.",
        "",
        "## Dataset Summary",
        "",
        "| Dataset | Source | Split | Raw Rows | Kept Rows | Dropped Rows | Verification Method(s) | Licence | Input SHA-256 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]

    if synthetic_manifest_path and synthetic_manifest_path.is_file():
        sm = json.loads(synthetic_manifest_path.read_text(encoding="utf-8"))
        methods = ", ".join(f"{k}:{v}" for k, v in sorted(sm.get("by_verification_method", {}).items()))
        lines.append(
            f"| `synthetic_verified_v1` | `data_gen.templates` (banking/telecom/retail) | `train` | {sm['attempts_total']} | **{sm['kept_count']}** | {sm['attempts_total'] - sm['kept_count']} | {methods} | Apache-2.0 | `seed={sm['seed']}` (out: `{sm['output_sha256'][:16]}...`) |"
        )

    for key, src in sorted(manifest["sources"].items()):
        methods = ", ".join(f"{k}:{v}" for k, v in sorted(src.get("by_verification_method", {}).items())) or "—"
        in_sha = (src.get("input_sha256") or "—")
        if len(in_sha) > 16:
            in_sha = f"`{in_sha[:16]}...`"
        lines.append(
            f"| `{key}` | `{src['source']}` | `{src['split']}` | {src['raw_rows']} | **{src['kept_rows']}** | {src['dropped_rows']} | {methods} | {src['licence']} | {in_sha} |"
        )

    lines.extend(
        [
            "",
            f"**Combined Real Train Output:** `{manifest['output_path']}` — **{manifest['kept_total']}** kept / **{manifest['raw_total']}** raw (**{manifest['dropped_total']}** dropped), `{manifest['output_mb']} MB`, SHA-256 `{manifest['output_sha256']}`.",
            "",
            "## Dropped-Row Breakdown by Source & Reason",
            "",
            "| Dataset | Reason | Count |",
            "| :--- | :--- | ---: |",
        ]
    )
    any_drop = False
    for key, src in sorted(manifest["sources"].items()):
        for reason, cnt in sorted(src.get("dropped_by_reason", {}).items()):
            lines.append(f"| `{key}` | `{reason}` | {cnt} |")
            any_drop = True
    if not any_drop:
        lines.append("| — | — | 0 |")

    lines.extend(
        [
            "",
            "## Complexity Breakdown (Kept Real Train Rows)",
            "",
            "| Complexity | Kept Rows |",
            "| :--- | ---: |",
        ]
    )
    for comp, cnt in sorted(manifest.get("by_complexity", {}).items()):
        lines.append(f"| `{comp}` | {cnt} |")

    ev = manifest.get("eval_leakage_index", {})
    lines.extend(
        [
            "",
            "## Zero-Leakage & Eval Overlap Audit",
            "",
            "All candidate training rows are screened against every evaluation set by normalized SQL hash, canonical schema fingerprint, normalized question hash, and 4-gram Jaccard (`>= 0.70`) / containment (`>= 0.80`) overlap.",
            "",
            f"- **Eval SQL hashes indexed:** `{ev.get('eval_sql_hashes', 0)}`",
            f"- **Eval schema fingerprints indexed:** `{ev.get('eval_schema_fingerprints', 0)}`",
            f"- **Eval question hashes indexed:** `{ev.get('eval_question_hashes', 0)}`",
            f"- **Eval 4-gram entries indexed:** `{ev.get('eval_ngram_entries', 0)}`",
            f"- **Eval overlaps dropped across real train sources:** `{manifest.get('eval_overlaps_dropped', 0)}`",
            "",
            "### Indexed Eval Sources",
            "",
        ]
    )
    for s_name, s_cnt in sorted(ev.get("sources_indexed", {}).items()):
        lines.append(f"- `{s_name}`: {s_cnt} entries")

    lines.extend(
        [
            "",
            "## Attribution & Citations",
            "",
        ]
    )
    for key, info in LICENCE_INFO.items():
        lines.append(f"- **`{key}` ({info['licence']}):** {info['attribution']}")
    lines.append(
        "- **`synthetic_verified_v1` (Apache-2.0):** Original banking/telecom/retail SQL templates generated locally by `data_gen/`."
    )
    lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_real_ingestion_pipeline(
    *,
    bird_train_path: str | Path | None = DEFAULT_BIRD_TRAIN_PATH,
    spider_train_path: str | Path | None = DEFAULT_SPIDER_TRAIN_PATH,
    cosql_train_path: str | Path | None = None,
    spider_db_dir: str | Path | None = None,
    bird_db_dir: str | Path | None = None,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    manifest_json_path: str | Path = DEFAULT_MANIFEST_JSON,
    manifest_md_path: str | Path = DEFAULT_MANIFEST_MD,
    synthetic_manifest_path: str | Path | None = DEFAULT_SYNTHETIC_MANIFEST,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Ingest BIRD train, Spider train, and CoSQL train into Prompt 8 JSONL format with strict guards & manifest."""
    root = Path(repo_root)
    input_paths: list[Path] = []
    for p_opt in (bird_train_path, spider_train_path, cosql_train_path):
        if p_opt is not None:
            input_paths.append(Path(p_opt))
    db_dirs: list[Path] = []
    for d_opt in (spider_db_dir, bird_db_dir):
        if d_opt is not None:
            db_dirs.append(Path(d_opt))

    # Hard-fail immediately if ANY dev/val/test/eval file or eval DB is present!
    assert_no_dev_test_files(input_paths, db_dirs=db_dirs, repo_root=root)

    t0 = time.perf_counter()
    leak_filter = EvalLeakageFilter.from_repo(repo_root=root)
    known_eval_dbs = _collect_known_eval_dbs(root)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sp_db_root = Path(spider_db_dir) if spider_db_dir is not None else None
    bd_db_root = Path(bird_db_dir) if bird_db_dir is not None else None
    open_conns: dict[str, sqlite3.Connection] = {}
    db_schemas: dict[str, dict[str, list[str]]] = {}

    def _get_conn_and_schema(base_dir: Path | None, db_id: str) -> tuple[sqlite3.Connection | None, dict[str, list[str]]]:
        if base_dir is None or not db_id:
            return None, {}
        cache_key = f"{base_dir.resolve()}::{db_id}"
        if cache_key in open_conns:
            return open_conns[cache_key], db_schemas[cache_key]
        cand_path = base_dir / db_id / f"{db_id}.sqlite"
        if not cand_path.is_file():
            return None, {}
        conn = _open_ro_sqlite(cand_path)
        sch = _read_sqlite_schema(conn)
        open_conns[cache_key] = conn
        db_schemas[cache_key] = sch
        return conn, sch

    sources_report: dict[str, dict[str, Any]] = {}
    by_complexity: Counter[str] = Counter()
    kept_total = 0
    raw_total = 0
    dropped_total = 0
    eval_overlaps_dropped = 0

    try:
        with out_p.open("w", encoding="utf-8") as fh:
            # --- 1. BIRD train ---
            if bird_train_path is not None and Path(bird_train_path).is_file():
                bp = Path(bird_train_path)
                rows = _load_bird_rows(bp)
                kept = 0
                drops: Counter[str] = Counter()
                methods: Counter[str] = Counter()

                for idx, row in enumerate(rows):
                    db_id = str(row.get("db_id") or "bird").strip()
                    if db_id.lower() in known_eval_dbs:
                        drops["eval_db_overlap"] += 1
                        eval_overlaps_dropped += 1
                        continue
                    raw_q = str(row.get("question") or "").strip()
                    ev = str(row.get("evidence") or "").strip()
                    sql = str(row.get("SQL") or row.get("sql") or "").strip()
                    ddl = str(row.get("schema") or "").strip()
                    if not raw_q or not sql:
                        drops["missing_fields"] += 1
                        continue
                    full_q = f"{raw_q} (Hint: {ev})" if ev else raw_q

                    conn, real_sch = _get_conn_and_schema(bd_db_root, db_id)
                    schema_tables = real_sch if real_sch else parse_ddl_to_schema(ddl)
                    if not schema_tables:
                        drops["schema_parse_failed"] += 1
                        continue

                    leaked, l_reason, _ = _check_leak_dual(
                        leak_filter,
                        dialect="sqlite",
                        raw_question=raw_q,
                        full_question=full_q,
                        sql=sql,
                        schema_tables=schema_tables,
                        register_self=False,
                    )
                    if leaked:
                        drops[l_reason] += 1
                        if l_reason.startswith("eval_leak_"):
                            eval_overlaps_dropped += 1
                        continue

                    if conn is not None:
                        ok, v_reason, rcnt, rhash = _verify_on_sqlite_conn(conn, sql)
                        method = "native_sqlite_db"
                    else:
                        ok, v_reason = _verify_ddl_explain(ddl, sql)
                        rcnt, rhash = 0, None
                        method = "sqlite_ddl_explain"
                    if not ok:
                        drops[v_reason] += 1
                        continue

                    leaked2, l_reason2, _ = _check_leak_dual(
                        leak_filter,
                        dialect="sqlite",
                        raw_question=raw_q,
                        full_question=full_q,
                        sql=sql,
                        schema_tables=schema_tables,
                        register_self=True,
                    )
                    if leaked2:
                        drops[l_reason2] += 1
                        continue

                    comp = classify_sql_complexity(sql)
                    kept += 1
                    kept_total += 1
                    methods[method] += 1
                    by_complexity[comp] += 1
                    rec = {
                        "id": f"bird_tr_{kept:06d}",
                        "source": "bird_train",
                        "split": "train",
                        "domain": db_id,
                        "dialect": "sqlite",
                        "complexity": comp,
                        "category": "bird_real_evidence" if ev else "bird_real",
                        "question": full_q,
                        "schema_tables": schema_tables,
                        "schema_fingerprint": schema_fingerprint(schema_tables),
                        "schema_metadata": {},
                        "gold_sql": sql,
                        "sqlite_sql": sql,
                        "verification": {
                            "passed": True,
                            "reason": "ok",
                            "error": None,
                            "row_count": rcnt,
                            "result_hash": rhash,
                            "method": method,
                        },
                        "provenance": {
                            "source_repo": LICENCE_INFO["bird_train"]["source"],
                            "source_split": "train",
                            "source_row_idx": idx,
                            "db_id": db_id,
                            "licence": LICENCE_INFO["bird_train"]["licence"],
                        },
                    }
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

                raw_cnt = len(rows)
                drop_cnt = raw_cnt - kept
                raw_total += raw_cnt
                dropped_total += drop_cnt
                sources_report["bird_train"] = {
                    **LICENCE_INFO["bird_train"],
                    "input_file": str(bp.name),
                    "input_sha256": _sha256_file(bp),
                    "raw_rows": raw_cnt,
                    "kept_rows": kept,
                    "dropped_rows": drop_cnt,
                    "dropped_by_reason": dict(sorted(drops.items())),
                    "by_verification_method": dict(sorted(methods.items())),
                }

            # --- 2. Spider train ---
            if spider_train_path is not None and Path(spider_train_path).is_file():
                sp = Path(spider_train_path)
                rows = json.loads(sp.read_text(encoding="utf-8"))
                kept = 0
                drops = Counter()
                methods = Counter()

                for idx, row in enumerate(rows):
                    extracted = _extract_spider_row(row)
                    if extracted is None:
                        drops["parse_failed"] += 1
                        continue
                    db_id, question, parsed_sch, sql = extracted
                    if db_id.lower() in known_eval_dbs:
                        drops["eval_db_overlap"] += 1
                        eval_overlaps_dropped += 1
                        continue
                    conn, real_sch = _get_conn_and_schema(sp_db_root, db_id)
                    schema_tables = real_sch if real_sch else parsed_sch
                    if not schema_tables:
                        drops["schema_parse_failed"] += 1
                        continue

                    leaked, l_reason, _ = _check_leak_dual(
                        leak_filter,
                        dialect="sqlite",
                        raw_question=question,
                        full_question=question,
                        sql=sql,
                        schema_tables=schema_tables,
                        register_self=False,
                    )
                    if leaked:
                        drops[l_reason] += 1
                        if l_reason.startswith("eval_leak_"):
                            eval_overlaps_dropped += 1
                        continue

                    if conn is not None:
                        ok, v_reason, rcnt, rhash = _verify_on_sqlite_conn(conn, sql)
                        method = "native_sqlite_db"
                    else:
                        ddl = "; ".join(f'CREATE TABLE "{t}" ({", ".join(chr(34)+c+chr(34)+" TEXT" for c in cs)})' for t, cs in schema_tables.items() if cs)
                        ok, v_reason = _verify_ddl_explain(ddl, sql)
                        rcnt, rhash = 0, None
                        method = "sqlite_ddl_explain"
                    if not ok:
                        drops[v_reason] += 1
                        continue

                    leaked2, l_reason2, _ = _check_leak_dual(
                        leak_filter,
                        dialect="sqlite",
                        raw_question=question,
                        full_question=question,
                        sql=sql,
                        schema_tables=schema_tables,
                        register_self=True,
                    )
                    if leaked2:
                        drops[l_reason2] += 1
                        continue

                    comp = classify_sql_complexity(sql)
                    kept += 1
                    kept_total += 1
                    methods[method] += 1
                    by_complexity[comp] += 1
                    rec = {
                        "id": f"spider_tr_{kept:06d}",
                        "source": "spider_train",
                        "split": "train",
                        "domain": db_id,
                        "dialect": "sqlite",
                        "complexity": comp,
                        "category": "spider_real",
                        "question": question,
                        "schema_tables": schema_tables,
                        "schema_fingerprint": schema_fingerprint(schema_tables),
                        "schema_metadata": {},
                        "gold_sql": sql,
                        "sqlite_sql": sql,
                        "verification": {
                            "passed": True,
                            "reason": "ok",
                            "error": None,
                            "row_count": rcnt,
                            "result_hash": rhash,
                            "method": method,
                        },
                        "provenance": {
                            "source_repo": LICENCE_INFO["spider_train"]["source"],
                            "source_split": "train",
                            "source_row_idx": idx,
                            "db_id": db_id,
                            "licence": LICENCE_INFO["spider_train"]["licence"],
                        },
                    }
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

                raw_cnt = len(rows)
                drop_cnt = raw_cnt - kept
                raw_total += raw_cnt
                dropped_total += drop_cnt
                sources_report["spider_train"] = {
                    **LICENCE_INFO["spider_train"],
                    "input_file": str(sp.name),
                    "input_sha256": _sha256_file(sp),
                    "raw_rows": raw_cnt,
                    "kept_rows": kept,
                    "dropped_rows": drop_cnt,
                    "dropped_by_reason": dict(sorted(drops.items())),
                    "by_verification_method": dict(sorted(methods.items())),
                }

            # --- 3. CoSQL train (standalone final + multi-turn interaction queries) ---
            if cosql_train_path is not None and Path(cosql_train_path).is_file():
                cp = Path(cosql_train_path)
                dialogs = json.loads(cp.read_text(encoding="utf-8"))
                kept = 0
                raw_cnt = 0
                drops = Counter()
                methods = Counter()

                for d_idx, dialog in enumerate(dialogs):
                    db_id = str(dialog.get("database_id") or "").strip()
                    if db_id.lower() in known_eval_dbs:
                        raw_cnt += (1 if (dialog.get("final") or {}).get("query") else 0) + sum(
                            1 for t in (dialog.get("interaction") or []) if t.get("query")
                        )
                        drops["eval_db_overlap"] += (1 if (dialog.get("final") or {}).get("query") else 0) + sum(
                            1 for t in (dialog.get("interaction") or []) if t.get("query")
                        )
                        eval_overlaps_dropped += (1 if (dialog.get("final") or {}).get("query") else 0) + sum(
                            1 for t in (dialog.get("interaction") or []) if t.get("query")
                        )
                        continue
                    conn, real_sch = _get_conn_and_schema(sp_db_root, db_id)

                    candidates: list[tuple[str, str, str, str]] = []  # (raw_q, full_q, sql, category)
                    final = dialog.get("final") or {}
                    f_utt = str(final.get("utterance") or "").strip()
                    f_sql = _clean_spider_sql(str(final.get("query") or "").strip())
                    if f_utt and f_sql:
                        candidates.append((f_utt, f_utt, f_sql, "cosql_final"))

                    prev_utts: list[str] = []
                    for t_idx, turn in enumerate(dialog.get("interaction") or []):
                        t_utt = str(turn.get("utterance") or "").strip()
                        t_sql = _clean_spider_sql(str(turn.get("query") or "").strip())
                        if t_utt and t_sql:
                            if prev_utts:
                                ctx = " | ".join(prev_utts[-2:])
                                full_q = f"Context: {ctx} | Follow-up: {t_utt}"
                                cat = "cosql_followup"
                            else:
                                full_q = t_utt
                                cat = "cosql_turn_0"
                            candidates.append((t_utt, full_q, t_sql, cat))
                        if t_utt:
                            prev_utts.append(t_utt)

                    for raw_q, full_q, sql, cat in candidates:
                        raw_cnt += 1
                        if not real_sch:
                            drops["missing_db_schema"] += 1
                            continue
                        leaked, l_reason, _ = _check_leak_dual(
                            leak_filter,
                            dialect="sqlite",
                            raw_question=raw_q,
                            full_question=full_q,
                            sql=sql,
                            schema_tables=real_sch,
                            register_self=False,
                        )
                        if leaked:
                            drops[l_reason] += 1
                            if l_reason.startswith("eval_leak_"):
                                eval_overlaps_dropped += 1
                            continue

                        if conn is None:
                            drops["missing_sqlite_db"] += 1
                            continue
                        ok, v_reason, rcnt, rhash = _verify_on_sqlite_conn(conn, sql)
                        if not ok:
                            drops[v_reason] += 1
                            continue

                        leaked2, l_reason2, _ = _check_leak_dual(
                            leak_filter,
                            dialect="sqlite",
                            raw_question=raw_q,
                            full_question=full_q,
                            sql=sql,
                            schema_tables=real_sch,
                            register_self=True,
                        )
                        if leaked2:
                            drops[l_reason2] += 1
                            continue

                        comp = classify_sql_complexity(sql)
                        kept += 1
                        kept_total += 1
                        methods["native_sqlite_db"] += 1
                        by_complexity[comp] += 1
                        rec = {
                            "id": f"cosql_tr_{kept:06d}",
                            "source": "cosql_train",
                            "split": "train",
                            "domain": db_id,
                            "dialect": "sqlite",
                            "complexity": comp,
                            "category": cat,
                            "question": full_q,
                            "schema_tables": real_sch,
                            "schema_fingerprint": schema_fingerprint(real_sch),
                            "schema_metadata": {},
                            "gold_sql": sql,
                            "sqlite_sql": sql,
                            "verification": {
                                "passed": True,
                                "reason": "ok",
                                "error": None,
                                "row_count": rcnt,
                                "result_hash": rhash,
                                "method": "native_sqlite_db",
                            },
                            "provenance": {
                                "source_repo": LICENCE_INFO["cosql_train"]["source"],
                                "source_split": "train",
                                "dialog_idx": d_idx,
                                "db_id": db_id,
                                "licence": LICENCE_INFO["cosql_train"]["licence"],
                            },
                        }
                        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

                drop_cnt = raw_cnt - kept
                raw_total += raw_cnt
                dropped_total += drop_cnt
                sources_report["cosql_train"] = {
                    **LICENCE_INFO["cosql_train"],
                    "input_file": str(cp.name),
                    "input_sha256": _sha256_file(cp),
                    "raw_rows": raw_cnt,
                    "kept_rows": kept,
                    "dropped_rows": drop_cnt,
                    "dropped_by_reason": dict(sorted(drops.items())),
                    "by_verification_method": dict(sorted(methods.items())),
                }
    finally:
        for conn in open_conns.values():
            conn.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    out_bytes = out_p.stat().st_size
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_name": "real_train_verified_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "raw_total": raw_total,
        "kept_total": kept_total,
        "dropped_total": dropped_total,
        "eval_overlaps_dropped": eval_overlaps_dropped,
        "elapsed_seconds": elapsed_s,
        "output_path": out_p.name,
        "output_bytes": out_bytes,
        "output_mb": round(out_bytes / (1024 * 1024), 2),
        "output_sha256": _sha256_file(out_p),
        "by_complexity": dict(sorted(by_complexity.items())),
        "sources": sources_report,
        "eval_leakage_index": leak_filter.summary(),
    }

    mj = Path(manifest_json_path)
    mj.parent.mkdir(parents=True, exist_ok=True)
    mj.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    syn_p = Path(synthetic_manifest_path) if synthetic_manifest_path else None
    write_manifest_markdown(manifest, Path(manifest_md_path), synthetic_manifest_path=syn_p)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_gen.real_ingest",
        description="Ingest BIRD/Spider/CoSQL training splits ONLY with hard-fail dev/test guard and licence manifest.",
    )
    parser.add_argument("--bird-train", default=str(DEFAULT_BIRD_TRAIN_PATH))
    parser.add_argument("--spider-train", default=str(DEFAULT_SPIDER_TRAIN_PATH))
    parser.add_argument("--cosql-train", default=None)
    parser.add_argument("--spider-db-dir", default=None)
    parser.add_argument("--bird-db-dir", default=None)
    parser.add_argument("--download-cosql", action="store_true", help="Download CoSQL train JSON + 140 train SQLite DBs only")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--manifest-json", default=str(DEFAULT_MANIFEST_JSON))
    parser.add_argument("--manifest-md", default=str(DEFAULT_MANIFEST_MD))
    args = parser.parse_args(argv)

    cosql_path = args.cosql_train
    spider_db_dir = args.spider_db_dir
    if args.download_cosql:
        dl = download_cosql_train_only(cache_dir=DEFAULT_COSQL_CACHE_DIR, download_dbs=True)
        print("Downloaded CoSQL train-only cache:", json.dumps(dl), file=sys.stderr)
        cosql_path = cosql_path or dl["cosql_train_path"]
        spider_db_dir = spider_db_dir or dl["db_dir"]

    try:
        manifest = run_real_ingestion_pipeline(
            bird_train_path=args.bird_train if args.bird_train else None,
            spider_train_path=args.spider_train if args.spider_train else None,
            cosql_train_path=cosql_path,
            spider_db_dir=spider_db_dir,
            bird_db_dir=args.bird_db_dir,
            output_path=args.output,
            manifest_json_path=args.manifest_json,
            manifest_md_path=args.manifest_md,
        )
    except DevTestSplitViolationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
