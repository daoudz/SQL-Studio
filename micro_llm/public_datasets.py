"""Public SQL Dataset Retrieval, DDL Normalization, Deduplication & Zero-Leakage Splitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "hf_cache"

DATASET_ARTIFACTS: tuple[dict[str, str], ...] = (
    {
        "dataset": "gretelai/synthetic_text_to_sql",
        "repo_id": "gretelai/synthetic_text_to_sql",
        "filename": "synthetic_text_to_sql_train.snappy.parquet",
        "local_name": "gretelai_train.snappy.parquet",
    },
    {
        "dataset": "gretelai/synthetic_text_to_sql",
        "repo_id": "gretelai/synthetic_text_to_sql",
        "filename": "synthetic_text_to_sql_test.snappy.parquet",
        "local_name": "gretelai_test.snappy.parquet",
    },
    {
        "dataset": "b-mc2/sql-create-context",
        "repo_id": "b-mc2/sql-create-context",
        "filename": "sql_create_context_v4.json",
        "local_name": "bmc2_sql_create_context_v4.json",
    },
    {
        "dataset": "knowrohit07/know_sql",
        "repo_id": "knowrohit07/know_sql",
        "filename": "know_sql_val3{ign}.json",
        "local_name": "know_sql_val3.json",
    },
    {
        "dataset": "richardr1126/spider-context-instruct",
        "repo_id": "richardr1126/spider-context-instruct",
        "filename": "train_sql.json",
        "local_name": "spider_context_train.json",
    },
    {
        "dataset": "richardr1126/spider-context-validation",
        "repo_id": "richardr1126/spider-context-validation",
        "filename": "validation_sql.json",
        "local_name": "spider_context_val.json",
    },
    {
        "dataset": "xu3kev/BIRD-SQL-data-train",
        "repo_id": "xu3kev/BIRD-SQL-data-train",
        "filename": "data/train-00000-of-00001-fe8894d41b7815be.parquet",
        "local_name": "bird_sql_train.parquet",
    },
    {
        "dataset": "motherduckdb/duckdb-text2sql-25k",
        "repo_id": "motherduckdb/duckdb-text2sql-25k",
        "filename": "train.jsonl",
        "local_name": "duckdb_text2sql_25k.jsonl",
    },
)

# Unsupported non-SELECT statement prefixes and Postgres/BigQuery-only features
_DISALLOWED_START_RE = re.compile(
    r"^\s*(?:CREATE|INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|EXPLAIN|GRANT|REVOKE|MERGE|PRAGMA|SHOW|DESCRIBE|SET|USE|CALL|BEGIN|COMMIT|ROLLBACK)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_DIALECT_RE = re.compile(
    r"(?:::"
    r"|\bILIKE\b"
    r"|\bDATE_TRUNC\s*\("
    r"|\bARRAY_AGG\s*\("
    r"|\bUNNEST\s*\("
    r"|\bGENERATE_SERIES\s*\("
    r"|\bSTRING_SPLIT\s*\("
    r"|\bREGEXP_MATCHES\s*\("
    r"|\bJSONB?\b"
    r"|->>"
    r"|\bFILTER\s*\(\s*WHERE\b"
    r"|\bRETURNING\b)",
    re.IGNORECASE,
)

_TABLE_CONSTRAINT_RE = re.compile(
    r"^(?:PRIMARY\s+KEY|FOREIGN\s+KEY|UNIQUE|CONSTRAINT|CHECK|INDEX|KEY|FULLTEXT|SPATIAL|EXCLUDE)\b",
    re.IGNORECASE,
)
_CREATE_TABLE_RE = re.compile(
    r"\bCREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?((?:[`\"\[]?[A-Za-z_][\w$]*[`\"\]]?\.)?[`\"\[]?[A-Za-z_][\w$]*[`\"\]]?)\s*\(",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_sql_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", " ", text)
    text = re.sub(r"--[^\r\n]*", " ", text)
    return text


def _find_matching_paren(text: str, open_idx: int) -> int | None:
    depth = 0
    in_quote: str | None = None
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quote is not None:
            if ch == in_quote:
                if i + 1 < n and text[i + 1] == in_quote:
                    i += 2
                    continue
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _split_top_level_commas(body: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    in_quote: str | None = None
    start = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if in_quote is not None:
            if ch == in_quote:
                if i + 1 < n and body[i + 1] == in_quote:
                    i += 2
                    continue
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
        elif ch == "," and depth == 0:
            item = body[start:i].strip()
            if item:
                parts.append(item)
            start = i + 1
        i += 1
    tail = body[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _clean_ident(raw: str) -> str:
    ident = raw.strip().split(".")[-1].strip()
    if len(ident) >= 2 and (
        (ident[0] == "`" and ident[-1] == "`")
        or (ident[0] == '"' and ident[-1] == '"')
        or (ident[0] == "[" and ident[-1] == "]")
    ):
        ident = ident[1:-1]
    return ident.strip()


def parse_ddl_to_schema(ddl_text: str) -> dict[str, list[str]]:
    """Parse CREATE TABLE DDL text (with nested DECIMAL(10,2), PRIMARY KEY(...), etc.) into {table: [cols]}."""
    if not ddl_text or not ddl_text.strip():
        return {}
    cleaned = _strip_sql_comments(ddl_text)
    schema: dict[str, list[str]] = {}
    pos = 0
    while True:
        m = _CREATE_TABLE_RE.search(cleaned, pos)
        if not m:
            break
        tbl_name = _clean_ident(m.group(1))
        open_paren = m.end() - 1
        close_paren = _find_matching_paren(cleaned, open_paren)
        if close_paren is None:
            pos = m.end()
            continue
        body = cleaned[open_paren + 1 : close_paren]
        cols: list[str] = schema.setdefault(tbl_name, [])
        seen_cols = {c.lower() for c in cols}
        for item in _split_top_level_commas(body):
            item_s = item.strip()
            if not item_s or _TABLE_CONSTRAINT_RE.match(item_s):
                continue
            col_m = re.match(r'^([`"\[]?[A-Za-z_][\w$]*[`"\]]?)', item_s)
            if not col_m:
                continue
            col_name = _clean_ident(col_m.group(1))
            if col_name and col_name.lower() not in seen_cols:
                seen_cols.add(col_name.lower())
                cols.append(col_name)
        pos = close_paren + 1
    return {t: c for t, c in schema.items() if c}


def format_compact_schema(
    schema_tables: dict[str, list[str]],
    max_tables: int = 4,
    max_cols: int = 10,
    reference_sql: str = "",
) -> str:
    items = list(schema_tables.items())
    if reference_sql and len(items) > 1:
        ref_lower = reference_sql.lower()
        items.sort(
            key=lambda kv: (
                0 if re.search(rf"\b{re.escape(kv[0].lower())}\b", ref_lower) else 1,
            )
        )
    chosen = items[:max_tables]
    formatted: list[str] = []
    ref_lower = reference_sql.lower() if reference_sql else ""
    for tbl, cols in chosen:
        if ref_lower and len(cols) > max_cols:
            prioritized = [c for c in cols if re.search(rf"\b{re.escape(c.lower())}\b", ref_lower)]
            others = [c for c in cols if c not in prioritized]
            use_cols = (prioritized + others)[:max_cols]
        else:
            use_cols = cols[:max_cols]
        formatted.append(f"{tbl}({','.join(use_cols)})")
    return ";".join(formatted)


def compute_schema_signature(schema_tables: dict[str, list[str]]) -> str:
    canonical = sorted(
        (tbl.lower(), tuple(sorted(c.lower() for c in cols)))
        for tbl, cols in schema_tables.items()
        if cols
    )
    payload = json.dumps(canonical, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def canonical_sql_hash(sql: str) -> str:
    s = _strip_sql_comments(sql or "")
    s = re.sub(r"\s+", " ", s).strip().rstrip(";").strip().lower()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:24]


def normalize_sql_whitespace(sql: str) -> str:
    s = re.sub(r"\s+", " ", (sql or "").strip()).rstrip(";").strip()
    return s


def is_supported_select_sql(sql: str, schema_tables: dict[str, list[str]]) -> bool:
    if not sql or not sql.strip():
        return False
    s = normalize_sql_whitespace(sql)
    # Require ASCII-only SQL so lossless ASCII tokenizer never emits UNK
    try:
        s.encode("ascii")
    except UnicodeEncodeError:
        return False
    if len(s) < 12 or len(s) > 420:
        return False
    # Reject stacked multi-statements
    if ";" in s:
        return False
    if _DISALLOWED_START_RE.match(s):
        return False
    if not re.match(r"^(?:SELECT|WITH)\b", s, re.IGNORECASE):
        return False
    if _UNSUPPORTED_DIALECT_RE.search(s):
        return False
    if not schema_tables:
        return False
    # Validate syntax & table compatibility under SQLite/MySQL baseline
    v_sqlite = validate_sql(s, dialect=SQLDialect.SQLITE, schema_tables=schema_tables)
    if v_sqlite.valid:
        return True
    v_mysql = validate_sql(s, dialect=SQLDialect.MYSQL, schema_tables=schema_tables)
    return v_mysql.valid


def _download_artifact(repo_id: str, filename: str, dest_path: Path, force: bool = False) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        return dest_path

    # Primary: huggingface_hub
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(dest_path.parent / "_hf_dl"),
            force_download=force,
        )
        src = Path(downloaded)
        if src.resolve() != dest_path.resolve():
            dest_path.write_bytes(src.read_bytes())
        return dest_path
    except Exception:
        pass

    # Fallback: direct HTTPS download via requests
    import requests

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    resp = requests.get(url, timeout=120, stream=True)
    resp.raise_for_status()
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp_path.replace(dest_path)
    return dest_path


def _clean_text_ascii(text: str, max_chars: int = 320) -> str | None:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return None
    try:
        s.encode("ascii")
    except UnicodeEncodeError:
        s = s.encode("ascii", errors="ignore").decode("ascii").strip()
    if len(s) < 6:
        return None
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].strip()
    return s


def _normalize_gretelai_row(row: dict[str, Any], source_split: str) -> dict[str, Any] | None:
    sql = normalize_sql_whitespace(str(row.get("sql") or ""))
    prompt = _clean_text_ascii(str(row.get("sql_prompt") or ""), max_chars=260)
    context = str(row.get("sql_context") or "")
    explanation = _clean_text_ascii(str(row.get("sql_explanation") or ""), max_chars=260) or ""
    complexity = str(row.get("sql_complexity") or "basic SQL")
    domain = str(row.get("domain") or "general")

    if not prompt:
        return None
    schema_tables = parse_ddl_to_schema(context)
    if not is_supported_select_sql(sql, schema_tables):
        return None
    # Rough token-length guard so prompt + schema + SQL stays well within max_seq_len=256
    compact_schema = format_compact_schema(schema_tables, max_tables=3, max_cols=8)
    if len(prompt) + len(compact_schema) + len(sql) > 540:
        return None

    return {
        "source": "gretelai/synthetic_text_to_sql",
        "source_split": source_split,
        "id": str(row.get("id") or ""),
        "prompt": prompt,
        "sql": sql,
        "explanation": explanation,
        "complexity": complexity,
        "domain": domain,
        "schema_tables": schema_tables,
        "compact_schema": compact_schema,
        "sql_hash": canonical_sql_hash(sql),
        "schema_sig": compute_schema_signature(schema_tables),
    }


def _normalize_bmc2_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    sql = normalize_sql_whitespace(str(row.get("answer") or ""))
    prompt = _clean_text_ascii(str(row.get("question") or ""), max_chars=240)
    context = str(row.get("context") or "")
    if not prompt:
        return None
    schema_tables = parse_ddl_to_schema(context)
    if not is_supported_select_sql(sql, schema_tables):
        return None
    compact_schema = format_compact_schema(schema_tables, max_tables=3, max_cols=8)
    if len(prompt) + len(compact_schema) + len(sql) > 540:
        return None

    return {
        "source": "b-mc2/sql-create-context",
        "source_split": "train",
        "id": f"bmc2_{idx}",
        "prompt": prompt,
        "sql": sql,
        "explanation": "",
        "complexity": "basic SQL" if "JOIN" not in sql.upper() and "GROUP BY" not in sql.upper() else "joins_or_agg",
        "domain": "general",
        "schema_tables": schema_tables,
        "compact_schema": compact_schema,
        "sql_hash": canonical_sql_hash(sql),
        "schema_sig": compute_schema_signature(schema_tables),
    }


def _classify_sql_complexity(sql: str) -> str:
    su = sql.upper()
    if "WITH " in su and " AS (" in su:
        return "cte"
    if "OVER (" in su or "OVER(" in su:
        return "window_functions"
    if "JOIN" in su and ("GROUP BY" in su or "HAVING" in su):
        return "joins_and_agg"
    if "JOIN" in su:
        return "joins"
    if "GROUP BY" in su or "HAVING" in su or "UNION" in su or "INTERSECT" in su or "EXCEPT" in su:
        return "aggregation_or_set"
    if su.count("SELECT") > 1:
        return "subqueries"
    return "basic SQL"


def _prune_schema_for_query(
    schema_tables: dict[str, list[str]],
    sql: str,
    max_tables: int = 4,
) -> dict[str, list[str]]:
    """Order tables referenced in SQL first so multi-table DBs (Spider/BIRD) keep solvable compact schemas."""
    if len(schema_tables) <= max_tables:
        return schema_tables
    ref_lower = sql.lower()
    used = {t: cols for t, cols in schema_tables.items() if re.search(rf"\b{re.escape(t.lower())}\b", ref_lower)}
    if not used:
        return dict(list(schema_tables.items())[:max_tables])
    ordered: dict[str, list[str]] = dict(used)
    for t, cols in schema_tables.items():
        if t not in ordered and len(ordered) < max_tables:
            ordered[t] = cols
    return ordered


def _normalize_generic_ddl_row(
    *,
    source: str,
    source_split: str,
    rec_id: str,
    prompt_raw: str,
    sql_raw: str,
    ddl_raw: str,
    domain: str = "general",
    explanation_raw: str = "",
) -> dict[str, Any] | None:
    sql = normalize_sql_whitespace(sql_raw)
    prompt = _clean_text_ascii(prompt_raw, max_chars=250)
    explanation = _clean_text_ascii(explanation_raw, max_chars=240) or ""
    if not prompt:
        return None
    full_schema = parse_ddl_to_schema(ddl_raw)
    if not is_supported_select_sql(sql, full_schema):
        return None
    # Compute schema_sig on FULL database schema so multi-table DBs (Spider/BIRD) never split across train/val/test
    full_sig = compute_schema_signature(full_schema)
    focused_schema = _prune_schema_for_query(full_schema, sql, max_tables=3)
    compact_schema = format_compact_schema(focused_schema, max_tables=3, max_cols=8, reference_sql=sql)
    if len(prompt) + len(compact_schema) + len(sql) > 540:
        return None
    return {
        "source": source,
        "source_split": source_split,
        "id": rec_id,
        "prompt": prompt,
        "sql": sql,
        "explanation": explanation,
        "complexity": _classify_sql_complexity(sql),
        "domain": domain,
        "schema_tables": focused_schema,
        "compact_schema": compact_schema,
        "sql_hash": canonical_sql_hash(sql),
        "schema_sig": full_sig,
    }


def _normalize_knowsql_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    return _normalize_generic_ddl_row(
        source="knowrohit07/know_sql",
        source_split="validation",
        rec_id=f"knowsql_{idx}",
        prompt_raw=str(row.get("question") or ""),
        sql_raw=str(row.get("answer") or ""),
        ddl_raw=str(row.get("context") or ""),
        domain="general",
    )


def _clean_spider_sql(sql: str) -> str:
    s = normalize_sql_whitespace(sql)
    # Tighten tokenized Spider formatting like `count ( * )` and `a , b`
    s = re.sub(r"\b(count|sum|avg|min|max)\s+\(", lambda m: f"{m.group(1).upper()}(", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s+,", ",", s)
    # Uppercase standard SQL keywords outside string literals for consistent idiomatic SQL style
    sql_kws = (
        "select", "from", "where", "and", "or", "not", "in", "exists", "between", "like",
        "is", "null", "as", "on", "join", "inner", "left", "right", "outer", "group", "by",
        "having", "order", "asc", "desc", "distinct", "union", "intersect", "except", "limit",
    )
    kw_re = re.compile(r"\b(" + "|".join(sql_kws) + r")\b", re.IGNORECASE)
    parts = re.split(r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")", s)
    for i in range(0, len(parts), 2):
        parts[i] = kw_re.sub(lambda m: m.group(1).upper(), parts[i])
    return "".join(parts)


def _schema_to_ddl(schema_tables: dict[str, list[str]]) -> str:
    return "; ".join(
        f"CREATE TABLE {tbl} ({', '.join(f'{c} TEXT' for c in cols)})"
        for tbl, cols in schema_tables.items()
        if cols
    )


def _parse_spider_pipe_schema(segments: list[str]) -> dict[str, list[str]]:
    schema: dict[str, list[str]] = {}
    for seg in segments:
        seg = seg.strip()
        if not seg or "=" in seg or ":" not in seg:
            continue
        tbl_part, cols_part = seg.split(":", 1)
        tbl = _clean_ident(tbl_part)
        if not tbl or not re.match(r"^[A-Za-z_][\w$]*$", tbl):
            continue
        cols: list[str] = []
        seen: set[str] = set()
        for raw_c in cols_part.split(","):
            c = _clean_ident(raw_c)
            if c and re.match(r"^[A-Za-z_][\w$]*$", c) and c.lower() not in seen:
                seen.add(c.lower())
                cols.append(c)
        if cols:
            schema[tbl] = cols
    return schema


def _parse_spider_hash_schema(db_info: str) -> dict[str, list[str]]:
    schema: dict[str, list[str]] = {}
    for m in re.finditer(r"#\s*([A-Za-z_][\w$]*)\s*\(([^)]+)\)", db_info or ""):
        tbl = _clean_ident(m.group(1))
        cols: list[str] = []
        seen: set[str] = set()
        for raw_c in m.group(2).split(","):
            c = _clean_ident(raw_c)
            if c and re.match(r"^[A-Za-z_][\w$]*$", c) and c.lower() not in seen:
                seen.add(c.lower())
                cols.append(c)
        if cols:
            schema[tbl] = cols
    return schema


def _normalize_spider_instruct_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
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
    if not schema:
        return None
    return _normalize_generic_ddl_row(
        source="richardr1126/spider-context-instruct",
        source_split="train",
        rec_id=f"spider_train_{idx}",
        prompt_raw=question,
        sql_raw=sql_raw,
        ddl_raw=_schema_to_ddl(schema),
        domain=str(row.get("db_id") or "spider"),
    )


def _normalize_spider_val_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    schema = _parse_spider_hash_schema(str(row.get("db_info") or ""))
    if not schema:
        return None
    return _normalize_generic_ddl_row(
        source="richardr1126/spider-context-validation",
        source_split="validation",
        rec_id=f"spider_val_{idx}",
        prompt_raw=str(row.get("question") or ""),
        sql_raw=_clean_spider_sql(str(row.get("ground_truth") or "")),
        ddl_raw=_schema_to_ddl(schema),
        domain=str(row.get("db_id") or "spider"),
    )


def _normalize_bird_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    q = str(row.get("question") or "").strip()
    ev = str(row.get("evidence") or "").strip()
    prompt_raw = f"{q} ({ev})" if ev and len(ev) <= 80 else q
    return _normalize_generic_ddl_row(
        source="xu3kev/BIRD-SQL-data-train",
        source_split="train",
        rec_id=f"bird_{idx}",
        prompt_raw=prompt_raw,
        sql_raw=str(row.get("SQL") or ""),
        ddl_raw=str(row.get("schema") or ""),
        domain=str(row.get("db_id") or "bird"),
    )


def _normalize_duckdb_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    return _normalize_generic_ddl_row(
        source="motherduckdb/duckdb-text2sql-25k",
        source_split="train",
        rec_id=f"duckdb_{idx}",
        prompt_raw=str(row.get("prompt") or ""),
        sql_raw=str(row.get("query") or ""),
        ddl_raw=str(row.get("schema") or ""),
        domain=str(row.get("category") or "analytics"),
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_cache_valid(cache_dir: Path) -> bool:
    manifest_path = cache_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        return False
    for split_name in ("train.jsonl", "val.jsonl", "heldout_test.jsonl"):
        if not (cache_dir / split_name).exists():
            return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_locals = {art["local_name"] for art in DATASET_ARTIFACTS}
        manifest_locals = {art["local_name"] for art in manifest.get("artifacts", [])}
        if not expected_locals.issubset(manifest_locals):
            return False
        for art in manifest.get("artifacts", []):
            local_path = cache_dir / "raw" / art["local_name"]
            if not local_path.exists():
                return False
            if sha256_file(local_path) != art["sha256"]:
                return False
        lc = manifest.get("leakage_checks", {})
        if lc.get("sql_hash_overlap") != 0 or lc.get("schema_fingerprint_overlap") != 0:
            return False
        return True
    except Exception:
        return False


def prepare_public_datasets(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Download, normalize, deduplicate, and zero-leakage group-split public SQL datasets."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    if not force and _is_cache_valid(cdir):
        manifest = json.loads((cdir / "dataset_manifest.json").read_text(encoding="utf-8"))
        print(f"[public_datasets] Cache verified offline at {cdir} (checksums & zero-leakage OK).", flush=True)
        return manifest

    raw_dir = cdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    artifact_records: list[dict[str, Any]] = []
    local_paths: dict[str, Path] = {}
    for art in DATASET_ARTIFACTS:
        dest = raw_dir / art["local_name"]
        print(f"[public_datasets] Ensuring {art['repo_id']}/{art['filename']}...", flush=True)
        _download_artifact(art["repo_id"], art["filename"], dest, force=force)
        digest = sha256_file(dest)
        local_paths[art["local_name"]] = dest
        artifact_records.append(
            {
                "dataset": art["dataset"],
                "repo_id": art["repo_id"],
                "filename": art["filename"],
                "local_name": art["local_name"],
                "bytes": dest.stat().st_size,
                "sha256": digest,
            }
        )

    import pandas as pd

    df_g_test = pd.read_parquet(local_paths["gretelai_test.snappy.parquet"])
    df_g_train = pd.read_parquet(local_paths["gretelai_train.snappy.parquet"])
    bmc2_raw = json.loads(local_paths["bmc2_sql_create_context_v4.json"].read_text(encoding="utf-8"))
    knowsql_raw = json.loads(local_paths["know_sql_val3.json"].read_text(encoding="utf-8"))
    spider_train_raw = json.loads(local_paths["spider_context_train.json"].read_text(encoding="utf-8"))
    spider_val_raw = json.loads(local_paths["spider_context_val.json"].read_text(encoding="utf-8"))
    df_bird_train = pd.read_parquet(local_paths["bird_sql_train.parquet"])
    duckdb_raw = load_jsonl(local_paths["duckdb_text2sql_25k.jsonl"])

    raw_counts = {
        "gretelai_train": int(len(df_g_train)),
        "gretelai_test": int(len(df_g_test)),
        "b_mc2_sql_create_context": int(len(bmc2_raw)),
        "know_sql": int(len(knowsql_raw)),
        "spider_context_train": int(len(spider_train_raw)),
        "spider_context_val": int(len(spider_val_raw)),
        "bird_sql_train": int(len(df_bird_train)),
        "duckdb_text2sql_25k": int(len(duckdb_raw)),
    }

    # STEP 1: Index gretelai official test split FIRST
    heldout_test_rows: list[dict[str, Any]] = []
    seen_sql_hashes: set[str] = set()
    test_schema_sigs: set[str] = set()

    for row in df_g_test.to_dict(orient="records"):
        rec = _normalize_gretelai_row(row, source_split="test")
        if rec is None:
            continue
        if rec["sql_hash"] in seen_sql_hashes:
            continue
        seen_sql_hashes.add(rec["sql_hash"])
        test_schema_sigs.add(rec["schema_sig"])
        heldout_test_rows.append(rec)

    # Also index any frozen_eval.json schemas/SQL hashes so they can NEVER leak into train/val
    frozen_eval_path = cdir / "frozen_eval.json"
    frozen_sql_hashes: set[str] = set()
    frozen_schema_sigs: set[str] = set()
    if frozen_eval_path.exists():
        frozen_bench = json.loads(frozen_eval_path.read_text(encoding="utf-8"))
        for gs in frozen_bench.get("generate_samples", []):
            frozen_sql_hashes.add(canonical_sql_hash(gs.get("target_sql", "")))
            st = gs.get("schema_tables") or {}
            if st:
                frozen_schema_sigs.add(compute_schema_signature(st))

    # STEP 2: Reproduce exact v1 gretelai_train + b-mc2 group split first so v1 heldout_test & frozen_eval stay 100% locked
    v1_pool_rows: list[dict[str, Any]] = []
    excluded_test_collisions = 0

    for row in df_g_train.to_dict(orient="records"):
        rec = _normalize_gretelai_row(row, source_split="train")
        if rec is None:
            continue
        if rec["sql_hash"] in seen_sql_hashes or rec["schema_sig"] in test_schema_sigs:
            excluded_test_collisions += 1
            continue
        seen_sql_hashes.add(rec["sql_hash"])
        v1_pool_rows.append(rec)

    for idx, row in enumerate(bmc2_raw):
        rec = _normalize_bmc2_row(row, idx)
        if rec is None:
            continue
        if rec["sql_hash"] in seen_sql_hashes or rec["schema_sig"] in test_schema_sigs:
            excluded_test_collisions += 1
            continue
        seen_sql_hashes.add(rec["sql_hash"])
        v1_pool_rows.append(rec)

    # Group-split v1 pool by schema_signature with exact seed=42
    v1_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in v1_pool_rows:
        v1_groups[rec["schema_sig"]].append(rec)

    v1_sig_keys = sorted(v1_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(v1_sig_keys)

    total_v1_pool = len(v1_pool_rows)
    target_v1_val = int(total_v1_pool * 0.075)
    target_v1_extra_test = int(total_v1_pool * 0.075)

    val_rows: list[dict[str, Any]] = []
    extra_test_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []

    for sig in v1_sig_keys:
        grp = v1_groups[sig]
        if len(val_rows) < target_v1_val:
            val_rows.extend(grp)
        elif len(extra_test_rows) < target_v1_extra_test:
            extra_test_rows.extend(grp)
        else:
            train_rows.extend(grp)

    heldout_test_rows.extend(extra_test_rows)

    # Lock ALL held-out & validation schema_sigs and sql_hashes before ingesting new datasets
    locked_test_sigs = {r["schema_sig"] for r in heldout_test_rows} | frozen_schema_sigs
    locked_test_hashes = {r["sql_hash"] for r in heldout_test_rows} | frozen_sql_hashes
    locked_val_sigs = {r["schema_sig"] for r in val_rows}
    locked_train_sigs = {r["schema_sig"] for r in train_rows}

    # STEP 3: Ingest 4 additional public SQL datasets (know_sql, Spider, BIRD-SQL, DuckDB-25k)
    # Strictly exclude any row colliding with locked heldout_test or frozen_eval (by sql_hash OR schema_sig),
    # and keep existing train/val schema_sigs disjoint from new split assignments.
    new_pool_rows: list[dict[str, Any]] = []
    new_rows_by_source: dict[str, int] = defaultdict(int)

    def _ingest_new(rec: dict[str, Any] | None) -> None:
        nonlocal excluded_test_collisions
        if rec is None:
            return
        if rec["sql_hash"] in locked_test_hashes or rec["schema_sig"] in locked_test_sigs:
            excluded_test_collisions += 1
            return
        if rec["sql_hash"] in seen_sql_hashes:
            return
        # If a new row shares a schema_sig already assigned to v1 val or train, keep it in that exact split (zero cross-split leakage)
        seen_sql_hashes.add(rec["sql_hash"])
        new_rows_by_source[rec["source"]] += 1
        if rec["schema_sig"] in locked_val_sigs:
            val_rows.append(rec)
        elif rec["schema_sig"] in locked_train_sigs:
            train_rows.append(rec)
        else:
            new_pool_rows.append(rec)

    for idx, row in enumerate(knowsql_raw):
        _ingest_new(_normalize_knowsql_row(row, idx))
    for idx, row in enumerate(spider_train_raw):
        _ingest_new(_normalize_spider_instruct_row(row, idx))
    for idx, row in enumerate(spider_val_raw):
        _ingest_new(_normalize_spider_val_row(row, idx))
    for idx, row in enumerate(df_bird_train.to_dict(orient="records")):
        _ingest_new(_normalize_bird_row(row, idx))
    for idx, row in enumerate(duckdb_raw):
        _ingest_new(_normalize_duckdb_row(row, idx))

    # Group-split remaining brand-new schemas into train (85%), val (7.5%), heldout_test (7.5%)
    new_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in new_pool_rows:
        new_groups[rec["schema_sig"]].append(rec)

    new_sig_keys = sorted(new_groups.keys())
    rng_new = random.Random(seed + 100)
    rng_new.shuffle(new_sig_keys)

    target_new_val = int(len(new_pool_rows) * 0.075)
    target_new_test = int(len(new_pool_rows) * 0.075)
    added_new_val = 0
    added_new_test = 0

    for sig in new_sig_keys:
        grp = new_groups[sig]
        if added_new_val < target_new_val:
            val_rows.extend(grp)
            added_new_val += len(grp)
        elif added_new_test < target_new_test:
            heldout_test_rows.extend(grp)
            added_new_test += len(grp)
        else:
            train_rows.extend(grp)

    # Shuffle rows within each split deterministically
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(heldout_test_rows)

    # Strict leakage verification assertions (including explicit frozen_eval.json checks)
    train_hashes = {r["sql_hash"] for r in train_rows}
    val_hashes = {r["sql_hash"] for r in val_rows}
    test_hashes = {r["sql_hash"] for r in heldout_test_rows}

    train_sigs = {r["schema_sig"] for r in train_rows}
    val_sigs = {r["schema_sig"] for r in val_rows}
    test_sigs = {r["schema_sig"] for r in heldout_test_rows}

    sql_hash_overlap = (
        len(train_hashes & val_hashes)
        + len(train_hashes & test_hashes)
        + len(val_hashes & test_hashes)
        + len(train_hashes & frozen_sql_hashes)
        + len(val_hashes & frozen_sql_hashes)
    )
    schema_fingerprint_overlap = (
        len(train_sigs & val_sigs)
        + len(train_sigs & test_sigs)
        + len(val_sigs & test_sigs)
        + len(train_sigs & frozen_schema_sigs)
        + len(val_sigs & frozen_schema_sigs)
    )

    assert sql_hash_overlap == 0, f"SQL hash leakage detected across splits: {sql_hash_overlap}"
    assert schema_fingerprint_overlap == 0, f"Schema signature leakage detected across splits: {schema_fingerprint_overlap}"

    _write_jsonl(cdir / "train.jsonl", train_rows)
    _write_jsonl(cdir / "val.jsonl", val_rows)
    _write_jsonl(cdir / "heldout_test.jsonl", heldout_test_rows)

    source_split_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "heldout_test": 0})
    for r in train_rows:
        source_split_counts[r["source"]]["train"] += 1
    for r in val_rows:
        source_split_counts[r["source"]]["val"] += 1
    for r in heldout_test_rows:
        source_split_counts[r["source"]]["heldout_test"] += 1

    manifest = {
        "version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "artifacts": artifact_records,
        "raw_row_counts": raw_counts,
        "excluded_test_collisions": excluded_test_collisions,
        "source_split_counts": dict(source_split_counts),
        "filtered_split_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "heldout_test": len(heldout_test_rows),
            "total_filtered_unique": len(train_rows) + len(val_rows) + len(heldout_test_rows),
        },
        "unique_schema_counts": {
            "train": len(train_sigs),
            "val": len(val_sigs),
            "heldout_test": len(test_sigs),
        },
        "leakage_checks": {
            "sql_hash_overlap": sql_hash_overlap,
            "schema_fingerprint_overlap": schema_fingerprint_overlap,
            "frozen_eval_sql_hash_overlap": len(train_hashes & frozen_sql_hashes) + len(val_hashes & frozen_sql_hashes),
            "frozen_eval_schema_overlap": len(train_sigs & frozen_schema_sigs) + len(val_sigs & frozen_schema_sigs),
            "zero_leakage_verified": True,
        },
    }
    (cdir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[public_datasets] Prepared train={len(train_rows)}, val={len(val_rows)}, "
        f"heldout_test={len(heldout_test_rows)} across {len(source_split_counts)} datasets "
        f"(sql_hash_overlap=0, schema_overlap=0).",
        flush=True,
    )
    return manifest


def build_frozen_heldout_benchmark(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    seed: int = 20260401,
) -> dict[str, Any]:
    """Create or load a deterministic stratified held-out benchmark (300 generate + 1500 classify/validate)."""
    cdir = Path(cache_dir)
    bench_path = cdir / "frozen_eval.json"
    if bench_path.exists():
        return json.loads(bench_path.read_text(encoding="utf-8"))

    heldout_rows = load_jsonl(cdir / "heldout_test.jsonl")
    rng = random.Random(seed)

    gretel_rows = [r for r in heldout_rows if r["source"] == "gretelai/synthetic_text_to_sql"]
    bmc2_rows = [r for r in heldout_rows if r["source"] == "b-mc2/sql-create-context"]

    # Stratify 300 generate samples across gretelai complexities + b-mc2, across all 5 dialects
    basic_gretel = [r for r in gretel_rows if "basic" in r["complexity"].lower()]
    complex_gretel = [r for r in gretel_rows if "basic" not in r["complexity"].lower()]
    rng.shuffle(basic_gretel)
    rng.shuffle(complex_gretel)
    rng.shuffle(bmc2_rows)

    chosen_gen_raw = basic_gretel[:120] + complex_gretel[:100] + bmc2_rows[:80]
    if len(chosen_gen_raw) < 300:
        remainder = [r for r in heldout_rows if r not in chosen_gen_raw]
        rng.shuffle(remainder)
        chosen_gen_raw.extend(remainder[: 300 - len(chosen_gen_raw)])
    chosen_gen_raw = chosen_gen_raw[:300]

    dialects = ("oracle", "teradata", "mssql", "mysql", "sqlite")
    generate_samples: list[dict[str, Any]] = []
    for idx, rec in enumerate(chosen_gen_raw):
        d = dialects[idx % len(dialects)]
        target_sql = rec["sql"]
        if d != "sqlite":
            tr = transpile_sql(rec["sql"], source_dialect="sqlite", target_dialect=d, pretty=False).translated_sql
            v = validate_sql(tr, dialect=d, schema_tables=rec["schema_tables"])
            if v.valid:
                target_sql = tr
            else:
                d = "sqlite"
        generate_samples.append(
            {
                "id": rec["id"],
                "source": rec["source"],
                "complexity": rec["complexity"],
                "dialect": d,
                "prompt": rec["prompt"],
                "compact_schema": rec["compact_schema"],
                "schema_tables": rec["schema_tables"],
                "target_sql": target_sql,
            }
        )

    # Import dataset helpers lazily to avoid circular imports
    from micro_llm.dataset import (
        DOMAIN_TABLES,
        _build_raw_classify_sql,
        build_conditioned_validate_examples,
        build_raw_validity_examples,
        extract_issue_vector,
    )

    classify_validate_samples: list[dict[str, Any]] = []
    # 500 tag-free dialect + issue raw SQL samples (100 per dialect)
    for idx in range(500):
        d = dialects[idx % len(dialects)]
        dom = DOMAIN_TABLES[idx % len(DOMAIN_TABLES)]
        raw_sql = _build_raw_classify_sql(d, dom, rng)
        classify_validate_samples.append(
            {
                "kind": "raw_dialect_issue",
                "dialect": d,
                "text": raw_sql,
                "issue_labels": extract_issue_vector(raw_sql, d),
                "validity_label": None,
            }
        )

    # 500 raw dialect-agnostic syntax/safety validity samples (250 valid, 250 invalid)
    raw_val_examples = build_raw_validity_examples(heldout_rows, count=500, rng=rng)
    for ex in raw_val_examples:
        classify_validate_samples.append(
            {
                "kind": "raw_validity",
                "dialect": None,
                "text": ex["text"],
                "issue_labels": None,
                "validity_label": ex["validity_label"],
            }
        )

    # 500 dialect- and schema-conditioned <|task:validate|> samples (250 valid, 250 invalid)
    cond_val_examples = build_conditioned_validate_examples(heldout_rows, count=500, rng=rng)
    for ex in cond_val_examples:
        classify_validate_samples.append(
            {
                "kind": "conditioned_validate",
                "dialect": ex["dialect"],
                "text": ex["prompt_text"],
                "issue_labels": None,
                "validity_label": ex["validity_label"],
            }
        )

    bench = {
        "version": 1,
        "seed": seed,
        "generate_count": len(generate_samples),
        "classify_validate_count": len(classify_validate_samples),
        "generate_samples": generate_samples,
        "classify_validate_samples": classify_validate_samples,
    }
    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    return bench


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve and prepare zero-leakage public SQL datasets")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = prepare_public_datasets(cache_dir=args.cache_dir, force=args.force, seed=args.seed)
    print(json.dumps(manifest["filtered_split_counts"], indent=2))
