"""Execution-Based SQL Evaluation Harness for MicroSQL-LM.

Evaluates generated SQL by executing it read-only against shipped SQLite
databases and comparing result sets against gold SQL:

- **Valid-execution rate**: fraction of evaluated examples where the generated
  SQL executed without error against the target SQLite file.
- **Execution match**: fraction of evaluated examples where predicted and gold
  result sets are equal as multisets, compared order-sensitively only when the
  gold query has a top-level ``ORDER BY`` clause.

Before scoring, every evaluation set is deduplicated against the training
corpus referenced by ``data/hf_cache/dataset_manifest.json`` by both normalized
SQL hash and normalized question hash, reporting exact dropped counts.

Spider 1.0 dev is intentionally refused because
``data/hf_cache/dataset_manifest.json`` includes
``richardr1126/spider-context-validation`` (1,034 rows = Spider 1.0 dev).

Usage:
    python -m micro_llm.execution_eval --dataset birdsql/bird_mini_dev --model-dir models --limit 500
    python -m micro_llm.execution_eval --dataset kaggledbqa --model-dir models
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from micro_llm.hard_mining import classify_failure_classes, empty_failure_class_counts
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.tokenizer import MicroSQLTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
PREBUILT_DEDUPE_INDEX_NAME = "train_hash_index.jsonl.gz"
DEFAULT_MODEL_DIR = REPO_ROOT / "models"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "hf_cache" / "dataset_manifest.json"
DEFAULT_EVAL_CACHE_DIR = REPO_ROOT / "data" / "eval_cache"

BIRD_MINIDEV_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
BIRD_HF_ROWS_API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=birdsql/bird_mini_dev&config=default&split=mini_dev_sqlite&offset={offset}&length={length}"
)

KAGGLEDBQA_DBS = (
    "GeoNuclearData",
    "GreaterManchesterCrime",
    "Pesticide",
    "StudentMathScore",
    "TheHistoryofBaseball",
    "USWildFires",
    "WhatCDHipHop",
    "WorldSoccerDataBase",
)
KAGGLEDBQA_EXAMPLE_URL = (
    "https://raw.githubusercontent.com/Chia-Hsuan-Lee/KaggleDBQA/main/examples/{db}_test.json"
)
KAGGLEDBQA_DB_ZIP_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1YM3ZK-yyUflnUKWNuduVZxGdwEnQr77c&export=download&confirm=t"
)
KAGGLEDBQA_DRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1g-Y9Up2_mtQijqUXBNcTWmsFIvsFnV7f"
)

CONTAMINATED_DATASETS = frozenset(
    {
        "spider",
        "spider_dev",
        "spider-dev",
        "spider1",
        "spider_1.0_dev",
        "xlangai/spider",
        "richardr1126/spider-context-validation",
    }
)


# ---------------------------------------------------------------------------
# Normalization & Deduplication
# ---------------------------------------------------------------------------


def normalize_sql(sql: str) -> str:
    """Normalize SQL with a quote-aware pass: strip comments outside literals, normalize spacing around parens/commas, trim semicolons, and lowercase."""
    if not sql:
        return ""
    out: list[str] = []
    n = len(sql)
    i = 0

    def _emit_space() -> None:
        if out and out[-1] not in (" ", "("):
            out.append(" ")

    while i < n:
        ch = sql[i]

        # Line comment outside literals/identifiers
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] not in ("\n", "\r"):
                i += 1
            _emit_space()
            continue

        # Block comment outside literals/identifiers
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            _emit_space()
            continue

        # Quoted strings or identifiers: preserve interior characters verbatim (lowercased)
        if ch in ("'", '"', "`"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(sql[start:i].lower())
            continue

        # Bracketed identifier: [...]
        if ch == "[":
            start = i
            i += 1
            while i < n and sql[i] != "]":
                i += 1
            if i < n:
                i += 1
            out.append(sql[start:i].lower())
            continue

        if ch.isspace():
            _emit_space()
            i += 1
            continue

        # Normalize spacing around SQL punctuation outside literals (e.g. `count ( * )` -> `count(*)`, `a , b` -> `a, b`)
        if ch == "(":
            if out and out[-1] == " ":
                # Keep space before '(' after keywords/operators, drop after function names like COUNT ( * )
                prev_word = []
                k = len(out) - 2
                while k >= 0 and (out[k].isalnum() or out[k] == "_"):
                    prev_word.append(out[k])
                    k -= 1
                word = "".join(reversed(prev_word))
                if word in {"count", "sum", "avg", "min", "max", "distinct", "cast", "substr", "round", "coalesce", "nullif", "ifnull", "lower", "upper", "length", "abs", "strftime", "date", "datetime", "replace", "instr", "group_concat"}:
                    out.pop()
            out.append("(")
            i += 1
            continue

        if ch == ")":
            if out and out[-1] == " ":
                out.pop()
            out.append(")")
            i += 1
            continue

        if ch == ",":
            if out and out[-1] == " ":
                out.pop()
            out.append(", ")
            i += 1
            continue

        out.append(ch.lower())
        i += 1

    text = "".join(out).strip()
    while text.endswith(";"):
        text = text[:-1].strip()
    return re.sub(r"\s+", " ", text)


def normalized_sql_hash(sql: str) -> str:
    """Return SHA-256 hex digest of normalized SQL."""
    return hashlib.sha256(normalize_sql(sql).encode("utf-8")).hexdigest()


def normalize_question(question: str) -> str:
    """Normalize a natural-language question by lowercasing, collapsing spaces, and trimming terminal punctuation."""
    text = re.sub(r"\s+", " ", (question or "").strip()).lower()
    text = text.rstrip("?!.").strip()
    return text


def normalized_question_hash(question: str) -> str:
    """Return SHA-256 hex digest of a normalized question."""
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()


@dataclass
class DedupeIndex:
    sql_hashes: set[str] = field(default_factory=set)
    question_hashes: set[str] = field(default_factory=set)
    sources_indexed: list[str] = field(default_factory=list)
    skipped_sources: list[str] = field(default_factory=list)

    def add_pair(self, sql: str | None, question: str | None) -> None:
        if sql:
            norm_s = normalize_sql(sql)
            if norm_s:
                self.sql_hashes.add(hashlib.sha256(norm_s.encode("utf-8")).hexdigest())
        if question:
            q_str = str(question).strip()
            if q_str:
                norm_q = normalize_question(q_str)
                if norm_q:
                    self.question_hashes.add(hashlib.sha256(norm_q.encode("utf-8")).hexdigest())
                # Also strip BIRD-style appended "(evidence)" suffix when present
                if " (" in q_str and q_str.endswith(")"):
                    base_q = normalize_question(q_str[: q_str.rfind(" (")])
                    if base_q:
                        self.question_hashes.add(hashlib.sha256(base_q.encode("utf-8")).hexdigest())


@dataclass
class EvalExample:
    example_id: str
    db_id: str
    db_path: Path
    question: str
    gold_sql: str
    evidence: str = ""
    difficulty: str = ""


@dataclass
class DedupeStats:
    total_before_dedupe: int
    dropped_by_sql_hash: int
    dropped_by_question_hash: int
    dropped_by_both: int
    total_dropped: int
    total_after_dedupe: int
    indexed_sql_hashes: int
    indexed_question_hashes: int
    sources_indexed: list[str]
    skipped_sources: list[str]
    complete: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_before_dedupe": self.total_before_dedupe,
            "dropped_by_sql_hash": self.dropped_by_sql_hash,
            "dropped_by_question_hash": self.dropped_by_question_hash,
            "dropped_by_both": self.dropped_by_both,
            "total_dropped": self.total_dropped,
            "total_after_dedupe": self.total_after_dedupe,
            "indexed_sql_hashes": self.indexed_sql_hashes,
            "indexed_question_hashes": self.indexed_question_hashes,
            "sources_indexed": self.sources_indexed,
            "skipped_sources": self.skipped_sources,
            "complete": self.complete,
            "warnings": self.warnings,
        }


def _index_parquet_file(path: Path, index: DedupeIndex) -> bool:
    """Index SQL and question columns from a parquet file if pyarrow or pandas is available."""
    sql_cols = ("sql", "SQL", "query", "answer", "ground_truth")
    q_cols = ("sql_prompt", "question", "prompt")
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pf = pq.ParquetFile(path)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in (*sql_cols, *q_cols) if c in avail]
        if not cols:
            return True
        table = pq.read_table(path, columns=cols)
        pydict = table.to_pydict()
        nrows = table.num_rows
        s_present = [c for c in sql_cols if c in pydict]
        q_present = [c for c in q_cols if c in pydict]
        for i in range(nrows):
            for c in s_present:
                v = pydict[c][i]
                if v:
                    index.add_pair(str(v), None)
            for c in q_present:
                v = pydict[c][i]
                if v:
                    index.add_pair(None, str(v))
        return True
    except ImportError:
        pass

    try:
        import pandas as pd  # type: ignore[import-not-found]

        df = pd.read_parquet(path)
        for c in sql_cols:
            if c in df.columns:
                for v in df[c].dropna():
                    index.add_pair(str(v), None)
        for c in q_cols:
            if c in df.columns:
                for v in df[c].dropna():
                    index.add_pair(None, str(v))
        return True
    except ImportError:
        return False


def load_manifest_dedupe_index(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    *,
    use_prebuilt_index: bool = True,
) -> DedupeIndex:
    """Build normalized SQL-hash and question-hash sets from dataset_manifest.json and its cached splits/artifacts."""
    mpath = Path(manifest_path)
    if not mpath.exists() and (REPO_ROOT / "dataset_manifest.json").exists():
        mpath = REPO_ROOT / "dataset_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    cache_dir = mpath.parent
    index = DedupeIndex()

    # 1. Index processed JSONL splits alongside dataset_manifest.json (covers all filtered rows across all 7 repos)
    for split_name in ("train.jsonl", "val.jsonl", "heldout_test.jsonl"):
        sp = cache_dir / split_name
        if not sp.exists():
            index.skipped_sources.append(f"{split_name} (not cached locally)")
            continue
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                index.add_pair(row.get("sql"), row.get("prompt"))
        index.sources_indexed.append(split_name)

    # 2. Index frozen_eval.json generation samples if present
    frozen_path = cache_dir / "frozen_eval.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        for gs in frozen.get("generate_samples", []):
            index.add_pair(gs.get("target_sql"), gs.get("prompt"))
        index.sources_indexed.append("frozen_eval.json")

    # 3. Index raw manifest artifacts when locally cached under raw/
    raw_dir = cache_dir / "raw"
    spider_re = re.compile(r"Convert text to sql:\s*([\s\S]*?)###\s*Response:\s*([\s\S]+)$", re.IGNORECASE)
    for art in manifest.get("artifacts", []):
        local_name = str(art.get("local_name") or "")
        if not local_name:
            continue
        raw_path = raw_dir / local_name
        if not raw_path.exists():
            index.skipped_sources.append(f"raw/{local_name} (not cached locally)")
            continue
        if local_name.endswith(".parquet"):
            if _index_parquet_file(raw_path, index):
                index.sources_indexed.append(f"raw/{local_name}")
            else:
                index.skipped_sources.append(
                    f"raw/{local_name} (pyarrow/pandas unavailable; raw filtered-out rows not indexed — install pyarrow for full raw coverage)"
                )
        elif local_name.endswith(".jsonl"):
            with raw_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    sql_v = row.get("sql") or row.get("SQL") or row.get("query") or row.get("answer") or row.get("ground_truth")
                    q_v = row.get("sql_prompt") or row.get("question") or row.get("prompt")
                    index.add_pair(sql_v, q_v)
            index.sources_indexed.append(f"raw/{local_name}")
        elif local_name.endswith(".json"):
            data = json.loads(raw_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for row in data:
                    if not isinstance(row, dict):
                        continue
                    sql_v = row.get("sql") or row.get("SQL") or row.get("query") or row.get("answer") or row.get("ground_truth")
                    q_v = row.get("sql_prompt") or row.get("question") or row.get("prompt")
                    if row.get("text") and (not sql_v or not q_v):
                        m = spider_re.search(str(row["text"]))
                        if m:
                            q_v = q_v or m.group(1).split("|")[0]
                            sql_v = sql_v or m.group(2)
                    index.add_pair(sql_v, q_v)
            index.sources_indexed.append(f"raw/{local_name}")

    # 4. Fall back to the prebuilt compact hash index when raw/split files are absent (e.g. clean clone)
    prebuilt_path = cache_dir / PREBUILT_DEDUPE_INDEX_NAME
    if use_prebuilt_index and index.skipped_sources and prebuilt_path.is_file():
        with gzip.open(prebuilt_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                kind = entry.get("k")
                digest = str(entry.get("h") or "").strip().lower()
                if not digest:
                    continue
                if kind == "sql":
                    index.sql_hashes.add(digest)
                elif kind == "q":
                    index.question_hashes.add(digest)
        index.sources_indexed.append(PREBUILT_DEDUPE_INDEX_NAME)
        index.skipped_sources.clear()

    return index


def dedupe_eval_examples(
    examples: list[EvalExample],
    dedupe_index: DedupeIndex,
) -> tuple[list[EvalExample], DedupeStats]:
    """Filter out evaluation examples colliding with training manifest by normalized SQL hash or question hash."""
    kept: list[EvalExample] = []
    dropped_sql = 0
    dropped_q = 0
    dropped_both = 0

    for ex in examples:
        sql_h = normalized_sql_hash(ex.gold_sql)
        q_h = normalized_question_hash(ex.question)
        sql_hit = (sql_h in dedupe_index.sql_hashes) or (sql_h[:16] in dedupe_index.sql_hashes)
        q_hit = (q_h in dedupe_index.question_hashes) or (q_h[:16] in dedupe_index.question_hashes)
        if sql_hit and q_hit:
            dropped_both += 1
            dropped_sql += 1
            dropped_q += 1
        elif sql_hit:
            dropped_sql += 1
        elif q_hit:
            dropped_q += 1
        else:
            kept.append(ex)

    total_dropped = len(examples) - len(kept)
    warnings: list[str] = []
    if len(dedupe_index.sql_hashes) == 0 and len(dedupe_index.question_hashes) == 0:
        warnings.append(
            "Dedupe index is EMPTY (0 SQL hashes, 0 question hashes): no training splits or raw manifest "
            "artifacts were found locally next to dataset_manifest.json. Hydrate data/hf_cache/ via "
            "'python -m micro_llm.public_datasets' to perform full manifest deduplication."
        )
    elif (
        "train.jsonl" not in dedupe_index.sources_indexed
        and PREBUILT_DEDUPE_INDEX_NAME not in dedupe_index.sources_indexed
        and not any(s.startswith("raw/") for s in dedupe_index.sources_indexed)
    ):
        warnings.append(
            "Dedupe index lacks training data (neither train.jsonl nor raw/ manifest artifacts were found "
            "locally). Hydrate data/hf_cache/ via 'python -m micro_llm.public_datasets' for full deduplication."
        )
    if dedupe_index.skipped_sources:
        warnings.append(
            f"{len(dedupe_index.skipped_sources)} manifest source(s) skipped during deduplication: "
            + "; ".join(dedupe_index.skipped_sources[:4])
            + (f" (+{len(dedupe_index.skipped_sources) - 4} more)" if len(dedupe_index.skipped_sources) > 4 else "")
        )

    stats = DedupeStats(
        total_before_dedupe=len(examples),
        dropped_by_sql_hash=dropped_sql,
        dropped_by_question_hash=dropped_q,
        dropped_by_both=dropped_both,
        total_dropped=total_dropped,
        total_after_dedupe=len(kept),
        indexed_sql_hashes=len(dedupe_index.sql_hashes),
        indexed_question_hashes=len(dedupe_index.question_hashes),
        sources_indexed=list(dedupe_index.sources_indexed),
        skipped_sources=list(dedupe_index.skipped_sources),
        complete=len(warnings) == 0,
        warnings=warnings,
    )
    return kept, stats


# ---------------------------------------------------------------------------
# Top-Level ORDER BY Detection
# ---------------------------------------------------------------------------


def has_top_level_order_by(sql: str) -> bool:
    """Return True iff SQL contains an ORDER BY clause at parenthesis depth 0 outside literals/comments/quoted idents."""
    if not sql:
        return False
    n = len(sql)
    i = 0
    depth = 0
    prev_top_token = ""

    while i < n:
        ch = sql[i]

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] not in ("\n", "\r"):
                i += 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            continue

        # Quoted strings or identifiers: '...', "...", `...`
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            if depth == 0:
                prev_top_token = ""
            continue

        # Bracketed identifier: [...]
        if ch == "[":
            i += 1
            while i < n and sql[i] != "]":
                i += 1
            i += 1
            if depth == 0:
                prev_top_token = ""
            continue

        if ch == "(":
            depth += 1
            i += 1
            continue

        if ch == ")":
            if depth > 0:
                depth -= 1
            if depth == 0:
                prev_top_token = ""
            i += 1
            continue

        # Unquoted keyword / identifier
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (sql[i].isalnum() or sql[i] in ("_", "$")):
                i += 1
            if depth == 0:
                tok = sql[start:i].upper()
                if prev_top_token == "ORDER" and tok == "BY":
                    return True
                prev_top_token = tok
            continue

        if not ch.isspace() and depth == 0:
            prev_top_token = ""
        i += 1

    return False


# ---------------------------------------------------------------------------
# Read-Only SQLite Execution & Result Set Comparison
# ---------------------------------------------------------------------------


def normalize_cell(value: Any) -> tuple[str, Any]:
    """Convert a SQLite cell value into a hashable, type-safe normalized representation."""
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("int", int(value))
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if math.isnan(value):
            return ("nan", None)
        if math.isinf(value):
            return ("inf", 1 if value > 0 else -1)
        rounded = round(value, 6)
        if rounded == 0.0:
            rounded = 0.0
        if abs(rounded) < (1 << 53) and rounded.is_integer():
            return ("int", int(rounded))
        return ("float", rounded)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ("bytes", bytes(value))
    return ("other", str(value))


@dataclass
class ExecutionResult:
    ok: bool
    ordered: bool
    row_count: int = 0
    rows_ordered: list[tuple[tuple[str, Any], ...]] | None = None
    rows_multiset: Counter[tuple[tuple[str, Any], ...]] | None = None
    elapsed_ms: float = 0.0
    error: str | None = None


def execute_sqlite_query(
    db_path: Path,
    sql: str,
    *,
    ordered: bool,
    timeout_seconds: float = 15.0,
    max_rows: int = 3_000_000,
    fetch_batch_size: int = 10_000,
) -> ExecutionResult:
    """Execute a single SQL query read-only against a SQLite file with wall-clock timeout and row-cap protection."""
    cleaned = (sql or "").strip()
    if not cleaned:
        return ExecutionResult(ok=False, ordered=ordered, error="empty_sql")

    t0 = time.perf_counter()
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.execute("PRAGMA query_only = ON;")

        deadline = time.monotonic() + timeout_seconds

        def _progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress_handler, 10_000)

        cur = conn.execute(cleaned)
        if cur.description is None:
            return ExecutionResult(
                ok=False,
                ordered=ordered,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error="non_select_statement",
            )

        rows_ordered: list[tuple[tuple[str, Any], ...]] | None = [] if ordered else None
        rows_multiset: Counter[tuple[tuple[str, Any], ...]] | None = Counter() if not ordered else None
        total = 0

        while True:
            batch = cur.fetchmany(fetch_batch_size)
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
            if ordered and rows_ordered is not None:
                rows_ordered.extend(tuple(normalize_cell(c) for c in row) for row in batch)
            elif rows_multiset is not None:
                rows_multiset.update(tuple(normalize_cell(c) for c in row) for row in batch)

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
        conn.close()


def results_match(pred: ExecutionResult, gold: ExecutionResult) -> bool:
    """Compare executed predicted and gold result sets (ordered iff gold has top-level ORDER BY, else multiset)."""
    if not pred.ok or not gold.ok:
        return False
    if pred.row_count != gold.row_count:
        return False
    if gold.ordered:
        if not pred.ordered or pred.rows_ordered is None or gold.rows_ordered is None:
            raise ValueError("Cannot perform ordered comparison when pred was executed without ordered=True.")
        return pred.rows_ordered == gold.rows_ordered
    pred_ms = pred.rows_multiset if pred.rows_multiset is not None else Counter(pred.rows_ordered or [])
    gold_ms = gold.rows_multiset if gold.rows_multiset is not None else Counter(gold.rows_ordered or [])
    return pred_ms == gold_ms


# ---------------------------------------------------------------------------
# Schema Introspection & Question-Only Compact Schema Formatting
# ---------------------------------------------------------------------------


def introspect_sqlite_schema(db_path: Path) -> dict[str, list[str]]:
    """Introspect all user tables and column names from a SQLite database file read-only."""
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        schema: dict[str, list[str]] = {}
        for tbl in tables:
            escaped = tbl.replace('"', '""')
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()]
            if cols:
                schema[tbl] = cols
        return schema
    finally:
        conn.close()


def _tokenize_identifier(name: str) -> set[str]:
    """Split snake_case, camelCase, and spaced identifiers into lowercase alpha-numeric words and simple stems."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    words = {w for w in re.findall(r"[a-z0-9]+", spaced.lower()) if len(w) >= 2}
    stems: set[str] = set(words)
    for w in words:
        if w.endswith("ies") and len(w) > 4:
            stems.add(w[:-3] + "y")
            stems.add(w[:-3])
        elif w.endswith("es") and len(w) > 4:
            stems.add(w[:-2])
        elif w.endswith("s") and len(w) > 3:
            stems.add(w[:-1])
    return stems


def build_schema_hint_for_question(
    schema_tables: dict[str, list[str]],
    question_text: str,
    tokenizer: MicroSQLTokenizer,
    *,
    dialect: str = "sqlite",
    max_prompt_tokens: int = 160,
) -> tuple[str, str]:
    """Rank tables/columns using ONLY question_text (zero gold leakage) and fit within max_prompt_tokens.

    Returns ``(schema_hint, effective_question)`` so that ``<|in|>question<|out|>`` is never truncated.
    """
    q_clean = re.sub(r"\s+", " ", (question_text or "").strip())
    q_lower = q_clean.lower()
    q_words = _tokenize_identifier(q_clean)

    ranked_tables: list[tuple[int, str, list[str]]] = []
    for tbl, cols in schema_tables.items():
        tbl_lower = tbl.lower()
        tbl_words = _tokenize_identifier(tbl)
        tbl_score = 0
        if re.search(rf"\b{re.escape(tbl_lower)}\b", q_lower):
            tbl_score += 12
        elif tbl_words and (tbl_words & q_words):
            tbl_score += 5 * len(tbl_words & q_words)

        scored_cols: list[tuple[int, int, str]] = []
        for idx, col in enumerate(cols):
            cl = col.lower()
            cwords = _tokenize_identifier(col)
            cscore = 0
            if cl in q_lower and len(cl) >= 3:
                cscore += 6
            overlap = cwords & q_words
            if overlap:
                cscore += 3 * len(overlap)
            # Slightly prioritize likely join keys when tied
            if cl == "id" or cl.endswith("_id") or cl.endswith("id"):
                cscore += 1
            scored_cols.append((cscore, idx, col))
            if cscore >= 3:
                tbl_score += 2

        scored_cols.sort(key=lambda item: (-item[0], item[1]))
        ranked_tables.append((tbl_score, tbl, [c for _, _, c in scored_cols]))

    ranked_tables.sort(key=lambda item: (-item[0], item[1]))

    def _encode_len(hint: str, q_str: str) -> int:
        prompt = tokenizer.format_prompt("generate", dialect, q_str, schema_hint=hint)
        return len(tokenizer.encode(prompt, add_bos=True, add_eos=False))

    # Include full database schema when it fits; otherwise trim tables/columns to preserve generation budget
    budgets = ((6, 25), (4, 16), (3, 12), (3, 8), (3, 6), (2, 6), (2, 4), (1, 5), (1, 3), (1, 2))
    for max_t, max_c in budgets:
        chosen = ranked_tables[:max_t]
        hint = ";".join(f"{tbl}({','.join(cols[:max_c])})" for _, tbl, cols in chosen)
        if _encode_len(hint, q_clean) <= max_prompt_tokens:
            return hint, q_clean

    # If the question itself is very long, keep top-1 table (3 cols) and trim question to fit cleanly
    minimal_hint = ";".join(f"{tbl}({','.join(cols[:3])})" for _, tbl, cols in ranked_tables[:1])
    words = q_clean.split(" ")
    while len(words) > 6 and _encode_len(minimal_hint, " ".join(words)) > max_prompt_tokens:
        words.pop()
    return minimal_hint, " ".join(words)


# ---------------------------------------------------------------------------
# Dataset Loaders (with Auto-Download / Extract Fallback)
# ---------------------------------------------------------------------------


def _download_file(url: str, dest: Path, timeout: int = 180, *, expect_zip: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "MicroSQL-LLM-ExecutionEval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if expect_zip and not zipfile.is_zipfile(tmp):
            raise RuntimeError(
                f"Downloaded file from {url} is not a valid ZIP archive (likely an upstream redirect or rate-limit page)."
            )
        tmp.replace(dest)
        return dest
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _extract_sqlite_dbs_from_zip(zip_path: Path, db_dir: Path) -> dict[str, Path]:
    db_dir.mkdir(parents=True, exist_ok=True)
    dbs: dict[str, Path] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or not info.filename.endswith(".sqlite"):
                continue
            if any(p == "__MACOSX" or p.startswith("._") for p in parts):
                continue
            fname = Path(info.filename).name
            db_id = Path(info.filename).stem
            target = db_dir / fname
            if not target.exists() or target.stat().st_size != info.file_size:
                tmp = target.with_suffix(target.suffix + ".tmp")
                try:
                    with zf.open(info, "r") as src, tmp.open("wb") as dst:
                        while True:
                            chunk = src.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
                    tmp.replace(target)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
            dbs[db_id] = target
    return dbs


def _download_bird_mini_dev_jsonl(dest: Path) -> Path:
    """Download all rows of birdsql/bird_mini_dev (mini_dev_sqlite split) to JSONL via HF datasets-server API."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while True:
        url = BIRD_HF_ROWS_API.format(offset=offset, length=page_size)
        req = urllib.request.Request(url, headers={"User-Agent": "MicroSQL-LLM-ExecutionEval/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < page_size:
            break
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def load_bird_mini_dev(eval_cache_dir: Path = DEFAULT_EVAL_CACHE_DIR) -> list[EvalExample]:
    """Load birdsql/bird_mini_dev (500 SQLite questions + extracted SQLite databases)."""
    base_dir = eval_cache_dir / "bird_mini_dev"
    jsonl_path = base_dir / "mini_dev_sqlite.jsonl"
    zip_path = base_dir / "minidev.zip"
    db_dir = base_dir / "databases"

    if not jsonl_path.exists():
        print(f"[execution_eval] Downloading birdsql/bird_mini_dev questions to {jsonl_path}...", flush=True)
        _download_bird_mini_dev_jsonl(jsonl_path)

    raw_rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_rows.append(json.loads(line))
    required_dbs = {str(r["db_id"]) for r in raw_rows}

    existing_dbs = {p.stem: p for p in db_dir.glob("*.sqlite")} if db_dir.exists() else {}
    if not required_dbs.issubset(existing_dbs):
        if not zip_path.exists():
            print(f"[execution_eval] Downloading BIRD Mini-Dev databases archive to {zip_path}...", flush=True)
            _download_file(BIRD_MINIDEV_ZIP_URL, zip_path, timeout=300, expect_zip=True)
        existing_dbs = _extract_sqlite_dbs_from_zip(zip_path, db_dir)

    examples: list[EvalExample] = []
    for idx, row in enumerate(raw_rows):
        db_id = str(row["db_id"])
        if db_id not in existing_dbs:
            raise FileNotFoundError(f"Missing BIRD SQLite database for db_id={db_id!r} in {db_dir}")
        examples.append(
            EvalExample(
                example_id=str(row.get("question_id", idx)),
                db_id=db_id,
                db_path=existing_dbs[db_id],
                question=str(row["question"]),
                gold_sql=str(row["SQL"]),
                evidence=str(row.get("evidence") or ""),
                difficulty=str(row.get("difficulty") or ""),
            )
        )
    return examples


def load_kaggledbqa(eval_cache_dir: Path = DEFAULT_EVAL_CACHE_DIR) -> list[EvalExample]:
    """Load KaggleDBQA test split (8 databases, 185 test questions + extracted SQLite databases)."""
    base_dir = eval_cache_dir / "kaggledbqa"
    examples_dir = base_dir / "examples"
    zip_path = base_dir / "databases.zip"
    db_dir = base_dir / "databases"

    examples_dir.mkdir(parents=True, exist_ok=True)
    for db_name in KAGGLEDBQA_DBS:
        ex_path = examples_dir / f"{db_name}_test.json"
        if not ex_path.exists():
            print(f"[execution_eval] Downloading KaggleDBQA {ex_path.name}...", flush=True)
            _download_file(KAGGLEDBQA_EXAMPLE_URL.format(db=db_name), ex_path, timeout=60)

    existing_dbs = {p.stem: p for p in db_dir.glob("*.sqlite")} if db_dir.exists() else {}
    if not all(db_name in existing_dbs for db_name in KAGGLEDBQA_DBS):
        if not zip_path.exists():
            print(f"[execution_eval] Downloading KaggleDBQA databases archive to {zip_path}...", flush=True)
            try:
                _download_file(KAGGLEDBQA_DB_ZIP_URL, zip_path, timeout=180, expect_zip=True)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download KaggleDBQA databases.zip automatically ({exc}). "
                    f"Download databases.zip manually from {KAGGLEDBQA_DRIVE_FOLDER_URL} and place it at {zip_path}."
                ) from exc
        existing_dbs = _extract_sqlite_dbs_from_zip(zip_path, db_dir)

    examples: list[EvalExample] = []
    for db_name in KAGGLEDBQA_DBS:
        ex_path = examples_dir / f"{db_name}_test.json"
        rows = json.loads(ex_path.read_text(encoding="utf-8"))
        for idx, row in enumerate(rows):
            db_id = str(row["db_id"])
            if db_id not in existing_dbs:
                raise FileNotFoundError(f"Missing KaggleDBQA SQLite database for db_id={db_id!r} in {db_dir}")
            examples.append(
                EvalExample(
                    example_id=f"{db_id}_{idx}",
                    db_id=db_id,
                    db_path=existing_dbs[db_id],
                    question=str(row["question"]),
                    gold_sql=str(row["query"]),
                )
            )
    return examples


def canonicalize_dataset_name(name: str) -> str:
    """Resolve supported evaluation dataset names and reject contaminated Spider dev."""
    key = (name or "").strip().lower()
    if key in CONTAMINATED_DATASETS or ("spider" in key and "2.0" not in key and "dr" not in key):
        raise ValueError(
            "Refusing to evaluate on Spider 1.0 dev: data/hf_cache/dataset_manifest.json includes "
            "richardr1126/spider-context-validation (1,034 rows = Spider 1.0 dev), so Spider dev is "
            "contaminated training data. Use 'birdsql/bird_mini_dev' or 'kaggledbqa' instead."
        )
    if key in ("birdsql/bird_mini_dev", "bird_mini_dev", "bird-mini-dev", "bird"):
        return "birdsql/bird_mini_dev"
    if key in ("kaggledbqa", "kaggle_dbqa", "kaggle-dbqa"):
        return "KaggleDBQA"
    raise ValueError(
        f"Unsupported dataset {name!r}. Supported execution-eval datasets: 'birdsql/bird_mini_dev', 'kaggledbqa'."
    )


# ---------------------------------------------------------------------------
# End-to-End Evaluation Runner
# ---------------------------------------------------------------------------


def _classify_sqlite_error(err: str | None) -> str:
    if not err:
        return "none"
    low = err.lower()
    if err == "empty_sql":
        return "empty_sql"
    if err == "non_select_statement":
        return "non_select_statement"
    if "row_limit_exceeded" in low:
        return "row_limit_exceeded"
    if "interrupted" in low:
        return "timeout"
    if "no such table" in low:
        return "no_such_table"
    if "no such column" in low:
        return "no_such_column"
    if "no such function" in low:
        return "no_such_function"
    if "syntax error" in low or "incomplete input" in low:
        return "syntax_error"
    if "ambiguous column" in low:
        return "ambiguous_column"
    if "misuse of aggregate" in low:
        return "misuse_of_aggregate"
    if "one statement at a time" in low:
        return "multi_statement"
    return err.split(":", 1)[0]


def evaluate_execution(
    *,
    dataset: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    eval_cache_dir: str | Path = DEFAULT_EVAL_CACHE_DIR,
    limit: int | None = None,
    mode: str = "neural",
    max_new_tokens: int = 96,
    timeout_seconds: float = 15.0,
    max_rows: int = 3_000_000,
    constrained_decoding: bool | None = None,
) -> dict[str, Any]:
    """Run deduplicated execution accuracy evaluation on a supported SQLite benchmark."""
    canonical_ds = canonicalize_dataset_name(dataset)
    if mode not in ("neural", "hybrid"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'neural' or 'hybrid'.")
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit must be a positive integer, got {limit!r}.")
    use_constrained = (mode == "hybrid") if constrained_decoding is None else bool(constrained_decoding)

    t_start = time.perf_counter()
    cdir = Path(eval_cache_dir)
    if canonical_ds == "birdsql/bird_mini_dev":
        raw_examples = load_bird_mini_dev(cdir)
    else:
        raw_examples = load_kaggledbqa(cdir)

    dedupe_index = load_manifest_dedupe_index(manifest_path)
    deduped_examples, dedupe_stats = dedupe_eval_examples(raw_examples, dedupe_index)

    eval_examples = deduped_examples[:limit] if limit is not None else deduped_examples

    engine = MicroSQLInferenceEngine.load(model_dir)
    hybrid_service = None
    if mode == "hybrid":
        from micro_llm.service import MicroSQLLLMService

        hybrid_service = MicroSQLLLMService(model_dir=model_dir)

    schema_cache: dict[Path, dict[str, list[str]]] = {}
    valid_exec_count = 0
    exec_match_count = 0
    ordered_count = 0
    ordered_match_count = 0
    unordered_count = 0
    unordered_match_count = 0
    gold_error_count = 0
    error_categories: Counter[str] = Counter()
    failure_class_counts = empty_failure_class_counts()
    gen_latencies: list[float] = []
    exec_latencies: list[float] = []
    per_db_stats: dict[str, dict[str, int]] = {}
    sample_matches: list[dict[str, Any]] = []
    sample_valid_mismatches: list[dict[str, Any]] = []
    sample_exec_errors: list[dict[str, Any]] = []

    max_prompt_tokens = max(64, engine.cfg.max_seq_len - max_new_tokens)

    for ex in eval_examples:
        if ex.db_path not in schema_cache:
            schema_cache[ex.db_path] = introspect_sqlite_schema(ex.db_path)
        schema_tables = schema_cache[ex.db_path]

        # Match public_datasets.py BIRD convention: include short evidence when present
        q_input = f"{ex.question} ({ex.evidence})" if (ex.evidence and len(ex.evidence) <= 80) else ex.question

        if mode == "hybrid" and hybrid_service is not None:
            t_gen = time.perf_counter()
            gen_res = hybrid_service.generate(
                q_input,
                dialect="sqlite",
                schema_tables=schema_tables,
                constrained_decoding=use_constrained,
            )
            pred_sql = str(gen_res.get("sql") or "").strip()
            gen_latencies.append((time.perf_counter() - t_gen) * 1000.0)
        else:
            schema_hint, effective_q = build_schema_hint_for_question(
                schema_tables,
                q_input,
                engine.tokenizer,
                dialect="sqlite",
                max_prompt_tokens=max_prompt_tokens,
            )
            prompt = engine.tokenizer.format_prompt("generate", "sqlite", effective_q, schema_hint=schema_hint)
            decoder = None
            if use_constrained:
                from micro_llm.constrained_decoding import SQLConstrainedDecoder

                decoder = SQLConstrainedDecoder(
                    engine.tokenizer,
                    dialect="sqlite",
                    schema_tables=schema_tables,
                )
            gen_res = engine.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                constrained_decoder=decoder,
            )
            pred_sql = str(gen_res.get("text") or "").strip()
            gen_latencies.append(float(gen_res["latency_ms"]))

        ordered = has_top_level_order_by(ex.gold_sql)
        if ordered:
            ordered_count += 1
        else:
            unordered_count += 1

        db_bucket = per_db_stats.setdefault(ex.db_id, {"n": 0, "valid_exec": 0, "exec_match": 0})
        db_bucket["n"] += 1

        pred_res = execute_sqlite_query(
            ex.db_path,
            pred_sql,
            ordered=ordered,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )
        exec_latencies.append(pred_res.elapsed_ms)

        if not pred_res.ok:
            cat = _classify_sqlite_error(pred_res.error)
            error_categories[cat] += 1
            for fc in classify_failure_classes(
                question=ex.question,
                sql=pred_sql or ex.gold_sql,
                dialect="sqlite",
                exec_error=pred_res.error,
                schema_tables=schema_tables,
            ):
                if fc in failure_class_counts:
                    failure_class_counts[fc] += 1
            if len(sample_exec_errors) < 5:
                sample_exec_errors.append(
                    {
                        "id": ex.example_id,
                        "db_id": ex.db_id,
                        "question": ex.question,
                        "pred_sql": pred_sql,
                        "error": pred_res.error,
                    }
                )
            continue

        valid_exec_count += 1
        db_bucket["valid_exec"] += 1

        gold_res = execute_sqlite_query(
            ex.db_path,
            ex.gold_sql,
            ordered=ordered,
            timeout_seconds=max(timeout_seconds, 30.0),
            max_rows=max_rows,
        )
        if not gold_res.ok:
            gold_error_count += 1
            continue

        matched = results_match(pred_res, gold_res)
        if matched:
            exec_match_count += 1
            db_bucket["exec_match"] += 1
            if ordered:
                ordered_match_count += 1
            else:
                unordered_match_count += 1
            if len(sample_matches) < 5:
                sample_matches.append(
                    {
                        "id": ex.example_id,
                        "db_id": ex.db_id,
                        "question": ex.question,
                        "pred_sql": pred_sql,
                        "gold_sql": ex.gold_sql,
                        "ordered": ordered,
                        "row_count": pred_res.row_count,
                    }
                )
        elif len(sample_valid_mismatches) < 5:
            sample_valid_mismatches.append(
                {
                    "id": ex.example_id,
                    "db_id": ex.db_id,
                    "question": ex.question,
                    "pred_sql": pred_sql,
                    "gold_sql": ex.gold_sql,
                    "ordered": ordered,
                    "pred_rows": pred_res.row_count,
                    "gold_rows": gold_res.row_count,
                }
            )
        if not matched:
            for fc in classify_failure_classes(
                question=ex.question,
                sql=pred_sql or ex.gold_sql,
                dialect="sqlite",
                schema_tables=schema_tables,
            ):
                if fc in failure_class_counts:
                    failure_class_counts[fc] += 1

    n_eval = len(eval_examples)
    valid_exec_rate = valid_exec_count / max(1, n_eval)
    exec_match_rate = exec_match_count / max(1, n_eval)
    total_seconds = round(time.perf_counter() - t_start, 2)

    return {
        "dataset": canonical_ds,
        "model_name": engine.cfg.model_name,
        "model_dir": str(Path(model_dir)),
        "mode": mode,
        "constrained_decoding": use_constrained,
        "dedupe": dedupe_stats.to_dict(),
        "evaluated_count": n_eval,
        "valid_execution_count": valid_exec_count,
        "valid_execution_rate": round(valid_exec_rate, 4),
        "execution_match_count": exec_match_count,
        "execution_match_rate": round(exec_match_rate, 4),
        "ordered_gold_count": ordered_count,
        "ordered_match_count": ordered_match_count,
        "unordered_gold_count": unordered_count,
        "unordered_match_count": unordered_match_count,
        "gold_execution_errors": gold_error_count,
        "avg_generate_latency_ms": round(sum(gen_latencies) / max(1, len(gen_latencies)), 2),
        "avg_exec_latency_ms": round(sum(exec_latencies) / max(1, len(exec_latencies)), 2),
        "total_eval_seconds": total_seconds,
        "error_categories": dict(error_categories.most_common()),
        "failure_class_counts": failure_class_counts,
        "per_db_breakdown": {
            db: {
                **counts,
                "valid_execution_rate": round(counts["valid_exec"] / max(1, counts["n"]), 4),
                "execution_match_rate": round(counts["exec_match"] / max(1, counts["n"]), 4),
            }
            for db, counts in sorted(per_db_stats.items())
        },
        "sample_matches": sample_matches,
        "sample_valid_mismatches": sample_valid_mismatches,
        "sample_exec_errors": sample_exec_errors,
    }


def _format_summary_report(report: dict[str, Any]) -> str:
    d = report["dedupe"]
    lines = [
        f"Dataset:             {report['dataset']}",
        f"Model / Mode:        {report['model_name']} ({report['mode']})",
        f"Before dedupe:       {d['total_before_dedupe']}",
        (
            f"Dropped vs manifest: {d['total_dropped']} "
            f"(sql_hash={d['dropped_by_sql_hash']}, question_hash={d['dropped_by_question_hash']}, both={d['dropped_by_both']})"
        ),
        f"N after dedupe:      {d['total_after_dedupe']} (evaluated: {report['evaluated_count']})",
        f"Manifest index:      {d['indexed_sql_hashes']:,} SQL hashes, {d['indexed_question_hashes']:,} question hashes",
        (
            f"Valid-execution:     {report['valid_execution_count']}/{report['evaluated_count']} "
            f"({report['valid_execution_rate'] * 100:.2f}%)"
        ),
        (
            f"Execution match:     {report['execution_match_count']}/{report['evaluated_count']} "
            f"({report['execution_match_rate'] * 100:.2f}%) "
            f"[ordered={report['ordered_match_count']}/{report['ordered_gold_count']}, "
            f"multiset={report['unordered_match_count']}/{report['unordered_gold_count']}]"
        ),
        (
            f"Latency / Runtime:   gen={report['avg_generate_latency_ms']:.2f} ms/q, "
            f"exec={report['avg_exec_latency_ms']:.2f} ms/q, total={report['total_eval_seconds']:.2f}s"
        ),
    ]
    if report["error_categories"]:
        top_errs = ", ".join(f"{k}={v}" for k, v in list(report["error_categories"].items())[:6])
        lines.append(f"Top exec errors:     {top_errs}")
    fc = report.get("failure_class_counts")
    if fc:
        lines.append(
            "Failure classes:     " + ", ".join(f"{k}={v}" for k, v in fc.items())
        )
    for warn in d.get("warnings", []):
        lines.append(f"Dedupe warning:      {warn}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate MicroSQL-LM execution accuracy against SQLite benchmarks (deduped vs dataset_manifest.json)."
    )
    parser.add_argument(
        "--dataset",
        default="birdsql/bird_mini_dev",
        help="Evaluation dataset: 'birdsql/bird_mini_dev' or 'kaggledbqa' (Spider 1.0 dev is rejected as contaminated).",
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Path to trained MicroSQL-LM model directory.")
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to data/hf_cache/dataset_manifest.json for SQL/question deduplication.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_EVAL_CACHE_DIR),
        help="Directory for cached evaluation datasets and extracted SQLite files.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of deduped rows to evaluate.")
    parser.add_argument(
        "--mode",
        choices=("neural", "hybrid"),
        default="neural",
        help="Evaluation mode: 'neural' (pure MicroSQL-LM weights, default) or 'hybrid' (with symbolic fallback).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=96, help="Maximum generated tokens per query.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-query SQLite execution timeout in seconds.")
    parser.add_argument("--constrained", dest="constrained_decoding", action="store_true", default=None, help="Enable constrained decoding.")
    parser.add_argument("--no-constrained", dest="constrained_decoding", action="store_false", help="Disable constrained decoding.")
    parser.add_argument("--output", default=None, help="Optional path to write full JSON evaluation report.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout.")
    args = parser.parse_args(argv)

    try:
        report = evaluate_execution(
            dataset=args.dataset,
            model_dir=args.model_dir,
            manifest_path=args.manifest,
            eval_cache_dir=args.cache_dir,
            limit=args.limit,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            timeout_seconds=args.timeout,
            constrained_decoding=args.constrained_decoding,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    for warn in report["dedupe"].get("warnings", []):
        print(f"WARNING: {warn}", file=sys.stderr)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_summary_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
