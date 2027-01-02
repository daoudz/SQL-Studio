"""Zero-leakage deduplication filter against ALL eval sets (SQL hash + schema fingerprint + question n-gram)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.fixture_db import FIXTURE_SCHEMA
from evals.golden_sets import ALL_GOLDEN_CASES
from micro_llm.execution_eval import (
    normalize_question,
    normalized_question_hash,
    normalized_sql_hash,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def schema_fingerprint(schema_tables: dict[str, list[str]]) -> str:
    """Return canonical SHA-256 fingerprint of sorted lowercase table(sorted_cols)."""
    parts: list[str] = []
    for raw_tbl, cols in schema_tables.items():
        short_tbl = raw_tbl.split(".")[-1].strip().strip('"`[]').lower()
        norm_cols = sorted({str(c).strip().strip('"`[]').lower() for c in cols if str(c).strip()})
        parts.append(f"{short_tbl}({','.join(norm_cols)})")
    parts.sort()
    return hashlib.sha256(";".join(parts).encode("utf-8")).hexdigest()


def question_ngrams(question: str, n: int = 4) -> frozenset[tuple[str, ...]]:
    """Extract normalized word n-grams from a natural-language question."""
    tokens = re.findall(r"[a-z0-9_]+", normalize_question(question))
    if len(tokens) < n:
        return frozenset()
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _sqlite_schema_dict(db_path: Path) -> dict[str, list[str]]:
    if not db_path.is_file():
        return {}
    schema: dict[str, list[str]] = {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for tbl in tables:
                safe_tbl = tbl.replace('"', '""')
                cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{safe_tbl}")').fetchall()]
                if cols:
                    schema[tbl] = cols
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return schema


@dataclass(frozen=True)
class LeakCheckResult:
    leaked: bool
    reason: str
    matched_source: str | None = None


class EvalLeakageFilter:
    """Checks candidate training examples against all eval SQL, schemas, and question n-grams."""

    def __init__(
        self,
        *,
        ngram_size: int = 4,
        jaccard_threshold: float = 0.70,
        containment_threshold: float = 0.80,
    ) -> None:
        self.ngram_size = ngram_size
        self.jaccard_threshold = jaccard_threshold
        self.containment_threshold = containment_threshold

        self.eval_sql_hashes: dict[str, str] = {}
        self.eval_schema_fps: dict[str, str] = {}
        self.eval_question_hashes: dict[str, str] = {}
        self._ngram_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._eval_ngrams: list[tuple[str, frozenset[tuple[str, ...]]]] = []
        self.sources_indexed: dict[str, int] = defaultdict(int)

        self._seen_sql: set[tuple[str, str]] = set()
        self._seen_questions: set[tuple[str, str]] = set()

    def add_eval_entry(
        self,
        source: str,
        *,
        sql: str | None = None,
        question: str | None = None,
        schema_tables: dict[str, list[str]] | None = None,
    ) -> None:
        if sql:
            h_sql = normalized_sql_hash(sql)
            self.eval_sql_hashes.setdefault(h_sql, source)
        if schema_tables:
            fp = schema_fingerprint(schema_tables)
            self.eval_schema_fps.setdefault(fp, source)
        if question:
            h_q = normalized_question_hash(question)
            self.eval_question_hashes.setdefault(h_q, source)
            ngs = question_ngrams(question, n=self.ngram_size)
            if ngs:
                idx = len(self._eval_ngrams)
                self._eval_ngrams.append((source, ngs))
                for ng in ngs:
                    self._ngram_index[ng].append(idx)
        self.sources_indexed[source] += 1

    @classmethod
    def from_repo(cls, repo_root: str | Path = REPO_ROOT) -> EvalLeakageFilter:
        """Load and index all eval sets present in the repository."""
        root = Path(repo_root)
        flt = cls()

        # 1. Fixture golden sets (always available)
        flt.add_eval_entry("fixture_golden", schema_tables=FIXTURE_SCHEMA)
        for case in ALL_GOLDEN_CASES:
            flt.add_eval_entry(
                f"fixture_golden:{case.case_id}",
                sql=case.gold_sql,
                question=case.question,
                schema_tables=case.schema_tables,
            )
            if case.sqlite_gold_sql:
                flt.add_eval_entry(f"fixture_golden:{case.case_id}", sql=case.sqlite_gold_sql)

        # 2. BIRD mini-dev (if cached)
        bird_jsonl = root / "data" / "eval_cache" / "bird_mini_dev" / "mini_dev_sqlite.jsonl"
        bird_db_root = root / "data" / "eval_cache" / "bird_mini_dev" / "databases"
        bird_schemas: dict[str, dict[str, list[str]]] = {}
        if bird_db_root.is_dir():
            for sqlite_f in bird_db_root.rglob("*.sqlite"):
                sch = _sqlite_schema_dict(sqlite_f)
                if sch:
                    bird_schemas[sqlite_f.stem] = sch
                    flt.add_eval_entry("bird_mini_dev", schema_tables=sch)
        if bird_jsonl.is_file():
            with bird_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    flt.add_eval_entry(
                        "bird_mini_dev",
                        sql=row.get("SQL") or row.get("sql"),
                        question=row.get("question"),
                        schema_tables=bird_schemas.get(str(row.get("db_id", ""))),
                    )

        # 3. KaggleDBQA (if cached)
        kag_examples = root / "data" / "eval_cache" / "kaggledbqa" / "examples"
        kag_db_root = root / "data" / "eval_cache" / "kaggledbqa" / "databases"
        if kag_db_root.is_dir():
            for sqlite_f in kag_db_root.rglob("*.sqlite"):
                sch = _sqlite_schema_dict(sqlite_f)
                if sch:
                    flt.add_eval_entry("kaggledbqa", schema_tables=sch)
        if kag_examples.is_dir():
            for jf in sorted(kag_examples.glob("*_test.json")):
                rows = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(rows, list):
                    for row in rows:
                        flt.add_eval_entry(
                            "kaggledbqa",
                            sql=row.get("query") or row.get("sql"),
                            question=row.get("question"),
                        )

        # 4. Spider dev (if cached) — schema uses `question`, `ground_truth`, `db_info`
        spider_val = root / "data" / "hf_cache" / "raw" / "spider_context_val.json"
        if spider_val.is_file():
            rows = json.loads(spider_val.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                for row in rows:
                    sp_schema: dict[str, list[str]] | None = None
                    db_info = str(row.get("db_info") or "")
                    if db_info:
                        parsed_s: dict[str, list[str]] = {}
                        for m in re.finditer(r"#\s*([A-Za-z_]\w*)\s*\(([^)]+)\)", db_info):
                            cols = [c.strip() for c in m.group(2).split(",") if c.strip()]
                            if cols:
                                parsed_s[m.group(1)] = cols
                        if parsed_s:
                            sp_schema = parsed_s
                    flt.add_eval_entry(
                        "spider_dev",
                        sql=row.get("ground_truth") or row.get("answer") or row.get("query") or row.get("sql"),
                        question=row.get("question"),
                        schema_tables=sp_schema,
                    )

        # 5. Frozen held-out eval (if present)
        frozen = root / "data" / "hf_cache" / "frozen_eval.json"
        if frozen.is_file():
            fe = json.loads(frozen.read_text(encoding="utf-8"))
            for row in fe.get("generate_samples", []):
                flt.add_eval_entry(
                    "frozen_eval",
                    sql=row.get("target_sql") or row.get("output") or row.get("sql"),
                    question=row.get("prompt") or row.get("input") or row.get("question"),
                    schema_tables=row.get("schema_tables"),
                )

        # 6. Heldout test split (if present)
        heldout = root / "data" / "hf_cache" / "heldout_test.jsonl"
        if heldout.is_file():
            with heldout.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("sql") or row.get("output"):
                        flt.add_eval_entry(
                            "heldout_test",
                            sql=row.get("sql") or row.get("output"),
                            question=row.get("prompt") or row.get("input") or row.get("question"),
                            schema_tables=row.get("schema_tables"),
                        )

        return flt

    def check_candidate(
        self,
        *,
        dialect: str,
        question: str,
        sql: str,
        schema_tables: dict[str, list[str]],
        register_self: bool = True,
    ) -> LeakCheckResult:
        """Check candidate against eval SQL hashes, schema fingerprints, question hashes/n-grams, and self-dupes."""
        h_sql = normalized_sql_hash(sql)
        if h_sql in self.eval_sql_hashes:
            return LeakCheckResult(True, "eval_leak_sql", self.eval_sql_hashes[h_sql])

        fp = schema_fingerprint(schema_tables)
        if fp in self.eval_schema_fps:
            return LeakCheckResult(True, "eval_leak_schema", self.eval_schema_fps[fp])

        h_q = normalized_question_hash(question)
        if h_q in self.eval_question_hashes:
            return LeakCheckResult(True, "eval_leak_question", self.eval_question_hashes[h_q])

        cand_ngs = question_ngrams(question, n=self.ngram_size)
        if cand_ngs:
            hit_counts: dict[int, int] = defaultdict(int)
            for ng in cand_ngs:
                for idx in self._ngram_index.get(ng, ()):
                    hit_counts[idx] += 1
            for idx, overlap in hit_counts.items():
                src, eval_ngs = self._eval_ngrams[idx]
                union_sz = len(cand_ngs) + len(eval_ngs) - overlap
                jaccard = overlap / union_sz if union_sz else 0.0
                containment = overlap / min(len(cand_ngs), len(eval_ngs))
                if jaccard >= self.jaccard_threshold or containment >= self.containment_threshold:
                    return LeakCheckResult(True, "eval_leak_question_ngram", src)

        d_key = dialect.lower().strip()
        if (d_key, h_sql) in self._seen_sql or (d_key, h_q) in self._seen_questions:
            return LeakCheckResult(True, "self_duplicate", None)

        if register_self:
            self._seen_sql.add((d_key, h_sql))
            self._seen_questions.add((d_key, h_q))
        return LeakCheckResult(False, "ok", None)

    def summary(self) -> dict[str, Any]:
        return {
            "eval_sql_hashes": len(self.eval_sql_hashes),
            "eval_schema_fingerprints": len(self.eval_schema_fps),
            "eval_question_hashes": len(self.eval_question_hashes),
            "eval_ngram_entries": len(self._eval_ngrams),
            "ngram_size": self.ngram_size,
            "jaccard_threshold": self.jaccard_threshold,
            "containment_threshold": self.containment_threshold,
            "sources_indexed": dict(sorted(self.sources_indexed.items())),
        }
