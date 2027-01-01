"""Teradata Dialect Pack: Offline dbc.* Catalog Importers, Teradata Generation/Review Rules & EXPLAIN Parser.

100% offline, read-only, zero live DB dependency.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from micro_llm.context_pack import ColumnMeta, ForeignKeyEdge, SchemaCatalog, TableMeta
from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.generator import DEFAULT_SCHEMA, generate_grounded_sql
from sql_engine.masking import mask_sql_literals_and_comments
from sql_engine.parser import parse_sql
from sql_engine.reviewer import SEVERITY_PENALTY, ReviewFinding, ReviewReport, review_sql
from sql_engine.validator import validate_sql


_TD_COLUMN_TYPE_MAP: dict[str, str] = {
    "I": "INTEGER",
    "I1": "BYTEINT",
    "I2": "SMALLINT",
    "I8": "BIGINT",
    "D": "DECIMAL",
    "N": "NUMBER",
    "F": "FLOAT",
    "DA": "DATE",
    "TS": "TIMESTAMP",
    "TZ": "TIMESTAMP",
    "AT": "TIME",
    "CV": "VARCHAR",
    "CF": "CHAR",
    "CO": "CLOB",
    "BO": "BLOB",
    "BV": "VARBYTE",
    "JN": "JSON",
}

_LOW_CARDINALITY_COL_HINTS: frozenset[str] = frozenset(
    {
        "status", "gender", "sex", "flag", "is_active", "active_flag", "deleted_flag",
        "region", "country_code", "currency", "channel", "tier", "type", "txn_type",
        "account_type", "segment", "indicator", "ind",
    }
)


def _read_csv_rows(source: str | Path | None) -> list[dict[str, str]]:
    if source is None:
        return []
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8-sig")
    elif isinstance(source, str):
        p = Path(source)
        if "\n" not in source and "," not in source and p.exists() and p.is_file():
            text = p.read_text(encoding="utf-8-sig")
        else:
            text = source
    else:
        return []
    reader = csv.DictReader(io.StringIO(text.strip()))
    rows: list[dict[str, str]] = []
    for raw in reader:
        norm = {str(k).strip().upper(): (str(v).strip() if v is not None else "") for k, v in raw.items() if k is not None}
        if any(norm.values()):
            rows.append(norm)
    return rows


def _to_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(float(val.replace(",", "").strip()))
    except ValueError:
        return None


def _is_stats_fresh(last_collect: str, *, reference_date: datetime.date | None = None, max_age_days: int = 30) -> bool:
    if not last_collect:
        return False
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", last_collect)
    if not m:
        return False
    try:
        collected = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return False
    ref = reference_date or datetime.date.today()
    return (ref - collected).days <= max_age_days


def import_teradata_catalog(
    *,
    tables_v_csv: str | Path | None = None,
    columns_v_csv: str | Path | None = None,
    indices_v_csv: str | Path | None = None,
    stats_v_csv: str | Path | None = None,
    foreign_keys_csv: str | Path | None = None,
    glossary: dict[str, str] | None = None,
    stats_reference_date: datetime.date | None = None,
    stats_max_age_days: int = 30,
) -> SchemaCatalog:
    """Import an offline Teradata SchemaCatalog from dbc.TablesV / ColumnsV / IndicesV / StatsV CSV exports."""
    t_rows = _read_csv_rows(tables_v_csv)
    c_rows = _read_csv_rows(columns_v_csv)
    i_rows = _read_csv_rows(indices_v_csv)
    s_rows = _read_csv_rows(stats_v_csv)
    fk_rows = _read_csv_rows(foreign_keys_csv)

    tables: dict[str, TableMeta] = {}

    def _tbl_key(db: str, tbl: str) -> str:
        return f"{db.lower()}.{tbl.lower()}" if db else tbl.lower()

    # 1. dbc.TablesV
    for r in t_rows:
        db = r.get("DATABASENAME", "")
        tname = r.get("TABLENAME", "")
        if not tname:
            continue
        key = _tbl_key(db, tname)
        tables[key] = TableMeta(
            name=tname.lower(),
            schema=db.lower() or None,
            columns=[],
            comment=r.get("COMMENTSTRING", ""),
            row_count=_to_int(r.get("ROWCOUNT")),
            stats_fresh=False,  # assume no stats until dbc.StatsV confirms fresh stats
        )

    # 2. dbc.ColumnsV
    for r in c_rows:
        db = r.get("DATABASENAME", "")
        tname = r.get("TABLENAME", "")
        cname = r.get("COLUMNNAME", "")
        if not tname or not cname:
            continue
        key = _tbl_key(db, tname)
        if key not in tables:
            tables[key] = TableMeta(name=tname.lower(), schema=db.lower() or None, columns=[], stats_fresh=False)
        raw_type = r.get("COLUMNTYPE", "CV").upper()
        dtype = _TD_COLUMN_TYPE_MAP.get(raw_type, raw_type)
        nullable = r.get("NULLABLE", "Y").upper() != "N"
        raw_samples = r.get("SAMPLEVALUES", "") or r.get("SAMPLE_VALUES", "")
        samples = tuple(s.strip() for s in raw_samples.split("|") if s.strip()) if raw_samples else ()
        tables[key].columns.append(
            ColumnMeta(
                name=cname.lower(),
                data_type=dtype,
                nullable=nullable,
                comment=r.get("COMMENTSTRING", ""),
                sample_values=samples,
            )
        )

    # 3. dbc.IndicesV (Primary Index 'P'/'U', Partitioned PI 'Q', Secondary Index 'S'/'V')
    # Sort by ColumnPosition when present so composite PI order is preserved
    i_rows_sorted = sorted(i_rows, key=lambda r: _to_int(r.get("COLUMNPOSITION")) or 999)
    for r in i_rows_sorted:
        db = r.get("DATABASENAME", "")
        tname = r.get("TABLENAME", "")
        cname = r.get("COLUMNNAME", "")
        itype = r.get("INDEXTYPE", "").upper()
        if not tname or not cname:
            continue
        key = _tbl_key(db, tname)
        if key not in tables:
            continue
        cl = cname.lower()
        tmeta = tables[key]
        col_meta = tmeta.get_column(cl)
        if itype in ("P", "U", "UPI", "NUPI"):
            if cl not in tmeta.primary_index:
                tmeta.primary_index.append(cl)
            if col_meta:
                col_meta.is_primary_index = True
                if itype in ("U", "UPI"):
                    col_meta.is_pk = True
        elif itype in ("Q", "PPI"):
            if cl not in tmeta.partition_columns:
                tmeta.partition_columns.append(cl)
            if col_meta:
                col_meta.is_partition_key = True
        elif itype == "K":
            if col_meta:
                col_meta.is_pk = True

    # 4. dbc.StatsV (row counts, unique value counts, stats freshness)
    ref_date = stats_reference_date or datetime.date.today()
    for r in s_rows:
        db = r.get("DATABASENAME", "")
        tname = r.get("TABLENAME", "")
        cname = r.get("COLUMNNAME", "")
        if not tname:
            continue
        key = _tbl_key(db, tname)
        if key not in tables:
            continue
        tmeta = tables[key]
        rc = _to_int(r.get("ROWCOUNT"))
        if rc is not None and (tmeta.row_count is None or rc > tmeta.row_count):
            tmeta.row_count = rc
        last_ts = r.get("LASTCOLLECTTIMESTAMP", "") or r.get("LASTALTERTIMESTAMP", "")
        fresh = _is_stats_fresh(last_ts, reference_date=ref_date, max_age_days=stats_max_age_days)
        if fresh:
            tmeta.stats_fresh = True
        uvc = _to_int(r.get("UNIQUEVALUECOUNT"))
        if cname and uvc is not None:
            col_meta = tmeta.get_column(cname.lower())
            if col_meta:
                col_meta.distinct_count = uvc

    # 5. Foreign keys (optional explicit CSV or inferred from UPI/PK matching)
    foreign_keys: list[ForeignKeyEdge] = []
    for r in fk_rows:
        src_db = r.get("CHILDDB", "") or r.get("FROM_DB", "")
        src_tbl = r.get("CHILDTABLE", "") or r.get("FROM_TABLE", "")
        src_col = r.get("CHILDKEYCOLUMN", "") or r.get("FROM_COLUMN", "")
        dst_db = r.get("PARENTDB", "") or r.get("TO_DB", src_db)
        dst_tbl = r.get("PARENTTABLE", "") or r.get("TO_TABLE", "")
        dst_col = r.get("PARENTKEYCOLUMN", "") or r.get("TO_COLUMN", src_col)
        if src_tbl and src_col and dst_tbl and dst_col:
            sk = _tbl_key(src_db, src_tbl)
            dk = _tbl_key(dst_db, dst_tbl)
            if sk in tables and dk in tables:
                cm = tables[sk].get_column(src_col)
                if cm:
                    cm.is_fk = True
                    cm.fk_target = f"{dk}.{dst_col.lower()}"
                foreign_keys.append(ForeignKeyEdge(sk, src_col.lower(), dk, dst_col.lower()))

    return SchemaCatalog(tables=tables, foreign_keys=foreign_keys, glossary=dict(glossary or {}), dialect="teradata")


def generate_teradata_sql(
    prompt: str,
    *,
    schema_tables: dict[str, list[str]] | None = None,
    catalog: SchemaCatalog | None = None,
    add_access_lock: bool = True,
) -> dict[str, Any]:
    """Generate Teradata-idiomatic SQL: QUALIFY ROW_NUMBER, SAMPLE, CAST/TRUNC/EXTRACT dates (never DATE_FORMAT), and volatile-table patterns."""
    active_schema = catalog.to_schema_tables() if catalog is not None else (schema_tables or DEFAULT_SCHEMA)
    pl = prompt.strip().lower()
    rationale: list[str] = []

    # Pattern A: Volatile table creation request
    if re.search(r"\bvolatile\s+table\b", pl):
        base = generate_grounded_sql(prompt, dialect=SQLDialect.TERADATA, schema_tables=active_schema)
        base_sql = re.sub(r"^\s*LOCKING\b[\s\S]*?\bFOR\s+ACCESS\s+", "", base["sql"], flags=re.IGNORECASE).strip()
        tbl_m = re.search(r"\bvolatile\s+table\s+([a-z_][a-z0-9_]*)\b", pl)
        vt_name = tbl_m.group(1) if tbl_m else "vt_stage_results"
        # Pick high-cardinality PI column from primary table
        primary_tbl = base["tables_used"][0] if base["tables_used"] else next(iter(active_schema.keys()))
        pi_col = active_schema[primary_tbl][0]
        if catalog is not None:
            tk = catalog.resolve_table_key(primary_tbl)
            if tk and catalog.tables[tk].primary_index:
                pi_col = catalog.tables[tk].primary_index[0]
        sql = (
            f"CREATE MULTISET VOLATILE TABLE {vt_name} AS (\n"
            f"  {base_sql}\n"
            f") WITH DATA\n"
            f"PRIMARY INDEX ({pi_col})\n"
            f"ON COMMIT PRESERVE ROWS"
        )
        rationale.append(
            f"Created Teradata MULTISET VOLATILE TABLE '{vt_name}' with explicit PRIMARY INDEX ({pi_col}) and ON COMMIT PRESERVE ROWS."
        )
        validation = validate_sql(sql, dialect=SQLDialect.TERADATA, schema_tables=active_schema).to_dict()
        return {
            "dialect": "teradata",
            "sql": sql,
            "tables_used": base["tables_used"],
            "rationale": rationale,
            "validation": validation,
        }

    # Pattern B: SAMPLE N / SAMPLE fraction request
    sample_m = re.search(r"\bsample\s+(?:of\s+)?(\d+(?:\.\d+)?)\b", pl)
    base = generate_grounded_sql(prompt, dialect=SQLDialect.TERADATA, schema_tables=active_schema)
    sql = base["sql"]
    rationale.extend(base["rationale"])

    if sample_m and "SAMPLE" not in sql.upper():
        sample_val = sample_m.group(1)
        # Remove TOP N if SAMPLE is requested instead
        sql = re.sub(r"\bSELECT\s+TOP\s+\d+\s+", "SELECT ", sql, count=1, flags=re.IGNORECASE)
        sql = f"{sql}\nSAMPLE {sample_val}"
        rationale.append(f"Used Teradata-native SAMPLE {sample_val} for efficient AMP-level sampling.")

    if add_access_lock and not sql.upper().lstrip().startswith("LOCKING "):
        sql = f"LOCKING ROW FOR ACCESS\n{sql}"
        rationale.append("Prefixed read query with LOCKING ROW FOR ACCESS to avoid blocking concurrent ETL loads.")

    sql = format_sql(sql)
    validation = validate_sql(sql, dialect=SQLDialect.TERADATA, schema_tables=active_schema, strict_schema=True).to_dict()
    return {
        "dialect": "teradata",
        "sql": sql,
        "tables_used": base["tables_used"],
        "rationale": rationale,
        "validation": validation,
    }


def review_teradata_sql(
    sql: str,
    *,
    schema_tables: dict[str, list[str]] | None = None,
    catalog: SchemaCatalog | None = None,
) -> ReviewReport:
    """Enterprise Teradata SQL review: missing PI in join/filter, skew-prone GROUP BY/PI, stale/no stats, SEL/LOCKING misuse, PPI pruning & product joins."""
    active_schema = catalog.to_schema_tables() if catalog is not None else schema_tables
    base = review_sql(sql, dialect=SQLDialect.TERADATA, schema_tables=active_schema)
    parsed = parse_sql(sql)
    masked, _ = mask_sql_literals_and_comments(sql)
    findings = list(base.findings)

    # TD008: LOCKING misuse (WRITE/EXCLUSIVE lock on SELECT, or ACCESS lock on DML)
    if parsed.has_locking_modifier:
        if parsed.statement_type == "SELECT" and re.search(r"\bLOCKING\b[\s\S]*?\bFOR\s+(?:WRITE|EXCLUSIVE)\b", masked, re.IGNORECASE):
            findings.append(
                ReviewFinding(
                    rule_id="TD008",
                    severity="HIGH",
                    category="dialect",
                    title="Overly restrictive WRITE/EXCLUSIVE LOCKING modifier on SELECT",
                    description="Acquiring a WRITE or EXCLUSIVE lock on a read-only SELECT blocks concurrent readers and ETL writers across AMPs.",
                    recommendation="Use LOCKING ROW FOR ACCESS for reporting queries.",
                )
            )
        if not parsed.is_read_only and re.search(r"\bLOCKING\b[\s\S]*?\bFOR\s+ACCESS\b", masked, re.IGNORECASE):
            findings.append(
                ReviewFinding(
                    rule_id="TD008",
                    severity="HIGH",
                    category="correctness",
                    title="LOCKING FOR ACCESS misused on DML statement",
                    description="ACCESS locks are meant for read-only reporting SELECTs, not write DML.",
                    recommendation="Remove LOCKING FOR ACCESS on INSERT/UPDATE/DELETE statements.",
                )
            )

    # Extract WHERE / JOIN ON / GROUP BY clauses for PI, PPI, and skew analysis
    where_m = re.search(r"\bWHERE\b([\s\S]+?)(?:\bGROUP\s+BY\b|\bQUALIFY\b|\bORDER\s+BY\b|\bHAVING\b|$)", masked, re.IGNORECASE)
    where_text = where_m.group(1) if where_m else ""
    on_clauses = " ".join(re.findall(r"\bON\b([\s\S]+?)(?:\b(?:INNER|LEFT|RIGHT|FULL|CROSS)?\s*JOIN\b|\bWHERE\b|\bGROUP\s+BY\b|\bQUALIFY\b|\bORDER\s+BY\b|$)", masked, re.IGNORECASE))
    filter_and_join_text = f"{where_text} {on_clauses}"

    gb_m = re.search(r"\bGROUP\s+BY\b([\s\S]+?)(?:\bHAVING\b|\bQUALIFY\b|\bORDER\s+BY\b|$)", masked, re.IGNORECASE)
    gb_text = gb_m.group(1) if gb_m else ""
    gb_cols = {c.lower() for c in re.findall(r"(?:\b[A-Za-z_]\w*\.)?([A-Za-z_]\w*)", gb_text)}

    # Catalog-driven Teradata rules (PI usage, stale/missing stats, PPI pruning, low-cardinality skew)
    if catalog is not None and parsed.statement_type == "SELECT":
        for tref in parsed.tables:
            if tref.is_cte:
                continue
            tk = catalog.resolve_table_key(tref.full_name) or catalog.resolve_table_key(tref.name)
            if not tk:
                continue
            tmeta = catalog.tables[tk]

            # TD005: Missing Primary Index (or partial composite PI) in JOIN or WHERE filter -> all-AMP scan + spool risk
            if tmeta.primary_index:
                pi_used = all(
                    re.search(rf"\b{re.escape(pi_col)}\b", filter_and_join_text, re.IGNORECASE)
                    for pi_col in tmeta.primary_index
                )
                if not pi_used and (tmeta.row_count is None or tmeta.row_count >= 10_000):
                    findings.append(
                        ReviewFinding(
                            rule_id="TD005",
                            severity="HIGH",
                            category="performance",
                            title=f"Primary Index ({', '.join(tmeta.primary_index)}) not fully referenced in JOIN/WHERE on '{tmeta.full_name}'",
                            description=(
                                f"Neither WHERE nor JOIN ON references all Primary Index column(s) ({', '.join(tmeta.primary_index)}) "
                                f"on '{tmeta.full_name}', forcing an all-AMP full table scan and hash redistribution spool risk."
                            ),
                            recommendation=f"Join or filter on full PI column(s) ({', '.join(tmeta.primary_index)}), or collect stats / use a covering secondary/join index.",
                        )
                    )

            # TD006: Skew-prone GROUP BY on low-cardinality PI or low-cardinality column
            for pi_col in tmeta.primary_index:
                cm = tmeta.get_column(pi_col)
                if pi_col.lower() in _LOW_CARDINALITY_COL_HINTS or (
                    cm is not None and cm.distinct_count is not None and cm.distinct_count <= 25 and (tmeta.row_count or 0) >= 10_000
                ):
                    if pi_col.lower() in gb_cols or parsed.has_group_by:
                        findings.append(
                            ReviewFinding(
                                rule_id="TD006",
                                severity="HIGH",
                                category="performance",
                                title=f"Skew-prone GROUP BY / low-cardinality Primary Index '{pi_col}' on '{tmeta.full_name}'",
                                description=(
                                    f"Column '{pi_col}' has very low cardinality on '{tmeta.full_name}', creating AMP data skew "
                                    f"and hot-AMP spool exhaustion during GROUP BY / redistribution."
                                ),
                                recommendation="Choose a high-cardinality join column as Primary Index and avoid redistributing huge tables by low-cardinality status/flag keys.",
                            )
                        )
                        break

            # TD007: Missing or stale statistics warning
            if tmeta.stats_fresh is False:
                pi_hint = f"COLUMN ({', '.join(tmeta.primary_index)})" if tmeta.primary_index else "INDEX (...)"
                findings.append(
                    ReviewFinding(
                        rule_id="TD007",
                        severity="MEDIUM",
                        category="performance",
                        title=f"Missing or stale Teradata statistics on '{tmeta.full_name}'",
                        description=f"dbc.StatsV indicates statistics on '{tmeta.full_name}' are missing or stale; the Teradata optimizer falls back to random AMP sampling ('no confidence') and risks spool blowups.",
                        recommendation=f"Run COLLECT STATISTICS {pi_hint} ON {tmeta.full_name}; (advisory — do not auto-apply).",
                    )
                )

            # TD009: PPI partition column wrapped in function
            for ppi_col in tmeta.partition_columns:
                if re.search(rf"\b[A-Za-z_]\w*\s*\(\s*(?:\w+\.)?{re.escape(ppi_col)}\b", where_text, re.IGNORECASE):
                    findings.append(
                        ReviewFinding(
                            rule_id="TD009",
                            severity="HIGH",
                            category="performance",
                            title=f"PPI column '{ppi_col}' wrapped in function disables partition elimination",
                            description=f"Applying a function to PPI column '{ppi_col}' on '{tmeta.full_name}' prevents Teradata Partition Elimination.",
                            recommendation=f"Filter '{ppi_col}' directly with SARGable DATE range predicates (e.g. {ppi_col} >= DATE '2025-01-01').",
                        )
                    )
    else:
        # Even without catalog, flag obvious low-cardinality PI in CREATE TABLE or GROUP BY on pure flag/status without WHERE
        pi_m = re.search(r"\bPRIMARY\s+INDEX\s*\(([^)]+)\)", masked, re.IGNORECASE)
        if pi_m:
            pi_cols = [c.strip().lower() for c in pi_m.group(1).split(",")]
            if len(pi_cols) == 1 and pi_cols[0] in _LOW_CARDINALITY_COL_HINTS:
                findings.append(
                    ReviewFinding(
                        rule_id="TD006",
                        severity="HIGH",
                        category="performance",
                        title=f"Low-cardinality PRIMARY INDEX ({pi_cols[0]}) risks severe AMP skew",
                        description=f"Hashing rows on low-cardinality column '{pi_cols[0]}' concentrates data on a few AMPs.",
                        recommendation="Pick a high-cardinality unique/join key for PRIMARY INDEX.",
                    )
                )

    # TD010: Product join / spool risk from OR in JOIN ON or CROSS JOIN
    if re.search(r"\bCROSS\s+JOIN\b", masked, re.IGNORECASE) or (
        on_clauses and re.search(r"\bOR\b", on_clauses, re.IGNORECASE)
    ):
        findings.append(
            ReviewFinding(
                rule_id="TD010",
                severity="HIGH",
                category="performance",
                title="Potential Teradata Product Join & Spool Blowup",
                description="CROSS JOIN or OR predicates inside JOIN ON typically trigger all-AMP product joins with quadratic spool growth.",
                recommendation="Replace OR join predicates with UNION ALL of equi-joins or explicit selective join keys.",
            )
        )

    penalty = sum(SEVERITY_PENALTY.get(f.severity, 0) for f in findings)
    score = max(0, min(100, 100 - penalty))
    grade = "A" if score >= 90 else "B" if score >= 78 else "C" if score >= 62 else "D" if score >= 45 else "F"
    crit_high = sum(1 for f in findings if f.severity in ("CRITICAL", "HIGH"))
    summary = (
        f"Teradata Enterprise Review ({parsed.statement_type}): {len(findings)} finding(s) "
        f"({crit_high} critical/high), score {score}/100 (Grade {grade})."
    )
    return ReviewReport(
        dialect="teradata",
        detected_dialect=parsed.detected_dialect.value,
        quality_score=score,
        grade=grade,
        complexity_level=base.complexity_level,
        summary=summary,
        findings=findings,
        metrics=base.metrics,
    )


@dataclass
class TeradataExplainAnalysis:
    steps: list[str] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    plain_language_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "issues": self.issues,
            "recommendations": self.recommendations,
            "plain_language_summary": self.plain_language_summary,
        }


def parse_teradata_explain(explain_text: str) -> TeradataExplainAnalysis:
    """Parse Teradata EXPLAIN text to explain all-AMP scans, spool redistribution, product joins, and skew in plain language."""
    text = explain_text or ""
    steps = [m.group(0).strip() for m in re.finditer(r"(?:^|\n)\s*\d+\)\s+[^\n]+(?:\n(?!\s*\d+\))[^\n]+)*", text)]
    issues: list[dict[str, Any]] = []
    recs: list[str] = []

    checks: list[tuple[str, str, str, str, str]] = [
        (
            r"product\s+join",
            "TD_EXPLAIN_PRODUCT_JOIN",
            "CRITICAL",
            "Teradata chose a PRODUCT JOIN (every row of left spool compared against right spool), causing extreme CPU and spool risk.",
            "Ensure equi-join predicates exist on indexed columns, remove OR/inequality join conditions, and run COLLECT STATISTICS on join keys.",
        ),
        (
            r"duplicated\s+on\s+all\s+amps",
            "TD_EXPLAIN_DUPLICATION",
            "HIGH",
            "A spool/table is being DUPLICATED ON ALL AMPs across the BYNET interconnect — high spool risk if the table is large.",
            "Align Primary Index (PI) columns across joined tables so Teradata can execute an AMP-local merge join without duplication.",
        ),
        (
            r"redistributed\s+by\s+(?:the\s+)?hash\s+code",
            "TD_EXPLAIN_REDISTRIBUTION",
            "MEDIUM",
            "Rows are REDISTRIBUTED BY HASH CODE into spool; if the redistribution key is skewed/low-cardinality, one AMP can exhaust spool.",
            "Check cardinality of the join/GROUP BY key and verify Primary Index alignment; collect statistics on the redistribution column.",
        ),
        (
            r"all-amps\s+retrieve",
            "TD_EXPLAIN_ALL_AMP_SCAN",
            "HIGH",
            "Query executes an ALL-AMPs RETRIEVE (full table scan across every AMP) without single-AMP PI lookup or partition elimination.",
            "Filter on Primary Index (PI) or Partitioned PI (PPI) date columns, or evaluate a Secondary Index (NUSI/USI).",
        ),
        (
            r"with\s+(?:no|low)\s+confidence",
            "TD_EXPLAIN_LOW_CONFIDENCE",
            "HIGH",
            "Optimizer reports NO/LOW CONFIDENCE in row estimates due to missing or stale statistics, risking wrong join order and spool overflow.",
            "Run COLLECT STATISTICS on the referenced table's PI, PPI, and WHERE/JOIN columns (advisory only — never auto-apply).",
        ),
    ]

    for pat, code, sev, expl, rec in checks:
        if re.search(pat, text, re.IGNORECASE):
            issues.append({"code": code, "severity": sev, "explanation": expl})
            recs.append(rec)

    if not issues:
        summary = f"Parsed {len(steps)} Teradata EXPLAIN step(s); no product joins, low-confidence stats, or full-AMP spool hazards detected."
    else:
        summary = (
            f"Parsed {len(steps)} Teradata EXPLAIN step(s) and flagged {len(issues)} spool/scan/skew risk(s): "
            + "; ".join(i["explanation"] for i in issues[:3])
        )
    return TeradataExplainAnalysis(
        steps=steps,
        issues=issues,
        recommendations=list(dict.fromkeys(recs)),
        plain_language_summary=summary,
    )
