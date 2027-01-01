"""Oracle Dialect Pack: Offline Data-Dictionary Importers, Oracle Generation/Review Rules & EXPLAIN PLAN Parser.

100% offline, read-only, zero live DB dependency.
"""

from __future__ import annotations

import csv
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


_VALID_ORACLE_HINTS: frozenset[str] = frozenset(
    {
        "FULL", "INDEX", "INDEX_FFS", "INDEX_DESC", "INDEX_ASC", "NO_INDEX",
        "USE_NL", "USE_HASH", "USE_MERGE", "LEADING", "ORDERED",
        "PARALLEL", "NO_PARALLEL", "APPEND", "DRIVING_SITE", "MATERIALIZE",
        "INLINE", "NO_MERGE", "PUSH_PRED", "NO_PUSH_PRED", "FIRST_ROWS",
        "ALL_ROWS", "DYNAMIC_SAMPLING", "CARDINALITY", "GATHER_PLAN_STATISTICS",
        "MONITOR", "RESULT_CACHE", "UNNEST", "NO_UNNEST", "QB_NAME",
    }
)

_DEPRECATED_ORACLE_HINTS: frozenset[str] = frozenset({"RULE", "CHOOSE"})


def _read_csv_rows(source: str | Path | None) -> list[dict[str, str]]:
    """Read CSV rows from a file Path or raw CSV text string, normalizing column headers to uppercase."""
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


def import_oracle_catalog(
    *,
    all_tables_csv: str | Path | None = None,
    all_tab_columns_csv: str | Path | None = None,
    all_constraints_csv: str | Path | None = None,
    all_synonyms_csv: str | Path | None = None,
    all_part_key_columns_csv: str | Path | None = None,
    glossary: dict[str, str] | None = None,
) -> SchemaCatalog:
    """Import an offline Oracle SchemaCatalog from ALL_TABLES / ALL_TAB_COLUMNS / ALL_CONSTRAINTS / ALL_SYNONYMS CSV exports."""
    tables_rows = _read_csv_rows(all_tables_csv)
    col_rows = _read_csv_rows(all_tab_columns_csv)
    cons_rows = _read_csv_rows(all_constraints_csv)
    syn_rows = _read_csv_rows(all_synonyms_csv)
    part_rows = _read_csv_rows(all_part_key_columns_csv)

    tables: dict[str, TableMeta] = {}

    def _tbl_key(owner: str, tbl: str) -> str:
        return f"{owner.lower()}.{tbl.lower()}" if owner else tbl.lower()

    # 1. ALL_TABLES
    for r in tables_rows:
        owner = r.get("OWNER", "")
        tname = r.get("TABLE_NAME", "")
        if not tname:
            continue
        key = _tbl_key(owner, tname)
        partitioned = r.get("PARTITIONED", "").upper() == "YES"
        part_col = r.get("PARTITION_KEY", "") or r.get("PARTITION_COLUMN", "")
        part_cols = [c.strip().lower() for c in part_col.split(",") if c.strip()] if part_col else []
        tags = ["partitioned"] if partitioned else []
        tables[key] = TableMeta(
            name=tname.lower(),
            schema=owner.lower() or None,
            columns=[],
            comment=r.get("COMMENTS", ""),
            row_count=_to_int(r.get("NUM_ROWS")),
            partition_columns=part_cols,
            tags=tags,
        )

    # 2. ALL_TAB_COLUMNS
    for r in col_rows:
        owner = r.get("OWNER", "")
        tname = r.get("TABLE_NAME", "")
        cname = r.get("COLUMN_NAME", "")
        if not tname or not cname:
            continue
        key = _tbl_key(owner, tname)
        if key not in tables:
            tables[key] = TableMeta(name=tname.lower(), schema=owner.lower() or None, columns=[])
        dtype = r.get("DATA_TYPE", "VARCHAR2")
        nullable = r.get("NULLABLE", "Y").upper() != "N"
        distinct = _to_int(r.get("NUM_DISTINCT"))
        raw_samples = r.get("SAMPLE_VALUES", "")
        samples = tuple(s.strip() for s in raw_samples.split("|") if s.strip()) if raw_samples else ()
        is_part = cname.lower() in {p.lower() for p in tables[key].partition_columns}
        tables[key].columns.append(
            ColumnMeta(
                name=cname.lower(),
                data_type=dtype,
                nullable=nullable,
                comment=r.get("COMMENTS", ""),
                sample_values=samples,
                is_partition_key=is_part,
                distinct_count=distinct,
            )
        )

    # 3. ALL_PART_KEY_COLUMNS (optional separate CSV)
    for r in part_rows:
        owner = r.get("OWNER", "")
        tname = r.get("NAME", "") or r.get("TABLE_NAME", "")
        cname = r.get("COLUMN_NAME", "")
        if not tname or not cname:
            continue
        key = _tbl_key(owner, tname)
        if key in tables:
            cl = cname.lower()
            if cl not in tables[key].partition_columns:
                tables[key].partition_columns.append(cl)
            col_meta = tables[key].get_column(cl)
            if col_meta:
                col_meta.is_partition_key = True

    # 4. ALL_CONSTRAINTS (PKs & FKs)
    pk_by_constraint: dict[tuple[str, str], tuple[str, str]] = {}
    fk_rows: list[dict[str, str]] = []
    for r in cons_rows:
        ctype = r.get("CONSTRAINT_TYPE", "").upper()
        owner = r.get("OWNER", "")
        tname = r.get("TABLE_NAME", "")
        cname = r.get("COLUMN_NAME", "")
        cons_name = r.get("CONSTRAINT_NAME", "")
        if not tname:
            continue
        key = _tbl_key(owner, tname)
        if ctype == "P" and cname and key in tables:
            col_meta = tables[key].get_column(cname)
            if col_meta:
                col_meta.is_pk = True
            if cons_name:
                pk_by_constraint[(owner.upper(), cons_name.upper())] = (key, cname.lower())
        elif ctype == "R":
            fk_rows.append(r)

    foreign_keys: list[ForeignKeyEdge] = []
    for r in fk_rows:
        owner = r.get("OWNER", "")
        tname = r.get("TABLE_NAME", "")
        cname = r.get("COLUMN_NAME", "")
        if not tname or not cname:
            continue
        src_key = _tbl_key(owner, tname)
        r_owner = r.get("R_OWNER", owner)
        r_tbl = r.get("R_TABLE_NAME", "")
        r_col = r.get("R_COLUMN_NAME", "")
        r_cons = r.get("R_CONSTRAINT_NAME", "")
        if (not r_tbl or not r_col) and r_cons:
            target_info = pk_by_constraint.get((r_owner.upper(), r_cons.upper()))
            if target_info:
                dst_key, r_col = target_info
            else:
                continue
        else:
            dst_key = _tbl_key(r_owner, r_tbl)
            r_col = r_col.lower()

        if src_key in tables and dst_key in tables:
            col_meta = tables[src_key].get_column(cname)
            if col_meta:
                col_meta.is_fk = True
                col_meta.fk_target = f"{dst_key}.{r_col}"
            foreign_keys.append(
                ForeignKeyEdge(
                    from_table=src_key,
                    from_column=cname.lower(),
                    to_table=dst_key,
                    to_column=r_col,
                )
            )

    # 5. ALL_SYNONYMS (synonyms & DB_LINK flags)
    for r in syn_rows:
        syn_name = r.get("SYNONYM_NAME", "")
        tbl_owner = r.get("TABLE_OWNER", "")
        tbl_name = r.get("TABLE_NAME", "")
        db_link = r.get("DB_LINK", "")
        if not syn_name or not tbl_name:
            continue
        key = _tbl_key(tbl_owner, tbl_name)
        if key not in tables:
            # Find matching short name if owner omitted
            matched_k = next((k for k, t in tables.items() if t.name.lower() == tbl_name.lower()), None)
            if matched_k is not None:
                key = matched_k
            else:
                # Create remote stub table when synonym points across a DB link
                tables[key] = TableMeta(name=tbl_name.lower(), schema=tbl_owner.lower() or None, columns=[])
        tmeta = tables[key]
        if syn_name.lower() not in [s.lower() for s in tmeta.synonyms]:
            tmeta.synonyms.append(syn_name.lower())
        if db_link:
            tmeta.db_link = db_link
            if "db_link" not in tmeta.tags:
                tmeta.tags.append("db_link")

    return SchemaCatalog(tables=tables, foreign_keys=foreign_keys, glossary=dict(glossary or {}), dialect="oracle")


def parameterize_oracle_literals(sql: str) -> tuple[str, dict[str, Any]]:
    """Convert WHERE/HAVING filter literals into Oracle named bind variables (:p_col) to prevent hard-parse storms."""
    binds: dict[str, Any] = {}
    counter = 0

    def _next_bind(col_hint: str, value: Any) -> str:
        nonlocal counter
        clean_col = re.sub(r"[^a-zA-Z0-9_]", "", col_hint.split(".")[-1].lower()) or "val"
        name = f"p_{clean_col}"
        if name in binds:
            counter += 1
            name = f"p_{clean_col}_{counter}"
        binds[name] = value
        return f":{name}"

    # Split SQL before WHERE so SELECT expressions (like TRUNC(col, 'MM')) aren't blindly parameterized
    where_m = re.search(r"\bWHERE\b", sql, re.IGNORECASE)
    if not where_m:
        return sql, binds

    head = sql[: where_m.start()]
    tail = sql[where_m.start() :]

    # Preserve FETCH FIRST N ROWS ONLY at end
    fetch_m = re.search(r"\bFETCH\s+(?:FIRST|NEXT)\s+\d+\s+ROWS?\s+ONLY\b", tail, re.IGNORECASE)
    fetch_suffix = ""
    if fetch_m:
        fetch_suffix = tail[fetch_m.start() :]
        tail = tail[: fetch_m.start()]

    # Replace col BETWEEN DATE '...' AND DATE '...' / '...' AND '...' / num AND num
    def _repl_between_date(m: re.Match[str]) -> str:
        col, d1, d2 = m.group(1), m.group(2), m.group(3)
        b1 = _next_bind(f"{col}_start", d1)
        b2 = _next_bind(f"{col}_end", d2)
        return f"{col} BETWEEN {b1} AND {b2}"

    tail = re.sub(
        r"\b([A-Za-z_][\w.]*)\s+BETWEEN\s+DATE\s+'(\d{4}-\d{2}-\d{2})'\s+AND\s+DATE\s+'(\d{4}-\d{2}-\d{2})'",
        _repl_between_date,
        tail,
        flags=re.IGNORECASE,
    )

    def _repl_between_num(m: re.Match[str]) -> str:
        col, n1, n2 = m.group(1), m.group(2), m.group(3)
        v1: int | float = float(n1) if "." in n1 else int(n1)
        v2: int | float = float(n2) if "." in n2 else int(n2)
        b1 = _next_bind(f"{col}_min", v1)
        b2 = _next_bind(f"{col}_max", v2)
        return f"{col} BETWEEN {b1} AND {b2}"

    tail = re.sub(
        r"\b([A-Za-z_][\w.]*)\s+BETWEEN\s+(\d+(?:\.\d+)?)\s+AND\s+(\d+(?:\.\d+)?)\b",
        _repl_between_num,
        tail,
        flags=re.IGNORECASE,
    )

    # Replace col [NOT] IN ('A', 'B', ...) or (1, 2, ...)
    def _repl_in_list(m: re.Match[str]) -> str:
        col = m.group(1)
        not_kw = m.group(2) or ""
        inner = m.group(3)
        items = [x.strip() for x in inner.split(",") if x.strip()]
        if not items:
            return m.group(0)
        new_items: list[str] = []
        changed = False
        for item in items:
            if len(item) >= 2 and item[0] == "'" and item[-1] == "'":
                new_items.append(_next_bind(col, item[1:-1]))
                changed = True
            elif re.fullmatch(r"\d+(?:\.\d+)?", item):
                val: int | float = float(item) if "." in item else int(item)
                new_items.append(_next_bind(col, val))
                changed = True
            else:
                new_items.append(item)
        if not changed:
            return m.group(0)
        return f"{col} {not_kw}IN ({', '.join(new_items)})"

    tail = re.sub(
        r"\b([A-Za-z_][\w.]*)\s+(NOT\s+)?IN\s*\(([^()]+)\)",
        _repl_in_list,
        tail,
        flags=re.IGNORECASE,
    )

    # Replace col <op> DATE 'YYYY-MM-DD'
    def _repl_date_lit(m: re.Match[str]) -> str:
        col, op, dt = m.group(1), m.group(2), m.group(3)
        b = _next_bind(col, dt)
        return f"{col} {op} {b}"

    tail = re.sub(
        r"\b([A-Za-z_][\w.]*)\s*(=|<>|!=|>=|<=|>|<)\s*DATE\s+'(\d{4}-\d{2}-\d{2})'",
        _repl_date_lit,
        tail,
        flags=re.IGNORECASE,
    )

    # Replace col <op> 'STRING'
    def _repl_str_lit(m: re.Match[str]) -> str:
        col, op, val = m.group(1), m.group(2), m.group(3)
        b = _next_bind(col, val)
        return f"{col} {op} {b}"

    tail = re.sub(
        r"\b([A-Za-z_][\w.]*)\s*(=|<>|!=|>=|<=|>|<)\s*'([^']*)'",
        _repl_str_lit,
        tail,
    )

    # Replace col <op> NUMBER (skip ROWNUM / rn)
    def _repl_num_lit(m: re.Match[str]) -> str:
        col, op, num = m.group(1), m.group(2), m.group(3)
        if col.split(".")[-1].lower() in ("rownum", "rn", "lvl", "level"):
            return m.group(0)
        val: int | float = float(num) if "." in num else int(num)
        b = _next_bind(col, val)
        return f"{col} {op} {b}"

    tail = re.sub(
        r"\b([A-Za-z_][\w.]*)\s*(=|<>|!=|>=|<=|>|<)\s*(\d+(?:\.\d+)?)\b",
        _repl_num_lit,
        tail,
    )

    return head + tail + fetch_suffix, binds


def generate_oracle_sql(
    prompt: str,
    *,
    schema_tables: dict[str, list[str]] | None = None,
    catalog: SchemaCatalog | None = None,
    use_bind_variables: bool = True,
) -> dict[str, Any]:
    """Generate Oracle-idiomatic SQL with FETCH FIRST, ANSI DATE literals, analytic functions, and optional bind variables."""
    active_schema = catalog.to_schema_tables() if catalog is not None else (schema_tables or DEFAULT_SCHEMA)
    res = generate_grounded_sql(prompt, dialect=SQLDialect.ORACLE, schema_tables=active_schema)
    sql = res["sql"]
    binds: dict[str, Any] = {}
    rationale = list(res["rationale"])

    if use_bind_variables:
        sql, binds = parameterize_oracle_literals(sql)
        if binds:
            rationale.append(f"Parameterized {len(binds)} filter literal(s) into Oracle bind variable(s) to avoid shared-pool hard parses.")

    sql = format_sql(sql)
    validation = validate_sql(sql, dialect=SQLDialect.ORACLE, schema_tables=active_schema, strict_schema=True).to_dict()
    return {
        "dialect": "oracle",
        "sql": sql,
        "bind_params": binds,
        "tables_used": res["tables_used"],
        "rationale": rationale,
        "validation": validation,
    }


def review_oracle_sql(
    sql: str,
    *,
    schema_tables: dict[str, list[str]] | None = None,
    catalog: SchemaCatalog | None = None,
) -> ReviewReport:
    """Enterprise Oracle SQL review covering ROWNUM-before-ORDER-BY, (+), implicit conversion, missing binds, hints & partition pruning."""
    active_schema = catalog.to_schema_tables() if catalog is not None else schema_tables
    base = review_sql(sql, dialect=SQLDialect.ORACLE, schema_tables=active_schema)
    parsed = parse_sql(sql)
    masked, _ = mask_sql_literals_and_comments(sql)
    findings = list(base.findings)

    # ORA004: Implicit type conversion (numeric/id column compared to string literal, and/or date column compared to raw string)
    id_str_m = re.search(
        r"\b([A-Za-z_][\w.]*(?:_id|id|salary|amount|balance|quantity|price|cost))\s*(=|<>|!=|>|<|>=|<=)\s*'\d+(?:\.\d+)?'",
        sql,
        re.IGNORECASE,
    )
    if id_str_m:
        findings.append(
            ReviewFinding(
                rule_id="ORA004",
                severity="HIGH",
                category="performance",
                title="Implicit NUMBER-to-VARCHAR2 conversion in predicate",
                description=f"Comparing numeric/ID column '{id_str_m.group(1)}' to a quoted numeric string causes implicit TO_NUMBER/TO_CHAR conversion and disables B-Tree indexes.",
                recommendation="Compare numeric columns against numeric bind variables (e.g. :p_id) or unquoted numeric values.",
            )
        )
    date_str_m = re.search(
        r"\b([A-Za-z_][\w.]*(?:_date|date|_dt))\s*(=|<>|!=|>|<|>=|<=)\s*'\d{4}-\d{2}-\d{2}'",
        sql,
        re.IGNORECASE,
    )
    if date_str_m:
        findings.append(
            ReviewFinding(
                rule_id="ORA004",
                severity="HIGH",
                category="performance",
                title="Implicit VARCHAR2-to-DATE conversion in Oracle predicate",
                description=f"Comparing DATE column '{date_str_m.group(1)}' to a raw string literal relies on NLS_DATE_FORMAT and can break index/partition pruning.",
                recommendation="Use ANSI DATE 'YYYY-MM-DD', TO_DATE(:p_date, 'YYYY-MM-DD'), or a DATE bind variable.",
            )
        )

    # ORA005: Missing bind variables in WHERE predicates (OLTP hard-parse storm risk; exclude ROWNUM/rn paging literals)
    where_part_m = re.search(
        r"\bWHERE\b([\s\S]+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bHAVING\b|\bFETCH\s+(?:FIRST|NEXT)\b|$)",
        sql,
        re.IGNORECASE,
    )
    if where_part_m:
        where_sql = re.sub(
            r"\b(?:ROWNUM|rn|level)\s*(?:<=|<|=)\s*\d+\b",
            "",
            where_part_m.group(1),
            flags=re.IGNORECASE,
        )
        has_binds = bool(re.search(r":[A-Za-z_]\w*", where_sql))
        has_filter_literals = bool(
            re.search(r"(?:=|<>|!=|>|<|>=|<=)\s*(?:'[^']+'|\d+(?:\.\d+)?\b)", where_sql)
        )
        if has_filter_literals and not has_binds:
            findings.append(
                ReviewFinding(
                    rule_id="ORA005",
                    severity="MEDIUM",
                    category="performance",
                    title="Missing bind variables in Oracle WHERE clause",
                    description="Hard-coded literals in Oracle WHERE predicates cause excessive hard parses and shared-pool latch contention.",
                    recommendation="Replace predicate literals with Oracle named bind variables (e.g. :p_status, :p_start_date).",
                )
            )

    # ORA006: Optimizer hint misuse
    if parsed.hints:
        declared_aliases = {t.alias.upper() for t in parsed.tables if t.alias} | {t.name.upper() for t in parsed.tables}
        full_targets: set[str] = set()
        index_targets: set[str] = set()
        for hint_raw in parsed.hints:
            inner = hint_raw[3:-2].strip()
            hint_tokens = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?", inner)
            for hname, hargs in hint_tokens:
                hu = hname.upper()
                if hu in _DEPRECATED_ORACLE_HINTS:
                    findings.append(
                        ReviewFinding(
                            rule_id="ORA006",
                            severity="HIGH",
                            category="performance",
                            title=f"Deprecated Oracle optimizer hint /*+ {hu} */",
                            description=f"The /*+ {hu} */ hint invokes the legacy Rule-Based Optimizer (desupported since Oracle 10g).",
                            recommendation="Remove the deprecated hint and rely on up-to-date DBMS_STATS statistics.",
                        )
                    )
                elif hu not in _VALID_ORACLE_HINTS:
                    findings.append(
                        ReviewFinding(
                            rule_id="ORA006",
                            severity="MEDIUM",
                            category="dialect",
                            title=f"Unrecognized or misspelled Oracle hint '{hu}'",
                            description=f"Oracle silently ignores malformed/unknown hint '{hu}' inside /*+ ... */.",
                            recommendation="Verify hint spelling against Oracle SQL Tuning Guide or remove the dead hint.",
                        )
                    )
                if hargs:
                    first_arg = hargs.strip().split()[0].upper()
                    if hu == "FULL":
                        full_targets.add(first_arg)
                    elif hu in ("INDEX", "INDEX_FFS", "INDEX_ASC", "INDEX_DESC"):
                        index_targets.add(first_arg)
                    if hu in ("FULL", "INDEX", "INDEX_FFS", "USE_NL", "USE_HASH", "DRIVING_SITE") and declared_aliases:
                        if first_arg not in declared_aliases and not first_arg.isdigit():
                            findings.append(
                                ReviewFinding(
                                    rule_id="ORA006",
                                    severity="MEDIUM",
                                    category="correctness",
                                    title=f"Oracle hint /*+ {hu}({first_arg}) */ references unknown table/alias",
                                    description=f"Target '{first_arg}' in hint is not declared in FROM/JOIN ({', '.join(sorted(declared_aliases))}); Oracle will ignore it.",
                                    recommendation="Match the hint target strictly to the query's table alias (not base table name when aliased).",
                                )
                            )
        conflicts = full_targets & index_targets
        if conflicts:
            findings.append(
                ReviewFinding(
                    rule_id="ORA006",
                    severity="HIGH",
                    category="correctness",
                    title=f"Conflicting Oracle hints FULL and INDEX on {', '.join(sorted(conflicts))}",
                    description="Specifying both FULL() and INDEX() hints on the same table alias contradicts the optimizer.",
                    recommendation="Remove the conflicting hint and validate the execution plan with DBMS_XPLAN.",
                )
            )

    # ORA007: DB-Link remote join warning
    dblink_m = re.search(r"@([A-Za-z_][\w.$]*)", masked)
    if dblink_m:
        findings.append(
            ReviewFinding(
                rule_id="ORA007",
                severity="MEDIUM",
                category="performance",
                title=f"Distributed DB-Link reference '@{dblink_m.group(1)}' detected",
                description="Joining local and remote tables over an Oracle DB-Link can pull entire remote tables across the network.",
                recommendation="Consider /*+ DRIVING_SITE(remote_alias) */ or materialize filtered remote rows before joining.",
            )
        )

    # ORA008: Partition pruning check when catalog metadata provides partition keys
    if catalog is not None and parsed.statement_type == "SELECT":
        where_tail = masked[re.search(r"\bWHERE\b", masked, re.IGNORECASE).end() :] if re.search(r"\bWHERE\b", masked, re.IGNORECASE) else ""
        for tref in parsed.tables:
            tk = catalog.resolve_table_key(tref.full_name) or catalog.resolve_table_key(tref.name)
            if not tk:
                continue
            tmeta = catalog.tables[tk]
            if tmeta.partition_columns:
                missing_part = not any(
                    re.search(rf"\b{re.escape(pk)}\b", where_tail, re.IGNORECASE) for pk in tmeta.partition_columns
                )
                if missing_part:
                    findings.append(
                        ReviewFinding(
                            rule_id="ORA008",
                            severity="HIGH",
                            category="performance",
                            title=f"No partition key predicate on partitioned table '{tmeta.full_name}'",
                            description=f"Table '{tmeta.full_name}' is partitioned on ({', '.join(tmeta.partition_columns)}), but WHERE does not filter on it (risking PARTITION RANGE ALL).",
                            recommendation=f"Add a SARGable predicate on {', '.join(tmeta.partition_columns)} to enable Oracle partition pruning.",
                        )
                    )

    penalty = sum(SEVERITY_PENALTY.get(f.severity, 0) for f in findings)
    score = max(0, min(100, 100 - penalty))
    grade = "A" if score >= 90 else "B" if score >= 78 else "C" if score >= 62 else "D" if score >= 45 else "F"
    crit_high = sum(1 for f in findings if f.severity in ("CRITICAL", "HIGH"))
    summary = (
        f"Oracle Enterprise Review ({parsed.statement_type}): {len(findings)} finding(s) "
        f"({crit_high} critical/high), score {score}/100 (Grade {grade})."
    )
    return ReviewReport(
        dialect="oracle",
        detected_dialect=parsed.detected_dialect.value,
        quality_score=score,
        grade=grade,
        complexity_level=base.complexity_level,
        summary=summary,
        findings=findings,
        metrics=base.metrics,
    )


@dataclass
class OraclePlanStep:
    step_id: int
    operation: str
    object_name: str
    rows: int | None
    cost: int | None


@dataclass
class OracleExplainAnalysis:
    steps: list[OraclePlanStep] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    plain_language_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [
                {"id": s.step_id, "operation": s.operation, "name": s.object_name, "rows": s.rows, "cost": s.cost}
                for s in self.steps
            ],
            "issues": self.issues,
            "recommendations": self.recommendations,
            "plain_language_summary": self.plain_language_summary,
        }


def _parse_xplan_count(raw: str) -> int | None:
    s = (raw or "").strip().upper()
    if not s:
        return None
    mult = 1_000_000_000 if s.endswith("G") or s.endswith("B") else (1_000_000 if s.endswith("M") else (1_000 if s.endswith("K") else 1))
    num_part = re.sub(r"[^0-9.]", "", s)
    if not num_part:
        return None
    try:
        return int(float(num_part) * mult)
    except ValueError:
        return None


def parse_oracle_explain_plan(plan_text: str) -> OracleExplainAnalysis:
    """Parse Oracle DBMS_XPLAN / EXPLAIN PLAN (DISPLAY & DISPLAY_CURSOR) tabular output into structured diagnostics."""
    steps: list[OraclePlanStep] = []
    issues: list[dict[str, Any]] = []
    recs: list[str] = []

    # Detect dynamic column layout from header row (handles both DISPLAY and DISPLAY_CURSOR ALLSTATS LAST)
    col_map: dict[str, int] = {"id": 0, "operation": 1, "name": 2, "rows": 3, "cost": 5}
    for line in (plan_text or "").splitlines():
        s = line.strip()
        if s.startswith("|") and "Operation" in s and "Id" in s:
            headers = [h.strip().lower() for h in s.strip("|").split("|")]
            new_map: dict[str, int] = {}
            for idx, h in enumerate(headers):
                if h == "id":
                    new_map["id"] = idx
                elif "operation" in h:
                    new_map["operation"] = idx
                elif h == "name":
                    new_map["name"] = idx
                elif h in ("rows", "e-rows"):
                    new_map["rows"] = idx
                elif h == "a-rows" and "rows" not in new_map:
                    new_map["rows"] = idx
                elif h.startswith("cost"):
                    new_map["cost"] = idx
            if "id" in new_map and "operation" in new_map:
                col_map = new_map
            break

    for line in (plan_text or "").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        id_idx = col_map.get("id", 0)
        op_idx = col_map.get("operation", 1)
        if len(cells) <= max(id_idx, op_idx):
            continue
        id_m = re.match(r"^\*?\s*(\d+)$", cells[id_idx])
        if not id_m:
            continue
        step_id = int(id_m.group(1))
        op = re.sub(r"\s+", " ", cells[op_idx]).strip()
        name_idx = col_map.get("name", 2)
        obj = cells[name_idx] if name_idx < len(cells) else ""
        rows_idx = col_map.get("rows")
        rows_val = _parse_xplan_count(cells[rows_idx]) if (rows_idx is not None and rows_idx < len(cells)) else None
        cost_idx = col_map.get("cost")
        cost_val: int | None = None
        if cost_idx is not None and cost_idx < len(cells):
            cm = re.match(r"^(\d+)", cells[cost_idx])
            if cm:
                cost_val = int(cm.group(1))
        steps.append(OraclePlanStep(step_id=step_id, operation=op, object_name=obj, rows=rows_val, cost=cost_val))

        op_u = op.upper()
        if "TABLE ACCESS FULL" in op_u:
            issues.append(
                {
                    "code": "XPLAN_FTS",
                    "severity": "HIGH",
                    "step_id": step_id,
                    "object": obj,
                    "explanation": f"Step {step_id} performs a FULL TABLE SCAN on '{obj or 'table'}' (est. rows={rows_val}, cost={cost_val}).",
                }
            )
            recs.append(f"Consider creating a selective B-Tree index on the WHERE/JOIN predicate columns of {obj or 'the scanned table'} (do not auto-apply without testing cardinality).")
        if "MERGE JOIN CARTESIAN" in op_u or "CARTESIAN" in op_u:
            issues.append(
                {
                    "code": "XPLAN_CARTESIAN",
                    "severity": "CRITICAL",
                    "step_id": step_id,
                    "object": obj,
                    "explanation": f"Step {step_id} executes a MERGE JOIN CARTESIAN — usually caused by a missing join predicate or stale statistics.",
                }
            )
            recs.append("Verify every JOIN has a complete ON predicate and refresh stats via DBMS_STATS.GATHER_TABLE_STATS.")
        if "PARTITION RANGE ALL" in op_u or "PARTITION LIST ALL" in op_u:
            issues.append(
                {
                    "code": "XPLAN_NO_PRUNE",
                    "severity": "HIGH",
                    "step_id": step_id,
                    "object": obj,
                    "explanation": f"Step {step_id} scans ALL partitions ({op}) instead of pruning to specific partitions.",
                }
            )
            recs.append("Add a SARGable predicate directly on the partition key column (avoid wrapping it in TRUNC/TO_CHAR).")
        if "TEMP SPACE" in line.upper() or "SORT ORDER BY" in op_u or "HASH GROUP BY" in op_u:
            if (cost_val or 0) >= 500 or "TEMP" in line.upper():
                issues.append(
                    {
                        "code": "XPLAN_TEMP_SPILL",
                        "severity": "MEDIUM",
                        "step_id": step_id,
                        "object": obj,
                        "explanation": f"Step {step_id} ({op}) shows heavy sort/hash work (cost={cost_val}) risking TEMP tablespace spill.",
                    }
                )
                recs.append("Reduce projected columns before sorting/grouping or align an index with ORDER BY / GROUP BY keys.")

    if not issues:
        summary = f"Parsed {len(steps)} Oracle plan step(s); no full scans, Cartesian joins, or partition-pruning issues detected."
    else:
        summary = (
            f"Parsed {len(steps)} Oracle plan step(s) and flagged {len(issues)} bottleneck(s): "
            + "; ".join(i["explanation"] for i in issues[:3])
        )
    return OracleExplainAnalysis(
        steps=steps,
        issues=issues,
        recommendations=list(dict.fromkeys(recs)),
        plain_language_summary=summary,
    )
