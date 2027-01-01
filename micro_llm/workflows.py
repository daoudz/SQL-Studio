"""Real-Work Offline Team Workflows on Top of MicroSQLClient SDK.

All workflows are 100% offline, read-only by default (dry_run=True, apply=False),
never auto-apply DDL/DML, and record a tamper-evident SHA-256 audit trail.

Workflows:
  1. PR Query Review: review changed .sql files, group findings by severity, emit PR comments.
  2. Oracle <-> Teradata Migration Assistant: translate SQL + list semantic risks requiring human sign-off.
  3. Slow-Query Explainer: parse Oracle/Teradata/SQLite EXPLAIN output, explain scan/spool/skew, suggest fixes (never auto-apply).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from micro_llm.context_pack import SchemaCatalog
from micro_llm.sdk import MicroSQLClient
from sql_engine.dialects import SQLDialect
from sql_engine.masking import mask_sql_literals_and_comments
from sql_engine.oracle_pack import parse_oracle_explain_plan, review_oracle_sql
from sql_engine.parser import parse_sql
from sql_engine.reviewer import review_sql
from sql_engine.teradata_pack import parse_teradata_explain, review_teradata_sql
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


SEVERITY_ORDER: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO")
SEVERITY_RANK: dict[str, int] = {s: idx for idx, s in enumerate(SEVERITY_ORDER)}


@dataclass
class AuditEntry:
    timestamp_utc: str
    workflow: str
    dry_run: bool
    apply_requested: bool
    actor: str
    input_summary: dict[str, Any]
    result_summary: dict[str, Any]
    status: str
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "workflow": self.workflow,
            "dry_run": self.dry_run,
            "apply_requested": self.apply_requested,
            "actor": self.actor,
            "input_summary": self.input_summary,
            "result_summary": self.result_summary,
            "status": self.status,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


class WorkflowAuditLog:
    """Append-only hash-chained audit trail for offline SQL workflows."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    def record(
        self,
        *,
        workflow: str,
        dry_run: bool,
        apply_requested: bool,
        actor: str,
        input_summary: dict[str, Any],
        result_summary: dict[str, Any],
        status: str = "OK",
    ) -> AuditEntry:
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        prev_hash = self._entries[-1].entry_hash if self._entries else "0" * 64
        payload = json.dumps(
            {
                "timestamp_utc": ts,
                "workflow": workflow,
                "dry_run": dry_run,
                "apply_requested": apply_requested,
                "actor": actor,
                "input_summary": input_summary,
                "result_summary": result_summary,
                "status": status,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        entry = AuditEntry(
            timestamp_utc=ts,
            workflow=workflow,
            dry_run=dry_run,
            apply_requested=apply_requested,
            actor=actor,
            input_summary=input_summary,
            result_summary=result_summary,
            status=status,
            prev_hash=prev_hash,
            entry_hash=digest,
        )
        self._entries.append(entry)
        return entry

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries]

    def verify_chain(self) -> bool:
        expected_prev = "0" * 64
        for e in self._entries:
            if e.prev_hash != expected_prev:
                return False
            payload = json.dumps(
                {
                    "timestamp_utc": e.timestamp_utc,
                    "workflow": e.workflow,
                    "dry_run": e.dry_run,
                    "apply_requested": e.apply_requested,
                    "actor": e.actor,
                    "input_summary": e.input_summary,
                    "result_summary": e.result_summary,
                    "status": e.status,
                    "prev_hash": e.prev_hash,
                },
                sort_keys=True,
            )
            if hashlib.sha256(payload.encode("utf-8")).hexdigest() != e.entry_hash:
                return False
            expected_prev = e.entry_hash
        return True

    def export_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_list(), indent=2), encoding="utf-8")
        return p

    def export_jsonl(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(e.to_dict(), sort_keys=True) for e in self._entries]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return p


# ---------------------------------------------------------------------------
# Workflow 1: PR Query Review
# ---------------------------------------------------------------------------


def review_pr_sql_files(
    sql_files: list[str | Path] | dict[str, str],
    *,
    dialect: str = "oracle",
    schema_tables: dict[str, list[str]] | None = None,
    catalog: SchemaCatalog | None = None,
    client: MicroSQLClient | None = None,
    fail_on_severity: str = "HIGH",
    apply: bool = False,
    output_path: str | Path | None = None,
    audit_log: WorkflowAuditLog | None = None,
    actor: str = "offline-reviewer",
) -> dict[str, Any]:
    """Review changed .sql files, group findings by severity, and produce PR review comments (dry-run by default)."""
    target = SQLDialect.parse(dialect)
    dry_run = not apply
    active_schema = catalog.to_schema_tables() if catalog is not None else schema_tables
    fail_rank = SEVERITY_RANK.get(fail_on_severity.upper(), SEVERITY_RANK["HIGH"])

    file_contents: dict[str, str] = {}
    if isinstance(sql_files, dict):
        file_contents = {str(k): str(v) for k, v in sql_files.items()}
    else:
        for item in sql_files:
            p = Path(item)
            file_contents[str(p)] = p.read_text(encoding="utf-8")

    by_severity: dict[str, list[dict[str, Any]]] = {sev: [] for sev in SEVERITY_ORDER}
    file_reports: list[dict[str, Any]] = []
    comments_md: list[str] = [f"## MicroSQL PR Review ({target.value.upper()})"]

    for fname, sql_text in file_contents.items():
        if target == SQLDialect.ORACLE:
            report = review_oracle_sql(sql_text, schema_tables=active_schema, catalog=catalog)
        elif target == SQLDialect.TERADATA:
            report = review_teradata_sql(sql_text, schema_tables=active_schema, catalog=catalog)
        else:
            report = review_sql(sql_text, dialect=target, schema_tables=active_schema)

        neural_summary: str | None = None
        if client is not None:
            sdk_rev = client.review(sql_text, dialect=target.value, schema_tables=active_schema)
            neural_summary = sdk_rev.get("neural_review_summary")

        sorted_findings = sorted(
            report.findings,
            key=lambda f: (SEVERITY_RANK.get(f.severity, 99), f.line, f.rule_id),
        )
        file_findings_dicts: list[dict[str, Any]] = []
        for f in sorted_findings:
            fd = {**f.to_dict(), "file": fname}
            file_findings_dicts.append(fd)
            by_severity.setdefault(f.severity, []).append(fd)

        file_reports.append(
            {
                "file": fname,
                "quality_score": report.quality_score,
                "grade": report.grade,
                "finding_count": len(sorted_findings),
                "findings": file_findings_dicts,
                "neural_review_summary": neural_summary,
            }
        )

        comments_md.append(f"\n### `{fname}` (Score: {report.quality_score}/100, Grade {report.grade})")
        if not sorted_findings:
            comments_md.append("- No issues found.")
        else:
            for f in sorted_findings:
                comments_md.append(
                    f"- **[{f.severity}] `{f.rule_id}` (line {f.line})**: {f.title} — {f.description} *Fix:* {f.recommendation}"
                )

    blocking = [
        item
        for sev, items in by_severity.items()
        if SEVERITY_RANK.get(sev, 99) <= fail_rank
        for item in items
    ]
    passed = len(blocking) == 0
    markdown_comment = "\n".join(comments_md) + "\n"

    wrote_output: str | None = None
    if apply and output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(markdown_comment, encoding="utf-8")
        wrote_output = str(out_p)

    log = audit_log if audit_log is not None else WorkflowAuditLog()
    log.record(
        workflow="pr_query_review",
        dry_run=dry_run,
        apply_requested=apply,
        actor=actor,
        input_summary={"dialect": target.value, "file_count": len(file_contents), "files": list(file_contents.keys())},
        result_summary={
            "passed": passed,
            "blocking_count": len(blocking),
            "severity_counts": {k: len(v) for k, v in by_severity.items()},
            "wrote_output": wrote_output,
        },
        status="PASSED" if passed else "BLOCKED",
    )

    return {
        "workflow": "pr_query_review",
        "dialect": target.value,
        "dry_run": dry_run,
        "applied": bool(wrote_output),
        "wrote_output": wrote_output,
        "passed": passed,
        "fail_on_severity": fail_on_severity.upper(),
        "blocking_count": len(blocking),
        "severity_counts": {k: len(v) for k, v in by_severity.items()},
        "findings_by_severity": by_severity,
        "files": file_reports,
        "markdown_comment": markdown_comment,
        "audit_trail": log.to_list(),
    }


# ---------------------------------------------------------------------------
# Workflow 2: Oracle <-> Teradata Migration Assistant
# ---------------------------------------------------------------------------


def _detect_oracle_teradata_risks(
    source_sql: str,
    translated_sql: str,
    src: SQLDialect,
    dst: SQLDialect,
) -> list[dict[str, Any]]:
    """Identify semantic Oracle <-> Teradata migration risks requiring explicit human sign-off."""
    risks: list[dict[str, Any]] = []
    masked_src, _ = mask_sql_literals_and_comments(source_sql)
    parsed_src = parse_sql(source_sql)

    # 1. Date arithmetic semantic differences
    has_date_arith = bool(
        re.search(r"\b(?:SYSDATE|CURRENT_DATE|\w*date\w*)\s*[+-]\s*\d+\b", masked_src, re.IGNORECASE)
        or re.search(r"\b(?:ADD_MONTHS|MONTHS_BETWEEN|INTERVAL|TRUNC)\b", masked_src, re.IGNORECASE)
    )
    if has_date_arith:
        risks.append(
            {
                "risk_id": "MIG_DATE_ARITH",
                "category": "date_arithmetic",
                "severity": "HIGH",
                "title": "Date arithmetic & calendar semantics differ between Oracle and Teradata",
                "explanation": (
                    "Oracle DATE includes time-of-day (HH:MI:SS) and `date1 - date2` returns fractional NUMBER days, "
                    "whereas Teradata DATE has no time component and `date1 - date2` returns integer days (and ADD_MONTHS/INTERVAL month-end handling can differ)."
                ),
                "mitigation": "Verify whether time-of-day precision is needed (TIMESTAMP vs DATE) and test month-end / leap-year edge cases.",
                "requires_signoff": True,
            }
        )

    # 2. Empty-string-as-NULL semantics (Oracle '' == NULL vs Teradata '' != NULL)
    has_str_null_risk = bool(
        re.search(r"''", source_sql)
        or re.search(r"\b(?:NVL|NVL2|COALESCE|NULLIF|IS\s+NULL|IS\s+NOT\s+NULL|LENGTH|CHAR_LENGTH|\|\|)\b", masked_src, re.IGNORECASE)
    )
    if has_str_null_risk:
        risks.append(
            {
                "risk_id": "MIG_EMPTY_STR_NULL",
                "category": "empty_string_as_null",
                "severity": "CRITICAL",
                "title": "Empty-string-as-NULL behavioral divergence (Oracle '' IS NULL vs Teradata '' IS NOT NULL)",
                "explanation": (
                    "Oracle treats zero-length string '' as NULL (so `col = ''` is UNKNOWN and `a || ''` ignores NULL), "
                    "whereas Teradata follows ANSI SQL where '' is a distinct non-NULL empty string (and `a || NULL` yields NULL!)."
                ),
                "mitigation": "Audit IS NULL / '' checks and string concatenations (wrap nullable operands in COALESCE(col, '') and use NULLIF(col, '') where Oracle semantics are expected).",
                "requires_signoff": True,
            }
        )

    # 3. QUALIFY vs analytic CTE/subquery & tie-breaking
    if parsed_src.has_qualify or parsed_src.has_window_functions:
        risks.append(
            {
                "risk_id": "MIG_QUALIFY_ANALYTIC",
                "category": "qualify_vs_analytic",
                "severity": "MEDIUM",
                "title": "QUALIFY vs analytic CTE / window tie-breaking semantics",
                "explanation": (
                    "Teradata QUALIFY filters analytic outputs inline, while Oracle requires a CTE/inline view (or 23ai); "
                    "also verify deterministic ORDER BY tie-breakers in ROW_NUMBER() / RANK() and NULLS FIRST/LAST defaults."
                ),
                "mitigation": "Ensure window ORDER BY includes a unique tie-breaker column and explicitly specify NULLS FIRST/LAST.",
                "requires_signoff": True,
            }
        )

    # 4. Primary Index (PI) & MULTISET/SET table distribution choice
    if (
        dst == SQLDialect.TERADATA
        and (
            parsed_src.statement_type == "CREATE"
            or parsed_src.joins
            or parsed_src.has_group_by
            or re.search(r"\bCREATE\s+(?:VOLATILE\s+|MULTISET\s+|SET\s+)?TABLE\b", masked_src, re.IGNORECASE)
        )
    ) or (
        src == SQLDialect.TERADATA
        and re.search(r"\b(?:PRIMARY\s+INDEX|NO\s+PRIMARY\s+INDEX|MULTISET|VOLATILE)\b", masked_src, re.IGNORECASE)
    ):
        risks.append(
            {
                "risk_id": "MIG_PI_CHOICE",
                "category": "primary_index_choice",
                "severity": "HIGH",
                "title": "Primary Index (PI) hash distribution & SET vs MULTISET duplicate semantics",
                "explanation": (
                    "Oracle uses heap storage with B-Tree indexes, whereas Teradata hash-distributes every row across AMPs via PRIMARY INDEX. "
                    "Wrong PI choice causes severe AMP skew/spool failure; Teradata SET tables also silently drop duplicate rows unless MULTISET is declared."
                ),
                "mitigation": "Review target table PRIMARY INDEX against join keys, verify high cardinality, and explicitly use MULTISET TABLE.",
                "requires_signoff": True,
            }
        )

    # 5. Oracle-only hierarchical / outer-join constructs
    if parsed_src.has_oracle_outer_join or re.search(r"\bCONNECT\s+BY\b|\bPIVOT\b", masked_src, re.IGNORECASE):
        risks.append(
            {
                "risk_id": "MIG_ORACLE_SPECIFIC_SYNTAX",
                "category": "dialect_construct",
                "severity": "HIGH",
                "title": "Oracle-specific construct ((+), CONNECT BY, or PIVOT) requires manual verification",
                "explanation": "Legacy (+) outer joins, CONNECT BY hierarchical queries, and Oracle PIVOT do not map 1:1 to Teradata without rewriting to ANSI JOIN / WITH RECURSIVE / conditional aggregation.",
                "mitigation": "Rewrite manually to ANSI syntax and verify row counts on production-representative fixtures.",
                "requires_signoff": True,
            }
        )

    # 6. Locking / transaction isolation semantics
    if parsed_src.has_locking_modifier or dst == SQLDialect.TERADATA:
        risks.append(
            {
                "risk_id": "MIG_LOCKING_ISOLATION",
                "category": "locking_isolation",
                "severity": "LOW",
                "title": "Oracle MVCC vs Teradata locking model",
                "explanation": "Oracle readers never block writers (MVCC); Teradata SELECT acquires a READ lock unless LOCKING ROW FOR ACCESS is specified.",
                "mitigation": "Confirm whether reporting queries in Teradata should include LOCKING ROW FOR ACCESS.",
                "requires_signoff": True,
            }
        )

    return risks


def migrate_oracle_teradata(
    sql: str,
    *,
    source_dialect: str,
    target_dialect: str,
    schema_tables: dict[str, list[str]] | None = None,
    client: MicroSQLClient | None = None,
    apply: bool = False,
    output_path: str | Path | None = None,
    audit_log: WorkflowAuditLog | None = None,
    actor: str = "migration-assistant",
) -> dict[str, Any]:
    """Translate SQL between Oracle and Teradata and enumerate semantic risks requiring human sign-off (dry-run default)."""
    src = SQLDialect.parse(source_dialect)
    dst = SQLDialect.parse(target_dialect)
    if {src, dst} != {SQLDialect.ORACLE, SQLDialect.TERADATA}:
        raise ValueError(
            f"Oracle<->Teradata migration assistant requires oracle and teradata dialects, got {src.value} -> {dst.value}."
        )

    dry_run = not apply
    if client is not None:
        tr_dict = client.translate(sql, source_dialect=src.value, target_dialect=dst.value)
        translated_sql = tr_dict["translated_sql"]
        transformations = list(tr_dict.get("transformations", []))
    else:
        tr = transpile_sql(sql, source_dialect=src, target_dialect=dst)
        translated_sql = tr.translated_sql
        transformations = list(tr.transformations)

    # Extra Oracle <-> Teradata DDL/type refinements
    if dst == SQLDialect.TERADATA:
        if re.search(r"\bVARCHAR2\b", translated_sql, re.IGNORECASE):
            translated_sql = re.sub(r"\bVARCHAR2\b", "VARCHAR", translated_sql, flags=re.IGNORECASE)
            transformations.append("Mapped Oracle VARCHAR2 to Teradata VARCHAR.")
        if re.search(r"\bTO_CHAR\s*\(\s*([^,]+)\s*,\s*'YYYY-MM'\s*\)", translated_sql, re.IGNORECASE):
            translated_sql = re.sub(
                r"\bTO_CHAR\s*\(\s*([^,]+)\s*,\s*'YYYY-MM'\s*\)",
                r"TRUNC(\1, 'MM')",
                translated_sql,
                flags=re.IGNORECASE,
            )
            transformations.append("Converted Oracle TO_CHAR(col, 'YYYY-MM') to Teradata TRUNC(col, 'MM').")
    else:
        if re.search(r"\bTD_MONTH_BEGIN\s*\(([^)]+)\)", translated_sql, re.IGNORECASE):
            translated_sql = re.sub(
                r"\bTD_MONTH_BEGIN\s*\(([^)]+)\)",
                r"TRUNC(\1, 'MM')",
                translated_sql,
                flags=re.IGNORECASE,
            )
            transformations.append("Converted Teradata TD_MONTH_BEGIN(col) to Oracle TRUNC(col, 'MM').")

    validation = validate_sql(translated_sql, dialect=dst, schema_tables=schema_tables).to_dict()
    risks = _detect_oracle_teradata_risks(sql, translated_sql, src, dst)
    signoff_checklist = [
        f"[ ] ({r['severity']}) {r['risk_id']}: {r['title']} — {r['mitigation']}"
        for r in risks
        if r.get("requires_signoff")
    ]

    wrote_output: str | None = None
    if apply and output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        header = [
            f"-- Migrated SQL ({src.value.upper()} -> {dst.value.upper()})",
            f"-- HUMAN SIGN-OFF REQUIRED: {'YES' if signoff_checklist else 'NO'}",
        ] + [f"-- {item}" for item in signoff_checklist]
        out_p.write_text("\n".join(header) + "\n\n" + translated_sql + ";\n", encoding="utf-8")
        wrote_output = str(out_p)

    log = audit_log if audit_log is not None else WorkflowAuditLog()
    log.record(
        workflow="oracle_teradata_migration",
        dry_run=dry_run,
        apply_requested=apply,
        actor=actor,
        input_summary={"source_dialect": src.value, "target_dialect": dst.value, "sql_length": len(sql)},
        result_summary={
            "valid_target_sql": validation["valid"],
            "risk_count": len(risks),
            "requires_human_signoff": bool(signoff_checklist),
            "wrote_output": wrote_output,
        },
        status="NEEDS_SIGNOFF" if signoff_checklist else "OK",
    )

    return {
        "workflow": "oracle_teradata_migration",
        "source_dialect": src.value,
        "target_dialect": dst.value,
        "dry_run": dry_run,
        "applied": bool(wrote_output),
        "wrote_output": wrote_output,
        "original_sql": sql,
        "translated_sql": translated_sql,
        "transformations": transformations,
        "validation": validation,
        "semantic_risks": risks,
        "requires_human_signoff": bool(signoff_checklist),
        "signoff_checklist": signoff_checklist,
        "audit_trail": log.to_list(),
    }


# ---------------------------------------------------------------------------
# Workflow 3: Slow-Query Explainer (NEVER auto-applies DDL/index/stats)
# ---------------------------------------------------------------------------


def explain_slow_query(
    explain_output: str,
    *,
    dialect: str = "teradata",
    sql: str | None = None,
    catalog: SchemaCatalog | None = None,
    apply: bool = False,
    output_path: str | Path | None = None,
    audit_log: WorkflowAuditLog | None = None,
    actor: str = "slow-query-explainer",
) -> dict[str, Any]:
    """Parse EXPLAIN output, explain scan/spool/skew in plain language, and suggest index/stats/PI fixes.

    Safety guarantee: NEVER auto-applies DDL, index, PI, or COLLECT STATISTICS changes (`auto_applied` is always False).
    Setting `apply=True` with `output_path` ONLY writes a human-readable Markdown advisory report.
    """
    target = SQLDialect.parse(dialect)
    dry_run = not apply

    if target == SQLDialect.ORACLE:
        plan_analysis = parse_oracle_explain_plan(explain_output).to_dict()
    elif target == SQLDialect.TERADATA:
        plan_analysis = parse_teradata_explain(explain_output).to_dict()
    else:
        # Generic fallback (SQLite EXPLAIN QUERY PLAN / MySQL / MSSQL text plans)
        issues: list[dict[str, Any]] = []
        recs: list[str] = []
        if re.search(r"\bSCAN\s+(?:TABLE\s+)?[A-Za-z_]\w*|Table\s+Scan|type:\s*ALL", explain_output, re.IGNORECASE):
            issues.append(
                {
                    "code": "PLAN_FULL_SCAN",
                    "severity": "HIGH",
                    "explanation": "Execution plan performs a full table scan.",
                }
            )
            recs.append("Evaluate adding a covering index on WHERE / JOIN filter columns (advisory only).")
        if re.search(r"TEMP\s+B-TREE|Using\s+temporary|Using\s+filesort|Spill", explain_output, re.IGNORECASE):
            issues.append(
                {
                    "code": "PLAN_TEMP_SORT",
                    "severity": "MEDIUM",
                    "explanation": "Execution plan builds a temporary sort/hash structure.",
                }
            )
            recs.append("Align an index with GROUP BY / ORDER BY columns to eliminate temporary sorts.")
        plan_analysis = {
            "steps": [ln.strip() for ln in explain_output.splitlines() if ln.strip()],
            "issues": issues,
            "recommendations": recs,
            "plain_language_summary": (
                f"Parsed {target.value} EXPLAIN output with {len(issues)} bottleneck(s)."
                if issues
                else f"Parsed {target.value} EXPLAIN output; no major scan/sort bottlenecks detected."
            ),
        }

    # Combine with SQL static review findings when SQL text is provided
    sql_findings: list[dict[str, Any]] = []
    if sql and sql.strip():
        if target == SQLDialect.ORACLE:
            sql_findings = [f.to_dict() for f in review_oracle_sql(sql, catalog=catalog).findings]
        elif target == SQLDialect.TERADATA:
            sql_findings = [f.to_dict() for f in review_teradata_sql(sql, catalog=catalog).findings]
        else:
            sql_findings = [f.to_dict() for f in review_sql(sql, dialect=target).findings]

    # Categorize issues clearly into scan / spool / skew buckets
    categories: dict[str, list[str]] = {"scan": [], "spool": [], "skew": []}
    for iss in plan_analysis["issues"]:
        code = str(iss.get("code", "")).upper()
        expl = str(iss.get("explanation", ""))
        if any(k in code for k in ("FTS", "ALL_AMP", "FULL_SCAN", "NO_PRUNE")):
            categories["scan"].append(expl)
        if any(k in code for k in ("PRODUCT_JOIN", "DUPLICATION", "REDISTRIBUTION", "TEMP_SPILL", "CARTESIAN", "TEMP_SORT")):
            categories["spool"].append(expl)
        if any(k in code for k in ("LOW_CONFIDENCE", "REDISTRIBUTION", "SKEW")):
            categories["skew"].append(expl)

    advisory_report_md = "\n".join(
        [
            f"# Slow-Query Advisory Report ({target.value.upper()})",
            "",
            f"**Summary:** {plan_analysis['plain_language_summary']}",
            "**Auto-Apply Policy:** DISABLED (`auto_applied=False` — review and run suggested DDL manually).",
            "",
            "## Bottlenecks by Category",
            f"- **Scan:** {'; '.join(categories['scan']) or 'None detected'}",
            f"- **Spool / Temp:** {'; '.join(categories['spool']) or 'None detected'}",
            f"- **Skew / Stats Confidence:** {'; '.join(categories['skew']) or 'None detected'}",
            "",
            "## Suggested Fixes (Manual Review Required)",
        ]
        + ([f"- {r}" for r in plan_analysis["recommendations"]] or ["- No structural index/stats changes required."])
    ) + "\n"

    wrote_output: str | None = None
    if apply and output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(advisory_report_md, encoding="utf-8")
        wrote_output = str(out_p)

    log = audit_log if audit_log is not None else WorkflowAuditLog()
    log.record(
        workflow="slow_query_explainer",
        dry_run=dry_run,
        apply_requested=apply,
        actor=actor,
        input_summary={"dialect": target.value, "has_sql": bool(sql), "explain_chars": len(explain_output)},
        result_summary={
            "plan_issue_count": len(plan_analysis["issues"]),
            "sql_finding_count": len(sql_findings),
            "auto_applied": False,
            "wrote_output": wrote_output,
        },
        status="OK",
    )

    return {
        "workflow": "slow_query_explainer",
        "dialect": target.value,
        "dry_run": dry_run,
        "applied": bool(wrote_output),
        "auto_applied": False,  # Hard invariant: NEVER auto-apply DDL/index/stats
        "wrote_output": wrote_output,
        "plain_language_summary": plan_analysis["plain_language_summary"],
        "bottlenecks": categories,
        "plan_analysis": plan_analysis,
        "sql_findings": sql_findings,
        "suggested_fixes": plan_analysis["recommendations"],
        "advisory_report_markdown": advisory_report_md,
        "audit_trail": log.to_list(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m micro_llm.workflows",
        description="Offline Read-Only Team SQL Workflows (PR Review, Oracle<->Teradata Migration, Slow-Query Explainer).",
    )
    parser.add_argument("--apply", action="store_true", help="Write report/migrated output to --output (default is dry-run)")
    parser.add_argument("--output", default=None, help="Optional output file path when --apply is set")
    parser.add_argument("--audit-out", default=None, help="Optional path to export JSON audit trail")

    sub = parser.add_subparsers(dest="workflow", required=True)

    p_pr = sub.add_parser("pr-review", help="Review one or more changed .sql files")
    p_pr.add_argument("--dialect", default="oracle")
    p_pr.add_argument("--fail-on", default="HIGH")
    p_pr.add_argument("files", nargs="+")

    p_mig = sub.add_parser("migrate", help="Migrate SQL between Oracle and Teradata with semantic risk report")
    p_mig.add_argument("--source", required=True, choices=["oracle", "teradata"])
    p_mig.add_argument("--target", required=True, choices=["oracle", "teradata"])
    p_mig.add_argument("--file", default=None)
    p_mig.add_argument("--sql", default=None)

    p_exp = sub.add_parser("explain-slow", help="Explain EXPLAIN output (scan/spool/skew) and suggest fixes (never auto-apply)")
    p_exp.add_argument("--dialect", default="teradata")
    p_exp.add_argument("--explain-file", required=True)
    p_exp.add_argument("--sql-file", default=None)

    args = parser.parse_args(argv)
    audit_log = WorkflowAuditLog()

    if args.workflow == "pr-review":
        res = review_pr_sql_files(
            args.files,
            dialect=args.dialect,
            fail_on_severity=args.fail_on,
            apply=args.apply,
            output_path=args.output,
            audit_log=audit_log,
        )
    elif args.workflow == "migrate":
        sql_text = Path(args.file).read_text(encoding="utf-8") if args.file else (args.sql or "")
        res = migrate_oracle_teradata(
            sql_text,
            source_dialect=args.source,
            target_dialect=args.target,
            apply=args.apply,
            output_path=args.output,
            audit_log=audit_log,
        )
    elif args.workflow == "explain-slow":
        explain_text = Path(args.explain_file).read_text(encoding="utf-8")
        sql_text = Path(args.sql_file).read_text(encoding="utf-8") if args.sql_file else None
        res = explain_slow_query(
            explain_text,
            dialect=args.dialect,
            sql=sql_text,
            apply=args.apply,
            output_path=args.output,
            audit_log=audit_log,
        )
    else:
        return 2

    if args.audit_out:
        audit_log.export_json(args.audit_out)

    print(json.dumps(res, indent=2))
    if args.workflow == "pr-review" and not res["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
