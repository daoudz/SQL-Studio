"""Autonomous SQL Agent: Schema Discovery, LLM Generation/Optimization, Self-Healing Execution, and Verification."""

from __future__ import annotations

import difflib
import re
import time
from dataclasses import dataclass, field
from typing import Any

from db_connectors.base import QueryResult
from db_connectors.manager import ConnectionManager
from micro_llm.service import MicroSQLLLMService
from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.masking import mask_sql_literals_and_comments, unmask_sql
from sql_engine.parser import parse_sql
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


@dataclass
class AgentStep:
    step_number: int
    tool: str
    status: str  # "OK", "WARNING", "RETRY", "FAILED", "BLOCKED"
    summary: str
    duration_ms: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_number": self.step_number,
            "tool": self.tool,
            "status": self.status,
            "summary": self.summary,
            "duration_ms": self.duration_ms,
            "details": self.details,
        }


class AutonomousSQLAgent:
    """Tool-using Enterprise SQL Agent backed by Micro-SQL-LLM and ConnectionManager."""

    def __init__(self, llm_service: MicroSQLLLMService, conn_manager: ConnectionManager) -> None:
        self.llm = llm_service
        self.conn_manager = conn_manager

    def run(
        self,
        connection_id: str,
        mode: str = "auto",
        prompt: str = "",
        sql: str = "",
        dialect: str | None = None,
        max_retries: int = 2,
        verify_equivalence: bool = True,
        allow_destructive: bool = False,
    ) -> dict[str, Any]:
        """Run an autonomous plan -> execute -> repair -> verify loop."""
        t_total = time.perf_counter()
        steps: list[AgentStep] = []

        def add_step(tool: str, status: str, summary: str, t0: float, details: dict[str, Any] | None = None) -> None:
            steps.append(
                AgentStep(
                    step_number=len(steps) + 1,
                    tool=tool,
                    status=status,
                    summary=summary,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    details=details or {},
                )
            )

        cfg = self.conn_manager.get_config(connection_id)
        if not cfg:
            add_step("resolve_connection", "FAILED", f"Connection '{connection_id}' not found.", t_total)
            return self._build_response(
                verdict="FAILED",
                mode=mode,
                dialect=dialect or "mssql",
                final_sql=sql,
                steps=steps,
                total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                summary=f"Connection '{connection_id}' does not exist.",
            )

        target_dialect = SQLDialect.parse(dialect) if dialect else cfg.engine

        # Resolve mode automatically if "auto"
        resolved_mode = mode.lower().strip()
        if resolved_mode == "auto":
            if sql.strip() and any(k in prompt.lower() for k in ("optim", "tune", "faster", "rewrite", "improve")):
                resolved_mode = "optimize_and_verify"
            elif sql.strip():
                resolved_mode = "run_and_verify"
            else:
                resolved_mode = "generate_and_verify"

        # Step 1: Introspect Live Schema
        t0 = time.perf_counter()
        schema_map: dict[str, list[str]] = {}
        try:
            schema_meta = self.conn_manager.introspect_schema(connection_id)
            schema_map = schema_meta.as_table_column_map()
            add_step(
                "inspect_schema",
                "OK",
                f"Discovered {len(schema_map)} tables on '{cfg.name}' ({target_dialect.value}).",
                t0,
                {"tables": list(schema_map.keys())},
            )
        except Exception as exc:
            add_step("inspect_schema", "WARNING", f"Schema introspection unavailable: {exc}", t0)

        # Mode A: Generate from NL -> Validate -> Execute -> Verify
        if resolved_mode == "generate_and_verify":
            if not prompt.strip():
                add_step("generate_sql", "FAILED", "No natural language prompt provided.", time.perf_counter())
                return self._build_response(
                    verdict="FAILED",
                    mode=resolved_mode,
                    dialect=target_dialect.value,
                    final_sql="",
                    steps=steps,
                    total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                    summary="Prompt is required for generate_and_verify mode.",
                )

            t0 = time.perf_counter()
            gen = self.llm.generate(prompt=prompt, dialect=target_dialect.value, schema_tables=schema_map or None)
            candidate_sql = gen["sql"]
            add_step(
                "generate_sql",
                "OK",
                f"Micro-SQL-LLM generated {target_dialect.value.upper()} SQL using tables {gen['tables_used']}.",
                t0,
                {
                    "sql": candidate_sql,
                    "rationale": gen["rationale"],
                    "neural_telemetry": gen["neural_telemetry"],
                },
            )
            return self._execute_repair_verify(
                connection_id=connection_id,
                target_dialect=target_dialect,
                sql=candidate_sql,
                schema_map=schema_map,
                steps=steps,
                add_step=add_step,
                mode=resolved_mode,
                max_retries=max_retries,
                allow_destructive=allow_destructive,
                t_total=t_total,
            )

        # Mode B: Optimize existing SQL -> Execute Baseline & Optimized -> Verify Equivalence
        if resolved_mode == "optimize_and_verify":
            if not sql.strip():
                add_step("optimize_sql", "FAILED", "No SQL query provided for optimization.", time.perf_counter())
                return self._build_response(
                    verdict="FAILED",
                    mode=resolved_mode,
                    dialect=target_dialect.value,
                    final_sql="",
                    steps=steps,
                    total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                    summary="SQL input is required for optimize_and_verify mode.",
                )

            t0 = time.perf_counter()
            review = self.llm.review(sql=sql, dialect=target_dialect.value, schema_tables=schema_map or None)
            add_step(
                "review_sql",
                "OK",
                review["summary"],
                t0,
                {"quality_score": review["quality_score"], "finding_count": review["finding_count"]},
            )

            t0 = time.perf_counter()
            opt = self.llm.optimize(sql=sql, dialect=target_dialect.value, schema_tables=schema_map or None)
            optimized_sql = opt["optimized_sql"]
            add_step(
                "optimize_sql",
                "OK",
                f"Applied {len(opt['changes'])} optimization(s); quality score {opt['before_score']} -> {opt['after_score']}.",
                t0,
                {
                    "changes": opt["changes"],
                    "before_score": opt["before_score"],
                    "after_score": opt["after_score"],
                    "index_recommendations": opt["index_recommendations"],
                },
            )

            # Execute baseline if read-only & verify_equivalence enabled
            baseline_res: QueryResult | None = None
            parsed_orig = parse_sql(sql)
            if verify_equivalence and parsed_orig.is_read_only:
                t0 = time.perf_counter()
                baseline_res = self.conn_manager.execute_query(
                    connection_id, sql, actor="sql_agent_baseline"
                )
                add_step(
                    "execute_baseline",
                    "OK" if baseline_res.success else "WARNING",
                    f"Baseline returned {baseline_res.row_count} row(s) in {baseline_res.execution_ms} ms."
                    if baseline_res.success
                    else f"Baseline execution failed (will verify optimized query): {baseline_res.error}",
                    t0,
                    {"row_count": baseline_res.row_count, "execution_ms": baseline_res.execution_ms},
                )

            resp = self._execute_repair_verify(
                connection_id=connection_id,
                target_dialect=target_dialect,
                sql=optimized_sql,
                schema_map=schema_map,
                steps=steps,
                add_step=add_step,
                mode=resolved_mode,
                max_retries=max_retries,
                allow_destructive=allow_destructive,
                t_total=t_total,
                baseline_result=baseline_res,
                optimization_report=opt,
            )
            return resp

        # Mode C: Run, Self-Heal, and Verify user SQL
        if not sql.strip():
            add_step("validate_sql", "FAILED", "SQL query cannot be empty.", time.perf_counter())
            return self._build_response(
                verdict="FAILED",
                mode=resolved_mode,
                dialect=target_dialect.value,
                final_sql="",
                steps=steps,
                total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                summary="SQL query is required for run_and_verify mode.",
            )

        return self._execute_repair_verify(
            connection_id=connection_id,
            target_dialect=target_dialect,
            sql=sql,
            schema_map=schema_map,
            steps=steps,
            add_step=add_step,
            mode=resolved_mode,
            max_retries=max_retries,
            allow_destructive=allow_destructive,
            t_total=t_total,
        )

    @staticmethod
    def _best_column_match(bad_col: str, candidate_cols: list[str]) -> str | None:
        """Find best schema column match using fuzzy ratio plus underscore-token similarity (e.g. amnt -> total_amount)."""
        if not candidate_cols:
            return None
        bad_low = bad_col.lower()
        best_col: str | None = None
        best_score = 0.0
        for col in candidate_cols:
            cl = col.lower()
            if cl == bad_low:
                return col
            full_ratio = difflib.SequenceMatcher(None, bad_low, cl).ratio()
            parts = cl.split("_")
            part_ratio = max(difflib.SequenceMatcher(None, bad_low, p).ratio() for p in parts)
            # Favor whole-name similarity, while still catching abbreviations of compound names like amnt -> total_amount
            score = max(full_ratio, part_ratio * 0.92)
            if score > best_score:
                best_score = score
                best_col = col
        return best_col if best_score >= 0.55 else None

    def _attempt_self_repair(
        self,
        sql: str,
        error_msg: str,
        target_dialect: SQLDialect,
        schema_map: dict[str, list[str]],
    ) -> tuple[str, str]:
        """Attempt intelligent table-scoped repair of SQL based on multi-engine DB errors and live schema."""
        err_low = error_msg.lower()
        parsed = parse_sql(sql)

        # Build lookup of alias/table-name -> columns for tables actually referenced in the query
        schema_lower = {k.lower(): v for k, v in schema_map.items()}
        schema_short = {k.split(".")[-1].lower(): v for k, v in schema_map.items()}
        alias_to_cols: dict[str, list[str]] = {}
        query_table_cols: list[str] = []
        for tref in parsed.tables:
            if tref.is_cte:
                continue
            cols = schema_lower.get(tref.full_name.lower()) or schema_short.get(tref.name.lower())
            if cols:
                query_table_cols.extend(cols)
                alias_to_cols[tref.name.lower()] = cols
                if tref.alias:
                    alias_to_cols[tref.alias.lower()] = cols

        # 1. Missing / misspelled column repair across SQLite, Oracle, MSSQL, MySQL, and Teradata
        col_patterns = (
            r"no such column:\s*([a-zA-Z_][\w.]*)",
            r"ORA-00904:\s*\"?([a-zA-Z_][\w.]*)\"?\s*:\s*invalid identifier",
            r"Invalid column name\s+'([a-zA-Z_][\w.]*)'",
            r"Unknown column\s+'([a-zA-Z_][\w.]*)'",
            r"Column\s+'?([a-zA-Z_][\w.]*)'?\s+not found",
        )
        bad_col_full: str | None = None
        for pat in col_patterns:
            m = re.search(pat, error_msg, re.IGNORECASE)
            if m:
                bad_col_full = m.group(1)
                break

        if bad_col_full and schema_map:
            if "." in bad_col_full:
                qual, bad_col = bad_col_full.rsplit(".", 1)
                scoped_cols = alias_to_cols.get(qual.lower()) or query_table_cols
            else:
                qual = None
                bad_col = bad_col_full
                scoped_cols = query_table_cols

            candidate_cols = list(dict.fromkeys(scoped_cols)) if scoped_cols else sorted(
                {c for cols in schema_map.values() for c in cols}
            )
            best = self._best_column_match(bad_col, candidate_cols)
            if best:
                masked, masks = mask_sql_literals_and_comments(sql)
                if qual:
                    fixed_masked = re.sub(
                        rf"\b{re.escape(qual)}\.{re.escape(bad_col)}\b",
                        f"{qual}.{best}",
                        masked,
                    )
                else:
                    fixed_masked = re.sub(rf"\b{re.escape(bad_col)}\b", best, masked)
                fixed = unmask_sql(fixed_masked, masks)
                if fixed != sql:
                    return format_sql(fixed), f"Replaced unknown column '{bad_col_full}' with closest schema column '{best}'."

        # 2. Missing / misspelled table repair across SQLite, Oracle, MSSQL, MySQL, and Teradata
        tbl_patterns = (
            r"no such table:\s*([a-zA-Z_][\w.]*)",
            r"Invalid object name\s+'([a-zA-Z_][\w.]*)'",
            r"Table\s+'(?:[^.]+\.)?([a-zA-Z_]\w*)'\s+doesn't exist",
            r"Object\s+'([a-zA-Z_][\w.]*)'\s+does not exist",
        )
        bad_tbl: str | None = None
        for pat in tbl_patterns:
            m = re.search(pat, error_msg, re.IGNORECASE)
            if m:
                bad_tbl = m.group(1).split(".")[-1]
                break

        if bad_tbl and schema_map:
            matches = difflib.get_close_matches(bad_tbl, list(schema_map.keys()), n=1, cutoff=0.5)
            if matches:
                masked, masks = mask_sql_literals_and_comments(sql)
                fixed_masked = re.sub(rf"\b{re.escape(bad_tbl)}\b", matches[0], masked)
                fixed = unmask_sql(fixed_masked, masks)
                if fixed != sql:
                    return format_sql(fixed), f"Replaced unknown table '{bad_tbl}' with closest schema table '{matches[0]}'."

        # 3. Dialect mismatch auto-transpilation
        if parsed.detected_dialect != target_dialect:
            trans = transpile_sql(sql, source_dialect=parsed.detected_dialect, target_dialect=target_dialect)
            if trans.translated_sql.strip() != sql.strip():
                return (
                    trans.translated_sql,
                    f"Auto-transpiled query from {parsed.detected_dialect.value} to {target_dialect.value}.",
                )

        # 4. Syntax/anti-pattern optimizer repair
        if "syntax" in err_low or "near" in err_low or "rownum" in err_low or "qualify" in err_low:
            opt = self.llm.optimize(sql, dialect=target_dialect.value, schema_tables=schema_map or None)
            if opt["optimized_sql"].strip() != sql.strip():
                return opt["optimized_sql"], "Applied Micro-SQL-LLM optimizer rewrite to resolve syntax/dialect issue."

        return sql, "No automatic repair rule matched this error."

    def _execute_repair_verify(
        self,
        connection_id: str,
        target_dialect: SQLDialect,
        sql: str,
        schema_map: dict[str, list[str]],
        steps: list[AgentStep],
        add_step: Any,
        mode: str,
        max_retries: int,
        allow_destructive: bool,
        t_total: float,
        baseline_result: QueryResult | None = None,
        optimization_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        current_sql = sql
        cfg = self.conn_manager.get_config(connection_id)
        read_only = cfg.read_only if cfg else True

        # Pre-execution validation & dialect check
        t0 = time.perf_counter()
        val = validate_sql(current_sql, dialect=target_dialect, schema_tables=schema_map or None, read_only_policy=read_only)
        safety_errors = [i for i in val.issues if i.category == "safety" and i.severity == "ERROR"]
        if safety_errors and not allow_destructive:
            msg = "; ".join(i.message for i in safety_errors)
            add_step("safety_guardrail", "BLOCKED", msg, t0, {"issues": [i.to_dict() for i in safety_errors]})
            return self._build_response(
                verdict="BLOCKED",
                mode=mode,
                dialect=target_dialect.value,
                final_sql=current_sql,
                steps=steps,
                total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                summary=f"Execution blocked by safety guardrails: {msg}",
                optimization_report=optimization_report,
            )

        dialect_errors = [i for i in val.issues if i.category == "dialect" and i.severity == "ERROR"]
        if dialect_errors:
            parsed = parse_sql(current_sql)
            trans = transpile_sql(current_sql, source_dialect=parsed.detected_dialect, target_dialect=target_dialect)
            add_step(
                "auto_transpile",
                "RETRY",
                f"Detected {len(dialect_errors)} dialect incompatibility error(s); transpiled {parsed.detected_dialect.value} -> {target_dialect.value}.",
                t0,
                {"transformations": trans.transformations},
            )
            current_sql = trans.translated_sql
        else:
            add_step(
                "validate_sql",
                "OK" if val.valid else "WARNING",
                "Static SQL syntax, dialect, and safety checks passed." if val.valid else f"Validation flagged {len(val.issues)} issue(s).",
                t0,
                val.to_dict(),
            )

        # Execution + Self-Healing Retry Loop
        exec_result: QueryResult | None = None
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            exec_result = self.conn_manager.execute_query(
                connection_id,
                current_sql,
                allow_destructive=allow_destructive,
                actor="sql_agent",
            )
            if exec_result.success:
                add_step(
                    "execute_query",
                    "OK",
                    f"Executed successfully on attempt {attempt + 1}: {exec_result.row_count} row(s) in {exec_result.execution_ms} ms.",
                    t0,
                    {
                        "attempt": attempt + 1,
                        "row_count": exec_result.row_count,
                        "columns": exec_result.columns,
                        "execution_ms": exec_result.execution_ms,
                        "dialect_emulated": exec_result.dialect_emulated,
                    },
                )
                break

            if exec_result.error and "Blocked by Enterprise SQL Safety Policy" in exec_result.error:
                add_step("execute_query", "BLOCKED", exec_result.error, t0)
                return self._build_response(
                    verdict="BLOCKED",
                    mode=mode,
                    dialect=target_dialect.value,
                    final_sql=current_sql,
                    steps=steps,
                    total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                    summary=exec_result.error,
                    query_result=exec_result.to_dict(),
                    optimization_report=optimization_report,
                )

            if attempt < max_retries:
                repaired_sql, repair_reason = self._attempt_self_repair(
                    current_sql, exec_result.error or "", target_dialect, schema_map
                )
                if repaired_sql.strip() != current_sql.strip():
                    add_step(
                        "self_repair",
                        "RETRY",
                        f"Attempt {attempt + 1} failed ({exec_result.error}). Self-repaired: {repair_reason}",
                        t0,
                        {"error": exec_result.error, "repaired_sql": repaired_sql},
                    )
                    current_sql = repaired_sql
                    continue

            add_step("execute_query", "FAILED", f"Execution failed: {exec_result.error}", t0, {"error": exec_result.error})
            break

        if not exec_result or not exec_result.success:
            return self._build_response(
                verdict="FAILED",
                mode=mode,
                dialect=target_dialect.value,
                final_sql=current_sql,
                steps=steps,
                total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                summary=f"Agent could not execute query after retries: {exec_result.error if exec_result else 'Unknown error'}",
                query_result=exec_result.to_dict() if exec_result else None,
                optimization_report=optimization_report,
            )

        # Final Verification Stage (Invariants + Optional Baseline Equivalence)
        t0 = time.perf_counter()
        checks: list[dict[str, Any]] = []
        checks.append({"check": "execution_succeeded", "passed": True, "detail": f"Returned {exec_result.row_count} row(s)."})
        checks.append({"check": "non_empty_result", "passed": exec_result.row_count > 0, "detail": f"{exec_result.row_count} row(s) returned."})

        if exec_result.rows and exec_result.columns:
            total_cells = len(exec_result.rows) * len(exec_result.columns)
            null_cells = sum(1 for r in exec_result.rows for v in r if v is None)
            null_ratio = round(null_cells / max(1, total_cells), 4)
            checks.append({"check": "null_density", "passed": null_ratio < 0.8, "detail": f"NULL ratio: {null_ratio * 100:.1f}%"})

        equivalence_info: dict[str, Any] | None = None
        if baseline_result and baseline_result.success:
            same_row_count = baseline_result.row_count == exec_result.row_count
            same_rows = sorted(map(str, baseline_result.rows)) == sorted(map(str, exec_result.rows))
            fixed_rownum_bug = bool(
                optimization_report
                and any(c["rule_id"] == "OPT_ORA_ROWNUM" for c in optimization_report.get("changes", []))
            )
            eq_passed = same_rows or (same_row_count and fixed_rownum_bug)
            equivalence_info = {
                "baseline_rows": baseline_result.row_count,
                "optimized_rows": exec_result.row_count,
                "exact_row_match": same_rows,
                "semantic_bug_fix_applied": fixed_rownum_bug,
                "equivalent_or_fixed": eq_passed,
                "baseline_ms": baseline_result.execution_ms,
                "optimized_ms": exec_result.execution_ms,
            }
            checks.append(
                {
                    "check": "baseline_equivalence",
                    "passed": eq_passed,
                    "detail": (
                        "Optimized query matches baseline rows identically."
                        if same_rows
                        else (
                            "Optimized query fixed Oracle ROWNUM-before-ORDER-BY ordering bug while preserving top-N count."
                            if fixed_rownum_bug and same_row_count
                            else f"Row mismatch: baseline={baseline_result.row_count}, optimized={exec_result.row_count}."
                        )
                    ),
                }
            )

        verdict = "VERIFIED" if exec_result.row_count > 0 else "VERIFIED_EMPTY"
        if equivalence_info and not equivalence_info["equivalent_or_fixed"]:
            verdict = "WARNING_DRIFT"

        add_step(
            "verify_result",
            "OK" if verdict in ("VERIFIED", "VERIFIED_EMPTY") else "WARNING",
            f"Verification verdict: {verdict} ({sum(1 for c in checks if c['passed'])}/{len(checks)} checks passed).",
            t0,
            {"checks": checks, "equivalence": equivalence_info},
        )

        return self._build_response(
            verdict=verdict,
            mode=mode,
            dialect=target_dialect.value,
            final_sql=current_sql,
            steps=steps,
            total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
            summary=f"Agent completed {mode} with verdict {verdict}: {exec_result.row_count} row(s) verified in {exec_result.execution_ms} ms.",
            query_result=exec_result.to_dict(),
            verification={"verdict": verdict, "checks": checks, "equivalence": equivalence_info},
            optimization_report=optimization_report,
        )

    @staticmethod
    def _build_response(
        verdict: str,
        mode: str,
        dialect: str,
        final_sql: str,
        steps: list[AgentStep],
        total_ms: float,
        summary: str,
        query_result: dict[str, Any] | None = None,
        verification: dict[str, Any] | None = None,
        optimization_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "verdict": verdict,
            "mode": mode,
            "dialect": dialect,
            "final_sql": final_sql,
            "summary": summary,
            "total_duration_ms": total_ms,
            "step_count": len(steps),
            "steps": [s.to_dict() for s in steps],
            "query_result": query_result,
            "verification": verification,
            "optimization_report": optimization_report,
        }
