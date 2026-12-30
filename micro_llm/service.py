"""Hybrid Neuro-Symbolic Micro-SQL-LLM Backend Service."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from micro_llm.inference import MicroSQLInferenceEngine
from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.generator import DEFAULT_SCHEMA, generate_grounded_sql
from sql_engine.masking import mask_sql_literals_and_comments
from sql_engine.optimizer import optimize_sql
from sql_engine.parser import parse_sql
from sql_engine.reviewer import review_sql, understand_sql
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

_STATUS_LITERALS = ("completed", "active", "pending", "cancelled", "closed", "posted", "open", "shipped")
_REGION_LITERALS = ("emea", "apac", "latam")
_ORDER_METRIC_HINTS = (
    "amount", "salary", "balance", "price", "cost", "revenue", "quantity", "date", "created_at", "count",
)


def _extract_row_limit(sql: str) -> int | None:
    """Extract the explicit numeric row limit from TOP, LIMIT, FETCH FIRST/NEXT, SAMPLE, or ROWNUM clauses."""
    masked, _ = mask_sql_literals_and_comments(sql)
    for pat in (
        r"\bTOP\s*\(\s*(\d+)\s*\)(?!\s+PERCENT\b)",
        r"\bTOP\s+(\d+)\b(?!\s+PERCENT\b)",
        r"\bFETCH\s+(?:FIRST|NEXT)\s+(\d+)\s+ROWS?\s+ONLY\b",
        r"\bLIMIT\s+(\d+)\b",
        r"\bSAMPLE\s+(\d+)\b",
        r"\bROWNUM\s*<=\s*(\d+)\b",
    ):
        m = re.search(pat, masked, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def _extract_order_by_specs(sql: str) -> dict[str, str]:
    """Extract unqualified lower-case column identifiers and sort direction ('asc'|'desc') from the outer ORDER BY clause."""
    masked, _ = mask_sql_literals_and_comments(sql)
    stripped = re.sub(r"\bOVER\s*\([^)]*\)", "", masked, flags=re.IGNORECASE)
    matches = list(re.finditer(r"\bORDER\s+BY\b", stripped, re.IGNORECASE))
    if not matches:
        return {}
    tail = stripped[matches[-1].end() :]
    stop = re.search(r"\b(?:FETCH|LIMIT|OFFSET|OPTION|FOR|UNION|INTERSECT|EXCEPT)\b|;", tail, re.IGNORECASE)
    clause = tail[: stop.start()] if stop else tail
    specs: dict[str, str] = {}
    for part in clause.split(","):
        direction = "desc" if re.search(r"\bDESC\b", part, re.IGNORECASE) else "asc"
        cleaned = re.sub(r"\b(?:ASC|DESC|NULLS|FIRST|LAST)\b", "", part, flags=re.IGNORECASE).strip()
        for ident in re.findall(r"(?:\b[A-Za-z_]\w*\.)?([A-Za-z_]\w*)", cleaned):
            specs[ident.lower()] = direction
    return specs


def _extract_order_by_columns(sql: str) -> set[str]:
    """Extract unqualified lower-case column identifiers from the outer ORDER BY clause."""
    return set(_extract_order_by_specs(sql).keys())


def _extract_group_by_columns(sql: str) -> set[str]:
    """Extract unqualified lower-case column identifiers from the GROUP BY clause."""
    masked, _ = mask_sql_literals_and_comments(sql)
    matches = list(re.finditer(r"\bGROUP\s+BY\b", masked, re.IGNORECASE))
    if not matches:
        return set()
    tail = masked[matches[-1].end() :]
    stop = re.search(r"\b(?:HAVING|QUALIFY|ORDER|FETCH|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT)\b|;", tail, re.IGNORECASE)
    clause = tail[: stop.start()] if stop else tail
    cols: set[str] = set()
    for part in clause.split(","):
        for ident in re.findall(r"(?:\b[A-Za-z_]\w*\.)?([A-Za-z_]\w*)", part.strip()):
            cols.add(ident.lower())
    return cols


def _compact_schema_hint(
    schema_tables: dict[str, list[str]] | None,
    context_text: str = "",
    max_tables: int = 2,
    max_cols: int = 6,
) -> str:
    """Format the most relevant table(s) in compact `t1(c1,c2,...);t2(...)` form, prioritizing prompt-matched columns."""
    if not schema_tables:
        return ""
    ctx_lower = context_text.lower()
    ctx_tokens = set(re.findall(r"[a-z_][a-z0-9_]*", ctx_lower))
    ranked: list[tuple[int, str, list[str]]] = []
    for tbl, cols in schema_tables.items():
        short = tbl.split(".")[-1].lower()
        stem = short[:-1] if short.endswith("s") and len(short) > 3 else short
        score = 0
        if re.search(rf"\b{re.escape(short)}\b", ctx_lower):
            score += 12
        elif re.search(rf"\b{re.escape(stem)}\b", ctx_lower):
            score += 7
        prioritized_cols: list[str] = []
        other_cols: list[str] = []
        for c in cols:
            cl = c.lower()
            if cl in ctx_tokens or (len(cl) >= 3 and cl in ctx_lower):
                score += 3
                prioritized_cols.append(c)
            else:
                other_cols.append(c)
        ordered_cols = (prioritized_cols + other_cols)[:max_cols]
        ranked.append((score, tbl, ordered_cols))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    chosen = ranked[:max_tables]
    return ";".join(f"{tbl.split('.')[-1]}({','.join(cols)})" for _, tbl, cols in chosen)


class MicroSQLLLMService:
    """Enterprise SQL Intelligence Service backed by quantized Micro-SQL-LLM + Dialect AST Engine."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.engine = MicroSQLInferenceEngine.load(self.model_dir)

    def model_info(self) -> dict[str, Any]:
        return self.engine.model_info()

    def understand(self, sql: str, dialect: str | None = None) -> dict[str, Any]:
        ast_info = understand_sql(sql, dialect=dialect)
        target_dialect = ast_info["dialect"]
        prompt = self.engine.tokenizer.format_prompt("understand", target_dialect, sql.strip())
        neural_analysis = self.engine.analyze_sequence(sql.strip())
        neural_gen = self.engine.generate(prompt, max_new_tokens=64, temperature=0.0)

        return {
            **ast_info,
            "neural_explanation": neural_gen["text"],
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "predicted_dialect": neural_analysis["predicted_dialect"],
                "dialect_probabilities": neural_analysis["dialect_probabilities"],
                "perplexity": neural_analysis["perplexity"],
                "latency_ms": round(neural_analysis["latency_ms"] + neural_gen["latency_ms"], 2),
                "generated_tokens": neural_gen["generated_tokens"],
            },
        }

    def review(
        self,
        sql: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        target = SQLDialect.parse(dialect)
        schema_hint = _compact_schema_hint(schema_tables, context_text=sql, max_tables=2)
        prompt = self.engine.tokenizer.format_prompt("review", target.value, sql.strip())
        validate_prompt = self.engine.tokenizer.format_prompt(
            "validate", target.value, sql.strip(), schema_hint=schema_hint
        )
        neural_analysis = self.engine.analyze_sequence(sql.strip())
        validate_analysis = self.engine.analyze_sequence(validate_prompt)
        neural_gen = self.engine.generate(prompt, max_new_tokens=56, temperature=0.0)

        report = review_sql(sql, dialect=target, schema_tables=schema_tables).to_dict()
        return {
            **report,
            "neural_review_summary": neural_gen["text"],
            "neural_risk_signals": neural_analysis["issue_probabilities"],
            "neural_flagged_risks": neural_analysis["flagged_issues"],
            "neural_validity_score": validate_analysis["validity_probability"],
            "neural_predicted_valid": validate_analysis["predicted_valid"],
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "predicted_dialect": neural_analysis["predicted_dialect"],
                "dialect_probabilities": neural_analysis["dialect_probabilities"],
                "validity_probability": validate_analysis["validity_probability"],
                "predicted_valid": validate_analysis["predicted_valid"],
                "raw_validity_probability": neural_analysis["validity_probability"],
                "perplexity": neural_analysis["perplexity"],
                "latency_ms": round(
                    neural_analysis["latency_ms"] + validate_analysis["latency_ms"] + neural_gen["latency_ms"], 2
                ),
                "generated_tokens": neural_gen["generated_tokens"],
            },
        }

    def validate(
        self,
        sql: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        target = SQLDialect.parse(dialect)
        schema_hint = _compact_schema_hint(schema_tables, context_text=sql, max_tables=2)
        validate_prompt = self.engine.tokenizer.format_prompt(
            "validate", target.value, sql.strip(), schema_hint=schema_hint
        )
        val_analysis = self.engine.analyze_sequence(validate_prompt)
        symbolic = validate_sql(sql, dialect=target, schema_tables=schema_tables).to_dict()
        return {
            **symbolic,
            "neural_validity_score": val_analysis["validity_probability"],
            "neural_predicted_valid": val_analysis["predicted_valid"],
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "validity_probability": val_analysis["validity_probability"],
                "predicted_valid": val_analysis["predicted_valid"],
                "latency_ms": val_analysis["latency_ms"],
            },
        }

    def optimize(
        self,
        sql: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
        add_teradata_access_lock: bool = False,
    ) -> dict[str, Any]:
        target = SQLDialect.parse(dialect)
        schema_hint = _compact_schema_hint(schema_tables, context_text=sql)
        prompt = self.engine.tokenizer.format_prompt("optimize", target.value, sql.strip(), schema_hint=schema_hint)
        neural_gen = self.engine.generate(prompt, max_new_tokens=96, temperature=0.0)
        neural_draft = neural_gen["text"]

        symbolic_opt = optimize_sql(
            sql,
            dialect=target,
            schema_tables=schema_tables,
            add_teradata_access_lock=add_teradata_access_lock,
        ).to_dict()

        # Validate whether neural draft is syntactically valid for target dialect
        neural_valid = False
        if neural_draft and neural_draft.upper().startswith(("SELECT", "WITH", "LOCKING", "INSERT", "UPDATE", "DELETE")):
            v = validate_sql(neural_draft, dialect=target, schema_tables=schema_tables)
            neural_valid = v.valid

        # Always guarantee semantics-preserving symbolic rewrite as primary output,
        # while transparently returning the neural candidate and verification status.
        return {
            **symbolic_opt,
            "neural_candidate_sql": format_sql(neural_draft) if neural_valid else neural_draft,
            "neural_candidate_valid": neural_valid,
            "execution_mode": "neuro_symbolic_verified",
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": neural_gen["dialect_probabilities"],
                "issue_probabilities": neural_gen["issue_probabilities"],
                "latency_ms": neural_gen["latency_ms"],
                "generated_tokens": neural_gen["generated_tokens"],
            },
        }

    def generate(
        self,
        prompt: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        target = SQLDialect.parse(dialect)
        active_schema = schema_tables if schema_tables else DEFAULT_SCHEMA
        schema_hint = _compact_schema_hint(active_schema, context_text=prompt)
        model_prompt = self.engine.tokenizer.format_prompt("generate", target.value, prompt.strip(), schema_hint=schema_hint)
        neural_gen = self.engine.generate(model_prompt, max_new_tokens=96, temperature=0.0)
        neural_draft = neural_gen["text"]

        # Check if neural draft is valid SQL AND strictly grounded in active_schema & prompt constraints
        neural_valid = False
        neural_schema_grounded = False
        if neural_draft and neural_draft.upper().startswith(("SELECT", "WITH", "LOCKING")):
            v = validate_sql(neural_draft, dialect=target, schema_tables=active_schema)
            neural_valid = v.valid
            parsed_draft = parse_sql(neural_draft)
            schema_lower = {k.lower(): {c.lower() for c in cols} for k, cols in active_schema.items()}
            short_schema = {k.split(".")[-1].lower(): {c.lower() for c in cols} for k, cols in active_schema.items()}
            base_tbls = [t.name.lower() for t in parsed_draft.tables if not t.is_cte and t.name.upper() != "DUAL"]
            tables_ok = neural_valid and bool(base_tbls) and all(t in schema_lower or t in short_schema for t in base_tbls)
            neural_valid = tables_ok
            if tables_ok:
                prompt_lower = prompt.lower()
                allowed_cols: set[str] = set()
                for t in base_tbls:
                    allowed_cols |= schema_lower.get(t, short_schema.get(t, set()))
                proj_cols = [c.strip().split()[-1].split(".")[-1].lower() for c in parsed_draft.select_columns]
                no_dupes = len(proj_cols) == len(set(proj_cols))
                cols_ok = all(
                    (c == "*" or "(" in orig or c in allowed_cols)
                    for c, orig in zip(proj_cols, parsed_draft.select_columns)
                )

                # String literal grounding (both directions: no hallucinated literals & no dropped requested filters)
                draft_lits = re.findall(r"(?:=|!=|<>)\s*'([A-Za-z_]+)'", neural_draft)
                for in_grp in re.findall(r"\bIN\s*\(([^)]+)\)", neural_draft, re.IGNORECASE):
                    draft_lits.extend(re.findall(r"'([A-Za-z_]+)'", in_grp))
                lits_ok = all(re.search(rf"\b{re.escape(lit.lower())}\b", prompt_lower) for lit in draft_lits)
                has_status_col = any("status" in c for c in allowed_cols)
                if has_status_col:
                    for st in _STATUS_LITERALS:
                        if re.search(rf"\b{st}\b", prompt_lower):
                            if not re.search(rf"(?:=\s*'{st}'|\bIN\s*\([^)]*'{st}'[^)]*\))", neural_draft, re.IGNORECASE):
                                lits_ok = False
                                break
                if "region" in allowed_cols:
                    for reg in _REGION_LITERALS:
                        if re.search(rf"\b{reg}\b", prompt_lower):
                            if not re.search(rf"(?:=\s*'{reg}'|\bIN\s*\([^)]*'{reg}'[^)]*\))", neural_draft, re.IGNORECASE):
                                lits_ok = False
                                break
                    if re.search(r"\bNA\b", prompt) or re.search(r"\b(?:in\s+na|na\s+region|region\s*=\s*'?na'?)\b", prompt_lower):
                        if not re.search(r"(?:=\s*'NA'|\bIN\s*\([^)]*'NA'[^)]*\))", neural_draft, re.IGNORECASE):
                            lits_ok = False

                # Exact row-limit clause verification (never match digits inside date literals)
                lim_m = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", prompt_lower)
                draft_lim = _extract_row_limit(neural_draft)
                if lim_m:
                    lim_ok = (draft_lim == int(lim_m.group(1))) and parsed_draft.has_limit_or_top
                else:
                    lim_ok = draft_lim is None

                # Year filter verification (allow SARGable year + 1 upper bound, reject missing or hallucinated years)
                prompt_years = set(re.findall(r"\b(20\d{2})\b", prompt_lower))
                draft_years = set(re.findall(r"\b(20\d{2})\b", neural_draft))
                if prompt_years:
                    allowed_years = prompt_years | {str(int(y) + 1) for y in prompt_years}
                    year_ok = prompt_years.issubset(draft_years) and draft_years.issubset(allowed_years)
                else:
                    year_ok = not draft_years

                # Numeric comparison threshold & operator polarity grounding
                num_ok = True
                num_op_rules = (
                    (r"(?:>=|at\s+least|greater\s+than\s+or\s+equal\s+to)", r">="),
                    (r"(?:<=|at\s+most|less\s+than\s+or\s+equal\s+to)", r"<="),
                    (r"(?:(?<!<)(?<!>)>(?!=)|greater\s+than|more\s+than|above|over|exceeding)", r">=?"),
                    (r"(?:(?<!<)<(?!=)(?!>)|less\s+than|below|under)", r"<=?"),
                )
                for p_op, sql_op_re in num_op_rules:
                    for nm in re.finditer(rf"(?:{p_op})\s+\$?(\d+(?:\.\d+)?)\b", prompt_lower):
                        if not re.search(rf"{sql_op_re}\s*{re.escape(nm.group(1))}\b", neural_draft):
                            num_ok = False
                            break
                    if not num_ok:
                        break

                # Aggregation / window / ORDER BY column & direction grounding
                wants_agg = bool(re.search(r"\b(sum|total|revenue|average|avg|count|group\s+by)\b", prompt_lower))
                agg_ok = True if not wants_agg else parsed_draft.has_group_by
                wants_window = any(k in prompt_lower for k in ("latest", "most recent", "row_number", "qualify"))
                window_ok = True if not wants_window else parsed_draft.has_window_functions

                order_ok = True
                order_specs = _extract_order_by_specs(neural_draft)
                order_cols = set(order_specs.keys())
                group_cols = _extract_group_by_columns(neural_draft)
                wants_asc = bool(re.search(r"\b(?:asc|ascending|lowest|smallest|cheapest|oldest)\b", prompt_lower))
                wants_desc = bool(re.search(r"\b(?:desc|descending|highest|largest|most\s+expensive)\b", prompt_lower))
                for om in re.finditer(r"\b(order(?:ed)?\s+by|sort(?:ed)?\s+by|by)\s+([a-z_][a-z0-9_]*)\b", prompt_lower):
                    kw, col = om.group(1), om.group(2)
                    if col not in allowed_cols:
                        continue
                    is_explicit_order = kw.startswith(("order", "sort"))
                    is_metric_or_date = any(h in col for h in _ORDER_METRIC_HINTS)
                    if is_explicit_order or not wants_agg or is_metric_or_date:
                        if not parsed_draft.has_order_by or col not in order_cols:
                            order_ok = False
                            break
                        if wants_asc and not wants_desc and order_specs.get(col) != "asc":
                            order_ok = False
                            break
                        if wants_desc and not wants_asc and order_specs.get(col) != "desc":
                            order_ok = False
                            break
                    elif col not in group_cols:
                        order_ok = False
                        break
                if order_ok and wants_asc and not wants_desc and order_specs:
                    if not any(d == "asc" for d in order_specs.values()):
                        order_ok = False

                neural_schema_grounded = (
                    no_dupes and cols_ok and lits_ok and lim_ok and year_ok and num_ok and agg_ok and window_ok and order_ok
                )

        grounded = generate_grounded_sql(prompt, dialect=target, schema_tables=active_schema)
        final_sql = grounded["sql"]
        used_neural_direct = False

        # Prefer neural output directly if it is valid, schema-grounded, AND covers all expected tables
        if neural_schema_grounded and grounded["tables_used"]:
            parsed_draft = parse_sql(neural_draft)
            draft_tbls = {t.name.lower() for t in parsed_draft.tables if not t.is_cte}
            expected_tables = {t.split(".")[-1].lower() for t in grounded["tables_used"]}
            if expected_tables and expected_tables.issubset(draft_tbls):
                final_sql = format_sql(neural_draft)
                used_neural_direct = True

        validation = validate_sql(final_sql, dialect=target, schema_tables=active_schema).to_dict()
        return {
            "dialect": target.value,
            "sql": final_sql,
            "tables_used": grounded["tables_used"],
            "rationale": grounded["rationale"],
            "validation": validation,
            "used_neural_direct": used_neural_direct,
            "neural_candidate_sql": format_sql(neural_draft) if neural_valid else neural_draft,
            "neural_candidate_valid": neural_valid,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": neural_gen["dialect_probabilities"],
                "latency_ms": neural_gen["latency_ms"],
                "generated_tokens": neural_gen["generated_tokens"],
            },
        }

    def translate(
        self,
        sql: str,
        source_dialect: str,
        target_dialect: str,
    ) -> dict[str, Any]:
        src = SQLDialect.parse(source_dialect)
        dst = SQLDialect.parse(target_dialect)
        model_prompt = self.engine.tokenizer.format_prompt("translate", dst.value, f"[{src.value}->{dst.value}] {sql.strip()}")
        neural_gen = self.engine.generate(model_prompt, max_new_tokens=96, temperature=0.0)
        transpiled = transpile_sql(sql, source_dialect=src, target_dialect=dst).to_dict()
        validation = validate_sql(transpiled["translated_sql"], dialect=dst).to_dict()
        return {
            **transpiled,
            "validation": validation,
            "neural_candidate_sql": neural_gen["text"],
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": neural_gen["dialect_probabilities"],
                "latency_ms": neural_gen["latency_ms"],
                "generated_tokens": neural_gen["generated_tokens"],
            },
        }
