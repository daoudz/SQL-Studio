"""Hybrid Neuro-Symbolic Micro-SQL-LLM Backend Service."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from micro_llm.constrained_decoding import SQLConstrainedDecoder
from micro_llm.context_pack import ContextPack, SchemaCatalog, build_context_pack
from micro_llm.hard_mining import HardExampleLogger
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.repair import assess_confidence_and_abstain, reconcile_rationale, run_repair_loop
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

    def __init__(
        self,
        model_dir: str | Path | None = None,
        hard_mining_log: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.engine = MicroSQLInferenceEngine.load(self.model_dir)
        self.hard_miner = HardExampleLogger(hard_mining_log)

    def log_correction(
        self,
        *,
        question: str,
        dialect: str,
        schema_tables: dict[str, list[str]] | None,
        failed_sql: str,
        corrected_sql: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Record an explicit user SQL correction to the opt-in local hard-mining log."""
        return self.hard_miner.log_user_correction(
            dialect=dialect,
            question=question,
            schema_tables=schema_tables,
            failed_sql=failed_sql,
            corrected_sql=corrected_sql,
            metadata=metadata,
        )

    def model_info(self) -> dict[str, Any]:
        return self.engine.model_info()

    def analyze(self, sql: str) -> dict[str, Any]:
        """Run neural sequence analysis with deterministic dialect & validity override when AST signals are decisive."""
        cleaned = (sql or "").strip()
        neural = self.engine.analyze_sequence(cleaned)
        parsed = parse_sql(cleaned)
        det_dialect = parsed.detected_dialect.value
        det_scores = parsed.dialect_scores
        det_signals = parsed.dialect_signals

        neural_dialect = neural["predicted_dialect"]
        final_dialect = neural_dialect
        overruled = False
        overrule_reason: str | None = None

        # Deterministic layer overrules the neural dialect head when explicit syntactic/schema signals exist
        has_strong_signal = bool(det_signals) and not (
            len(det_signals) == 1 and "No dialect-specific markers" in det_signals[0]
        )
        det_top_score = det_scores.get(det_dialect, 0.0)
        det_neural_score = det_scores.get(neural_dialect, 0.0)
        if has_strong_signal and det_dialect != neural_dialect and (det_top_score - det_neural_score) >= 0.20:
            final_dialect = det_dialect
            overruled = True
            overrule_reason = f"Deterministic AST dialect signals ({'; '.join(det_signals[:3])}) overruled neural head ({neural_dialect})."

        return {
            **neural,
            "predicted_dialect": final_dialect,
            "neural_predicted_dialect": neural_dialect,
            "deterministic_dialect": det_dialect,
            "deterministic_signals": det_signals,
            "dialect_overruled": overruled,
            "overrule_reason": overrule_reason,
        }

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
        strict_schema: bool = False,
    ) -> dict[str, Any]:
        target = SQLDialect.parse(dialect)
        schema_hint = _compact_schema_hint(schema_tables, context_text=sql, max_tables=2)
        validate_prompt = self.engine.tokenizer.format_prompt(
            "validate", target.value, sql.strip(), schema_hint=schema_hint
        )
        val_analysis = self.engine.analyze_sequence(validate_prompt)
        symbolic = validate_sql(
            sql,
            dialect=target,
            schema_tables=schema_tables,
            strict_schema=strict_schema,
        ).to_dict()
        if self.hard_miner.enabled and not symbolic["valid"]:
            self.hard_miner.log_validator_rejection(
                dialect=target.value,
                schema_tables=schema_tables,
                failed_sql=sql.strip(),
                validator_codes=[i["code"] for i in symbolic.get("issues", []) if i.get("severity") == "ERROR"],
            )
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

    def _evaluate_neural_candidate(
        self,
        candidate_sql: str,
        *,
        prompt: str,
        target: SQLDialect,
        active_schema: dict[str, list[str]],
        expected_tables: set[str] | None = None,
    ) -> tuple[bool, bool]:
        """Return ``(valid_in_schema, prompt_grounded)`` for a neural SQL candidate (initial or repair re-gen)."""
        if not candidate_sql or not candidate_sql.upper().startswith(("SELECT", "WITH", "LOCKING")):
            return False, False
        v = validate_sql(candidate_sql, dialect=target, schema_tables=active_schema, strict_schema=True)
        if not v.valid:
            return False, False
        parsed_draft = parse_sql(candidate_sql)
        schema_lower = {k.lower(): {c.lower() for c in cols} for k, cols in active_schema.items()}
        short_schema = {k.split(".")[-1].lower(): {c.lower() for c in cols} for k, cols in active_schema.items()}
        base_tbls = [t.name.lower() for t in parsed_draft.tables if not t.is_cte and t.name.upper() != "DUAL"]
        tables_ok = bool(base_tbls) and all(t in schema_lower or t in short_schema for t in base_tbls)
        if not tables_ok:
            return False, False
        if expected_tables and not expected_tables.issubset(set(base_tbls)):
            return True, False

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
        draft_lits = re.findall(r"(?:=|!=|<>)\s*'([A-Za-z_]+)'", candidate_sql)
        for in_grp in re.findall(r"\bIN\s*\(([^)]+)\)", candidate_sql, re.IGNORECASE):
            draft_lits.extend(re.findall(r"'([A-Za-z_]+)'", in_grp))
        lits_ok = all(re.search(rf"\b{re.escape(lit.lower())}\b", prompt_lower) for lit in draft_lits)
        has_status_col = any("status" in c for c in allowed_cols)
        if has_status_col:
            for st in _STATUS_LITERALS:
                if re.search(rf"\b{st}\b", prompt_lower):
                    if not re.search(rf"(?:=\s*'{st}'|\bIN\s*\([^)]*'{st}'[^)]*\))", candidate_sql, re.IGNORECASE):
                        lits_ok = False
                        break
        if "region" in allowed_cols:
            for reg in _REGION_LITERALS:
                if re.search(rf"\b{reg}\b", prompt_lower):
                    if not re.search(rf"(?:=\s*'{reg}'|\bIN\s*\([^)]*'{reg}'[^)]*\))", candidate_sql, re.IGNORECASE):
                        lits_ok = False
                        break
            if re.search(r"\bNA\b", prompt) or re.search(r"\b(?:in\s+na|na\s+region|region\s*=\s*'?na'?)\b", prompt_lower):
                if not re.search(r"(?:=\s*'NA'|\bIN\s*\([^)]*'NA'[^)]*\))", candidate_sql, re.IGNORECASE):
                    lits_ok = False

        # Exact row-limit clause verification (never match digits inside date literals)
        lim_m = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", prompt_lower)
        draft_lim = _extract_row_limit(candidate_sql)
        if lim_m:
            lim_ok = (draft_lim == int(lim_m.group(1))) and parsed_draft.has_limit_or_top
        else:
            lim_ok = draft_lim is None

        # Year & temporal polarity verification (reject hallucinated years AND wrong after/before polarity)
        prompt_years = set(re.findall(r"\b(19\d{2}|20\d{2})\b", prompt_lower))
        draft_years = set(re.findall(r"\b(19\d{2}|20\d{2})\b", candidate_sql))
        if prompt_years:
            allowed_years = prompt_years | {str(int(y) + 1) for y in prompt_years}
            year_ok = bool(draft_years) and draft_years.issubset(allowed_years)
            # Enforce "after YYYY" does not emit bounded during-YYYY (< YYYY+1-01-01)
            m_after = re.search(r"\b(?:after|later\s+than|post|past)\s+(19\d{2}|20\d{2})\b", prompt_lower)
            if m_after:
                yr = int(m_after.group(1))
                if re.search(rf"<\s*(?:DATE\s+)?'{yr + 1}-01-01'", candidate_sql, re.IGNORECASE):
                    year_ok = False
                if not re.search(
                    rf"(?:>=\s*(?:DATE\s+)?'{yr + 1}-01-01'|>\s*(?:DATE\s+)?'{yr}-12-31')",
                    candidate_sql,
                    re.IGNORECASE,
                ):
                    year_ok = False
            m_before = re.search(r"\b(?:before|prior\s+to|earlier\s+than|pre)\s+(19\d{2}|20\d{2})\b", prompt_lower)
            if m_before:
                yr = int(m_before.group(1))
                if not re.search(rf"<\s*(?:DATE\s+)?'{yr}-01-01'", candidate_sql, re.IGNORECASE):
                    year_ok = False
        else:
            # Reject invented date/year filters when prompt does not mention any year or date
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
                if not re.search(rf"{sql_op_re}\s*{re.escape(nm.group(1))}\b", candidate_sql):
                    num_ok = False
                    break
            if not num_ok:
                break

        # Aggregation / monthly / window / ORDER BY column & direction grounding
        wants_monthly = bool(re.search(r"\b(?:monthly|by\s+month|per\s+month|each\s+month)\b", prompt_lower))
        wants_agg = wants_monthly or bool(re.search(r"\b(sum|total|revenue|sales|average|avg|count|group\s+by)\b", prompt_lower))
        agg_ok = True if not wants_agg else parsed_draft.has_group_by
        if wants_monthly and not re.search(
            r"\b(?:TRUNC|TO_CHAR|EXTRACT|DATE_FORMAT|STRFTIME|CONVERT|FORMAT|TD_MONTH_BEGIN)\b",
            candidate_sql,
            re.IGNORECASE,
        ):
            agg_ok = False
        wants_window = any(k in prompt_lower for k in ("latest", "most recent", "row_number", "qualify"))
        window_ok = True if not wants_window else parsed_draft.has_window_functions

        order_ok = True
        order_specs = _extract_order_by_specs(candidate_sql)
        order_cols = set(order_specs.keys())
        group_cols = _extract_group_by_columns(candidate_sql)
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

        # Reject hallucinated negation predicates (NOT IN / NOT EXISTS / != / <>) when prompt has no negation
        prompt_has_neg = bool(
            re.search(r"\b(?:not|without|except|exclude|excluding|missing|never|no|non)\b|!=|<>", prompt_lower)
        )
        draft_has_neg = bool(
            re.search(r"\b(?:NOT\s+IN|NOT\s+EXISTS)\b|!=|<>", candidate_sql, re.IGNORECASE)
        )
        neg_ok = True if prompt_has_neg else not draft_has_neg

        # Specialized dialect constructs must be present if requested in prompt
        special_ok = True
        if target == SQLDialect.ORACLE and re.search(r"\b(?:connect\s+by|hierarchy|hierarchical)\b", prompt_lower):
            special_ok = "CONNECT BY" in candidate_sql.upper()
        if special_ok and target == SQLDialect.ORACLE and re.search(r"\bpivot\b", prompt_lower):
            special_ok = "PIVOT" in candidate_sql.upper()
        if special_ok and target == SQLDialect.TERADATA and re.search(r"\bvolatile\s+table\b", prompt_lower):
            special_ok = "VOLATILE TABLE" in candidate_sql.upper()
        if special_ok and target == SQLDialect.TERADATA and re.search(r"\bsample\s+(?:of\s+)?\d+", prompt_lower):
            special_ok = "SAMPLE" in candidate_sql.upper()
        if special_ok and re.search(r"\b(?:reconcil\w*|merge\s+staging|merge[- ]read|staging\s+read)\b", prompt_lower):
            special_ok = bool(parsed_draft.ctes) and bool(
                re.search(r"\bLEFT\s+(?:OUTER\s+)?JOIN\b", candidate_sql, re.IGNORECASE)
            )

        grounded_ok = (
            no_dupes
            and cols_ok
            and lits_ok
            and lim_ok
            and year_ok
            and num_ok
            and agg_ok
            and window_ok
            and order_ok
            and neg_ok
            and special_ok
        )
        return True, grounded_ok

    def generate(
        self,
        prompt: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
        catalog: SchemaCatalog | None = None,
        confidence_threshold: float = 0.55,
        allow_abstain: bool = True,
        max_repair_rounds: int = 2,
        constrained_decoding: bool = True,
    ) -> dict[str, Any]:
        target = SQLDialect.parse(dialect)
        raw_schema = catalog.to_schema_tables() if catalog is not None else (schema_tables if schema_tables else DEFAULT_SCHEMA)
        context_pack: ContextPack = build_context_pack(
            question=prompt,
            catalog=catalog if catalog is not None else raw_schema,
            tokenizer=self.engine.tokenizer,
        )
        has_schema_match = bool(context_pack.selected_tables)
        use_pruned_tables = len(raw_schema) > 12 and has_schema_match
        # Prune tables via Context Pack on large catalogs/dicts, while preserving all real columns of selected tables
        # so grounded generation never drops filters/metrics and strict validation never rejects valid columns.
        active_schema = (
            {tbl: raw_schema[tbl] for tbl in context_pack.selected_tables if tbl in raw_schema}
            if use_pruned_tables
            else raw_schema
        )

        # Resolve catalog table synonyms (e.g. Oracle ALL_SYNONYMS) into canonical table names for grounded linking
        grounded_prompt = prompt
        if catalog is not None:
            for tmeta in catalog.tables.values():
                for syn in tmeta.synonyms:
                    if syn and re.search(rf"\b{re.escape(syn)}\b", grounded_prompt, re.IGNORECASE):
                        grounded_prompt = re.sub(
                            rf"\b{re.escape(syn)}\b",
                            tmeta.name,
                            grounded_prompt,
                            flags=re.IGNORECASE,
                        )

        hint_source = context_pack.schema_tables if use_pruned_tables else active_schema
        schema_hint = _compact_schema_hint(hint_source, context_text=grounded_prompt)
        model_prompt = self.engine.tokenizer.format_prompt("generate", target.value, grounded_prompt.strip(), schema_hint=schema_hint)
        decoder = (
            SQLConstrainedDecoder(self.engine.tokenizer, dialect=target.value, schema_tables=active_schema)
            if constrained_decoding
            else None
        )
        neural_gen = self.engine.generate(
            model_prompt,
            max_new_tokens=96,
            temperature=0.0,
            constrained_decoder=decoder,
        )
        neural_draft = neural_gen["text"]
        total_constrained_steps = int(neural_gen.get("constrained_steps", 0))

        grounded = generate_grounded_sql(grounded_prompt, dialect=target, schema_tables=active_schema)
        expected_tables = {t.split(".")[-1].lower() for t in grounded["tables_used"]} if grounded["tables_used"] else None

        # Check if neural draft is valid SQL (strict schema!) AND strictly grounded in active_schema & prompt constraints
        neural_valid, neural_schema_grounded = self._evaluate_neural_candidate(
            neural_draft,
            prompt=prompt,
            target=target,
            active_schema=active_schema,
            expected_tables=expected_tables,
        )

        candidate_sql = grounded["sql"]
        used_neural_direct = False

        # Prefer neural output directly if it is valid, schema-grounded, AND covers all expected tables
        if neural_schema_grounded and grounded["tables_used"]:
            candidate_sql = format_sql(neural_draft)
            used_neural_direct = True

        def _fallback_repair_generate(repair_instructions: list[dict[str, Any]]) -> dict[str, Any]:
            # If the broken candidate came from neural direct, fall back to grounded SQL first when valid
            if used_neural_direct:
                grounded_candidate = grounded["sql"].strip()
                if grounded_candidate and grounded_candidate != candidate_sql.strip():
                    v_g = validate_sql(
                        grounded_candidate,
                        dialect=target,
                        schema_tables=active_schema,
                        strict_schema=True,
                    )
                    if v_g.valid:
                        codes = ", ".join(ins["code"] for ins in repair_instructions[:4])
                        return {
                            "sql": grounded_candidate,
                            "strategy": "grounded_regen",
                            "action": f"Fell back to grounded SQL after neural candidate failed validation ({codes}).",
                        }

            # Condition neural re-generation on structured validator repair instructions
            instr_parts = [
                f"{ins['code']}:{ins['action']}({ins.get('suggestion') or ins.get('message', '')})"[:72]
                for ins in repair_instructions[:3]
            ]
            repair_input = (
                f"{grounded_prompt.strip()} [FIX: {'; '.join(instr_parts)}]"
                if instr_parts
                else grounded_prompt.strip()
            )
            repair_prompt = self.engine.tokenizer.format_prompt(
                "generate", target.value, repair_input, schema_hint=schema_hint
            )
            regen_decoder = (
                SQLConstrainedDecoder(self.engine.tokenizer, dialect=target.value, schema_tables=active_schema)
                if constrained_decoding
                else None
            )
            regen = self.engine.generate(
                repair_prompt,
                max_new_tokens=96,
                temperature=0.0,
                constrained_decoder=regen_decoder,
            )
            regen_sql = (regen.get("text") or "").strip()
            if regen_sql:
                regen_valid, regen_grounded = self._evaluate_neural_candidate(
                    regen_sql,
                    prompt=prompt,
                    target=target,
                    active_schema=active_schema,
                    expected_tables=expected_tables,
                )
                if regen_valid and regen_grounded:
                    codes = ", ".join(ins["code"] for ins in repair_instructions[:4])
                    return {
                        "sql": format_sql(regen_sql),
                        "strategy": "neural_regen",
                        "action": f"Accepted neural re-generation conditioned on repair instructions ({codes}).",
                    }
                if regen_valid and not regen_grounded:
                    return {
                        "sql": "",
                        "strategy": "neural_regen",
                        "action": "Rejected neural re-generation because it violated prompt-grounding guardrails.",
                    }
            return {
                "sql": "",
                "strategy": "neural_regen",
                "action": "Neural re-generation conditioned on validator instructions did not resolve validation errors.",
            }

        # Deterministic-first generate -> validate -> repair loop (max_repair_rounds=2)
        final_sql, validation, repair_log = run_repair_loop(
            candidate_sql,
            dialect=target,
            schema_tables=active_schema,
            max_rounds=max_repair_rounds,
            fallback_generator=_fallback_repair_generate,
        )

        if any(entry.get("strategy") == "grounded_regen" and entry.get("after_valid") for entry in repair_log):
            used_neural_direct = False

        # Evaluate neural validity head on final_sql for confidence calibration
        val_prompt = self.engine.tokenizer.format_prompt("validate", target.value, final_sql, schema_hint=schema_hint)
        val_analysis = self.engine.analyze_sequence(val_prompt)
        neural_val_score = val_analysis.get("validity_probability")

        # Reconcile rationale strictly against final_sql (never claim CTE/window absent from SQL)
        reconciled_rationale = reconcile_rationale(final_sql, grounded["rationale"], target.value)

        # Calibrated confidence & abstention gate
        assessment = assess_confidence_and_abstain(
            prompt=prompt,
            final_sql=final_sql,
            validation=validation,
            schema_tables=active_schema,
            link_margin=context_pack.link_margin,
            has_schema_match=has_schema_match,
            ambiguous_candidates=context_pack.ambiguous_candidates,
            neural_validity_score=neural_val_score,
            confidence_threshold=confidence_threshold,
            allow_abstain=allow_abstain,
        )

        if assessment.abstained:
            final_sql = ""
            used_neural_direct = False
            reconciled_rationale = [
                f"Abstained ({assessment.abstain_reason}) because confidence ({assessment.score:.2f}) fell below guardrail threshold ({confidence_threshold:.2f})."
            ]
            validation = {
                **validation,
                "valid": False,
            }
            final_tables_used: list[str] = []
        elif any(entry.get("strategy") == "neural_regen" and entry.get("after_valid") for entry in repair_log):
            parsed_final = parse_sql(final_sql)
            final_tables_used = list(
                dict.fromkeys(t.full_name for t in parsed_final.tables if not t.is_cte and t.name.upper() != "DUAL")
            )
        else:
            final_tables_used = grounded["tables_used"]

        if self.hard_miner.enabled:
            issue_codes = [i["code"] for i in validation.get("issues", []) if i.get("severity") == "ERROR"]
            if assessment.abstained:
                self.hard_miner.log_abstention(
                    dialect=target.value,
                    question=prompt,
                    schema_tables=active_schema,
                    abstain_reason=assessment.abstain_reason,
                    failed_sql=candidate_sql,
                    validator_codes=issue_codes,
                )
            elif repair_log:
                self.hard_miner.log_repair(
                    dialect=target.value,
                    question=prompt,
                    schema_tables=active_schema,
                    failed_sql=candidate_sql,
                    corrected_sql=final_sql if validation.get("valid") else None,
                    repair_log=repair_log,
                    validator_codes=issue_codes,
                )
            elif not validation.get("valid"):
                self.hard_miner.log_validator_rejection(
                    dialect=target.value,
                    question=prompt,
                    schema_tables=active_schema,
                    failed_sql=final_sql or candidate_sql,
                    validator_codes=issue_codes,
                )

        return {
            "dialect": target.value,
            "sql": final_sql,
            "tables_used": final_tables_used,
            "rationale": reconciled_rationale,
            "validation": validation,
            "used_neural_direct": used_neural_direct,
            "neural_candidate_sql": format_sql(neural_draft) if neural_valid else neural_draft,
            "neural_candidate_valid": neural_valid,
            "confidence": assessment.score,
            "confidence_breakdown": assessment.breakdown,
            "abstained": assessment.abstained,
            "abstain_reason": assessment.abstain_reason,
            "clarifying_questions": assessment.clarifying_questions,
            "repair_log": repair_log,
            "repair_rounds": len(repair_log),
            "context_pack": context_pack.to_dict(),
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": neural_gen["dialect_probabilities"],
                "validity_probability": neural_val_score,
                "latency_ms": neural_gen["latency_ms"],
                "generated_tokens": neural_gen["generated_tokens"],
                "constrained_decoding": constrained_decoding,
                "constrained_steps": total_constrained_steps,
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
