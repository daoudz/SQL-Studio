"""Pure-NumPy Constrained Decoding for MicroSQL-LM (Phase 2 / Prompt 11).

Enforces deterministic generation guardrails directly on token logits:
  (a) Schema allowlist for tables, columns, and qualified ``alias.column`` references.
  (b) Dialect function & clause allowlist derived from ``sql_engine.validator.DIALECT_INCOMPATIBILITIES``.
  (c) Strict per-character ISO date/timestamp literal grammar (rejects ``'2025--31'``,
      month > 12, day > month max including leap years such as ``'2025-02-29'``).
  (d) Balanced parentheses, quotes, and safe EOS termination near ``max_new_tokens``.

Zero PyTorch required; runs strictly on NumPy + Python stdlib + tokenizer.
"""

from __future__ import annotations

import calendar
import time
from dataclasses import dataclass, field

import numpy as np

from micro_llm.tokenizer import SPECIAL_TOKENS, MicroSQLTokenizer
from sql_engine.dialects import SQLDialect
from sql_engine.validator import DIALECT_INCOMPATIBILITIES

# Base ANSI/multi-dialect SQL keywords, types, and functions (filtered per dialect below).
_BASE_SQL_WORDS: frozenset[str] = frozenset(
    {
        # Core SQL clauses & operators
        "SELECT", "FROM", "WHERE", "AND", "OR", "NOT", "IN", "EXISTS", "BETWEEN", "LIKE",
        "GLOB", "REGEXP", "ESCAPE", "IS", "NULL", "TRUE", "FALSE", "AS", "ON", "USING",
        "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "NATURAL", "GROUP",
        "BY", "HAVING", "ORDER", "ASC", "DESC", "NULLS", "FIRST", "LAST", "DISTINCT",
        "UNION", "ALL", "EXCEPT", "INTERSECT", "MINUS", "WITH", "RECURSIVE", "CASE",
        "WHEN", "THEN", "ELSE", "END", "OVER", "PARTITION", "ROWS", "RANGE", "GROUPS",
        "UNBOUNDED", "PRECEDING", "FOLLOWING", "CURRENT", "ROW", "ONLY", "FETCH", "NEXT",
        "OFFSET", "LIMIT", "TIES", "PERCENT", "TOP", "QUALIFY", "INTO", "VALUES",
        "CREATE", "TEMP", "TEMPORARY", "VOLATILE", "MULTISET", "SET", "TABLE", "INDEX",
        "PRIMARY", "KEY", "NO", "DATA", "PRESERVE", "COMMIT", "DELETE", "INSERT",
        "UPDATE", "MERGE", "DROP", "ALTER", "TRUNCATE", "COLLATE", "NOCASE", "BINARY",
        # Dialect-specific keywords / constructs (pruned per dialect via DIALECT_INCOMPATIBILITIES)
        "SEL", "LOCKING", "ACCESS", "FOR", "SHARE", "READ", "WRITE", "SAMPLE", "STATS",
        "STATISTICS", "COLLECT", "FALLBACK", "JOURNAL", "FORMAT", "TITLE", "NAMED",
        "ROWNUM", "ROWID", "LEVEL", "DUAL", "SYSDATE", "SYSTIMESTAMP", "CONNECT", "PRIOR",
        "START", "NOCYCLE", "SIBLINGS", "PIVOT", "UNPIVOT", "WITHIN", "KEEP", "DENSE_RANK",
        "NOLOCK", "OPTION", "RECOMPILE", "MAXDOP", "APPLY", "BEGIN", "IF",
        "SEPARATOR", "IGNORE", "RESPECT", "FILTER", "IIF",
        # Common aggregates, window functions, scalar functions
        "COUNT", "SUM", "AVG", "MIN", "MAX", "TOTAL", "COALESCE", "NULLIF", "CAST",
        "CONVERT", "TRY_CAST", "TRY_CONVERT", "TRYCAST", "ROUND", "ABS", "FLOOR", "CEIL",
        "CEILING", "MOD", "POWER", "SQRT", "EXP", "LN", "LOG", "SIGN",
        "UPPER", "LOWER", "TRIM", "LTRIM", "RTRIM", "LENGTH", "LEN", "CHAR_LENGTH",
        "SUBSTR", "SUBSTRING", "REPLACE", "INSTR", "CHARINDEX", "POSITION", "CONCAT",
        "LEFT_FN", "CHAR", "ASCII", "UNICODE", "LPAD", "RPAD", "REVERSE", "INITCAP",
        "ROW_NUMBER", "RANK", "LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE", "NTILE",
        "PERCENT_RANK", "CUME_DIST",
        "DATE", "TIME", "TIMESTAMP", "DATETIME", "DATETIME2", "INTERVAL", "YEAR", "MONTH",
        "DAY", "HOUR", "MINUTE", "SECOND", "QUARTER", "WEEK", "EXTRACT", "TRUNC",
        "ADD_MONTHS", "LAST_DAY", "MONTHS_BETWEEN", "NEXT_DAY", "TO_DATE", "TO_CHAR",
        "TO_NUMBER", "TO_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP",
        "DATE_TRUNC", "DATE_PART", "DATEDIFF", "DATEADD", "DATE_ADD", "DATE_SUB", "EOMONTH",
        "GETDATE", "SYSDATETIME", "CURDATE", "NOW", "STRFTIME", "DATE_FORMAT", "STR_TO_DATE",
        "TD_MONTH_BEGIN", "TD_MONTH_END", "TD_DAY_OF_WEEK", "TD_YEAR_BEGIN",
        "NVL", "NVL2", "DECODE", "ISNULL", "IFNULL", "ZEROIFNULL", "NULLIFZERO",
        "LISTAGG", "GROUP_CONCAT", "STRING_AGG", "XMLAGG", "MEDIAN", "STDDEV", "VARIANCE",
        "GROUPING", "ROLLUP", "CUBE", "SETS", "ANY", "SOME", "LIKE_ANY",
        # SQL data types
        "INT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "FLOAT", "DOUBLE", "REAL",
        "NUMERIC", "DECIMAL", "NUMBER", "CHAR", "VARCHAR", "VARCHAR2", "NVARCHAR",
        "NCHAR", "TEXT", "CLOB", "BLOB", "BOOLEAN", "BOOL", "BIT", "UUID", "JSON",
        "BYTEINT", "PRECISION", "VARYING",
        # Format / unit keywords
        "YYYY", "MM", "DD", "HH", "MI", "SS", "WK", "MON", "QTR",
        "USING", "FROM", "OF", "TO", "AT", "ZONE", "LOCAL",
    }
)

_TABLE_END_KEYWORDS: frozenset[str] = frozenset(
    {
        "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "NATURAL",
        "GROUP", "ORDER", "HAVING", "QUALIFY", "LIMIT", "OFFSET", "FETCH", "UNION",
        "EXCEPT", "INTERSECT", "MINUS", "ON", "USING", "SET", "VALUES", "SAMPLE",
        "SELECT", "SEL", "WITH", "AND", "OR", "WHEN", "THEN", "ELSE", "END", "FOR",
        "LOCKING", "OPTION", "PIVOT", "UNPIVOT", "START", "CONNECT", "AS",
    }
)

_CLAUSE_EXPECT_TABLE: frozenset[str] = frozenset({"FROM", "JOIN"})
_TABLE_SKIP_KEYWORDS: frozenset[str] = frozenset(
    {"OUTER", "ONLY", "LATERAL", "TABLE", "VOLATILE", "GLOBAL", "TEMP", "TEMPORARY"}
)
_IDENT_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$")
_DIGIT_CHARS: frozenset[str] = frozenset("0123456789")
_ALIAS_LEAD_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")


def _build_prefixes(words: frozenset[str] | set[str]) -> frozenset[str]:
    prefixes: set[str] = set()
    for w in words:
        for i in range(1, len(w) + 1):
            prefixes.add(w[:i])
    return frozenset(prefixes)


def _extract_dialect_forbidden() -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    """Derive (forbidden_clauses, forbidden_functions) per dialect from validator rules."""
    out: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    for d in SQLDialect:
        clauses: set[str] = set()
        funcs: set[str] = set()
        for rule_dialect, tok_up, req_call, _msg, _sug in DIALECT_INCOMPATIBILITIES:
            if rule_dialect == d:
                if req_call:
                    funcs.add(tok_up.upper())
                else:
                    clauses.add(tok_up.upper())
        out[d.value] = (frozenset(clauses), frozenset(funcs))
    return out


_DIALECT_FORBIDDEN: dict[str, tuple[frozenset[str], frozenset[str]]] = _extract_dialect_forbidden()
_DIALECT_ALLOWED_KEYWORDS: dict[str, frozenset[str]] = {}
_DIALECT_ALLOWED_KW_PREFIXES: dict[str, frozenset[str]] = {}
for _dname, (_fclauses, _ffuncs) in _DIALECT_FORBIDDEN.items():
    _allowed_kw = frozenset(w.lower() for w in _BASE_SQL_WORDS if w not in _fclauses and w not in _ffuncs)
    _DIALECT_ALLOWED_KEYWORDS[_dname] = _allowed_kw
    _DIALECT_ALLOWED_KW_PREFIXES[_dname] = _build_prefixes(_allowed_kw)


@dataclass
class _TokenizerConstraintCache:
    vocab_size: int
    id_to_token: tuple[str, ...]
    eos_id: int
    pad_id: int
    static_non_special_mask: np.ndarray  # bool (V,), True = allowed (not a control special token)
    token_opens_delta: tuple[int, ...]  # net paren depth change for budget check


_TOK_CACHE: dict[tuple[int, int], _TokenizerConstraintCache] = {}


def _get_tokenizer_cache(tokenizer: MicroSQLTokenizer) -> _TokenizerConstraintCache:
    key = (id(tokenizer), tokenizer.vocab_size)
    cached = _TOK_CACHE.get(key)
    if cached is not None:
        return cached
    special_set = set(SPECIAL_TOKENS)
    eos_id = tokenizer.eos_id
    pad_id = tokenizer.pad_id
    mask = np.ones((tokenizer.vocab_size,), dtype=bool)
    id_to_tok = tuple(tokenizer.id_to_token)
    paren_deltas: list[int] = []
    for idx, tok in enumerate(id_to_tok):
        if idx == eos_id:
            mask[idx] = True
            paren_deltas.append(0)
            continue
        if tok in special_set or idx == pad_id or tok == "" or tok.startswith("<|extra_"):
            mask[idx] = False
            paren_deltas.append(0)
            continue
        paren_deltas.append(tok.count("(") - tok.count(")"))
    cached = _TokenizerConstraintCache(
        vocab_size=tokenizer.vocab_size,
        id_to_token=id_to_tok,
        eos_id=eos_id,
        pad_id=pad_id,
        static_non_special_mask=mask,
        token_opens_delta=tuple(paren_deltas),
    )
    _TOK_CACHE[key] = cached
    return cached


@dataclass(slots=True)
class _DecoderState:
    paren_depth: int = 0
    in_single_quote: bool = False
    in_double_quote: bool = False
    in_backtick: bool = False
    date_mode: str = "none"  # none | expect_date_quote | expect_ts_quote | typed_date | typed_ts | bare_date
    date_buf: str = ""
    str_buf: str = ""
    word_buf: str = ""
    word_is_numeric: bool = False
    word_is_alias_or_cte: bool = False
    prev_word: str = ""
    prev_was_ident: bool = False
    last_table: str = ""
    clause_state: str = "GENERAL"  # GENERAL | EXPECT_TABLE | AFTER_TABLE | AFTER_AS | AFTER_DOT | AFTER_WITH | AFTER_COLON
    as_binds_table: str = ""
    dot_qualifier: str = ""
    alias_map: dict[str, str] = field(default_factory=dict)
    cte_names: set[str] = field(default_factory=set)
    last_completed_word: str = ""
    has_emitted_content: bool = False
    after_date_in_extract: int = 0  # non-zero when inside EXTRACT( ... )

    def clone(self) -> _DecoderState:
        return _DecoderState(
            paren_depth=self.paren_depth,
            in_single_quote=self.in_single_quote,
            in_double_quote=self.in_double_quote,
            in_backtick=self.in_backtick,
            date_mode=self.date_mode,
            date_buf=self.date_buf,
            str_buf=self.str_buf,
            word_buf=self.word_buf,
            word_is_numeric=self.word_is_numeric,
            word_is_alias_or_cte=self.word_is_alias_or_cte,
            prev_word=self.prev_word,
            prev_was_ident=self.prev_was_ident,
            last_table=self.last_table,
            clause_state=self.clause_state,
            as_binds_table=self.as_binds_table,
            dot_qualifier=self.dot_qualifier,
            alias_map=self.alias_map.copy() if self.alias_map else {},
            cte_names=self.cte_names.copy() if self.cte_names else set(),
            last_completed_word=self.last_completed_word,
            has_emitted_content=self.has_emitted_content,
            after_date_in_extract=self.after_date_in_extract,
        )


def _check_date_char(mode: str, buf: str, ch: str) -> tuple[bool, str, str]:
    """Validate one character inside a date/timestamp literal.

    Returns ``(ok, new_mode, new_buf)``. When ``new_mode == "done"``, closing quote matched cleanly.
    """
    pos = len(buf)
    if mode in ("typed_date", "bare_date"):
        if pos < 4:
            if ch in _DIGIT_CHARS:
                if pos == 0 and mode == "typed_date" and ch not in ("1", "2"):
                    return False, mode, buf
                return True, mode, buf + ch
            return False, mode, buf
        if pos == 4:
            return (True, mode, buf + ch) if ch == "-" else (False, mode, buf)
        if pos == 5:
            return (True, mode, buf + ch) if ch in ("0", "1") else (False, mode, buf)
        if pos == 6:
            if ch not in _DIGIT_CHARS:
                return False, mode, buf
            month = int(buf[5] + ch)
            if 1 <= month <= 12:
                return True, mode, buf + ch
            return False, mode, buf
        if pos == 7:
            if ch == "-":
                return True, mode, buf + ch
            if ch == "'" and mode == "bare_date":
                return True, "done", ""
            return False, mode, buf
        if pos == 8:
            if ch not in _DIGIT_CHARS:
                return False, mode, buf
            month = int(buf[5:7])
            if month == 2 and ch > "2":
                return False, mode, buf
            if ch > "3":
                return False, mode, buf
            return True, mode, buf + ch
        if pos == 9:
            if ch not in _DIGIT_CHARS:
                return False, mode, buf
            year = int(buf[0:4])
            month = int(buf[5:7])
            day = int(buf[8] + ch)
            max_day = calendar.monthrange(year, month)[1]
            if 1 <= day <= max_day:
                return True, mode, buf + ch
            return False, mode, buf
        if pos == 10:
            if ch == "'":
                return True, "done", ""
            if mode == "bare_date" and ch in (" ", "T"):
                return True, "typed_ts", buf + ch
            return False, mode, buf
        return False, mode, buf

    # typed_ts
    if pos <= 9:
        return _check_date_char("typed_date", buf, ch)
    if pos == 10:
        if ch in (" ", "T"):
            return True, "typed_ts", buf + ch
        return False, mode, buf
    if pos == 11:
        return (True, "typed_ts", buf + ch) if ch in ("0", "1", "2") else (False, mode, buf)
    if pos == 12:
        if ch not in _DIGIT_CHARS:
            return False, mode, buf
        hour = int(buf[11] + ch)
        return (True, "typed_ts", buf + ch) if 0 <= hour <= 23 else (False, mode, buf)
    if pos == 13:
        return (True, "typed_ts", buf + ch) if ch == ":" else (False, mode, buf)
    if pos == 14:
        return (True, "typed_ts", buf + ch) if ch in "012345" else (False, mode, buf)
    if pos == 15:
        return (True, "typed_ts", buf + ch) if ch in _DIGIT_CHARS else (False, mode, buf)
    if pos == 16:
        if ch == "'":
            return True, "done", ""
        if ch == ":":
            return True, "typed_ts", buf + ch
        return False, mode, buf
    if pos == 17:
        return (True, "typed_ts", buf + ch) if ch in "012345" else (False, mode, buf)
    if pos == 18:
        return (True, "typed_ts", buf + ch) if ch in _DIGIT_CHARS else (False, mode, buf)
    if pos == 19:
        if ch == "'":
            return True, "done", ""
        if ch == ".":
            return True, "typed_ts", buf + ch
        return False, mode, buf
    if pos > 19:
        if ch == "'":
            return True, "done", ""
        if ch in _DIGIT_CHARS and pos <= 26:
            return True, "typed_ts", buf + ch
        return False, mode, buf
    return False, mode, buf


class SQLConstrainedDecoder:
    """Incremental schema + dialect + date-literal + balanced-delimiter token masker."""

    def __init__(
        self,
        tokenizer: MicroSQLTokenizer,
        *,
        dialect: str = "sqlite",
        schema_tables: dict[str, list[str]] | None = None,
        enforce_schema: bool = True,
        enforce_dialect: bool = True,
        enforce_dates: bool = True,
        enforce_balance: bool = True,
        max_paren_depth: int = 4,
    ) -> None:
        self.tokenizer = tokenizer
        self.cache = _get_tokenizer_cache(tokenizer)
        self.dialect = (dialect or "sqlite").lower().strip()
        if self.dialect not in _DIALECT_FORBIDDEN:
            self.dialect = "sqlite"

        self.enforce_dialect = enforce_dialect
        self.enforce_dates = enforce_dates
        self.enforce_balance = enforce_balance
        self.max_paren_depth = max_paren_depth

        f_clauses, f_funcs = _DIALECT_FORBIDDEN[self.dialect]
        self.forbidden_clauses = f_clauses
        self.forbidden_functions = f_funcs
        self.allowed_kw = _DIALECT_ALLOWED_KEYWORDS[self.dialect]
        self.allowed_kw_prefixes = _DIALECT_ALLOWED_KW_PREFIXES[self.dialect]

        # Build schema prefix sets
        self.schema_tables = schema_tables or {}
        self.enforce_schema = bool(enforce_schema and self.schema_tables)
        self.table_words: set[str] = set()
        self.schema_qualifiers: dict[str, set[str]] = {}
        self.table_col_words: dict[str, set[str]] = {}
        self.table_col_prefixes: dict[str, frozenset[str]] = {}
        self.all_col_words: set[str] = set()

        for raw_tbl, cols in self.schema_tables.items():
            parts = raw_tbl.split(".")
            short = parts[-1].lower()
            self.table_words.add(short)
            if len(parts) > 1:
                qual = parts[0].lower()
                self.table_words.add(qual)
                self.schema_qualifiers.setdefault(qual, set()).add(short)
            col_set = {c.lower() for c in cols if c}
            self.table_col_words[short] = col_set
            self.table_col_prefixes[short] = _build_prefixes(col_set)
            self.all_col_words.update(col_set)

        if self.dialect == "oracle":
            self.table_words.add("dual")
            self.table_col_words.setdefault("dual", {"dummy"})
            self.table_col_prefixes.setdefault("dual", _build_prefixes({"dummy"}))

        self.table_prefixes = _build_prefixes(self.table_words)
        self.schema_qual_prefixes = {
            q: _build_prefixes(tbls) for q, tbls in self.schema_qualifiers.items()
        }
        self.all_col_prefixes = _build_prefixes(self.all_col_words)
        self.general_words = self.table_words | self.all_col_words | self.allowed_kw
        self.general_prefixes = _build_prefixes(self.general_words)

        # Forbidden words that have NO strictly longer legal extension (so emitting them would dead-end).
        # Words like "SEL" (prefix of "SELECT") remain allowed mid-word and are caught in _finalize_word.
        self.all_forbidden_upper = self.forbidden_clauses | self.forbidden_functions
        self.all_forbidden_lower = frozenset(w.lower() for w in self.all_forbidden_upper)
        self.forbidden_func_lower = frozenset(w.lower() for w in self.forbidden_functions)
        self.forbidden_clause_lower = frozenset(w.lower() for w in self.forbidden_clauses)
        ext_pool = self.general_words if self.enforce_schema else self.allowed_kw
        dead: set[str] = set()
        for fw in self.all_forbidden_lower:
            if fw in self.forbidden_func_lower and self.enforce_schema and fw in self.all_col_words:
                continue
            if not any(len(w) > len(fw) and w.startswith(fw) for w in ext_pool):
                dead.add(fw)
        self.dead_forbidden_lower: frozenset[str] = frozenset(dead)

        self.state = _DecoderState()
        self.total_steps = 0
        self.constrained_steps = 0
        self.fallback_steps = 0
        self.mask_time_ms = 0.0

    def reset(self) -> None:
        self.state = _DecoderState()
        self.total_steps = 0
        self.constrained_steps = 0
        self.fallback_steps = 0
        self.mask_time_ms = 0.0

    def _is_valid_prefix(self, state: _DecoderState, word_low: str) -> bool:
        """Check whether an in-progress identifier prefix is legal in current clause_state."""
        if not word_low:
            return True
        cs = state.clause_state
        if cs == "AFTER_COLON" or cs == "AFTER_WITH":
            return True
        if cs == "AFTER_AS":
            return True
        if self.enforce_dialect and cs != "AFTER_DOT" and word_low in self.dead_forbidden_lower:
            return False
        if cs == "AFTER_DOT":
            if not self.enforce_schema:
                return True
            q = state.dot_qualifier
            if q in self.schema_qual_prefixes:
                return word_low in self.schema_qual_prefixes[q]
            if q in state.alias_map:
                tname = state.alias_map[q]
                if tname in self.table_col_prefixes:
                    return word_low in self.table_col_prefixes[tname]
                return word_low in self.all_col_prefixes
            if q in self.table_col_prefixes:
                return word_low in self.table_col_prefixes[q]
            if q in state.cte_names:
                return True
            return word_low in self.all_col_prefixes
        if cs == "EXPECT_TABLE":
            if not self.enforce_schema:
                return True
            if word_low in self.table_prefixes:
                return True
            if any(c.startswith(word_low) for c in state.cte_names):
                return True
            # Allow subqueries or table modifiers like OUTER / ONLY / SELECT
            if word_low in ("select", "sel", "outer", "only", "lateral", "table", "volatile", "global", "temp", "temporary"):
                return True
            return False
        if cs == "AFTER_TABLE":
            if not self.enforce_schema:
                return True
            if word_low in self.allowed_kw_prefixes:
                return True
            # Allow short table alias (<= 4 chars starting with letter/underscore)
            if len(word_low) <= 4 and word_low[0] in _ALIAS_LEAD_CHARS:
                if self.enforce_dialect and word_low in self.forbidden_clause_lower:
                    return False
                return True
            return False
        # GENERAL
        if not self.enforce_schema:
            return True
        if word_low in self.general_prefixes:
            return True
        if word_low in state.alias_map or word_low in state.cte_names:
            return True
        if any(a.startswith(word_low) for a in state.alias_map) or any(c.startswith(word_low) for c in state.cte_names):
            return True
        # Allow short forward-referenced table aliases (1-3 chars, e.g. e, d, c, o, t1, t2)
        if len(word_low) <= 3 and word_low[0] in _ALIAS_LEAD_CHARS:
            return True
        return False

    def _finalize_word(self, state: _DecoderState, next_char: str) -> bool:
        """Finalize `state.word_buf` when terminated by a delimiter, space, or EOS."""
        word = state.word_buf
        if not word:
            return True
        state.word_buf = ""

        if state.word_is_numeric:
            state.word_is_numeric = False
            state.prev_word = word
            state.prev_was_ident = False
            state.last_completed_word = ""
            if state.clause_state == "AFTER_DOT":
                state.clause_state = "GENERAL"
            return True

        w_low = word.lower()
        w_up = word.upper()

        # 1. Dialect allowlist check (always enforced outside quotes when enforce_dialect=True)
        if self.enforce_dialect:
            if w_up in self.forbidden_clauses:
                return False
            if w_up in self.forbidden_functions:
                is_schema_col = self.enforce_schema and (w_low in self.all_col_words)
                if not is_schema_col or next_char == "(":
                    return False

        cs = state.clause_state

        # 2. Clause-specific schema & alias transitions
        if cs == "AFTER_COLON":
            state.clause_state = "GENERAL"
            state.prev_word = w_low
            state.prev_was_ident = True
            state.last_completed_word = w_up
            return True

        if cs == "AFTER_WITH":
            if w_up == "RECURSIVE":
                return True
            state.cte_names.add(w_low)
            state.clause_state = "GENERAL"
            state.prev_word = w_low
            state.prev_was_ident = True
            state.last_completed_word = w_up
            return True

        if cs == "AFTER_AS":
            if state.as_binds_table:
                state.alias_map[w_low] = state.as_binds_table
                state.as_binds_table = ""
                state.last_table = ""
            state.clause_state = "GENERAL"
            state.prev_word = w_low
            state.prev_was_ident = True
            state.last_completed_word = w_up
            return True

        if cs == "AFTER_DOT":
            q = state.dot_qualifier
            if self.enforce_schema:
                if q in self.schema_qualifiers:
                    if w_low not in self.schema_qualifiers[q]:
                        return False
                    state.last_table = w_low
                    state.clause_state = "AFTER_TABLE"
                    state.prev_word = w_low
                    state.prev_was_ident = True
                    state.last_completed_word = w_up
                    return True
                if q in state.alias_map:
                    tname = state.alias_map[q]
                    if tname in self.table_col_words and w_low not in self.table_col_words[tname]:
                        return False
                elif q in self.table_col_words:
                    if w_low not in self.table_col_words[q]:
                        return False
                elif q not in state.cte_names and w_low not in self.all_col_words:
                    return False
            state.clause_state = "GENERAL"
            state.dot_qualifier = ""
            state.prev_word = w_low
            state.prev_was_ident = True
            state.last_completed_word = w_up
            return True

        if cs == "EXPECT_TABLE":
            if w_up in _TABLE_SKIP_KEYWORDS:
                return True
            if w_up in ("SELECT", "SEL"):
                state.clause_state = "GENERAL"
                state.prev_word = w_low
                state.prev_was_ident = False
                state.last_completed_word = w_up
                return True
            if self.enforce_schema and (w_low not in self.table_words) and (w_low not in state.cte_names):
                return False
            if w_low in self.schema_qualifiers and next_char == ".":
                state.dot_qualifier = w_low
                state.clause_state = "AFTER_DOT"
                state.prev_word = w_low
                state.prev_was_ident = True
                state.last_completed_word = w_up
                return True
            state.last_table = w_low
            state.clause_state = "AFTER_TABLE"
            state.prev_word = w_low
            state.prev_was_ident = True
            state.last_completed_word = w_up
            return True

        if cs == "AFTER_TABLE":
            if w_up == "AS":
                state.clause_state = "AFTER_AS"
                state.as_binds_table = state.last_table
                state.prev_word = w_low
                state.prev_was_ident = False
                state.last_completed_word = w_up
                return True
            if w_up in _TABLE_END_KEYWORDS:
                if w_up in _CLAUSE_EXPECT_TABLE:
                    state.clause_state = "EXPECT_TABLE"
                elif w_up == "WITH":
                    state.clause_state = "AFTER_WITH"
                else:
                    state.clause_state = "GENERAL"
                state.last_table = ""
                state.prev_word = w_low
                state.prev_was_ident = False
                state.last_completed_word = w_up
                return True
            if not self.enforce_schema or (len(w_low) <= 4 and w_low[0] in _ALIAS_LEAD_CHARS):
                state.alias_map[w_low] = state.last_table
                state.last_table = ""
                state.clause_state = "GENERAL"
                state.prev_word = w_low
                state.prev_was_ident = True
                state.last_completed_word = w_up
                return True
            return False

        # GENERAL
        if self.enforce_schema:
            is_known = (
                (w_low in self.general_words)
                or (w_low in state.alias_map)
                or (w_low in state.cte_names)
            )
            # Allow short alias (<=3 chars) when immediately followed by '.' (e.g. e.name)
            is_forward_alias = (len(w_low) <= 3 and w_low[0] in _ALIAS_LEAD_CHARS and next_char == ".")
            if not is_known and not is_forward_alias:
                return False

        # Trigger state transitions for SQL keywords
        if w_up in _CLAUSE_EXPECT_TABLE:
            state.clause_state = "EXPECT_TABLE"
        elif w_up == "AS":
            state.clause_state = "AFTER_AS"
            state.as_binds_table = ""
        elif w_up == "WITH":
            state.clause_state = "AFTER_WITH"
        elif w_up == "DATE" and self.enforce_dates and state.after_date_in_extract == 0:
            state.date_mode = "expect_date_quote"
        elif w_up == "TIMESTAMP" and self.enforce_dates and state.after_date_in_extract == 0:
            state.date_mode = "expect_ts_quote"

        state.prev_word = w_low
        state.prev_was_ident = w_up not in _TABLE_END_KEYWORDS and w_up not in self.allowed_kw
        state.last_completed_word = w_up
        return True

    def _try_advance(self, tok_id: int, remaining_steps: int) -> _DecoderState | None:
        """Attempt to advance current state by ``tok_id``. Returns new state or None if illegal."""
        if tok_id < 0 or tok_id >= self.cache.vocab_size:
            return None
        if not self.cache.static_non_special_mask[tok_id]:
            return None

        s = self.state
        if tok_id == self.cache.eos_id:
            if not s.has_emitted_content:
                return None
            if self.enforce_balance and (s.paren_depth > 0 or s.in_single_quote or s.in_double_quote or s.in_backtick):
                return None
            if self.enforce_dates and s.date_mode in ("typed_date", "typed_ts", "bare_date"):
                return None
            ns = s.clone()
            if ns.word_buf and not self._finalize_word(ns, ""):
                return None
            if ns.clause_state in ("EXPECT_TABLE", "AFTER_DOT", "AFTER_AS", "AFTER_COLON"):
                return None
            return ns

        tok_str = self.cache.id_to_token[tok_id]
        if not tok_str:
            return None

        # Prevent opening new delimiters when remaining budget can barely close existing ones
        if self.enforce_balance:
            close_needed = s.paren_depth + int(s.in_single_quote) + int(s.in_double_quote) + int(s.in_backtick)
            if remaining_steps <= close_needed + 1:
                if self.cache.token_opens_delta[tok_id] > 0:
                    return None

        ns = s.clone()
        for ch in tok_str:
            if ch not in (" ", "\t", "\n", "\r"):
                ns.has_emitted_content = True

            # Active date / timestamp literal grammar
            if self.enforce_dates and ns.date_mode in ("typed_date", "typed_ts", "bare_date"):
                ok, new_mode, new_buf = _check_date_char(ns.date_mode, ns.date_buf, ch)
                if not ok:
                    return None
                if new_mode == "done":
                    ns.date_mode = "none"
                    ns.date_buf = ""
                    ns.str_buf = ""
                    ns.in_single_quote = False
                else:
                    ns.date_mode = new_mode
                    ns.date_buf = new_buf
                continue

            # Inside regular single-quoted literal
            if ns.in_single_quote:
                if ch == "'":
                    ns.in_single_quote = False
                    ns.str_buf = ""
                    continue
                if self.enforce_dates and len(ns.str_buf) < 12:
                    ns.str_buf += ch
                    if (
                        len(ns.str_buf) == 5
                        and ns.str_buf[4] == "-"
                        and ns.str_buf[:2] in ("19", "20")
                        and ns.str_buf[2:4].isdigit()
                    ):
                        ns.date_mode = "bare_date"
                        ns.date_buf = ns.str_buf
                        ns.str_buf = ""
                continue

            # Inside double-quoted or backtick identifier
            if ns.in_double_quote:
                if ch == '"':
                    ns.in_double_quote = False
                continue
            if ns.in_backtick:
                if ch == "`":
                    ns.in_backtick = False
                continue

            # Outside quotes
            if ch in _IDENT_CHARS:
                # If we were waiting for a quote after DATE/TIMESTAMP and got an identifier char, cancel
                if ns.date_mode in ("expect_date_quote", "expect_ts_quote"):
                    ns.date_mode = "none"
                if not ns.word_buf:
                    ns.word_is_numeric = ch in _DIGIT_CHARS
                elif ns.word_is_numeric and ch not in _DIGIT_CHARS:
                    # e.g., numeric literal immediately followed by letter is illegal (except hex/sci rarely)
                    return None
                ns.word_buf += ch
                if not ns.word_is_numeric and not self._is_valid_prefix(ns, ns.word_buf.lower()):
                    return None
                continue

            # Delimiter / whitespace / punctuation ends any in-progress word
            if ns.word_buf:
                if not self._finalize_word(ns, ch):
                    return None

            if ch in (" ", "\t", "\n", "\r"):
                continue

            if ch == "'":
                ns.in_single_quote = True
                ns.str_buf = ""
                if self.enforce_dates and ns.date_mode == "expect_date_quote":
                    ns.date_mode = "typed_date"
                    ns.date_buf = ""
                elif self.enforce_dates and ns.date_mode == "expect_ts_quote":
                    ns.date_mode = "typed_ts"
                    ns.date_buf = ""
                else:
                    ns.date_mode = "none"
                continue

            if ns.date_mode in ("expect_date_quote", "expect_ts_quote"):
                ns.date_mode = "none"

            if ch == '"':
                ns.in_double_quote = True
                if ns.clause_state == "EXPECT_TABLE":
                    ns.clause_state = "AFTER_TABLE"
                continue
            if ch == "`":
                ns.in_backtick = True
                if ns.clause_state == "EXPECT_TABLE":
                    ns.clause_state = "AFTER_TABLE"
                continue

            if ch == "(":
                # Catch forbidden function called right after whitespace (e.g. `NVL (`)
                if (
                    self.enforce_dialect
                    and ns.last_completed_word in self.forbidden_functions
                ):
                    return None
                ns.paren_depth += 1
                if self.enforce_balance and ns.paren_depth > self.max_paren_depth:
                    return None
                if ns.last_completed_word == "EXTRACT":
                    ns.after_date_in_extract = ns.paren_depth
                ns.prev_was_ident = False
                ns.last_completed_word = ""
                continue

            if ch == ")":
                if self.enforce_balance and ns.paren_depth <= 0:
                    return None
                if ns.after_date_in_extract == ns.paren_depth:
                    ns.after_date_in_extract = 0
                ns.paren_depth = max(0, ns.paren_depth - 1)
                if ns.clause_state == "AFTER_TABLE":
                    ns.clause_state = "GENERAL"
                ns.prev_was_ident = False
                ns.last_completed_word = ""
                continue

            if ch == ".":
                if ns.prev_was_ident and ns.prev_word:
                    ns.dot_qualifier = ns.prev_word.lower()
                    ns.clause_state = "AFTER_DOT"
                continue

            if ch == ":":
                ns.clause_state = "AFTER_COLON"
                continue

            if ch == ",":
                if ns.clause_state == "AFTER_TABLE":
                    ns.clause_state = "EXPECT_TABLE"
                elif ns.clause_state in ("AFTER_DOT", "AFTER_AS"):
                    ns.clause_state = "GENERAL"
                ns.prev_was_ident = False
                ns.last_completed_word = ""
                continue

            if ch == ";":
                if self.enforce_balance and ns.paren_depth > 0:
                    return None
                ns.clause_state = "GENERAL"
                ns.alias_map.clear()
                ns.prev_was_ident = False
                ns.last_completed_word = ""
                continue

            if ch == "*":
                if ns.clause_state == "AFTER_DOT":
                    ns.clause_state = "GENERAL"
                    ns.dot_qualifier = ""
                ns.prev_was_ident = False
                ns.last_completed_word = ""
                continue

            # Other operators (=, <, >, +, -, /, %, !, etc.)
            if ns.clause_state == "AFTER_TABLE":
                ns.clause_state = "GENERAL"
            ns.prev_was_ident = False
            ns.last_completed_word = ""

        return ns

    def get_allowed_mask(self, remaining_steps: int = 99) -> np.ndarray:
        """Compute full boolean validity mask over vocab (used for sampling & tests)."""
        allowed = np.zeros((self.cache.vocab_size,), dtype=bool)
        static = self.cache.static_non_special_mask
        for tok_id in range(self.cache.vocab_size):
            if static[tok_id] and self._try_advance(tok_id, remaining_steps) is not None:
                allowed[tok_id] = True
        return allowed

    def step_token(self, tok_id: int, remaining_steps: int = 99) -> None:
        """Commit an accepted token to the automaton state."""
        nxt = self._try_advance(tok_id, remaining_steps)
        if nxt is not None:
            self.state = nxt

    def select_next_token(
        self,
        logits: np.ndarray,
        *,
        temperature: float = 0.0,
        top_p: float = 0.9,
        rng: np.random.Generator | None = None,
        remaining_steps: int = 99,
    ) -> tuple[int, bool]:
        """Select next valid token ID. Returns ``(token_id, was_constrained)``."""
        t0 = time.perf_counter()
        self.total_steps += 1
        masked = np.where(self.cache.static_non_special_mask, logits, -1e9)

        if temperature <= 1e-5:
            top1 = int(np.argmax(masked))
            if self._try_advance(top1, remaining_steps) is not None:
                self.mask_time_ms += (time.perf_counter() - t0) * 1000.0
                return top1, False

            # Fast top-48 check before sorting full vocab
            k = min(48, masked.size)
            part_idx = np.argpartition(-masked, k - 1)[:k]
            part_sorted = part_idx[np.argsort(-masked[part_idx])]
            for idx in part_sorted:
                tid = int(idx)
                if masked[tid] <= -1e8:
                    break
                if self._try_advance(tid, remaining_steps) is not None:
                    self.constrained_steps += 1
                    self.mask_time_ms += (time.perf_counter() - t0) * 1000.0
                    return tid, True

            # Full vocabulary fallback sorted by logit descending
            full_sorted = np.argsort(-masked)
            for idx in full_sorted:
                tid = int(idx)
                if masked[tid] <= -1e8:
                    break
                if self._try_advance(tid, remaining_steps) is not None:
                    self.constrained_steps += 1
                    self.mask_time_ms += (time.perf_counter() - t0) * 1000.0
                    return tid, True

            self.fallback_steps += 1
            self.mask_time_ms += (time.perf_counter() - t0) * 1000.0
            return top1, False

        # Sampling path
        allowed = self.get_allowed_mask(remaining_steps)
        if not np.any(allowed):
            self.fallback_steps += 1
            self.mask_time_ms += (time.perf_counter() - t0) * 1000.0
            return int(np.argmax(masked)), False

        unconstrained_top = int(np.argmax(masked))
        was_constrained = not bool(allowed[unconstrained_top])
        cand_logits = np.where(allowed, logits, -1e9)
        scaled = cand_logits / temperature
        x_max = np.max(scaled)
        e = np.exp(scaled - x_max)
        probs = e / np.sum(e)
        sorted_idx = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[sorted_idx])
        cutoff = int(np.searchsorted(cum, top_p)) + 1
        top_idx = sorted_idx[: max(1, cutoff)]
        top_probs = probs[top_idx]
        top_probs = top_probs / np.sum(top_probs)
        generator = rng if rng is not None else np.random.default_rng()
        chosen = int(generator.choice(top_idx, p=top_probs))
        if was_constrained:
            self.constrained_steps += 1
        self.mask_time_ms += (time.perf_counter() - t0) * 1000.0
        return chosen, was_constrained
