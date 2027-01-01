"""Clause-aware Multi-Dialect SQL Parser and Dialect Detector."""

from __future__ import annotations

from dataclasses import dataclass, field

from sql_engine.dialects import DIALECT_PROFILES, SQLDialect
from sql_engine.lexer import Token, TokenType, strip_identifier_quotes, tokenize_sql


@dataclass
class TableRef:
    name: str
    schema: str | None = None
    alias: str | None = None
    is_cte: bool = False
    line: int = 1

    @property
    def full_name(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema else self.name


@dataclass
class JoinClause:
    join_type: str  # INNER, LEFT, RIGHT, FULL, CROSS, IMPLICIT
    table: TableRef
    has_on_or_using: bool = False
    line: int = 1


@dataclass
class ParsedQuery:
    raw_sql: str
    tokens: list[Token]
    statement_type: str  # SELECT, INSERT, UPDATE, DELETE, MERGE, CREATE, ALTER, DROP, TRUNCATE, etc.
    is_read_only: bool
    ctes: list[str] = field(default_factory=list)
    tables: list[TableRef] = field(default_factory=list)
    joins: list[JoinClause] = field(default_factory=list)
    select_columns: list[str] = field(default_factory=list)
    has_select_star: bool = False
    has_distinct: bool = False
    has_where: bool = False
    has_group_by: bool = False
    has_having: bool = False
    has_qualify: bool = False
    has_order_by: bool = False
    has_limit_or_top: bool = False
    has_union: bool = False
    has_union_all: bool = False
    has_window_functions: bool = False
    has_subquery: bool = False
    max_paren_depth: int = 0
    functions: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    has_locking_modifier: bool = False
    has_nolock: bool = False
    has_oracle_outer_join: bool = False
    has_rownum: bool = False
    detected_dialect: SQLDialect = SQLDialect.MSSQL
    dialect_scores: dict[str, float] = field(default_factory=dict)
    dialect_signals: list[str] = field(default_factory=list)
    syntax_errors: list[str] = field(default_factory=list)


READ_ONLY_STATEMENTS = frozenset({"SELECT", "EXPLAIN", "SHOW", "DESCRIBE", "PRAGMA"})
CLAUSE_STOP_KEYWORDS = frozenset(
    {
        "WHERE", "GROUP", "HAVING", "QUALIFY", "ORDER", "LIMIT", "OFFSET", "FETCH",
        "UNION", "INTERSECT", "EXCEPT", "MINUS", "JOIN", "INNER", "LEFT", "RIGHT",
        "FULL", "CROSS", "OUTER", "NATURAL", "ON", "USING", "SET", "VALUES", "INTO",
        "OPTION", "FOR", "SAMPLE", "WINDOW", "CONNECT", "START",
    }
)


def _is_ident(tok: Token) -> bool:
    return tok.type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT)


def _parse_table_ref(tokens: list[Token], idx: int, cte_names: set[str]) -> tuple[TableRef | None, int]:
    """Parse [schema.]table [[AS] alias] starting at idx. Returns (TableRef, next_idx)."""
    n = len(tokens)
    if idx >= n:
        return None, idx
    tok = tokens[idx]
    if not _is_ident(tok) and not (tok.type == TokenType.KEYWORD and tok.upper == "DUAL"):
        return None, idx

    part1 = strip_identifier_quotes(tok.value)
    line = tok.line
    i = idx + 1
    schema: str | None = None
    name = part1

    # Handle db.schema.table or schema.table
    while i + 1 < n and tokens[i].value == "." and _is_ident(tokens[i + 1]):
        schema = name if schema is None else f"{schema}.{name}"
        name = strip_identifier_quotes(tokens[i + 1].value)
        i += 2

    # Optional alias
    alias: str | None = None
    if i < n and tokens[i].is_kw("AS") and i + 1 < n and _is_ident(tokens[i + 1]):
        alias = strip_identifier_quotes(tokens[i + 1].value)
        i += 2
    elif i < n and _is_ident(tokens[i]) and tokens[i].upper not in CLAUSE_STOP_KEYWORDS:
        # Don't treat WITH (NOLOCK) or next table hint as alias
        alias = strip_identifier_quotes(tokens[i].value)
        i += 1

    return TableRef(
        name=name,
        schema=schema,
        alias=alias,
        is_cte=(name.upper() in cte_names and schema is None),
        line=line,
    ), i


def detect_dialect(tokens: list[Token], raw_sql: str) -> tuple[SQLDialect, dict[str, float], list[str]]:
    """Heuristic dialect detector across Oracle, Teradata, MSSQL, MySQL, and SQLite."""
    scores: dict[SQLDialect, float] = {d: 0.0 for d in SQLDialect}
    signals: list[str] = []

    upper_tokens = [t.upper for t in tokens]
    token_set = set(upper_tokens)

    # Check quoted identifier style
    for t in tokens:
        if t.type == TokenType.QUOTED_IDENT:
            if t.value.startswith("["):
                scores[SQLDialect.MSSQL] += 2.5
                signals.append("MSSQL bracketed identifier []")
            elif t.value.startswith("`"):
                scores[SQLDialect.MYSQL] += 2.5
                signals.append("MySQL backtick identifier ``")
        elif t.type == TokenType.OPERATOR and t.value == "(+)":
            scores[SQLDialect.ORACLE] += 5.0
            signals.append("Oracle legacy outer join (+)")
        elif t.type == TokenType.HINT:
            scores[SQLDialect.ORACLE] += 2.5
            signals.append("Oracle-style optimizer hint /*+ */")
        elif t.type == TokenType.PARAM:
            if t.value.startswith("@"):
                scores[SQLDialect.MSSQL] += 1.5
                signals.append("T-SQL @variable parameter")
            elif t.value.startswith(":"):
                scores[SQLDialect.ORACLE] += 1.5
                signals.append("Oracle :bind parameter")

    # Strong dialect-specific tokens
    strong_markers: list[tuple[SQLDialect, set[str], float, str]] = [
        (SQLDialect.ORACLE, {"ROWNUM", "DUAL", "SYSDATE", "SYSTIMESTAMP", "NVL", "NVL2", "DECODE", "VARCHAR2", "MINUS", "LISTAGG", "CONNECT", "PRIOR"}, 3.0, "Oracle keyword/function"),
        (SQLDialect.TERADATA, {"SEL", "QUALIFY", "LOCKING", "VOLATILE", "MULTISET", "ZEROIFNULL", "NULLIFZERO", "SAMPLE", "NOPI", "HASHAMP"}, 3.5, "Teradata keyword/function"),
        (SQLDialect.MSSQL, {"NOLOCK", "ISNULL", "GETDATE", "SYSDATETIME", "DATEADD", "DATEDIFF", "NVARCHAR", "DATETIME2", "APPLY", "RECOMPILE", "MAXDOP", "NOCOUNT", "STRING_AGG", "TRY_CAST", "TRY_CONVERT"}, 3.0, "MSSQL T-SQL keyword/function"),
        (SQLDialect.MYSQL, {"IFNULL", "CURDATE", "DATE_FORMAT", "GROUP_CONCAT", "AUTO_INCREMENT", "STRAIGHT_JOIN", "INNODB", "DUPLICATE"}, 3.0, "MySQL keyword/function"),
        (SQLDialect.SQLITE, {"PRAGMA", "AUTOINCREMENT", "SQLITE_VERSION", "STRFTIME"}, 3.5, "SQLite keyword/function"),
    ]

    for dialect, markers, weight, label in strong_markers:
        hits = token_set & markers
        for h in sorted(hits):
            scores[dialect] += weight
            signals.append(f"{label}: {h}")

    # Schema/catalog prefix signals (e.g., dbo.Orders -> MSSQL, dbc.TablesV -> Teradata, ALL_TABLES -> Oracle)
    for idx, t in enumerate(tokens):
        if idx + 1 < len(tokens) and tokens[idx + 1].value == ".":
            prefix_u = strip_identifier_quotes(t.value).upper()
            if prefix_u == "DBO":
                scores[SQLDialect.MSSQL] += 4.5
                signals.append("MSSQL default schema prefix: dbo.")
            elif prefix_u == "DBC":
                scores[SQLDialect.TERADATA] += 4.5
                signals.append("Teradata data dictionary prefix: dbc.")
            elif prefix_u in ("SYS", "SYSTEM") and idx + 2 < len(tokens):
                next_u = strip_identifier_quotes(tokens[idx + 2].value).upper()
                if next_u.startswith(("ALL_", "DBA_", "USER_", "V$")):
                    scores[SQLDialect.ORACLE] += 4.0
                    signals.append(f"Oracle data dictionary object: {prefix_u}.{next_u}")
        if t.type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
            name_u = strip_identifier_quotes(t.value).upper()
            if name_u in {
                "ALL_TABLES", "ALL_TAB_COLUMNS", "ALL_CONSTRAINTS", "ALL_SYNONYMS",
                "ALL_PART_KEY_COLUMNS", "USER_TABLES", "DBA_TABLES", "V$SESSION", "V$SQL",
            }:
                scores[SQLDialect.ORACLE] += 4.0
                signals.append(f"Oracle data dictionary view: {name_u}")

    # Secondary markers
    if "TOP" in token_set:
        has_paren_top = any(
            tokens[i].upper == "TOP" and i + 1 < len(tokens) and tokens[i + 1].value == "("
            for i in range(len(tokens))
        )
        if has_paren_top:
            scores[SQLDialect.MSSQL] += 2.5
            scores[SQLDialect.TERADATA] += 0.5
            signals.append("MSSQL parenthesized TOP (N)")
        else:
            scores[SQLDialect.MSSQL] += 1.6
            scores[SQLDialect.TERADATA] += 1.4
    if "LIMIT" in token_set:
        scores[SQLDialect.MYSQL] += 1.8
        scores[SQLDialect.SQLITE] += 1.2
    if "FETCH" in token_set and "FIRST" in token_set:
        scores[SQLDialect.ORACLE] += 1.8
    if "FETCH" in token_set and "NEXT" in token_set and "OFFSET" in token_set:
        scores[SQLDialect.MSSQL] += 1.8
        scores[SQLDialect.ORACLE] += 1.0
    if "COLLECT" in token_set and ("STATISTICS" in token_set or "STATS" in token_set):
        scores[SQLDialect.TERADATA] += 5.0
        signals.append("Teradata COLLECT STATISTICS")
    if "PRIMARY" in token_set and "INDEX" in token_set:
        scores[SQLDialect.TERADATA] += 4.0
        signals.append("Teradata PRIMARY INDEX")
    if "TO_DATE" in token_set or "TO_CHAR" in token_set:
        scores[SQLDialect.ORACLE] += 2.5
        signals.append("Oracle TO_DATE/TO_CHAR")
    if "NOW" in token_set:
        scores[SQLDialect.MYSQL] += 1.5

    # Also score against DialectProfile keywords/functions lightly
    for d, prof in DIALECT_PROFILES.items():
        kw_hits = len(token_set & (prof.signature_keywords | prof.signature_functions))
        scores[d] += kw_hits * 0.25

    total = sum(scores.values())
    if total <= 0:
        norm_scores = {d.value: 0.2 for d in SQLDialect}
        return SQLDialect.MSSQL, norm_scores, ["No dialect-specific markers; standard ANSI SQL"]

    best = max(scores, key=lambda d: scores[d])
    norm_scores = {d.value: round(scores[d] / total, 4) for d in SQLDialect}
    # Deduplicate signals preserving order
    unique_signals = list(dict.fromkeys(signals))
    return best, norm_scores, unique_signals


def parse_sql(sql: str) -> ParsedQuery:
    """Parse a SQL statement into a structured ParsedQuery representation."""
    tokens = tokenize_sql(sql, include_whitespace=False, include_comments=False)
    syntax_errors: list[str] = []

    if not tokens:
        return ParsedQuery(
            raw_sql=sql,
            tokens=[],
            statement_type="EMPTY",
            is_read_only=True,
            syntax_errors=["SQL query is empty."],
        )

    # Check lexical errors (unclosed strings, unclosed comments, unknown chars)
    for tok in tokens:
        if tok.type == TokenType.UNKNOWN:
            if tok.value.startswith("'") or tok.value.lower().startswith("n'"):
                syntax_errors.append(f"Unterminated string literal at line {tok.line}, col {tok.col}.")
            elif tok.value.startswith("/*"):
                syntax_errors.append(f"Unterminated block comment at line {tok.line}, col {tok.col}.")
            elif tok.value.startswith(('"', "[", "`")):
                syntax_errors.append(f"Unterminated quoted identifier at line {tok.line}, col {tok.col}.")
            else:
                syntax_errors.append(f"Unexpected token {tok.value!r} at line {tok.line}, col {tok.col}.")

    # Check parenthesis balance and max depth
    depth = 0
    max_depth = 0
    for tok in tokens:
        if tok.type == TokenType.PUNCTUATION:
            if tok.value == "(":
                depth += 1
                if depth > max_depth:
                    max_depth = depth
            elif tok.value == ")":
                depth -= 1
                if depth < 0:
                    syntax_errors.append(f"Unmatched closing parenthesis ')' at line {tok.line}, col {tok.col}.")
                    depth = 0
    if depth > 0:
        syntax_errors.append(f"Unclosed parenthesis: {depth} opening '(' without matching ')'.")

    # Detect Teradata LOCKING modifier prefix
    has_locking = False
    start_idx = 0
    if tokens[0].is_kw("LOCKING"):
        has_locking = True
        # Advance past LOCKING ... FOR ACCESS|SHARE|WRITE|READ|EXCLUSIVE
        j = 1
        while j < len(tokens):
            if tokens[j].is_kw("ACCESS", "SHARE", "WRITE", "EXCLUSIVE") or tokens[j].upper == "READ":
                start_idx = j + 1
                break
            if tokens[j].is_kw("SELECT", "SEL", "WITH", "INSERT", "UPDATE", "DELETE"):
                start_idx = j
                break
            j += 1

    # Extract CTEs if starts with WITH
    ctes: list[str] = []
    stmt_idx = start_idx
    if stmt_idx < len(tokens) and tokens[stmt_idx].is_kw("WITH"):
        j = stmt_idx + 1
        if j < len(tokens) and tokens[j].is_kw("RECURSIVE"):
            j += 1
        paren_lvl = 0
        while j < len(tokens):
            t = tokens[j]
            if paren_lvl == 0 and _is_ident(t):
                # Look ahead for AS (
                k = j + 1
                if k < len(tokens) and tokens[k].value == "(":
                    # Optional CTE column list: cte(a, b) AS (...)
                    col_depth = 1
                    k += 1
                    while k < len(tokens) and col_depth > 0:
                        if tokens[k].value == "(":
                            col_depth += 1
                        elif tokens[k].value == ")":
                            col_depth -= 1
                        k += 1
                if k < len(tokens) and tokens[k].is_kw("AS"):
                    ctes.append(strip_identifier_quotes(t.value))
                    j = k + 1
                    continue
            if t.value == "(":
                paren_lvl += 1
            elif t.value == ")":
                paren_lvl = max(0, paren_lvl - 1)
                # After closing CTE body, either ',' for next CTE or main statement keyword
                if paren_lvl == 0 and j + 1 < len(tokens):
                    if tokens[j + 1].value == ",":
                        j += 2
                        continue
                    stmt_idx = j + 1
                    break
            j += 1

    # Determine statement type
    statement_type = "UNKNOWN"
    if stmt_idx < len(tokens):
        first = tokens[stmt_idx]
        if first.is_kw("SEL"):
            statement_type = "SELECT"
        elif first.is_kw("COLLECT"):
            statement_type = "COLLECT_STATISTICS"
        elif first.type == TokenType.KEYWORD:
            statement_type = first.upper
        else:
            statement_type = first.upper

    # Check if CTE query actually ends in DML (INSERT/UPDATE/DELETE/MERGE)
    is_read_only = statement_type in READ_ONLY_STATEMENTS

    cte_name_set = {c.upper() for c in ctes}
    tables: list[TableRef] = []
    joins: list[JoinClause] = []
    functions: list[str] = []
    hints: list[str] = []
    select_columns: list[str] = []

    has_select_star = False
    has_distinct = False
    has_where = False
    has_group_by = False
    has_having = False
    has_qualify = False
    has_order_by = False
    has_limit_or_top = False
    has_union = False
    has_union_all = False
    has_window_functions = False
    has_subquery = False
    has_nolock = False
    has_oracle_outer_join = False
    has_rownum = False

    # Scan tokens for structural features, functions, tables, joins
    n = len(tokens)
    p_depth = 0
    in_select_list = False
    select_col_buf: list[str] = []

    i = 0
    while i < n:
        tok = tokens[i]

        if tok.type == TokenType.HINT:
            hints.append(tok.value)
            i += 1
            continue

        if tok.type == TokenType.OPERATOR and tok.value == "(+)":
            has_oracle_outer_join = True

        if tok.is_kw("ROWNUM"):
            has_rownum = True
        if tok.is_kw("NOLOCK"):
            has_nolock = True

        if tok.value == "(":
            p_depth += 1
            if i + 1 < n and tokens[i + 1].is_kw("SELECT", "SEL"):
                has_subquery = True
        elif tok.value == ")":
            p_depth = max(0, p_depth - 1)

        # Function calls: IDENT/KEYWORD followed by '('
        if (
            i + 1 < n
            and tokens[i + 1].value == "("
            and tok.type in (TokenType.IDENTIFIER, TokenType.KEYWORD)
            and tok.upper not in {
                "SELECT", "SEL", "FROM", "WHERE", "IN", "EXISTS", "AND", "OR", "NOT",
                "AS", "ON", "VALUES", "SET", "TOP", "OVER", "PARTITION", "WITH", "USING",
            }
        ):
            functions.append(tok.upper)

        # Clauses at top level or anywhere
        if tok.is_kw("DISTINCT"):
            has_distinct = True
        elif tok.is_kw("WHERE"):
            has_where = True
            if p_depth == 0:
                in_select_list = False
        elif tok.is_kw("GROUP") and i + 1 < n and tokens[i + 1].is_kw("BY"):
            has_group_by = True
        elif tok.is_kw("HAVING"):
            has_having = True
        elif tok.is_kw("QUALIFY"):
            has_qualify = True
        elif tok.is_kw("ORDER") and i + 1 < n and tokens[i + 1].is_kw("BY"):
            has_order_by = True
        elif tok.is_kw("TOP", "LIMIT", "SAMPLE"):
            has_limit_or_top = True
        elif tok.is_kw("FETCH") and i + 1 < n and tokens[i + 1].is_kw("FIRST", "NEXT"):
            has_limit_or_top = True
        elif tok.is_kw("UNION"):
            has_union = True
            if i + 1 < n and tokens[i + 1].is_kw("ALL"):
                has_union_all = True
        elif tok.is_kw("OVER") and i + 1 < n and tokens[i + 1].value == "(":
            has_window_functions = True

        # Track top-level SELECT column list
        if p_depth == 0 and tok.is_kw("SELECT", "SEL") and i >= stmt_idx:
            in_select_list = True
            select_col_buf = []
            i += 1
            # Skip DISTINCT / ALL / TOP N / hints
            while i < n:
                if tokens[i].is_kw("DISTINCT", "ALL"):
                    if tokens[i].is_kw("DISTINCT"):
                        has_distinct = True
                    i += 1
                elif tokens[i].type == TokenType.HINT:
                    hints.append(tokens[i].value)
                    i += 1
                elif tokens[i].is_kw("TOP"):
                    has_limit_or_top = True
                    i += 1
                    if i < n and tokens[i].value == "(":
                        while i < n and tokens[i].value != ")":
                            i += 1
                        i += 1
                    elif i < n and tokens[i].type == TokenType.NUMBER:
                        i += 1
                    if i < n and tokens[i].is_kw("PERCENT"):
                        i += 1
                else:
                    break
            continue

        if in_select_list:
            if p_depth == 0 and (tok.is_kw("FROM", "INTO", "WHERE") or tok.value == ";"):
                if select_col_buf:
                    col_expr = " ".join(select_col_buf).strip()
                    if col_expr:
                        select_columns.append(col_expr)
                        if col_expr == "*" or col_expr.endswith(".*") or col_expr.endswith(". *"):
                            has_select_star = True
                    select_col_buf = []
                in_select_list = False
            elif p_depth == 0 and tok.value == ",":
                col_expr = " ".join(select_col_buf).strip()
                if col_expr:
                    select_columns.append(col_expr)
                    if col_expr == "*" or col_expr.endswith(".*") or col_expr.endswith(". *"):
                        has_select_star = True
                select_col_buf = []
                i += 1
                continue
            else:
                select_col_buf.append(tok.value)

        # Also catch SELECT * inside CTEs / subqueries
        if tok.value == "*" and i > 0:
            prev = tokens[i - 1]
            if prev.is_kw("SELECT", "SEL", "DISTINCT") or prev.value in (",", "."):
                has_select_star = True

        # Table extraction after FROM / INTO / UPDATE
        if tok.is_kw("FROM"):
            j = i + 1
            first_from = True
            while j < n:
                if tokens[j].value == "(":
                    # Derived table; skip past matching )
                    sub_d = 1
                    j += 1
                    while j < n and sub_d > 0:
                        if tokens[j].value == "(":
                            sub_d += 1
                        elif tokens[j].value == ")":
                            sub_d -= 1
                        j += 1
                    # optional alias
                    if j < n and tokens[j].is_kw("AS"):
                        j += 2
                    elif j < n and _is_ident(tokens[j]) and tokens[j].upper not in CLAUSE_STOP_KEYWORDS:
                        j += 1
                else:
                    tref, next_j = _parse_table_ref(tokens, j, cte_name_set)
                    if tref is None:
                        break
                    tables.append(tref)
                    if not first_from:
                        joins.append(JoinClause(join_type="IMPLICIT", table=tref, has_on_or_using=False, line=tref.line))
                    first_from = False
                    j = next_j
                    # Skip MSSQL table hints like WITH (NOLOCK)
                    if j + 1 < n and tokens[j].is_kw("WITH") and tokens[j + 1].value == "(":
                        j += 2
                        while j < n and tokens[j].value != ")":
                            if tokens[j].is_kw("NOLOCK"):
                                has_nolock = True
                            j += 1
                        j += 1
                if j < n and tokens[j].value == ",":
                    j += 1
                    continue
                break

        # JOIN extraction
        if tok.is_kw("JOIN"):
            join_type = "INNER"
            if i >= 1:
                prev1 = tokens[i - 1].upper
                prev2 = tokens[i - 2].upper if i >= 2 else ""
                if prev1 == "OUTER" and prev2 in ("LEFT", "RIGHT", "FULL"):
                    join_type = prev2
                elif prev1 in ("LEFT", "RIGHT", "FULL", "CROSS", "INNER", "NATURAL"):
                    join_type = prev1
            if i + 1 < n and tokens[i + 1].value != "(":
                tref, next_j = _parse_table_ref(tokens, i + 1, cte_name_set)
                if tref:
                    tables.append(tref)
                    # Skip optional WITH (NOLOCK)
                    k = next_j
                    if k + 1 < n and tokens[k].is_kw("WITH") and tokens[k + 1].value == "(":
                        k += 2
                        while k < n and tokens[k].value != ")":
                            k += 1
                        k += 1
                    has_on = k < n and tokens[k].is_kw("ON", "USING")
                    joins.append(JoinClause(join_type=join_type, table=tref, has_on_or_using=has_on, line=tok.line))

        # UPDATE <table> / INSERT INTO <table> / DELETE [FROM] <table> / MERGE INTO <table> / TRUNCATE TABLE <table>
        if tok.is_kw("UPDATE", "INTO") and i + 1 < n:
            tref, _ = _parse_table_ref(tokens, i + 1, cte_name_set)
            if tref and not any(t.full_name == tref.full_name and t.line == tref.line for t in tables):
                tables.append(tref)
        elif tok.is_kw("TRUNCATE") and i + 1 < n:
            idx_t = i + 2 if (i + 2 < n and tokens[i + 1].is_kw("TABLE")) else i + 1
            tref, _ = _parse_table_ref(tokens, idx_t, cte_name_set)
            if tref:
                tables.append(tref)

        i += 1

    # Flush any trailing select columns (e.g. SELECT 1, GETDATE() without FROM)
    if in_select_list and select_col_buf:
        col_expr = " ".join(select_col_buf).strip()
        if col_expr:
            select_columns.append(col_expr)
            if col_expr == "*" or col_expr.endswith(".*"):
                has_select_star = True

    # Deduplicate tables preserving order
    dedup_tables: list[TableRef] = []
    seen_tables: set[tuple[str | None, str, str | None]] = set()
    for t in tables:
        key = (t.schema.upper() if t.schema else None, t.name.upper(), t.alias.upper() if t.alias else None)
        if key not in seen_tables:
            seen_tables.add(key)
            dedup_tables.append(t)

    detected_dialect, dialect_scores, dialect_signals = detect_dialect(tokens, sql)

    return ParsedQuery(
        raw_sql=sql,
        tokens=tokens,
        statement_type=statement_type,
        is_read_only=is_read_only,
        ctes=ctes,
        tables=dedup_tables,
        joins=joins,
        select_columns=select_columns,
        has_select_star=has_select_star,
        has_distinct=has_distinct,
        has_where=has_where,
        has_group_by=has_group_by,
        has_having=has_having,
        has_qualify=has_qualify,
        has_order_by=has_order_by,
        has_limit_or_top=has_limit_or_top,
        has_union=has_union,
        has_union_all=has_union_all,
        has_window_functions=has_window_functions,
        has_subquery=has_subquery,
        max_paren_depth=max_depth,
        functions=list(dict.fromkeys(functions)),
        hints=hints,
        has_locking_modifier=has_locking,
        has_nolock=has_nolock,
        has_oracle_outer_join=has_oracle_outer_join,
        has_rownum=has_rownum,
        detected_dialect=detected_dialect,
        dialect_scores=dialect_scores,
        dialect_signals=dialect_signals,
        syntax_errors=syntax_errors,
    )
