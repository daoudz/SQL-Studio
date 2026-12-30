"""Multi-Dialect SQL Pretty-Printer / Formatter (token-aware & comment-safe)."""

from __future__ import annotations

from sql_engine.lexer import Token, TokenType, tokenize_sql


# Multi-word clauses checked before single-word clauses (tuples of uppercase words)
MULTI_WORD_CLAUSES: tuple[tuple[str, ...], ...] = (
    ("LOCKING", "ROW", "FOR", "ACCESS"),
    ("LOCKING", "TABLE", "FOR", "ACCESS"),
    ("LEFT", "OUTER", "JOIN"),
    ("RIGHT", "OUTER", "JOIN"),
    ("FULL", "OUTER", "JOIN"),
    ("INNER", "JOIN"),
    ("LEFT", "JOIN"),
    ("RIGHT", "JOIN"),
    ("FULL", "JOIN"),
    ("CROSS", "JOIN"),
    ("UNION", "ALL"),
    ("GROUP", "BY"),
    ("ORDER", "BY"),
    ("FETCH", "FIRST"),
    ("FETCH", "NEXT"),
    ("START", "WITH"),
    ("CONNECT", "BY"),
)

SINGLE_WORD_CLAUSES: frozenset[str] = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "HAVING",
        "QUALIFY",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "MINUS",
        "SET",
        "VALUES",
        "OPTION",
    }
)

# Keywords that are frequently used as column/identifier names; do not force-uppercase
# when used right after '.' or as standalone projected identifiers
IDENT_LIKE_KEYWORDS: frozenset[str] = frozenset(
    {"TITLE", "FORMAT", "ENGINE", "GLOBAL", "SAMPLE", "PLAN", "STATS", "NO", "ACTION", "KEY", "LEVEL"}
)

NO_SPACE_BEFORE: frozenset[str] = frozenset({",", ")", ".", ";"})
NO_SPACE_AFTER: frozenset[str] = frozenset({"(", "."})
NON_FN_KEYWORDS: frozenset[str] = frozenset(
    {
        "SELECT", "SEL", "FROM", "WHERE", "AND", "OR", "IN", "NOT", "ON", "AS",
        "JOIN", "TOP", "OVER", "VALUES", "SET", "CASE", "WHEN", "THEN", "ELSE",
        "EXISTS", "HAVING", "QUALIFY", "WITH", "USING", "BY",
    }
)


def _match_multi_clause(tokens: list[Token], idx: int) -> int:
    """Return length of matching multi-word clause at idx, or 0."""
    n = len(tokens)
    for clause in MULTI_WORD_CLAUSES:
        clen = len(clause)
        if idx + clen <= n and all(
            tokens[idx + k].type == TokenType.KEYWORD and tokens[idx + k].upper == clause[k]
            for k in range(clen)
        ):
            return clen
    return 0


def _format_tok(tok: Token, prev: Token | None, uppercase_keywords: bool) -> str:
    if uppercase_keywords and tok.type == TokenType.KEYWORD:
        if prev is not None and prev.value == ".":
            return tok.value
        if tok.upper in IDENT_LIKE_KEYWORDS:
            return tok.value
        return tok.upper
    return tok.value


def format_sql(sql: str, uppercase_keywords: bool = True) -> str:
    """Format SQL with clean clause indentation, preserving string literals, hints, and comments safely."""
    if not sql or not sql.strip():
        return ""

    tokens = tokenize_sql(sql, include_whitespace=False, include_comments=True)
    if not tokens:
        return sql.strip()

    out: list[str] = []
    n = len(tokens)
    i = 0
    depth = 0
    at_line_start = True

    def emit(text: str) -> None:
        nonlocal at_line_start
        out.append(text)
        at_line_start = text.endswith("\n")

    def need_space(prev: Token | None, cur: Token) -> bool:
        if at_line_start or prev is None:
            return False
        if cur.value in NO_SPACE_BEFORE or prev.value in NO_SPACE_AFTER:
            return False
        # Keep function name attached to '('
        if (
            cur.value == "("
            and prev.type in (TokenType.IDENTIFIER, TokenType.KEYWORD)
            and prev.upper not in NON_FN_KEYWORDS
        ):
            return False
        return True

    prev_tok: Token | None = None
    while i < n:
        tok = tokens[i]

        # Single-line comments MUST end with a newline so they never comment out subsequent SQL
        if tok.type == TokenType.COMMENT:
            if tok.value.startswith("--"):
                if not at_line_start:
                    emit(" ")
                emit(tok.value.rstrip() + "\n")
            else:
                if need_space(prev_tok, tok):
                    emit(" ")
                emit(tok.value)
            prev_tok = tok
            i += 1
            continue

        if tok.type == TokenType.HINT:
            if need_space(prev_tok, tok):
                emit(" ")
            emit(tok.value)
            prev_tok = tok
            i += 1
            continue

        # Track parenthesis depth strictly on punctuation tokens (never inside strings/comments)
        if tok.type == TokenType.PUNCTUATION:
            if tok.value == "(":
                if need_space(prev_tok, tok):
                    emit(" ")
                emit("(")
                depth += 1
            elif tok.value == ")":
                depth = max(0, depth - 1)
                emit(")")
            else:
                if need_space(prev_tok, tok):
                    emit(" ")
                emit(tok.value)
            prev_tok = tok
            i += 1
            continue

        # At depth 0, break major clauses onto their own line
        if depth == 0 and tok.type == TokenType.KEYWORD:
            multi_len = _match_multi_clause(tokens, i)
            if multi_len > 0:
                if not at_line_start:
                    emit("\n")
                clause_text = " ".join(
                    _format_tok(tokens[i + k], tokens[i + k - 1] if i + k > 0 else None, uppercase_keywords)
                    for k in range(multi_len)
                )
                emit(clause_text)
                prev_tok = tokens[i + multi_len - 1]
                i += multi_len
                continue

            if tok.upper in SINGLE_WORD_CLAUSES and (prev_tok is None or prev_tok.value != "."):
                if not at_line_start:
                    emit("\n")
                emit(_format_tok(tok, prev_tok, uppercase_keywords))
                prev_tok = tok
                i += 1
                continue

            if tok.upper in ("AND", "OR"):
                if not at_line_start:
                    emit("\n")
                emit("  " + _format_tok(tok, prev_tok, uppercase_keywords))
                prev_tok = tok
                i += 1
                continue

        if need_space(prev_tok, tok):
            emit(" ")
        emit(_format_tok(tok, prev_tok, uppercase_keywords))
        prev_tok = tok
        i += 1

    formatted = "".join(out)
    lines = [ln.rstrip() for ln in formatted.splitlines() if ln.strip()]
    return "\n".join(lines)
