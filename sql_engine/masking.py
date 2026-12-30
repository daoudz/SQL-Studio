"""Token-aware SQL string/comment masking and top-level structural helpers."""

from __future__ import annotations

from sql_engine.lexer import Token, TokenType, tokenize_sql


def mask_sql_literals_and_comments(sql: str) -> tuple[str, dict[str, str]]:
    """Replace string literals and comments with deterministic placeholders so regex rewrites never corrupt them."""
    tokens = tokenize_sql(sql, include_whitespace=True, include_comments=True)
    if not tokens:
        return sql, {}

    out: list[str] = []
    placeholders: dict[str, str] = {}
    idx = 0

    for tok in tokens:
        if tok.type in (TokenType.STRING, TokenType.COMMENT):
            key = f"__SQLMASK{idx}__"
            idx += 1
            placeholders[key] = tok.value
            out.append(key)
        else:
            out.append(tok.value)

    return "".join(out), placeholders


def unmask_sql(sql: str, placeholders: dict[str, str]) -> str:
    """Restore previously masked string literals and comments verbatim."""
    if not placeholders:
        return sql
    out = sql
    # Replace longest keys first to avoid any prefix collision
    for key in sorted(placeholders.keys(), key=len, reverse=True):
        out = out.replace(key, placeholders[key])
    return out


def find_top_level_select_token(tokens: list[Token]) -> Token | None:
    """Return the main outer SELECT/SEL token at parenthesis depth 0 (skipping CTE definitions)."""
    depth = 0
    for tok in tokens:
        if tok.type == TokenType.PUNCTUATION:
            if tok.value == "(":
                depth += 1
            elif tok.value == ")":
                depth = max(0, depth - 1)
        elif depth == 0 and tok.is_kw("SELECT", "SEL"):
            return tok
    return None


def find_top_level_keyword_after(tokens: list[Token], start_offset: int, *keywords: str) -> Token | None:
    """Return the first matching keyword token at parenthesis depth 0 whose start >= start_offset."""
    depth = 0
    for tok in tokens:
        if tok.type == TokenType.PUNCTUATION:
            if tok.value == "(":
                depth += 1
            elif tok.value == ")":
                depth = max(0, depth - 1)
        elif depth == 0 and tok.start >= start_offset and tok.is_kw(*keywords):
            return tok
    return None


def extract_balanced_parens(text: str, open_idx: int) -> int | None:
    """Given text[open_idx] == '(', return the index of the matching ')', or None if unbalanced."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return None
