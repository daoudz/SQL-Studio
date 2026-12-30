"""Multi-dialect SQL Lexer with line/column tracking, optimizer hints, and quoted identifiers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TokenType(str, Enum):
    KEYWORD = "KEYWORD"
    IDENTIFIER = "IDENTIFIER"
    QUOTED_IDENT = "QUOTED_IDENT"
    NUMBER = "NUMBER"
    STRING = "STRING"
    OPERATOR = "OPERATOR"
    PUNCTUATION = "PUNCTUATION"
    PARAM = "PARAM"
    HINT = "HINT"
    COMMENT = "COMMENT"
    WHITESPACE = "WHITESPACE"
    UNKNOWN = "UNKNOWN"


SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        # Core SQL
        "SELECT", "SEL", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS",
        "NATURAL", "ON", "USING", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "NULLS", "FIRST", "LAST",
        "LIMIT", "OFFSET", "FETCH", "NEXT", "ROWS", "ROW", "ONLY", "TOP", "PERCENT", "TIES", "WITH", "RECURSIVE",
        "AS", "DISTINCT", "ALL", "UNION", "INTERSECT", "EXCEPT", "MINUS", "INTO", "VALUES", "SET",
        "INSERT", "UPDATE", "DELETE", "MERGE", "WHEN", "MATCHED", "THEN", "ELSE", "END", "CASE",
        "CREATE", "ALTER", "DROP", "TRUNCATE", "REPLACE", "TABLE", "VIEW", "INDEX", "SEQUENCE", "TRIGGER",
        "PROCEDURE", "FUNCTION", "DATABASE", "SCHEMA", "TEMP", "TEMPORARY", "VOLATILE", "MULTISET", "GLOBAL",
        "PRIMARY", "KEY", "FOREIGN", "REFERENCES", "UNIQUE", "CHECK", "DEFAULT", "CONSTRAINT", "NOT", "NULL",
        "AND", "OR", "IN", "EXISTS", "BETWEEN", "LIKE", "ILIKE", "IS", "TRUE", "FALSE", "ESCAPE",
        "OVER", "PARTITION", "RANGE", "UNBOUNDED", "PRECEDING", "FOLLOWING", "CURRENT", "WINDOW",
        "GRANT", "REVOKE", "COMMIT", "ROLLBACK", "SAVEPOINT", "BEGIN", "TRANSACTION", "DECLARE", "EXEC", "EXECUTE",
        "EXPLAIN", "ANALYZE", "PLAN", "SHOW", "DESCRIBE", "PRAGMA", "USE",
        # Oracle specific
        "ROWNUM", "ROWID", "DUAL", "CONNECT", "PRIOR", "START", "SYSDATE", "SYSTIMESTAMP", "NOCYCLE",
        "RETURNING", "PIVOT", "UNPIVOT", "WITHIN", "KEEP", "DENSE_RANK",
        # Teradata specific
        "QUALIFY", "LOCKING", "ACCESS", "SHARE", "WRITE", "EXCLUSIVE", "SAMPLE", "COLLECT", "STATISTICS",
        "STATS", "NO", "FALLBACK", "JOURNAL", "FORMAT", "TITLE", "NAMED", "BT", "ET",
        # MSSQL specific
        "APPLY", "NOLOCK", "UPDLOCK", "HOLDLOCK", "READPAST", "OPTION", "RECOMPILE", "MAXDOP", "OUTPUT",
        "NOCOUNT", "GO", "TRY", "CATCH", "THROW", "RAISERROR", "PRINT", "IF", "WHILE", "BREAK", "CONTINUE",
        # MySQL specific
        "DUPLICATE", "STRAIGHT_JOIN", "FORCE", "IGNORE", "DELAYED", "LOW_PRIORITY", "HIGH_PRIORITY", "ENGINE",
        # Casting / types
        "CAST", "CONVERT", "TRY_CAST", "TRY_CONVERT", "INT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT",
        "DECIMAL", "NUMERIC", "NUMBER", "FLOAT", "DOUBLE", "REAL", "VARCHAR", "VARCHAR2", "NVARCHAR",
        "CHAR", "NCHAR", "TEXT", "CLOB", "BLOB", "DATE", "TIME", "TIMESTAMP", "DATETIME", "DATETIME2",
        "BOOLEAN", "BIT", "JSON", "XML", "INTERVAL",
    }
)


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: str
    line: int
    col: int
    start: int
    end: int

    @property
    def upper(self) -> str:
        return self.value.upper()

    def is_kw(self, *words: str) -> bool:
        return self.type == TokenType.KEYWORD and self.upper in words


MULTI_CHAR_OPS = ("(+)", "<>", "!=", "<=", ">=", "||", "::", "+=", "-=", "*=", "/=", "**")
SINGLE_CHAR_OPS = set("=<>+-*/%~&|^!")
PUNCTUATION_CHARS = set("(),.;:")


def tokenize_sql(sql: str, include_whitespace: bool = False, include_comments: bool = False) -> list[Token]:
    """Tokenize SQL text into a list of Tokens with accurate line/column metadata."""
    tokens: list[Token] = []
    n = len(sql)
    i = 0
    line = 1
    col = 1

    def advance(count: int = 1) -> str:
        nonlocal i, line, col
        chunk = sql[i : i + count]
        for ch in chunk:
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1
        i += count
        return chunk

    while i < n:
        start_i, start_line, start_col = i, line, col
        ch = sql[i]

        # Whitespace
        if ch.isspace():
            while i < n and sql[i].isspace():
                advance()
            if include_whitespace:
                tokens.append(Token(TokenType.WHITESPACE, sql[start_i:i], start_line, start_col, start_i, i))
            continue

        # Single-line comment -- ...
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                advance()
            if include_comments:
                tokens.append(Token(TokenType.COMMENT, sql[start_i:i], start_line, start_col, start_i, i))
            continue

        # Block comment /* ... */ or Optimizer Hint /*+ ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            is_hint = i + 2 < n and sql[i + 2] == "+"
            advance(2)
            closed = False
            while i < n:
                if sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    advance(2)
                    closed = True
                    break
                advance()
            tok_val = sql[start_i:i]
            if not closed:
                tokens.append(Token(TokenType.UNKNOWN, tok_val, start_line, start_col, start_i, i))
            elif is_hint:
                tokens.append(Token(TokenType.HINT, tok_val, start_line, start_col, start_i, i))
            elif include_comments:
                tokens.append(Token(TokenType.COMMENT, tok_val, start_line, start_col, start_i, i))
            continue

        # Single-quoted string literal (including N'...' national strings)
        if ch == "'" or (ch in ("N", "n") and i + 1 < n and sql[i + 1] == "'"):
            if ch in ("N", "n"):
                advance()
            advance()  # opening quote
            closed = False
            while i < n:
                if sql[i] == "'":
                    advance()
                    if i < n and sql[i] == "'":
                        advance()  # escaped ''
                        continue
                    closed = True
                    break
                if sql[i] == "\\" and i + 1 < n:
                    advance(2)
                    continue
                advance()
            tok_type = TokenType.STRING if closed else TokenType.UNKNOWN
            tokens.append(Token(tok_type, sql[start_i:i], start_line, start_col, start_i, i))
            continue

        # Quoted identifiers: "ident", [ident], `ident`
        if ch in ('"', "[", "`"):
            close_ch = "]" if ch == "[" else ch
            advance()
            closed = False
            while i < n:
                if sql[i] == close_ch:
                    advance()
                    if close_ch != "]" and i < n and sql[i] == close_ch:
                        advance()
                        continue
                    closed = True
                    break
                advance()
            tok_type = TokenType.QUOTED_IDENT if closed else TokenType.UNKNOWN
            tokens.append(Token(tok_type, sql[start_i:i], start_line, start_col, start_i, i))
            continue

        # Bind parameters: @var, :param, ?
        if ch == "?":
            advance()
            tokens.append(Token(TokenType.PARAM, "?", start_line, start_col, start_i, i))
            continue
        if ch in ("@", ":") and i + 1 < n and (sql[i + 1].isalpha() or sql[i + 1] in ("_", "@")):
            advance()
            while i < n and (sql[i].isalnum() or sql[i] in ("_", "$", "@")):
                advance()
            tokens.append(Token(TokenType.PARAM, sql[start_i:i], start_line, start_col, start_i, i))
            continue

        # Numbers
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            has_dot = ch == "."
            advance()
            while i < n and (sql[i].isdigit() or (sql[i] == "." and not has_dot)):
                if sql[i] == ".":
                    has_dot = True
                advance()
            if i < n and sql[i] in ("e", "E"):
                advance()
                if i < n and sql[i] in ("+", "-"):
                    advance()
                while i < n and sql[i].isdigit():
                    advance()
            tokens.append(Token(TokenType.NUMBER, sql[start_i:i], start_line, start_col, start_i, i))
            continue

        # Identifiers & Keywords
        if ch.isalpha() or ch in ("_", "$", "#"):
            while i < n and (sql[i].isalnum() or sql[i] in ("_", "$", "#")):
                advance()
            val = sql[start_i:i]
            tok_type = TokenType.KEYWORD if val.upper() in SQL_KEYWORDS else TokenType.IDENTIFIER
            tokens.append(Token(tok_type, val, start_line, start_col, start_i, i))
            continue

        # Multi-character operators (must check '(+)' before '(')
        matched_multi = None
        for op in MULTI_CHAR_OPS:
            if sql.startswith(op, i):
                matched_multi = op
                break
        if matched_multi:
            advance(len(matched_multi))
            tokens.append(Token(TokenType.OPERATOR, matched_multi, start_line, start_col, start_i, i))
            continue

        # Single-character operators
        if ch in SINGLE_CHAR_OPS:
            advance()
            tokens.append(Token(TokenType.OPERATOR, ch, start_line, start_col, start_i, i))
            continue

        # Punctuation
        if ch in PUNCTUATION_CHARS:
            advance()
            tokens.append(Token(TokenType.PUNCTUATION, ch, start_line, start_col, start_i, i))
            continue

        # Fallback unknown char
        advance()
        tokens.append(Token(TokenType.UNKNOWN, ch, start_line, start_col, start_i, i))

    return tokens


def strip_identifier_quotes(ident: str) -> str:
    if len(ident) >= 2:
        if (ident[0] == '"' and ident[-1] == '"') or (ident[0] == "`" and ident[-1] == "`"):
            return ident[1:-1]
        if ident[0] == "[" and ident[-1] == "]":
            return ident[1:-1]
    return ident


def split_statements(sql: str) -> list[str]:
    """Split a SQL script into individual statements respecting strings, comments, and MSSQL GO."""
    tokens = tokenize_sql(sql, include_whitespace=True, include_comments=True)
    statements: list[str] = []
    buf: list[str] = []
    for tok in tokens:
        if tok.type == TokenType.PUNCTUATION and tok.value == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        elif tok.type == TokenType.KEYWORD and tok.upper == "GO" and (not buf or buf[-1].endswith("\n")):
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(tok.value)
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements
