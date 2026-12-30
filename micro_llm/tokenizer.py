"""SQL-Specialized Compact Tokenizer with Dialect Control Tokens and Lossless ASCII Fallback."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|dialect:oracle|>",
    "<|dialect:teradata|>",
    "<|dialect:mssql|>",
    "<|dialect:mysql|>",
    "<|dialect:sqlite|>",
    "<|task:understand|>",
    "<|task:review|>",
    "<|task:optimize|>",
    "<|task:generate|>",
    "<|task:translate|>",
    "<|in|>",
    "<|out|>",
    "<|schema|>",
    "<|sep|>",
    "<|task:validate|>",
)

CURATED_SQL_VOCAB: tuple[str, ...] = (
    # Core SQL keywords (with leading space variants for compact encoding)
    "SELECT", " SELECT", "FROM", " FROM", "WHERE", " WHERE", "AND", " AND", "OR", " OR",
    "NOT", " NOT", "IN", " IN", "EXISTS", " EXISTS", "BETWEEN", " BETWEEN", "LIKE", " LIKE",
    "IS", " IS", "NULL", " NULL", "AS", " AS", "ON", " ON", "USING", " USING",
    "JOIN", " JOIN", "INNER", " INNER", "LEFT", " LEFT", "RIGHT", " RIGHT", "FULL", " FULL",
    "OUTER", " OUTER", "CROSS", " CROSS", "GROUP", " GROUP", "BY", " BY", "HAVING", " HAVING",
    "ORDER", " ORDER", "ASC", " ASC", "DESC", " DESC", "DISTINCT", " DISTINCT",
    "UNION", " UNION", "ALL", " ALL", "EXCEPT", " EXCEPT", "INTERSECT", " INTERSECT", "MINUS", " MINUS",
    "WITH", " WITH", "CASE", " CASE", "WHEN", " WHEN", "THEN", " THEN", "ELSE", " ELSE", "END", " END",
    "INSERT", "INTO", " INTO", "VALUES", " VALUES", "UPDATE", "SET", " SET", "DELETE", "MERGE",
    "CREATE", "TABLE", " TABLE", "INDEX", " INDEX", "VIEW", "ALTER", "DROP", "TRUNCATE",
    "OVER", " OVER", "PARTITION", " PARTITION", "ROWS", " ROWS", "ONLY", " ONLY",
    "FETCH", " FETCH", "FIRST", " FIRST", "NEXT", " NEXT", "OFFSET", " OFFSET", "LIMIT", " LIMIT",
    # Oracle specific
    "ROWNUM", " ROWNUM", "DUAL", " DUAL", "SYSDATE", " SYSDATE", "SYSTIMESTAMP",
    "NVL", " NVL", "NVL2", "DECODE", "TO_DATE", " TO_DATE", "TO_CHAR", "LISTAGG",
    "TRUNC", " TRUNC", "VARCHAR2", "NUMBER", "CONNECT", "PRIOR", "(+)", "/*+", "*/",
    # Teradata specific
    "SEL", "QUALIFY", " QUALIFY", "LOCKING", "ROW", " ROW", "FOR", " FOR", "ACCESS", " ACCESS",
    "VOLATILE", "MULTISET", "PRIMARY", " PRIMARY", "SAMPLE", "COLLECT", "STATISTICS",
    "ZEROIFNULL", "NULLIFZERO", "CURRENT_DATE", "CURRENT_TIMESTAMP",
    # MSSQL specific
    "TOP", " TOP", "NOLOCK", " NOLOCK", "ISNULL", " ISNULL", "GETDATE", "SYSDATETIME",
    "DATEADD", "DATEDIFF", "STRING_AGG", "APPLY", "OPTION", "RECOMPILE", "MAXDOP",
    "NVARCHAR", "DATETIME2", "TRY_CAST", "TRY_CONVERT", "CONVERT",
    # MySQL specific
    "IFNULL", " IFNULL", "NOW", "CURDATE", "DATE_FORMAT", "GROUP_CONCAT", "AUTO_INCREMENT",
    # Common functions & aggregates
    "COUNT", " COUNT", "SUM", " SUM", "AVG", " AVG", "MIN", " MIN", "MAX", " MAX",
    "COALESCE", " COALESCE", "CAST", " CAST", "NULLIF", "YEAR", " YEAR", "MONTH", "DAY",
    "ROW_NUMBER", " ROW_NUMBER", "RANK", "DENSE_RANK", "LAG", "LEAD", "UPPER", "LOWER",
    "DATE", " DATE", "INTEGER", "DECIMAL", "VARCHAR", "INT",
    # Multi-char operators & patterns
    " = ", " <> ", " != ", " <= ", " >= ", " < ", " > ", ", ", " (", ") ", "()", ".*",
    " = '", "' ", "'\n", "\n  ", "\n", "  ", "    ", "01-01", "2024", "2025", "2026",
    # Common enterprise SQL identifiers & review/explanation words
    "customer", "customers", "order", "orders", "product", "products", "employee", "employees",
    "department", "departments", "account", "accounts", "transaction", "transactions", "item", "items",
    "_id", "_date", "_amount", "_name", "_status", "_type", "_pct", "_at",
    "total", "amount", "region", "status", "category", "segment", "salary", "balance", "price", "quantity",
    "oracle", "teradata", "mssql", "mysql", "sqlite", "query", "table", "column", "columns",
    "index", "filter", "filters", "filters ", "join", "joins", "aggregate", "aggregates", "sort", "sorts",
    "window", "function", "predicate", "sargable", "non-sargable", "avoid", "replace", "rewrite",
    "performance", "risk", "warning", "clean", "optimized", "score", "high", "medium", "low",
    "rows", "top", "latest", "recent", "revenue", "sales", "active", "completed", "pending",
    " the ", " to ", " of ", " by ", " in ", " on ", " for ", " with ", " from ", " and ", " or ",
    " is ", " are ", " as ", " uses ", " using ", " returns ", " selects ", " groups ", " orders ",
)


_SPECIAL_RE = re.compile("|".join(re.escape(tok) for tok in sorted(SPECIAL_TOKENS, key=len, reverse=True)))


class _TrieNode:
    __slots__ = ("children", "token_id")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.token_id: int | None = None


class MicroSQLTokenizer:
    """Compact deterministic longest-match SQL subword tokenizer with lossless ASCII fallback."""

    def __init__(self, vocab: list[str] | None = None) -> None:
        if vocab is None:
            vocab = self._build_base_vocab()
        self.id_to_token: list[str] = list(vocab)
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        self._special_set: set[str] = {tok for tok in SPECIAL_TOKENS if tok in self.token_to_id}
        self._root = _TrieNode()
        self._rebuild_trie()

    @staticmethod
    def _build_base_vocab() -> list[str]:
        vocab: list[str] = []
        seen: set[str] = set()

        def add(tok: str) -> None:
            if tok not in seen:
                seen.add(tok)
                vocab.append(tok)

        for tok in SPECIAL_TOKENS:
            add(tok)
        # Single-character lossless ASCII fallback
        for ch in ("\n", "\t", "\r"):
            add(ch)
        for code in range(32, 127):
            add(chr(code))
        for tok in CURATED_SQL_VOCAB:
            add(tok)
        return vocab

    def _rebuild_trie(self) -> None:
        root = _TrieNode()
        for idx, tok in enumerate(self.id_to_token):
            node = root
            for ch in tok:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _TrieNode()
                    node.children[ch] = nxt
                node = nxt
            node.token_id = idx
        self._root = root

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<|eos|>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<|unk|>"]

    def train_from_texts(self, texts: Iterable[str], target_vocab_size: int = 2560) -> None:
        """Expand the base SQL vocabulary using fast indexed BPE subword merges up to target_vocab_size."""
        vocab = self._build_base_vocab()
        seen = set(vocab)

        # Split out special control tokens first so punctuation/BPE merges never touch '<|' or '|>'.
        # Do NOT attach leading spaces to BPE tokens so schema identifiers like '<|schema|>tbl(col)'
        # share exact token IDs with SQL identifiers like 'FROM tbl' and 'SELECT col'.
        word_re = re.compile(r"[A-Za-z0-9_]{2,24}")
        word_freqs: Counter[str] = Counter()
        for text in texts:
            for segment in _SPECIAL_RE.split(text):
                if not segment:
                    continue
                for w in word_re.findall(segment):
                    if w not in seen:
                        word_freqs[w] += 1

        # Build indexed BPE state: word_id -> (freq, symbol_list) and pair -> {word_ids} + pair_counts
        words_list: list[str] = list(word_freqs.keys())
        freqs_list: list[int] = [word_freqs[w] for w in words_list]
        syms_list: list[list[str]] = [list(w) for w in words_list]

        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_words: dict[tuple[str, str], set[int]] = {}
        for wid, syms in enumerate(syms_list):
            freq = freqs_list[wid]
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                if len(p[0]) + len(p[1]) <= 8:
                    pair_counts[p] += freq
                    s = pair_words.get(p)
                    if s is None:
                        pair_words[p] = {wid}
                    else:
                        s.add(wid)

        while len(vocab) < target_vocab_size and pair_counts:
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            p0, p1 = best_pair
            merged = p0 + p1
            if len(merged) <= 8 and merged not in seen and "<|" not in merged and "|>" not in merged:
                seen.add(merged)
                vocab.append(merged)

            affected = list(pair_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for wid in affected:
                syms = syms_list[wid]
                if len(syms) < 2:
                    continue
                freq = freqs_list[wid]
                # Remove old pair contributions for this word
                for i in range(len(syms) - 1):
                    op = (syms[i], syms[i + 1])
                    if op in pair_counts:
                        pair_counts[op] -= freq
                        if pair_counts[op] <= 0:
                            del pair_counts[op]
                    pw = pair_words.get(op)
                    if pw is not None:
                        pw.discard(wid)
                        if not pw:
                            del pair_words[op]

                # Apply merge
                new_syms: list[str] = []
                i = 0
                n = len(syms)
                while i < n:
                    if i + 1 < n and syms[i] == p0 and syms[i + 1] == p1:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                syms_list[wid] = new_syms

                # Add new pair contributions for this word
                for i in range(len(new_syms) - 1):
                    np_pair = (new_syms[i], new_syms[i + 1])
                    if len(np_pair[0]) + len(np_pair[1]) <= 8:
                        pair_counts[np_pair] += freq
                        pw = pair_words.get(np_pair)
                        if pw is None:
                            pair_words[np_pair] = {wid}
                        else:
                            pw.add(wid)

        # Pad unused slots if corpus had fewer unique merges (rare)
        extra_idx = 0
        while len(vocab) < target_vocab_size:
            cand = f"<|extra_{extra_idx}|>"
            extra_idx += 1
            if cand not in seen:
                seen.add(cand)
                vocab.append(cand)

        self.id_to_token = vocab[:target_vocab_size]
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        self._special_set = {tok for tok in SPECIAL_TOKENS if tok in self.token_to_id}
        self._rebuild_trie()

    def _encode_plain_segment(self, segment: str, ids: list[int]) -> None:
        n = len(segment)
        i = 0
        root = self._root
        unk = self.unk_id

        while i < n:
            node = root
            best_id: int | None = None
            best_end = i
            j = i
            while j < n:
                nxt = node.children.get(segment[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if node.token_id is not None:
                    best_id = node.token_id
                    best_end = j
            if best_id is not None:
                ids.append(best_id)
                i = best_end
            else:
                ids.append(unk)
                i += 1

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, max_length: int | None = None) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        pos = 0
        for m in _SPECIAL_RE.finditer(text):
            if m.start() > pos:
                self._encode_plain_segment(text[pos : m.start()], ids)
            tok = m.group(0)
            if tok in self._special_set:
                ids.append(self.token_to_id[tok])
            else:
                self._encode_plain_segment(tok, ids)
            pos = m.end()
        if pos < len(text):
            self._encode_plain_segment(text[pos:], ids)

        if add_eos:
            ids.append(self.eos_id)

        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            if add_eos:
                ids[-1] = self.eos_id
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        specials = set(SPECIAL_TOKENS)
        out: list[str] = []
        vsize = len(self.id_to_token)
        for tid in ids:
            if 0 <= tid < vsize:
                tok = self.id_to_token[tid]
                if skip_special_tokens and (tok in specials or tok.startswith("<|extra_")):
                    continue
                out.append(tok)
        return "".join(out)

    def format_prompt(
        self,
        task: str,
        dialect: str,
        user_input: str,
        schema_hint: str = "",
    ) -> str:
        d_tok = f"<|dialect:{dialect.lower()}|>"
        if d_tok not in self.token_to_id:
            d_tok = "<|dialect:mssql|>"
        t_tok = f"<|task:{task.lower()}|>"
        if t_tok not in self.token_to_id:
            t_tok = "<|task:generate|>"
        schema_part = f"<|schema|>{schema_hint}" if schema_hint else ""
        return f"{t_tok}{d_tok}{schema_part}<|in|>{user_input}<|out|>"

    def save(self, path: str | Path) -> None:
        payload = {"version": 1, "vocab_size": len(self.id_to_token), "vocab": self.id_to_token}
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MicroSQLTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=payload["vocab"])
