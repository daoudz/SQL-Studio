"""Context Pack v1: Schema Linking, Join-Graph Expansion, Compression & Enrichment for 256-Token Budgets.

Compiles a large enterprise schema catalog (hundreds of tables, columns, types, PK/FK,
comments, synonyms, partitions, primary indexes, sample values, and business glossary)
into the smallest accurate context pack that fits MicroSQL-LM's 256-token context window.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol


class _TokenizerLike(Protocol):
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, max_length: int | None = None) -> list[int]:
        ...


TYPE_CODE_LEGEND: dict[str, str] = {
    "I": "int",
    "N": "num",
    "S": "str",
    "D": "date",
    "T": "ts",
    "B": "bool",
    "O": "other",
}

DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("total_amount", "net_amount", "sales", "amount", "orders", "invoices"),
    "sales": ("orders", "total_amount", "revenue", "amount", "order_items"),
    "spend": ("total_amount", "amount", "orders", "transactions"),
    "payroll": ("salary", "compensation", "employees", "wage"),
    "salary": ("employees", "payroll", "compensation", "wage"),
    "wage": ("salary", "employees"),
    "staff": ("employees", "employee"),
    "worker": ("employees", "employee"),
    "employee": ("employees", "staff", "hire_date", "salary"),
    "client": ("customers", "customer"),
    "buyer": ("customers", "customer"),
    "customer": ("customers", "client"),
    "dept": ("departments", "department"),
    "department": ("departments", "dept"),
    "acct": ("accounts", "account"),
    "account": ("accounts", "balance"),
    "tx": ("transactions", "txn", "txn_date", "txn_type"),
    "txn": ("transactions", "transaction"),
    "transaction": ("transactions", "txn"),
    "product": ("products", "sku", "item", "merchandise"),
    "item": ("order_items", "products", "sku"),
    "hired": ("hire_date", "employees"),
    "joined": ("hire_date", "created_at", "opened_date"),
    "monthly": ("order_date", "txn_date", "created_at", "date"),
    "order": ("orders", "order_id", "order_date"),
    "location": ("region", "country", "location"),
    "balance": ("accounts", "balance"),
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "from", "with", "that", "this", "what", "which", "where",
        "show", "list", "get", "find", "give", "all", "are", "was", "were", "have",
        "has", "had", "into", "over", "under", "than", "then", "only", "each", "every",
        "per", "top", "first", "last", "most", "least", "high", "highest", "low", "lowest",
        "total", "sum", "avg", "average", "count", "number", "records", "rows", "data",
        "query", "sql", "select", "table", "tables", "column", "columns", "sort", "order",
        "ordered", "sorted", "group", "grouped", "asc", "desc", "ascending", "descending",
        "after", "before", "since", "between", "during", "until", "through",
    }
)


def encode_type_code(data_type: str) -> str:
    """Encode an arbitrary SQL type name into a compact 1-char type code."""
    t = (data_type or "").strip().upper()
    base = re.split(r"[\s(]", t, maxsplit=1)[0]
    if base in {"INT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "BYTEINT", "PLS_INTEGER", "INT4", "INT8", "I", "I1", "I2", "I4", "I8"}:
        return "I"
    if base in {"NUMBER", "NUMERIC", "DECIMAL", "DEC", "FLOAT", "DOUBLE", "REAL", "MONEY", "SMALLMONEY", "BINARY_FLOAT", "BINARY_DOUBLE", "D", "F", "N"}:
        if base == "D" and t == "DATE":
            return "D"
        if "(0)" in t or re.match(r"^NUMBER\(\d+,0\)$", t):
            return "I"
        return "N"
    if base in {"DATE", "DA"}:
        return "D"
    if base in {"TIMESTAMP", "DATETIME", "DATETIME2", "SMALLDATETIME", "DATETIMEOFFSET", "TIME", "TS", "TZ"}:
        return "T"
    if base in {"BOOL", "BOOLEAN", "BIT"}:
        return "B"
    if base in {"VARCHAR", "VARCHAR2", "NVARCHAR", "NVARCHAR2", "CHAR", "NCHAR", "TEXT", "CLOB", "NCLOB", "STRING", "CV", "CF", "LONG"}:
        return "S"
    return "O"


def format_row_count_magnitude(row_count: int | None) -> str:
    """Format row count as a compact magnitude token (e.g. ~500, ~12K, ~3.4M, ~1.2B)."""
    if row_count is None or row_count < 0:
        return ""
    if row_count >= 1_000_000_000:
        return f"~{row_count / 1_000_000_000:.1f}B".replace(".0B", "B")
    if row_count >= 1_000_000:
        return f"~{row_count / 1_000_000:.1f}M".replace(".0M", "M")
    if row_count >= 1_000:
        return f"~{row_count / 1_000:.1f}K".replace(".0K", "K")
    return f"~{row_count}"


def _tokenize_text(text: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return [w for w in re.findall(r"[a-z0-9_]+", spaced.lower()) if len(w) >= 2]


def _stem_words(words: list[str] | set[str]) -> set[str]:
    out: set[str] = set()
    for w in words:
        out.add(w)
        if "_" in w:
            for part in w.split("_"):
                if len(part) >= 2:
                    out.add(part)
        if w.endswith("ies") and len(w) > 4:
            out.add(w[:-3] + "y")
        elif w.endswith("es") and len(w) > 4:
            out.add(w[:-2])
        elif w.endswith("s") and len(w) > 3:
            out.add(w[:-1])
    return out


def estimate_token_count(text: str, tokenizer: _TokenizerLike | None = None) -> int:
    """Count exact tokens via MicroSQLTokenizer when available, else use a conservative SQL-aware estimator."""
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_bos=False, add_eos=False))
    # Conservative subword/punctuation estimator matching SQL trie tokenizer granularity
    chunks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", text)
    total = 0
    for c in chunks:
        if len(c) <= 6:
            total += 1
        else:
            total += max(1, (len(c) + 4) // 5)
    return total


@dataclass
class ColumnMeta:
    name: str
    data_type: str = "VARCHAR"
    is_pk: bool = False
    is_fk: bool = False
    fk_target: str | None = None  # "target_table.target_col"
    comment: str = ""
    sample_values: tuple[str, ...] = ()
    is_partition_key: bool = False
    is_primary_index: bool = False
    nullable: bool = True
    distinct_count: int | None = None

    @property
    def type_code(self) -> str:
        return encode_type_code(self.data_type)


@dataclass
class ForeignKeyEdge:
    from_table: str
    from_column: str
    to_table: str
    to_column: str


@dataclass
class TableMeta:
    name: str
    columns: list[ColumnMeta]
    schema: str | None = None
    comment: str = ""
    row_count: int | None = None
    partition_columns: list[str] = field(default_factory=list)
    primary_index: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    db_link: str | None = None
    stats_fresh: bool | None = None
    tags: list[str] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema else self.name

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def get_column(self, col_name: str) -> ColumnMeta | None:
        cl = col_name.lower()
        for c in self.columns:
            if c.name.lower() == cl:
                return c
        return None


@dataclass
class SchemaCatalog:
    """Full enterprise schema catalog supporting rich metadata, FK graph, and business glossary."""

    tables: dict[str, TableMeta] = field(default_factory=dict)
    foreign_keys: list[ForeignKeyEdge] = field(default_factory=list)
    glossary: dict[str, str] = field(default_factory=dict)
    dialect: str | None = None

    @classmethod
    def from_dict(
        cls,
        schema_tables: dict[str, list[str]],
        *,
        foreign_keys: list[ForeignKeyEdge] | None = None,
        glossary: dict[str, str] | None = None,
        dialect: str | None = None,
    ) -> SchemaCatalog:
        tables: dict[str, TableMeta] = {}
        inferred_fks: list[ForeignKeyEdge] = list(foreign_keys or [])
        pk_owner: dict[str, str] = {}

        # First pass: infer basic types and primary keys
        for raw_name, cols in schema_tables.items():
            if "." in raw_name:
                sch, short = raw_name.rsplit(".", 1)
            else:
                sch, short = None, raw_name
            stem = short[:-1].lower() if short.lower().endswith("s") and len(short) > 3 else short.lower()
            col_metas: list[ColumnMeta] = []
            for idx, cname in enumerate(cols):
                cl = cname.lower()
                if cl.endswith("_date") or cl == "date" or cl.endswith("_dt"):
                    dtype = "DATE"
                elif cl.endswith("_at") or "timestamp" in cl or "time" in cl:
                    dtype = "TIMESTAMP"
                elif cl.endswith("_id") or cl == "id" or cl in ("quantity", "qty", "count"):
                    dtype = "INTEGER"
                elif any(k in cl for k in ("amount", "salary", "balance", "price", "cost", "pct", "rate", "revenue")):
                    dtype = "DECIMAL"
                elif cl.startswith(("is_", "has_")) or cl == "active":
                    dtype = "BOOLEAN"
                else:
                    dtype = "VARCHAR"
                is_pk = (idx == 0 and (cl == "id" or cl == f"{stem}_id" or cl.endswith("_id")))
                if is_pk:
                    pk_owner[cl] = raw_name
                col_metas.append(ColumnMeta(name=cname, data_type=dtype, is_pk=is_pk))
            tables[raw_name] = TableMeta(name=short, schema=sch, columns=col_metas)

        # Second pass: infer FKs if none supplied explicitly
        if not inferred_fks:
            for tbl_key, tmeta in tables.items():
                for c in tmeta.columns:
                    cl = c.name.lower()
                    if not c.is_pk and cl in pk_owner and pk_owner[cl] != tbl_key:
                        c.is_fk = True
                        c.fk_target = f"{pk_owner[cl]}.{c.name}"
                        inferred_fks.append(
                            ForeignKeyEdge(
                                from_table=tbl_key,
                                from_column=c.name,
                                to_table=pk_owner[cl],
                                to_column=c.name,
                            )
                        )

        return cls(tables=tables, foreign_keys=inferred_fks, glossary=dict(glossary or {}), dialect=dialect)

    def to_schema_tables(self, table_keys: list[str] | None = None) -> dict[str, list[str]]:
        keys = table_keys if table_keys is not None else list(self.tables.keys())
        return {k: self.tables[k].column_names() for k in keys if k in self.tables}

    def resolve_table_key(self, name: str) -> str | None:
        if name in self.tables:
            return name
        nl = name.lower()
        for k, t in self.tables.items():
            if k.lower() == nl or t.name.lower() == nl or t.full_name.lower() == nl:
                return k
            if any(s.lower() == nl for s in t.synonyms):
                return k
        return None


@dataclass
class ContextPack:
    """Compact context pack compiled to fit inside MicroSQL-LM's 256-token budget."""

    question: str
    compact_text: str
    schema_tables: dict[str, list[str]]
    selected_tables: list[str]
    bridge_tables: list[str]
    table_aliases: dict[str, str]
    join_paths: list[str]
    matched_glossary: dict[str, str]
    type_legend: dict[str, str]
    token_count: int
    token_budget: int
    total_catalog_tables: int
    dropped_tables_count: int
    dropped_columns_count: int
    link_scores: dict[str, float]
    link_margin: float
    ambiguous_candidates: list[str]
    report: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "compact_text": self.compact_text,
            "schema_tables": self.schema_tables,
            "selected_tables": self.selected_tables,
            "bridge_tables": self.bridge_tables,
            "table_aliases": self.table_aliases,
            "join_paths": self.join_paths,
            "matched_glossary": self.matched_glossary,
            "type_legend": self.type_legend,
            "token_count": self.token_count,
            "token_budget": self.token_budget,
            "total_catalog_tables": self.total_catalog_tables,
            "dropped_tables_count": self.dropped_tables_count,
            "dropped_columns_count": self.dropped_columns_count,
            "link_scores": self.link_scores,
            "link_margin": self.link_margin,
            "ambiguous_candidates": self.ambiguous_candidates,
            "report": self.report,
        }


def _assign_short_aliases(table_keys: list[str], catalog: SchemaCatalog) -> dict[str, str]:
    """Assign deterministic shortest unique SQL aliases (e.g. orders->o, order_items->oi)."""
    used: set[str] = set()
    aliases: dict[str, str] = {}
    for tk in table_keys:
        short = catalog.tables[tk].name.lower()
        parts = [p for p in short.split("_") if p]
        candidates: list[str] = []
        if len(parts) >= 2:
            candidates.append("".join(p[0] for p in parts))
        if parts:
            candidates.append(parts[0][0])
            candidates.append(parts[0][:2])
            candidates.append(parts[0][:3])
        chosen = None
        for cand in candidates:
            if cand and cand not in used and cand not in {"as", "in", "on", "or", "by", "is", "to", "no"}:
                chosen = cand
                break
        if chosen is None:
            idx = 1
            base = parts[0][0] if parts else "t"
            while f"{base}{idx}" in used:
                idx += 1
            chosen = f"{base}{idx}"
        used.add(chosen)
        aliases[tk] = chosen
    return aliases


def _build_fk_graph(catalog: SchemaCatalog) -> dict[str, list[tuple[str, ForeignKeyEdge]]]:
    """Build undirected adjacency list of FK relationships across catalog tables."""
    adj: dict[str, list[tuple[str, ForeignKeyEdge]]] = {k: [] for k in catalog.tables}

    def _add_edge(edge: ForeignKeyEdge) -> None:
        src = catalog.resolve_table_key(edge.from_table)
        dst = catalog.resolve_table_key(edge.to_table)
        if not src or not dst or src == dst:
            return
        norm_edge = ForeignKeyEdge(src, edge.from_column, dst, edge.to_column)
        adj[src].append((dst, norm_edge))
        adj[dst].append((src, norm_edge))

    for edge in catalog.foreign_keys:
        _add_edge(edge)

    # Also honor inline ColumnMeta.fk_target if not already in foreign_keys
    seen_pairs: set[tuple[str, str, str, str]] = {
        (e.from_table.lower(), e.from_column.lower(), e.to_table.lower(), e.to_column.lower())
        for e in catalog.foreign_keys
    }
    for tk, tmeta in catalog.tables.items():
        for col in tmeta.columns:
            if col.fk_target and "." in col.fk_target:
                tgt_tbl, tgt_col = col.fk_target.rsplit(".", 1)
                resolved_tgt = catalog.resolve_table_key(tgt_tbl)
                if resolved_tgt:
                    sig = (tk.lower(), col.name.lower(), resolved_tgt.lower(), tgt_col.lower())
                    if sig not in seen_pairs:
                        seen_pairs.add(sig)
                        _add_edge(ForeignKeyEdge(tk, col.name, resolved_tgt, tgt_col))
    return adj


def _shortest_fk_path(
    adj: dict[str, list[tuple[str, ForeignKeyEdge]]],
    start: str,
    goal: str,
    max_hops: int = 3,
) -> tuple[list[str], list[ForeignKeyEdge]] | None:
    """BFS shortest path in FK graph between two tables (returns node list and edge list)."""
    if start == goal:
        return [start], []
    q: deque[tuple[str, list[str], list[ForeignKeyEdge]]] = deque([(start, [start], [])])
    visited: set[str] = {start}
    while q:
        cur, nodes, edges = q.popleft()
        if len(edges) >= max_hops:
            continue
        for nxt, edge in adj.get(cur, []):
            if nxt in visited:
                continue
            new_nodes = nodes + [nxt]
            new_edges = edges + [edge]
            if nxt == goal:
                return new_nodes, new_edges
            visited.add(nxt)
            q.append((nxt, new_nodes, new_edges))
    return None


def _score_catalog(
    question: str,
    catalog: SchemaCatalog,
    extra_synonyms: dict[str, tuple[str, ...]] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, str]]:
    """Score every table and column in catalog against the user question using lexical + synonym + glossary + sample matches."""
    q_lower = (question or "").lower()
    raw_words = _tokenize_text(q_lower)
    q_words = [w for w in raw_words if w not in _STOP_WORDS]
    q_stems = _stem_words(q_words)

    # Expand synonyms from built-in dictionary + caller overrides
    syn_map: dict[str, tuple[str, ...]] = dict(DEFAULT_SYNONYMS)
    if extra_synonyms:
        for k, vals in extra_synonyms.items():
            syn_map[k.lower()] = tuple(v.lower() for v in vals)

    expanded_terms: set[str] = set()
    for w in list(q_stems):
        for target in syn_map.get(w, ()):
            expanded_terms.add(target.lower())

    # Match business glossary entries whose term appears in the question
    matched_glossary: dict[str, str] = {}
    glossary_tokens: set[str] = set()
    for term, definition in catalog.glossary.items():
        tl = term.lower().strip()
        if not tl:
            continue
        if re.search(rf"\b{re.escape(tl)}\b", q_lower):
            matched_glossary[term] = definition
            glossary_tokens.update(_stem_words(_tokenize_text(definition)))

    # Precompute column frequency so unique columns carry much more signal than generic `status`/`id`
    col_freq: dict[str, int] = {}
    for tmeta in catalog.tables.values():
        for c in tmeta.columns:
            cl = c.name.lower()
            col_freq[cl] = col_freq.get(cl, 0) + 1

    table_scores: dict[str, float] = {}
    col_scores: dict[str, dict[str, float]] = {}

    for tk, tmeta in catalog.tables.items():
        t_score = 0.0
        c_map: dict[str, float] = {}
        short = tmeta.name.lower()
        t_stem = short[:-1] if short.endswith("s") and len(short) > 3 else short
        t_parts = [p for p in short.split("_") if len(p) >= 2 and p not in _STOP_WORDS]
        t_part_stems = _stem_words(t_parts)

        # Direct table name / stem / synonym match
        if re.search(rf"\b{re.escape(short)}\b", q_lower):
            t_score += 24.0
        elif len(t_stem) >= 3 and re.search(rf"\b{re.escape(t_stem)}\b", q_lower):
            t_score += 18.0
        elif short in expanded_terms or t_stem in expanded_terms:
            t_score += 13.0
        elif t_parts and all(p in q_stems for p in t_parts):
            t_score += 16.0
        elif t_part_stems & q_stems:
            overlap = len(t_part_stems & q_stems)
            t_score += min(10.0, 5.0 * overlap)

        # Table synonyms (e.g., Oracle ALL_SYNONYMS)
        for syn in tmeta.synonyms:
            sl = syn.lower()
            if re.search(rf"\b{re.escape(sl)}\b", q_lower):
                t_score += 20.0
                break

        # Table comment overlap
        if tmeta.comment:
            comm_stems = _stem_words([w for w in _tokenize_text(tmeta.comment) if w not in _STOP_WORDS])
            comm_overlap = len(comm_stems & q_stems)
            if comm_overlap:
                t_score += min(8.0, 2.5 * comm_overlap)

        # Glossary reference to table
        if short in glossary_tokens or t_stem in glossary_tokens:
            t_score += 12.0

        # Score each column
        for col in tmeta.columns:
            cl = col.name.lower()
            spaced = cl.replace("_", " ")
            c_score = 0.0
            uniqueness = 1.0 if col_freq.get(cl, 1) == 1 else (0.55 if col_freq.get(cl, 1) <= 3 else 0.25)

            if re.search(rf"\b{re.escape(cl)}\b", q_lower):
                c_score += 14.0 * uniqueness
            elif "_" in cl and len(spaced) >= 5 and re.search(rf"\b{re.escape(spaced)}\b", q_lower):
                c_score += 12.0 * uniqueness
            elif cl in expanded_terms:
                c_score += 8.5 * uniqueness
            else:
                c_parts = _stem_words([p for p in cl.split("_") if len(p) >= 2 and p not in _STOP_WORDS])
                if c_parts & q_stems:
                    c_score += 4.5 * len(c_parts & q_stems) * uniqueness

            # Sample values match (e.g., "COMPLETED", "EMEA" in prompt)
            for sv in col.sample_values:
                svl = str(sv).strip().lower()
                if len(svl) >= 2 and re.search(rf"\b{re.escape(svl)}\b", q_lower):
                    c_score += 8.0 * uniqueness
                    break

            # Column comment overlap
            if col.comment:
                cc_stems = _stem_words([w for w in _tokenize_text(col.comment) if w not in _STOP_WORDS])
                if cc_stems & q_stems:
                    c_score += min(5.0, 2.0 * len(cc_stems & q_stems)) * uniqueness

            # Glossary reference to column
            if cl in glossary_tokens:
                c_score += 7.0 * uniqueness

            c_map[col.name] = round(c_score, 3)
            if c_score >= 4.0:
                t_score += min(10.0, c_score * 0.65)

        table_scores[tk] = round(t_score, 3)
        col_scores[tk] = c_map

    return table_scores, col_scores, matched_glossary


def _select_seed_tables(
    table_scores: dict[str, float],
    max_seed_tables: int = 4,
    min_score: float = 5.0,
) -> tuple[list[str], float, list[str]]:
    """Select relevant seed tables and compute normalized schema-link margin & ambiguity list."""
    ranked = sorted(table_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    positive = [(t, s) for t, s in ranked if s >= min_score]

    if not positive:
        # No table met threshold — report zero margin and top ambiguous candidates
        ambiguous = [t for t, _ in ranked[:3]]
        return [], 0.0, ambiguous

    top_score = positive[0][1]
    selected: list[str] = []
    # Keep tables with strong absolute score or within 40% of top score (up to max_seed_tables)
    cutoff = max(min_score, top_score * 0.38)
    for tbl, sc in positive:
        if len(selected) >= max_seed_tables:
            break
        if sc >= cutoff:
            selected.append(tbl)

    # Compute link margin: compares selected set vs the first UNSELECTED table
    unselected = [(t, s) for t, s in ranked if t not in selected]
    next_unselected = unselected[0][1] if unselected else 0.0
    if top_score <= 0:
        margin = 0.0
    else:
        margin = round(max(0.0, min(1.0, (top_score - next_unselected) / max(top_score, 12.0))), 4)

    # Ambiguous candidates: unselected tables very close to the lowest selected table
    lowest_sel = table_scores[selected[-1]]
    ambiguous = [t for t, s in unselected[:3] if s >= max(min_score, lowest_sel * 0.85)]
    return selected, margin, ambiguous


_IMPLICIT_STATUS_RE = re.compile(
    r"\b(?:completed|active|inactive|pending|cancelled|canceled|closed|posted|open|shipped|paid)\b",
    re.IGNORECASE,
)
_IMPLICIT_REGION_RE = re.compile(
    r"\b(?:emea|apac|latam)\b|\bNA\b|\b(?:in\s+na|na\s+region)\b",
)
_IMPLICIT_TEMPORAL_RE = re.compile(
    r"\b(?:19\d{2}|20\d{2}|\d{4}-\d{2}-\d{2}|after|before|since|between|monthly|month|latest|recent|hired|opened)\b",
    re.IGNORECASE,
)
_IMPLICIT_METRIC_RE = re.compile(
    r"\b(?:revenue|sales|total|sum|avg|average|amount|balance|salary|payroll|reconcil\w*|merge|top|highest|lowest|price|cost|spend|gmv)\b",
    re.IGNORECASE,
)
_METRIC_COL_NAMES: tuple[str, ...] = (
    "total_amount", "net_amount", "amount", "balance", "salary",
    "revenue", "list_price", "unit_price", "unit_cost", "freight_cost", "quantity",
)


def _select_columns_for_table(
    tmeta: TableMeta,
    col_scores: dict[str, float],
    join_cols: set[str],
    max_cols: int,
    question: str = "",
) -> list[ColumnMeta]:
    """Keep PKs, join keys, partition/PI keys, implicit filter/metric/date cols, and highest-scoring columns."""
    scored: list[tuple[float, int, ColumnMeta]] = []
    part_lower = {p.lower() for p in tmeta.partition_columns}
    pi_lower = {p.lower() for p in tmeta.primary_index}
    join_lower = {j.lower() for j in join_cols}

    q = question or ""
    wants_status = bool(_IMPLICIT_STATUS_RE.search(q))
    wants_region = bool(_IMPLICIT_REGION_RE.search(q)) or bool(re.search(r"\b(?:emea|apac|latam)\b", q, re.IGNORECASE))
    wants_temporal = bool(_IMPLICIT_TEMPORAL_RE.search(q))
    wants_metric = bool(_IMPLICIT_METRIC_RE.search(q))

    for idx, col in enumerate(tmeta.columns):
        cl = col.name.lower()
        prio = col_scores.get(col.name, 0.0)
        if cl in join_lower:
            prio += 100.0
        if col.is_pk:
            prio += 40.0
        if col.is_partition_key or cl in part_lower:
            prio += 25.0
        if col.is_primary_index or cl in pi_lower:
            prio += 25.0
        if wants_status and "status" in cl:
            prio += 18.0
        if wants_region and "region" in cl:
            prio += 18.0
        if wants_temporal and (col.type_code in ("D", "T") or any(k in cl for k in ("date", "created_at", "time"))):
            prio += 16.0
        if wants_metric and any(m in cl for m in _METRIC_COL_NAMES):
            prio += 15.0
        if col.is_fk:
            prio += 12.0
        if col.sample_values:
            prio += 4.0
        scored.append((prio, idx, col))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = scored[:max_cols]
    # Restore original table column order for readability
    chosen.sort(key=lambda x: x[1])
    return [c for _, _, c in chosen]


def _render_compact_pack(
    table_keys: list[str],
    catalog: SchemaCatalog,
    aliases: dict[str, str],
    kept_columns: dict[str, list[ColumnMeta]],
    join_edges: list[ForeignKeyEdge],
    matched_glossary: dict[str, str],
    *,
    include_samples: bool = True,
    max_samples: int = 3,
    include_glossary: bool = True,
    include_enrichments: bool = True,
    include_legend: bool = True,
) -> tuple[str, dict[str, str], list[str]]:
    """Render the compact schema representation, used type legend, and human-readable join paths."""
    used_codes: set[str] = set()
    table_chunks: list[str] = []

    for tk in table_keys:
        tmeta = catalog.tables[tk]
        alias = aliases[tk]
        cols = kept_columns.get(tk, [])
        col_parts: list[str] = []
        for c in cols:
            code = c.type_code
            used_codes.add(code)
            piece = f"{c.name}:{code}"
            if include_samples and c.sample_values:
                vals = ",".join(str(v) for v in c.sample_values[:max_samples])
                piece += f"[{vals}]"
            col_parts.append(piece)

        header = f"{tmeta.name}({alias})"
        if include_enrichments:
            meta_tags: list[str] = []
            rc = format_row_count_magnitude(tmeta.row_count)
            if rc:
                meta_tags.append(rc)
            if tmeta.db_link:
                meta_tags.append(f"@{tmeta.db_link}")
            if tmeta.primary_index:
                meta_tags.append(f"PI:{','.join(tmeta.primary_index[:2])}")
            if tmeta.partition_columns:
                meta_tags.append(f"P:{','.join(tmeta.partition_columns[:2])}")
            if tmeta.stats_fresh is False:
                meta_tags.append("STALE_STATS")
            if meta_tags:
                header += "{" + ";".join(meta_tags) + "}"
        table_chunks.append(f"{header}[" + ",".join(col_parts) + "]")

    sections: list[str] = []
    legend_used = {k: TYPE_CODE_LEGEND[k] for k in TYPE_CODE_LEGEND if k in used_codes}
    if include_legend and legend_used:
        sections.append("T:" + ",".join(f"{k}={v}" for k, v in legend_used.items()))

    sections.append("S:" + ";".join(table_chunks))

    join_strs: list[str] = []
    seen_joins: set[str] = set()
    for e in join_edges:
        if e.from_table in aliases and e.to_table in aliases:
            j = f"{aliases[e.from_table]}.{e.from_column}={aliases[e.to_table]}.{e.to_column}"
            if j not in seen_joins:
                seen_joins.add(j)
                join_strs.append(j)
    if join_strs:
        sections.append("J:" + ";".join(join_strs))

    if include_glossary and matched_glossary:
        g_parts = [f"{k}={v[:48].strip()}" for k, v in list(matched_glossary.items())[:3]]
        sections.append("G:" + ";".join(g_parts))

    return " | ".join(sections), legend_used, join_strs


def build_context_pack(
    question: str,
    catalog: SchemaCatalog | dict[str, list[str]],
    *,
    token_budget: int = 180,
    max_total_tokens: int = 256,
    max_seed_tables: int = 4,
    max_cols_per_table: int = 6,
    tokenizer: _TokenizerLike | None = None,
    extra_synonyms: dict[str, tuple[str, ...]] | None = None,
) -> ContextPack:
    """Compile a full schema catalog + user question into a compact ContextPack within the 256-token budget."""
    cat = catalog if isinstance(catalog, SchemaCatalog) else SchemaCatalog.from_dict(catalog)
    total_tables = len(cat.tables)

    # Reserve tokens for the question + prompt framing so total stays <= max_total_tokens (256)
    if tokenizer is not None and hasattr(tokenizer, "format_prompt"):
        # Measure exact prompt framing + question tokens with non-empty schema tag
        base_with_tag = tokenizer.format_prompt("generate", "teradata", question, schema_hint="x")
        base_prompt_tokens = len(tokenizer.encode(base_with_tag, add_bos=True))
    else:
        q_tokens = estimate_token_count(question, tokenizer)
        base_prompt_tokens = q_tokens + 24
    effective_budget = max(0, min(token_budget, max_total_tokens - base_prompt_tokens))

    if total_tables == 0:
        return ContextPack(
            question=question,
            compact_text="",
            schema_tables={},
            selected_tables=[],
            bridge_tables=[],
            table_aliases={},
            join_paths=[],
            matched_glossary={},
            type_legend={},
            token_count=0,
            token_budget=effective_budget,
            total_catalog_tables=0,
            dropped_tables_count=0,
            dropped_columns_count=0,
            link_scores={},
            link_margin=0.0,
            ambiguous_candidates=[],
            report="Context Used: empty schema catalog (0 tables).",
        )

    # Step 1: Schema linking
    table_scores, col_scores, matched_glossary = _score_catalog(question, cat, extra_synonyms=extra_synonyms)
    seed_tables, link_margin, ambiguous = _select_seed_tables(table_scores, max_seed_tables=max_seed_tables)

    # Step 2: Join-graph expansion (connect selected seed tables via shortest FK paths)
    adj = _build_fk_graph(cat)
    final_tables: list[str] = list(seed_tables)
    bridge_tables: list[str] = []
    join_edges: list[ForeignKeyEdge] = []

    if len(seed_tables) >= 2:
        connected = {seed_tables[0]}
        remaining = list(seed_tables[1:])
        while remaining:
            best_path: tuple[list[str], list[ForeignKeyEdge]] | None = None
            best_target: str | None = None
            for target in remaining:
                for src in list(connected):
                    path = _shortest_fk_path(adj, src, target, max_hops=3)
                    if path is not None:
                        if best_path is None or len(path[1]) < len(best_path[1]):
                            best_path = path
                            best_target = target
            if best_path is None or best_target is None:
                # Disconnected component: add remaining target without bridge
                connected.add(remaining.pop(0))
                continue
            nodes, edges = best_path
            for node in nodes:
                if node not in final_tables:
                    final_tables.append(node)
                    bridge_tables.append(node)
                connected.add(node)
            join_edges.extend(edges)
            remaining.remove(best_target)

    # Also include direct FK edges already existing between any two tables in final_tables
    final_set = set(final_tables)
    seen_edge_keys = {(e.from_table, e.from_column, e.to_table, e.to_column) for e in join_edges}
    for tk in final_tables:
        for nbr, edge in adj.get(tk, []):
            if nbr in final_set:
                ek = (edge.from_table, edge.from_column, edge.to_table, edge.to_column)
                if ek not in seen_edge_keys:
                    seen_edge_keys.add(ek)
                    join_edges.append(edge)

    # Collect required join columns per table
    join_cols_by_table: dict[str, set[str]] = {tk: set() for tk in final_tables}
    for edge in join_edges:
        if edge.from_table in join_cols_by_table:
            join_cols_by_table[edge.from_table].add(edge.from_column)
        if edge.to_table in join_cols_by_table:
            join_cols_by_table[edge.to_table].add(edge.to_column)

    aliases = _assign_short_aliases(final_tables, cat)

    # Step 3 & 4: Compression + Enrichment with progressive budget pruning
    cur_max_cols = max_cols_per_table
    include_samples = True
    max_samples = 3
    include_glossary = True
    include_enrichments = True
    include_legend = True
    include_joins = True
    active_tables = list(final_tables)

    def _compile() -> tuple[str, dict[str, str], list[str], dict[str, list[ColumnMeta]], int]:
        if not active_tables or effective_budget == 0:
            return "", {}, [], {}, 0
        kept_cols: dict[str, list[ColumnMeta]] = {}
        for tk in active_tables:
            # Bridge tables only need join keys + PK + up to 2 matched cols
            cap = min(cur_max_cols, 3) if tk in bridge_tables else cur_max_cols
            kept_cols[tk] = _select_columns_for_table(
                cat.tables[tk],
                col_scores.get(tk, {}),
                join_cols_by_table.get(tk, set()),
                max_cols=max(1, cap),
                question=question,
            )
        cur_edges = [e for e in join_edges if e.from_table in active_tables and e.to_table in active_tables] if include_joins else []
        txt, legend, j_strs = _render_compact_pack(
            active_tables,
            cat,
            aliases,
            kept_cols,
            cur_edges,
            matched_glossary,
            include_samples=include_samples,
            max_samples=max_samples,
            include_glossary=include_glossary,
            include_enrichments=include_enrichments,
            include_legend=include_legend,
        )
        toks = estimate_token_count(txt, tokenizer)
        return txt, legend, j_strs, kept_cols, toks

    compact_text, type_legend, join_paths, kept_cols, tok_count = _compile()

    # Iteratively prune to strictly satisfy effective_budget
    prune_steps = (
        "reduce_samples",
        "drop_samples",
        "drop_glossary",
        "drop_enrichments",
        "shrink_cols_4",
        "shrink_cols_3",
        "shrink_cols_2",
        "drop_legend",
        "shrink_cols_1",
        "drop_joins",
    )
    for step_name in prune_steps:
        if tok_count <= effective_budget:
            break
        if step_name == "reduce_samples":
            max_samples = 2
        elif step_name == "drop_samples":
            include_samples = False
        elif step_name == "drop_glossary":
            include_glossary = False
        elif step_name == "drop_enrichments":
            include_enrichments = False
        elif step_name == "shrink_cols_4":
            cur_max_cols = min(cur_max_cols, 4)
        elif step_name == "shrink_cols_3":
            cur_max_cols = min(cur_max_cols, 3)
        elif step_name == "shrink_cols_2":
            cur_max_cols = min(cur_max_cols, 2)
        elif step_name == "drop_legend":
            include_legend = False
        elif step_name == "shrink_cols_1":
            cur_max_cols = 1
        elif step_name == "drop_joins":
            include_joins = False
        compact_text, type_legend, join_paths, kept_cols, tok_count = _compile()

    # Hard budget guarantee: if still over budget (e.g. very long table names or tight budget),
    # drop lowest-scoring tables until tok_count <= effective_budget
    while tok_count > effective_budget and active_tables:
        # Prefer dropping bridge tables first, then lowest-scored seed table
        drop_cand = next(
            (tk for tk in reversed(active_tables) if tk in bridge_tables),
            min(active_tables, key=lambda tk: (table_scores.get(tk, 0.0), tk)),
        )
        active_tables.remove(drop_cand)
        compact_text, type_legend, join_paths, kept_cols, tok_count = _compile()

    final_tables = active_tables
    bridge_tables = [tk for tk in bridge_tables if tk in final_tables]
    aliases = {tk: aliases[tk] for tk in final_tables}
    seed_tables = [tk for tk in seed_tables if tk in final_tables]

    # Build pruned schema_tables dict for downstream validation/generation
    pruned_schema: dict[str, list[str]] = {
        tk: [c.name for c in kept_cols.get(tk, [])] for tk in final_tables
    }
    total_selected_orig_cols = sum(len(cat.tables[tk].columns) for tk in final_tables)
    total_kept_cols = sum(len(v) for v in pruned_schema.values())
    dropped_tables_count = max(0, total_tables - len(final_tables))
    dropped_columns_count = max(0, total_selected_orig_cols - total_kept_cols)

    # Human-readable "Context Used" report
    report_lines = [
        f"Context Pack Summary ({tok_count}/{effective_budget} tokens; max_seq_len={max_total_tokens}):",
        f"  Catalog: {total_tables} total table(s) -> selected {len(seed_tables)} linked + {len(bridge_tables)} join-bridge ({dropped_tables_count} dropped).",
    ]
    for tk in final_tables:
        tmeta = cat.tables[tk]
        role = "bridge" if tk in bridge_tables else f"linked (score={table_scores.get(tk, 0.0):.1f})"
        extras: list[str] = []
        if tmeta.row_count is not None:
            extras.append(f"rows={format_row_count_magnitude(tmeta.row_count)}")
        if tmeta.primary_index:
            extras.append(f"PI=({', '.join(tmeta.primary_index)})")
        if tmeta.partition_columns:
            extras.append(f"partition=({', '.join(tmeta.partition_columns)})")
        if tmeta.db_link:
            extras.append(f"db_link=@{tmeta.db_link}")
        if tmeta.synonyms:
            extras.append(f"synonyms={','.join(tmeta.synonyms[:3])}")
        if tmeta.stats_fresh is False:
            extras.append("stats=STALE")
        extra_s = f" [{'; '.join(extras)}]" if extras else ""
        report_lines.append(
            f"  - {tk} AS {aliases[tk]} ({role}): cols=[{', '.join(pruned_schema[tk])}]{extra_s}"
        )
    if join_paths:
        report_lines.append(f"  Join Paths: {'; '.join(join_paths)}")
    if matched_glossary:
        report_lines.append(f"  Glossary Terms: {', '.join(matched_glossary.keys())}")
    report_lines.append(f"  Link Margin: {link_margin:.2f}" + (f" (ambiguous: {', '.join(ambiguous)})" if ambiguous else ""))
    report = "\n".join(report_lines)

    top_link_scores = {
        tk: table_scores[tk]
        for tk in sorted(table_scores, key=lambda k: (-table_scores[k], k))[:6]
        if table_scores[tk] > 0
    }

    return ContextPack(
        question=question,
        compact_text=compact_text,
        schema_tables=pruned_schema,
        selected_tables=final_tables,
        bridge_tables=bridge_tables,
        table_aliases=aliases,
        join_paths=join_paths,
        matched_glossary=matched_glossary,
        type_legend=type_legend,
        token_count=tok_count,
        token_budget=effective_budget,
        total_catalog_tables=total_tables,
        dropped_tables_count=dropped_tables_count,
        dropped_columns_count=dropped_columns_count,
        link_scores=top_link_scores,
        link_margin=link_margin,
        ambiguous_candidates=ambiguous,
        report=report,
    )
