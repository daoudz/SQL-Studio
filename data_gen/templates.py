"""Parameterized multi-domain, multi-dialect SQL + paraphrase generators for Prompt 8."""

from __future__ import annotations

import datetime
import random
from dataclasses import dataclass
from typing import Any, Iterator

from data_gen.schemas import DomainSpec, get_domain_catalog

DIALECT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("oracle", 0.35),
    ("teradata", 0.35),
    ("mssql", 0.10),
    ("mysql", 0.10),
    ("sqlite", 0.10),
)

_ALL_DIALECTS: tuple[str, ...] = tuple(d for d, _ in DIALECT_WEIGHTS)
_WEIGHT_VALS: tuple[float, ...] = tuple(w for _, w in DIALECT_WEIGHTS)


@dataclass(frozen=True)
class SyntheticCandidate:
    domain: str
    dialect: str
    complexity: str  # "basic" | "join" | "date" | "analytic"
    category: str
    question: str
    schema_tables: dict[str, list[str]]
    schema_metadata: dict[str, dict[str, Any]]
    gold_sql: str
    sqlite_override_sql: str | None
    template_id: str
    paraphrase_idx: int


def _pick_dialect(rng: random.Random) -> str:
    return rng.choices(_ALL_DIALECTS, weights=_WEIGHT_VALS, k=1)[0]


def _fmt_date_lit(iso_date: str, dialect: str) -> str:
    if dialect in ("oracle", "teradata"):
        return f"DATE '{iso_date}'"
    return f"'{iso_date}'"


def _wrap_limit(select_sql: str, n: int, dialect: str) -> str:
    if dialect == "oracle":
        return f"{select_sql}\nFETCH FIRST {n} ROWS ONLY"
    if dialect == "teradata":
        return select_sql.replace("SELECT ", f"SELECT TOP {n} ", 1)
    if dialect == "mssql":
        return select_sql.replace("SELECT ", f"SELECT TOP ({n}) ", 1)
    return f"{select_sql}\nLIMIT {n}"


def _month_expr(col: str, dialect: str) -> str:
    if dialect in ("oracle", "teradata"):
        return f"TRUNC({col}, 'MM')"
    if dialect == "mssql":
        return f"CONVERT(VARCHAR(7), {col}, 120)"
    if dialect == "mysql":
        return f"DATE_FORMAT({col}, '%Y-%m')"
    return f"strftime('%Y-%m', {col})"


def _sub_schema(spec: DomainSpec, *tables: str) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    st = {t: list(spec.schema_tables[t]) for t in tables}
    sm = {t: dict(spec.metadata[t]) for t in tables}
    return st, sm


# Domain table configs used across templates
_BASIC_CFGS: dict[str, list[dict[str, Any]]] = {
    "banking": [
        {
            "table": "transactions",
            "pk": "txn_id",
            "cols": ["txn_id", "account_id", "txn_date", "txn_type", "channel", "amount", "status"],
            "metric": "amount",
            "metric_label": "transaction amount",
            "status_col": "status",
            "statuses": ("COMPLETED", "PENDING", "REVERSED"),
            "dim_col": "channel",
            "dims": ("WEB", "MOBILE", "BRANCH", "POS"),
            "dim2_col": "txn_type",
            "dims2": ("DEBIT", "CREDIT", "WIRE", "FEE"),
            "thresholds": (100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7500, 9000, 10000),
            "date_col": "txn_date",
        },
        {
            "table": "accounts",
            "pk": "account_id",
            "cols": ["account_id", "customer_id", "account_type", "balance", "currency", "status", "opened_date"],
            "metric": "balance",
            "metric_label": "account balance",
            "status_col": "status",
            "statuses": ("ACTIVE", "CLOSED", "FROZEN"),
            "dim_col": "account_type",
            "dims": ("CHECKING", "SAVINGS", "TREASURY", "CD"),
            "dim2_col": "currency",
            "dims2": ("USD", "EUR", "GBP"),
            "thresholds": (500, 1000, 2500, 5000, 10000, 15000, 20000, 30000, 50000, 75000, 100000),
            "date_col": "opened_date",
        },
        {
            "table": "loans",
            "pk": "loan_id",
            "cols": ["loan_id", "customer_id", "branch_id", "loan_type", "principal_amount", "interest_rate", "origination_date", "status"],
            "metric": "principal_amount",
            "metric_label": "loan principal",
            "status_col": "status",
            "statuses": ("ACTIVE", "CLOSED", "DELINQUENT"),
            "dim_col": "loan_type",
            "dims": ("MORTGAGE", "AUTO", "COMMERCIAL", "PERSONAL"),
            "dim2_col": "status",
            "dims2": ("ACTIVE", "CLOSED", "DELINQUENT"),
            "thresholds": (10000, 25000, 50000, 75000, 100000, 150000, 200000, 300000),
            "date_col": "origination_date",
        },
    ],
    "telecom": [
        {
            "table": "usage_events",
            "pk": "event_id",
            "cols": ["event_id", "subscriber_id", "region_id", "event_date", "event_type", "duration_sec", "charge_amount", "status"],
            "metric": "charge_amount",
            "metric_label": "usage charge",
            "status_col": "status",
            "statuses": ("BILLED", "PENDING", "WAIVED"),
            "dim_col": "event_type",
            "dims": ("DATA", "VOICE", "SMS", "ROAMING"),
            "dim2_col": "status",
            "dims2": ("BILLED", "PENDING", "WAIVED"),
            "thresholds": (1, 2, 5, 8, 10, 12, 15, 20, 25, 30, 35),
            "date_col": "event_date",
        },
        {
            "table": "billing_invoices",
            "pk": "invoice_id",
            "cols": ["invoice_id", "subscriber_id", "subscription_id", "invoice_date", "due_amount", "paid_amount", "payment_method", "status"],
            "metric": "due_amount",
            "metric_label": "invoice due amount",
            "status_col": "status",
            "statuses": ("PAID", "PENDING", "OVERDUE"),
            "dim_col": "payment_method",
            "dims": ("CARD", "BANK", "AUTOPAY", "CASH"),
            "dim2_col": "status",
            "dims2": ("PAID", "PENDING", "OVERDUE"),
            "thresholds": (30, 50, 75, 100, 120, 150, 180, 200, 225, 250, 275),
            "date_col": "invoice_date",
        },
    ],
    "retail": [
        {
            "table": "orders",
            "pk": "order_id",
            "cols": ["order_id", "customer_id", "store_id", "order_date", "channel", "region", "total_amount", "status"],
            "metric": "total_amount",
            "metric_label": "order total",
            "status_col": "status",
            "statuses": ("COMPLETED", "PENDING", "CANCELLED"),
            "dim_col": "region",
            "dims": ("NA", "EMEA", "APAC", "LATAM"),
            "dim2_col": "channel",
            "dims2": ("WEB", "MOBILE", "BRANCH", "POS"),
            "thresholds": (50, 100, 200, 300, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000),
            "date_col": "order_date",
        },
        {
            "table": "order_items",
            "pk": "item_id",
            "cols": ["item_id", "order_id", "product_id", "quantity", "line_amount", "discount_pct"],
            "metric": "line_amount",
            "metric_label": "line amount",
            "status_col": "quantity",
            "statuses": ("1", "2", "3", "4", "5"),
            "dim_col": "discount_pct",
            "dims": ("0", "5", "10", "15"),
            "dim2_col": "quantity",
            "dims2": ("1", "2", "3", "4"),
            "thresholds": (25, 50, 100, 150, 200, 300, 400, 500, 600, 750, 900),
            "date_col": None,
        },
        {
            "table": "returns",
            "pk": "return_id",
            "cols": ["return_id", "order_id", "return_date", "reason", "refund_amount", "status"],
            "metric": "refund_amount",
            "metric_label": "refund amount",
            "status_col": "status",
            "statuses": ("APPROVED", "PENDING", "REJECTED"),
            "dim_col": "reason",
            "dims": ("DAMAGED", "WRONG_SIZE", "CHANGED_MIND", "LATE"),
            "dim2_col": "status",
            "dims2": ("APPROVED", "PENDING", "REJECTED"),
            "thresholds": (20, 40, 60, 80, 100, 125, 150, 200, 250),
            "date_col": "return_date",
        },
    ],
}

_JOIN_CFGS: dict[str, list[dict[str, Any]]] = {
    "banking": [
        {
            "tables": ("accounts", "customers"),
            "a_fk": "customer_id",
            "b_pk": "customer_id",
            "grp_col": "segment",
            "filter_col": "status",
            "filters": ("ACTIVE", "CLOSED", "FROZEN"),
            "b_filter_col": "region",
            "b_filters": ("NA", "EMEA", "APAC", "LATAM"),
            "metric": "balance",
            "metric_label": "account balance",
            "date_col": "opened_date",
        },
        {
            "tables": ("loans", "branches"),
            "a_fk": "branch_id",
            "b_pk": "branch_id",
            "grp_col": "branch_name",
            "filter_col": "status",
            "filters": ("ACTIVE", "CLOSED", "DELINQUENT"),
            "b_filter_col": "region",
            "b_filters": ("NA", "EMEA", "APAC", "LATAM"),
            "metric": "principal_amount",
            "metric_label": "loan principal",
            "date_col": "origination_date",
        },
        {
            "tables": ("transactions", "accounts"),
            "a_fk": "account_id",
            "b_pk": "account_id",
            "grp_col": "account_type",
            "filter_col": "status",
            "filters": ("COMPLETED", "PENDING", "REVERSED"),
            "b_filter_col": "currency",
            "b_filters": ("USD", "EUR", "GBP"),
            "metric": "amount",
            "metric_label": "transaction volume",
            "date_col": "txn_date",
        },
        {
            "tables": ("cards", "customers"),
            "a_fk": "customer_id",
            "b_pk": "customer_id",
            "grp_col": "region",
            "filter_col": "status",
            "filters": ("ACTIVE", "FROZEN", "CLOSED"),
            "b_filter_col": "segment",
            "b_filters": ("ENTERPRISE", "RETAIL", "VIP", "SMB"),
            "metric": "credit_limit",
            "metric_label": "card credit limit",
            "date_col": "issued_date",
        },
    ],
    "telecom": [
        {
            "tables": ("billing_invoices", "subscribers"),
            "a_fk": "subscriber_id",
            "b_pk": "subscriber_id",
            "grp_col": "segment",
            "filter_col": "status",
            "filters": ("PAID", "PENDING", "OVERDUE"),
            "b_filter_col": "channel",
            "b_filters": ("WEB", "MOBILE", "BRANCH", "POS"),
            "metric": "due_amount",
            "metric_label": "billed amount",
            "date_col": "invoice_date",
        },
        {
            "tables": ("usage_events", "regions"),
            "a_fk": "region_id",
            "b_pk": "region_id",
            "grp_col": "region_name",
            "filter_col": "event_type",
            "filters": ("DATA", "VOICE", "SMS", "ROAMING"),
            "b_filter_col": "market_code",
            "b_filters": ("NA", "EMEA", "APAC", "LATAM"),
            "metric": "charge_amount",
            "metric_label": "usage charges",
            "date_col": "event_date",
        },
        {
            "tables": ("subscriptions", "plans"),
            "a_fk": "plan_id",
            "b_pk": "plan_id",
            "grp_col": "plan_tier",
            "filter_col": "status",
            "filters": ("ACTIVE", "PENDING", "CANCELLED"),
            "b_filter_col": "status",
            "b_filters": ("ACTIVE", "RETIRED"),
            "metric": "monthly_charge",
            "metric_label": "recurring charge",
            "date_col": "start_date",
        },
    ],
    "retail": [
        {
            "tables": ("orders", "customers"),
            "a_fk": "customer_id",
            "b_pk": "customer_id",
            "grp_col": "segment",
            "filter_col": "status",
            "filters": ("COMPLETED", "PENDING", "CANCELLED"),
            "b_filter_col": "region",
            "b_filters": ("NA", "EMEA", "APAC", "LATAM"),
            "metric": "total_amount",
            "metric_label": "order revenue",
            "date_col": "order_date",
        },
        {
            "tables": ("orders", "stores"),
            "a_fk": "store_id",
            "b_pk": "store_id",
            "grp_col": "store_name",
            "filter_col": "status",
            "filters": ("COMPLETED", "PENDING", "CANCELLED"),
            "b_filter_col": "region",
            "b_filters": ("NA", "EMEA", "APAC", "LATAM"),
            "metric": "total_amount",
            "metric_label": "store sales",
            "date_col": "order_date",
        },
        {
            "tables": ("order_items", "products"),
            "a_fk": "product_id",
            "b_pk": "product_id",
            "grp_col": "brand",
            "filter_col": "discount_pct",
            "filters": ("0", "5", "10", "15"),
            "b_filter_col": "status",
            "b_filters": ("ACTIVE", "DISCONTINUED"),
            "metric": "line_amount",
            "metric_label": "line revenue",
            "date_col": None,
        },
        {
            "tables": ("returns", "orders"),
            "a_fk": "order_id",
            "b_pk": "order_id",
            "grp_col": "channel",
            "filter_col": "status",
            "filters": ("APPROVED", "PENDING", "REJECTED"),
            "b_filter_col": "region",
            "b_filters": ("NA", "EMEA", "APAC", "LATAM"),
            "metric": "refund_amount",
            "metric_label": "refund total",
            "date_col": "return_date",
        },
    ],
}

_THREE_JOIN_CFGS: dict[str, list[dict[str, Any]]] = {
    "banking": [
        {
            "tables": ("transactions", "accounts", "customers"),
            "fk1": ("a.account_id", "b.account_id"),
            "fk2": ("b.customer_id", "c.customer_id"),
            "grp": "c.segment",
            "grp2": "b.account_type",
            "filter_col": "a.status",
            "filters": ("COMPLETED", "PENDING", "REVERSED"),
            "metric": "a.amount",
            "metric_label": "transaction total",
            "date_col": "a.txn_date",
        },
        {
            "tables": ("cards", "accounts", "branches"),
            "fk1": ("a.account_id", "b.account_id"),
            "fk2": ("b.branch_id", "c.branch_id"),
            "grp": "c.region",
            "grp2": "a.card_network",
            "filter_col": "a.status",
            "filters": ("ACTIVE", "FROZEN", "CLOSED"),
            "metric": "a.credit_limit",
            "metric_label": "credit limit sum",
            "date_col": "a.issued_date",
        },
    ],
    "telecom": [
        {
            "tables": ("billing_invoices", "subscriptions", "plans"),
            "fk1": ("a.subscription_id", "b.subscription_id"),
            "fk2": ("b.plan_id", "c.plan_id"),
            "grp": "c.plan_tier",
            "grp2": "a.payment_method",
            "filter_col": "a.status",
            "filters": ("PAID", "PENDING", "OVERDUE"),
            "metric": "a.due_amount",
            "metric_label": "invoice total",
            "date_col": "a.invoice_date",
        },
        {
            "tables": ("usage_events", "subscribers", "regions"),
            "fk1": ("a.subscriber_id", "b.subscriber_id"),
            "fk2": ("b.region_id", "c.region_id"),
            "grp": "c.market_code",
            "grp2": "a.event_type",
            "filter_col": "a.status",
            "filters": ("BILLED", "PENDING", "WAIVED"),
            "metric": "a.charge_amount",
            "metric_label": "usage revenue",
            "date_col": "a.event_date",
        },
    ],
    "retail": [
        {
            "tables": ("order_items", "products", "categories"),
            "fk1": ("a.product_id", "b.product_id"),
            "fk2": ("b.category_id", "c.category_id"),
            "grp": "c.department_code",
            "grp2": "b.brand",
            "filter_col": "b.status",
            "filters": ("ACTIVE", "DISCONTINUED"),
            "metric": "a.line_amount",
            "metric_label": "category sales",
            "date_col": None,
        },
        {
            "tables": ("order_items", "orders", "customers"),
            "fk1": ("a.order_id", "b.order_id"),
            "fk2": ("b.customer_id", "c.customer_id"),
            "grp": "c.segment",
            "grp2": "b.channel",
            "filter_col": "b.status",
            "filters": ("COMPLETED", "PENDING", "CANCELLED"),
            "metric": "a.line_amount",
            "metric_label": "item revenue",
            "date_col": "b.order_date",
        },
    ],
}

_ANTI_JOIN_CFGS: dict[str, list[dict[str, Any]]] = {
    "banking": [
        {"parent": "customers", "child": "loans", "pk": "customer_id", "fk": "customer_id", "cols": ("customer_id", "full_name", "segment", "region"), "filter_col": "region", "filters": ("NA", "EMEA", "APAC", "LATAM"), "date_col": "onboarded_date"},
        {"parent": "customers", "child": "accounts", "pk": "customer_id", "fk": "customer_id", "cols": ("customer_id", "full_name", "segment", "region"), "filter_col": "segment", "filters": ("ENTERPRISE", "RETAIL", "VIP", "SMB"), "date_col": "onboarded_date"},
        {"parent": "accounts", "child": "transactions", "pk": "account_id", "fk": "account_id", "cols": ("account_id", "customer_id", "account_type", "balance"), "filter_col": "account_type", "filters": ("CHECKING", "SAVINGS", "TREASURY", "CD"), "date_col": "opened_date"},
        {"parent": "accounts", "child": "cards", "pk": "account_id", "fk": "account_id", "cols": ("account_id", "customer_id", "account_type", "status"), "filter_col": "currency", "filters": ("USD", "EUR", "GBP"), "date_col": "opened_date"},
    ],
    "telecom": [
        {"parent": "subscribers", "child": "subscriptions", "pk": "subscriber_id", "fk": "subscriber_id", "cols": ("subscriber_id", "subscriber_name", "segment", "channel"), "filter_col": "segment", "filters": ("RETAIL", "ENTERPRISE", "VIP", "SMB"), "date_col": "activated_date"},
        {"parent": "subscribers", "child": "billing_invoices", "pk": "subscriber_id", "fk": "subscriber_id", "cols": ("subscriber_id", "subscriber_name", "segment", "status"), "filter_col": "channel", "filters": ("WEB", "MOBILE", "BRANCH", "POS"), "date_col": "activated_date"},
        {"parent": "subscribers", "child": "usage_events", "pk": "subscriber_id", "fk": "subscriber_id", "cols": ("subscriber_id", "subscriber_name", "channel", "status"), "filter_col": "segment", "filters": ("RETAIL", "ENTERPRISE", "VIP", "SMB"), "date_col": "activated_date"},
    ],
    "retail": [
        {"parent": "customers", "child": "orders", "pk": "customer_id", "fk": "customer_id", "cols": ("customer_id", "customer_name", "segment", "region"), "filter_col": "region", "filters": ("NA", "EMEA", "APAC", "LATAM"), "date_col": "signup_date"},
        {"parent": "orders", "child": "returns", "pk": "order_id", "fk": "order_id", "cols": ("order_id", "customer_id", "channel", "total_amount"), "filter_col": "channel", "filters": ("WEB", "MOBILE", "BRANCH", "POS"), "date_col": "order_date"},
        {"parent": "orders", "child": "order_items", "pk": "order_id", "fk": "order_id", "cols": ("order_id", "customer_id", "region", "total_amount"), "filter_col": "region", "filters": ("NA", "EMEA", "APAC", "LATAM"), "date_col": "order_date"},
    ],
}

_ANALYTIC_CFGS: dict[str, list[dict[str, Any]]] = {
    "banking": [
        {"table": "transactions", "id_col": "txn_id", "part_col": "account_id", "part_dims": ("account_id", "channel", "txn_type", "currency"), "metric": "amount", "date_col": "txn_date", "status_col": "status", "statuses": ("COMPLETED", "PENDING", "REVERSED")},
        {"table": "accounts", "id_col": "account_id", "part_col": "customer_id", "part_dims": ("customer_id", "branch_id", "account_type", "currency"), "metric": "balance", "date_col": "opened_date", "status_col": "status", "statuses": ("ACTIVE", "CLOSED", "FROZEN")},
        {"table": "loans", "id_col": "loan_id", "part_col": "branch_id", "part_dims": ("branch_id", "customer_id", "loan_type"), "metric": "principal_amount", "date_col": "origination_date", "status_col": "status", "statuses": ("ACTIVE", "CLOSED", "DELINQUENT")},
    ],
    "telecom": [
        {"table": "usage_events", "id_col": "event_id", "part_col": "subscriber_id", "part_dims": ("subscriber_id", "region_id", "event_type"), "metric": "charge_amount", "date_col": "event_date", "status_col": "status", "statuses": ("BILLED", "PENDING", "WAIVED")},
        {"table": "billing_invoices", "id_col": "invoice_id", "part_col": "subscriber_id", "part_dims": ("subscriber_id", "payment_method", "status"), "metric": "due_amount", "date_col": "invoice_date", "status_col": "status", "statuses": ("PAID", "PENDING", "OVERDUE")},
    ],
    "retail": [
        {"table": "orders", "id_col": "order_id", "part_col": "customer_id", "part_dims": ("customer_id", "store_id", "region", "channel"), "metric": "total_amount", "date_col": "order_date", "status_col": "status", "statuses": ("COMPLETED", "PENDING", "CANCELLED")},
        {"table": "order_items", "id_col": "item_id", "part_col": "order_id", "part_dims": ("order_id", "product_id", "discount_pct"), "metric": "line_amount", "date_col": None, "status_col": None, "statuses": ()},
        {"table": "returns", "id_col": "return_id", "part_col": "order_id", "part_dims": ("order_id", "reason", "status"), "metric": "refund_amount", "date_col": "return_date", "status_col": "status", "statuses": ("APPROVED", "PENDING", "REJECTED")},
    ],
}

_DATE_YEARS = (2022, 2023, 2024, 2025)
_AGGS = (("SUM", "total"), ("AVG", "average"), ("MAX", "maximum"), ("MIN", "minimum"))
_LIMITS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25)
_DIRECTIONS = (("DESC", "highest"), ("ASC", "lowest"))


def _pred_expr(col: str, val: str) -> str:
    if val.replace(".", "", 1).isdigit():
        return f"{col} = {val}"
    return f"{col} = '{val}'"


def _random_date_pair(rng: random.Random) -> tuple[str, str]:
    y1 = rng.choice((2022, 2023, 2024, 2025))
    m1 = rng.randint(1, 12)
    d1 = rng.choice((1, 5, 10, 15, 20))
    start = datetime.date(y1, m1, d1)
    span_days = rng.choice((45, 60, 90, 120, 150, 180, 210, 240, 270, 300, 365, 450, 540))
    end = min(datetime.date(2026, 6, 28), start + datetime.timedelta(days=span_days))
    if end <= start:
        end = start + datetime.timedelta(days=30)
    return start.isoformat(), end.isoformat()


def _gen_basic(rng: random.Random, spec: DomainSpec, dialect: str, pidx: int) -> SyntheticCandidate:
    cfg = rng.choice(_BASIC_CFGS[spec.domain])
    tbl = cfg["table"]
    st, sm = _sub_schema(spec, tbl)
    cols = ", ".join(cfg["cols"])
    metric = cfg["metric"]
    mlabel = cfg["metric_label"]
    mode = rng.choice(("filter_basic", "top_k_filtered", "aggregation_basic", "multi_filter"))

    if mode == "filter_basic":
        s_val = rng.choice(cfg["statuses"])
        thr = rng.choice(cfg["thresholds"])
        op, op_word = rng.choice(((">", "above"), (">=", "at least"), ("<", "below"), ("<=", "at most")))
        ord_dir, ord_word = rng.choice(_DIRECTIONS)
        sql = f"SELECT {cols}\nFROM {tbl}\nWHERE {_pred_expr(cfg['status_col'], s_val)} AND {metric} {op} {thr}\nORDER BY {metric} {ord_dir}"
        phrases = (
            f"List {tbl} where {cfg['status_col']} is {s_val} and {mlabel} is {op_word} {thr} sorted by {metric} {ord_word} first",
            f"Show all {s_val.lower()} {tbl} having {metric} {op} {thr} ordered {ord_dir.lower()}",
            f"Find {tbl} records with {cfg['status_col']}={s_val} and {mlabel} {op_word} {thr}, {ord_word} {metric} first",
            f"Retrieve {tbl} matching {cfg['status_col']} {s_val} and {metric} {op_word} {thr} ranked by {metric} {ord_dir.lower()}",
        )
        return SyntheticCandidate(spec.domain, dialect, "basic", "filter_basic", phrases[pidx % len(phrases)], st, sm, sql, None, f"basic_filter_{spec.domain}_{tbl}", pidx)

    if mode == "top_k_filtered":
        k = rng.choice(_LIMITS)
        d_val = rng.choice(cfg["dims"])
        s_val = rng.choice(cfg["statuses"])
        thr = rng.choice(cfg["thresholds"])
        ord_dir, ord_word = rng.choice(_DIRECTIONS)
        base = (
            f"SELECT {cols}\nFROM {tbl}\n"
            f"WHERE {_pred_expr(cfg['dim_col'], d_val)} AND {_pred_expr(cfg['status_col'], s_val)} AND {metric} >= {thr}\n"
            f"ORDER BY {metric} {ord_dir}"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Top {k} {tbl} in {cfg['dim_col']} {d_val} with {cfg['status_col']} {s_val} and {metric} >= {thr} ({ord_word} {metric})",
            f"Show the {k} {ord_word} {mlabel} rows from {tbl} for {cfg['dim_col']}={d_val}, {cfg['status_col']}={s_val}, min {metric} {thr}",
            f"Fetch first {k} {tbl} matching {d_val} and {s_val} above {thr} by {metric} {ord_dir.lower()}",
        )
        return SyntheticCandidate(spec.domain, dialect, "basic", "top_k_filtered", phrases[pidx % len(phrases)], st, sm, sql, None, f"basic_topk_{spec.domain}_{tbl}", pidx)

    if mode == "multi_filter":
        d1 = rng.choice(cfg["dims"])
        d2 = rng.choice(cfg["dims2"])
        thr = rng.choice(cfg["thresholds"])
        k = rng.choice(_LIMITS)
        ord_dir = rng.choice(("DESC", "ASC"))
        base = (
            f"SELECT {cols}\nFROM {tbl}\n"
            f"WHERE {_pred_expr(cfg['dim_col'], d1)} AND {_pred_expr(cfg['dim2_col'], d2)} AND {metric} > {thr}\n"
            f"ORDER BY {metric} {ord_dir}, {cfg['pk']} ASC"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Get up to {k} {tbl} for {cfg['dim_col']} {d1} and {cfg['dim2_col']} {d2} with {mlabel} over {thr} sorted {ord_dir.lower()}",
            f"Return top {k} {tbl} rows where {cfg['dim_col']}={d1}, {cfg['dim2_col']}={d2}, and {metric} > {thr} ({ord_dir.lower()})",
            f"List {k} {tbl} entries matching {d1} / {d2} exceeding {thr} on {mlabel}, order {ord_dir.lower()}",
        )
        return SyntheticCandidate(spec.domain, dialect, "basic", "multi_filter", phrases[pidx % len(phrases)], st, sm, sql, None, f"basic_multi_{spec.domain}_{tbl}", pidx)

    # aggregation_basic
    agg_fn, agg_word = rng.choice(_AGGS)
    gcol = rng.choice((cfg["dim_col"], cfg["dim2_col"], cfg["status_col"]))
    other_col = cfg["dim2_col"] if gcol == cfg["dim_col"] else cfg["dim_col"]
    other_val = rng.choice(cfg["dims2"] if other_col == cfg["dim2_col"] else cfg["dims"])
    min_cnt = rng.choice((1, 2, 3, 4, 5, 6, 8, 10))
    use_other = rng.random() < 0.75
    where_clause = f"WHERE {_pred_expr(other_col, other_val)}\n" if use_other else ""
    sql = (
        f"SELECT {gcol}, COUNT(*) AS row_count, {agg_fn}({metric}) AS {agg_word}_{metric}\n"
        f"FROM {tbl}\n"
        f"{where_clause}"
        f"GROUP BY {gcol}\n"
        f"HAVING COUNT(*) >= {min_cnt}\n"
        f"ORDER BY {agg_word}_{metric} DESC"
    )
    scope_txt = f" where {other_col} is {other_val}" if use_other else ""
    phrases = (
        f"Compute {agg_word} {mlabel} and count in {tbl} grouped by {gcol}{scope_txt} with at least {min_cnt} rows",
        f"Summarize {tbl}{scope_txt} by {gcol} showing record count and {agg_word} {metric} (min {min_cnt} rows)",
        f"Show {gcol} breakdown of {agg_word} {mlabel} from {tbl}{scope_txt} having count >= {min_cnt}",
    )
    return SyntheticCandidate(spec.domain, dialect, "basic", "aggregation_basic", phrases[pidx % len(phrases)], st, sm, sql, None, f"basic_agg_{spec.domain}_{tbl}", pidx)


def _gen_join(rng: random.Random, spec: DomainSpec, dialect: str, pidx: int) -> SyntheticCandidate:
    mode = rng.choices(("two_table_join", "three_table_join", "join_aggregation", "anti_join"), weights=(0.30, 0.25, 0.25, 0.20), k=1)[0]

    if mode == "anti_join":
        cfg = rng.choice(_ANTI_JOIN_CFGS[spec.domain])
        p_tbl, c_tbl = cfg["parent"], cfg["child"]
        st, sm = _sub_schema(spec, p_tbl, c_tbl)
        cols = ", ".join(f"p.{c}" for c in cfg["cols"])
        fval = rng.choice(cfg["filters"])
        use_not_exists = rng.random() < 0.5
        k = rng.choice((5, 8, 10, 15, 20, 25, 50))
        yr_cut = rng.choice((None, 2022, 2023, 2024))
        yr_pred = f" AND p.{cfg['date_col']} >= {_fmt_date_lit(f'{yr_cut}-01-01', dialect)}" if yr_cut else ""
        if use_not_exists:
            base = (
                f"SELECT {cols}\n"
                f"FROM {p_tbl} p\n"
                f"WHERE {_pred_expr('p.' + cfg['filter_col'], fval)}{yr_pred}\n"
                f"  AND NOT EXISTS (\n"
                f"    SELECT 1 FROM {c_tbl} c WHERE c.{cfg['fk']} = p.{cfg['pk']}\n"
                f"  )\n"
                f"ORDER BY p.{cfg['pk']} ASC"
            )
        else:
            base = (
                f"SELECT {cols}\n"
                f"FROM {p_tbl} p\n"
                f"LEFT JOIN {c_tbl} c ON p.{cfg['pk']} = c.{cfg['fk']}\n"
                f"WHERE {_pred_expr('p.' + cfg['filter_col'], fval)}{yr_pred}\n"
                f"  AND c.{cfg['fk']} IS NULL\n"
                f"ORDER BY p.{cfg['pk']} ASC"
            )
        sql = _wrap_limit(base, k, dialect)
        since_txt = f" since {yr_cut}" if yr_cut else ""
        phrases = (
            f"Find up to {k} {p_tbl} in {cfg['filter_col']} {fval}{since_txt} with no matching {c_tbl}",
            f"List {p_tbl} ({cfg['filter_col']}={fval}{since_txt}) that have never appeared in {c_tbl}, limit {k}",
            f"Show {k} unmatched {p_tbl} lacking any {c_tbl} record for {cfg['filter_col']} {fval}{since_txt}",
        )
        return SyntheticCandidate(spec.domain, dialect, "join", "anti_join", phrases[pidx % len(phrases)], st, sm, sql, None, f"join_anti_{spec.domain}_{p_tbl}_{c_tbl}", pidx)

    if mode == "three_table_join":
        cfg = rng.choice(_THREE_JOIN_CFGS[spec.domain])
        t1, t2, t3 = cfg["tables"]
        st, sm = _sub_schema(spec, t1, t2, t3)
        fval = rng.choice(cfg["filters"])
        agg_fn, agg_word = rng.choice(_AGGS)
        use_both_grp = rng.random() < 0.65
        grp_expr = f"{cfg['grp']}, {cfg['grp2']}" if use_both_grp else cfg["grp"]
        k = rng.choice((3, 5, 8, 10, 12, 15))
        d_cond = ""
        d_txt = ""
        if cfg["date_col"] and rng.random() < 0.7:
            d1, d2 = _random_date_pair(rng)
            d_cond = f" AND {cfg['date_col']} >= {_fmt_date_lit(d1, dialect)} AND {cfg['date_col']} < {_fmt_date_lit(d2, dialect)}"
            d_txt = f" between {d1} and {d2}"
        base = (
            f"SELECT {grp_expr}, COUNT(*) AS row_count, {agg_fn}({cfg['metric']}) AS metric_val\n"
            f"FROM {t1} a\n"
            f"INNER JOIN {t2} b ON {cfg['fk1'][0]} = {cfg['fk1'][1]}\n"
            f"INNER JOIN {t3} c ON {cfg['fk2'][0]} = {cfg['fk2'][1]}\n"
            f"WHERE {_pred_expr(cfg['filter_col'], fval)}{d_cond}\n"
            f"GROUP BY {grp_expr}\n"
            f"ORDER BY metric_val DESC"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Join {t1}, {t2}, and {t3} for {fval}{d_txt}: top {k} {agg_word} {cfg['metric_label']} by {grp_expr}",
            f"Show top {k} {grp_expr} ranked by {agg_word} {cfg['metric_label']} across {t1}, {t2}, {t3} ({fval}{d_txt})",
            f"Aggregate {agg_word} {cfg['metric_label']} over {t1}-{t2}-{t3} where {cfg['filter_col']}={fval}{d_txt}, top {k} by {grp_expr}",
        )
        return SyntheticCandidate(spec.domain, dialect, "join", "three_table_join", phrases[pidx % len(phrases)], st, sm, sql, None, f"join3_{spec.domain}_{t1}_{t3}", pidx)

    cfg = rng.choice(_JOIN_CFGS[spec.domain])
    t1, t2 = cfg["tables"]
    st, sm = _sub_schema(spec, t1, t2)
    f1 = rng.choice(cfg["filters"])
    f2 = rng.choice(cfg["b_filters"])
    agg_fn, agg_word = rng.choice(_AGGS)
    k = rng.choice((3, 5, 6, 8, 10, 12, 15))
    min_cnt = rng.choice((1, 2, 3, 4))
    d_cond = ""
    d_txt = ""
    if cfg["date_col"] and rng.random() < 0.7:
        d1, d2 = _random_date_pair(rng)
        d_cond = f" AND a.{cfg['date_col']} >= {_fmt_date_lit(d1, dialect)} AND a.{cfg['date_col']} < {_fmt_date_lit(d2, dialect)}"
        d_txt = f" from {d1} to {d2}"

    if mode == "two_table_join":
        ord_dir = rng.choice(("DESC", "ASC"))
        base = (
            f"SELECT b.{cfg['grp_col']}, a.{cfg['filter_col']}, a.{cfg['metric']}\n"
            f"FROM {t1} a\n"
            f"INNER JOIN {t2} b ON a.{cfg['a_fk']} = b.{cfg['b_pk']}\n"
            f"WHERE {_pred_expr('a.' + cfg['filter_col'], f1)} AND {_pred_expr('b.' + cfg['b_filter_col'], f2)}{d_cond}\n"
            f"ORDER BY a.{cfg['metric']} {ord_dir}"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"List top {k} {t1} joined to {t2} where {t1}.{cfg['filter_col']}={f1} and {t2}.{cfg['b_filter_col']}={f2}{d_txt} ({ord_dir.lower()})",
            f"Show {k} {t1} rows with {t2}.{cfg['grp_col']} for {f1} / {f2}{d_txt} sorted by {cfg['metric']} {ord_dir.lower()}",
            f"Combine {t1} and {t2} matching {cfg['filter_col']} {f1}, {cfg['b_filter_col']} {f2}{d_txt}; return {k} rows {ord_dir.lower()}",
        )
        return SyntheticCandidate(spec.domain, dialect, "join", "two_table_join", phrases[pidx % len(phrases)], st, sm, sql, None, f"join2_{spec.domain}_{t1}_{t2}", pidx)

    # join_aggregation
    base = (
        f"SELECT b.{cfg['grp_col']}, COUNT(*) AS row_count, {agg_fn}(a.{cfg['metric']}) AS metric_val\n"
        f"FROM {t1} a\n"
        f"INNER JOIN {t2} b ON a.{cfg['a_fk']} = b.{cfg['b_pk']}\n"
        f"WHERE {_pred_expr('a.' + cfg['filter_col'], f1)} AND {_pred_expr('b.' + cfg['b_filter_col'], f2)}{d_cond}\n"
        f"GROUP BY b.{cfg['grp_col']}\n"
        f"HAVING COUNT(*) >= {min_cnt}\n"
        f"ORDER BY metric_val DESC"
    )
    sql = _wrap_limit(base, k, dialect)
    phrases = (
        f"Compute {agg_word} {cfg['metric_label']} by {t2}.{cfg['grp_col']} for {f1} {t1} and {f2} {t2}{d_txt} (min {min_cnt}, top {k})",
        f"Top {k} {cfg['grp_col']} groups by {agg_word} {cfg['metric']} joining {t1} ({f1}) with {t2} ({f2}){d_txt}, count >= {min_cnt}",
        f"Summarize {agg_word} {cfg['metric_label']} across {t1} and {t2} grouped by {cfg['grp_col']} ({f1}, {f2}{d_txt}), top {k}",
    )
    return SyntheticCandidate(spec.domain, dialect, "join", "join_aggregation", phrases[pidx % len(phrases)], st, sm, sql, None, f"join_agg_{spec.domain}_{t1}_{t2}", pidx)


def _gen_date(rng: random.Random, spec: DomainSpec, dialect: str, pidx: int) -> SyntheticCandidate:
    date_cfgs = [c for c in _BASIC_CFGS[spec.domain] if c["date_col"]]
    cfg = rng.choice(date_cfgs)
    tbl = cfg["table"]
    dcol = cfg["date_col"]
    metric = cfg["metric"]
    mlabel = cfg["metric_label"]
    st, sm = _sub_schema(spec, tbl)
    mode = rng.choices(("monthly_agg", "date_range", "date_after_before", "date_year_agg"), weights=(0.35, 0.25, 0.20, 0.20), k=1)[0]

    if mode == "monthly_agg":
        m_expr = _month_expr(dcol, dialect)
        agg_fn, agg_word = rng.choice(_AGGS)
        use_filter = rng.random() < 0.70
        f_sql = ""
        f_txt = ""
        if use_filter:
            fval = rng.choice(cfg["statuses"])
            f_sql = f" AND {_pred_expr(cfg['status_col'], fval)}"
            f_txt = f" for {cfg['status_col']} {fval}"
        d1, d2 = _random_date_pair(rng)
        use_year = rng.random() < 0.5
        if use_year:
            yr = rng.choice(_DATE_YEARS)
            d1, d2 = f"{yr}-01-01", f"{yr + 1}-01-01"
            period_txt = f"in {yr}"
        else:
            period_txt = f"between {d1} and {d2}"
        sql = (
            f"SELECT {m_expr} AS month_bucket, COUNT(*) AS row_count, {agg_fn}({metric}) AS metric_val\n"
            f"FROM {tbl}\n"
            f"WHERE {dcol} >= {_fmt_date_lit(d1, dialect)} AND {dcol} < {_fmt_date_lit(d2, dialect)}{f_sql}\n"
            f"GROUP BY {m_expr}\n"
            f"ORDER BY {m_expr} ASC"
        )
        phrases = (
            f"Monthly {agg_word} {mlabel} and count from {tbl} {period_txt}{f_txt}",
            f"Show {agg_word} {metric} by month in {tbl} {period_txt}{f_txt}",
            f"Aggregate {tbl} per month ({period_txt}{f_txt}) calculating {agg_word} {mlabel}",
        )
        return SyntheticCandidate(spec.domain, dialect, "date", "monthly_agg", phrases[pidx % len(phrases)], st, sm, sql, None, f"date_monthly_{spec.domain}_{tbl}", pidx)

    if mode == "date_after_before":
        yr = rng.choice((2022, 2023, 2024, 2025))
        is_after = rng.random() < 0.55
        s_val = rng.choice(cfg["statuses"])
        thr = rng.choice(cfg["thresholds"])
        k = rng.choice(_LIMITS)
        if is_after:
            cut = f"{yr + 1}-01-01"
            pred = f"{dcol} >= {_fmt_date_lit(cut, dialect)}"
            tword = f"after {yr}"
        else:
            cut = f"{yr}-01-01"
            pred = f"{dcol} < {_fmt_date_lit(cut, dialect)}"
            tword = f"before {yr}"
        ord_dir = rng.choice(("DESC", "ASC"))
        cols = ", ".join(cfg["cols"])
        base = (
            f"SELECT {cols}\nFROM {tbl}\n"
            f"WHERE {pred} AND {_pred_expr(cfg['status_col'], s_val)} AND {metric} >= {thr}\n"
            f"ORDER BY {dcol} {ord_dir}, {cfg['pk']} ASC"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Top {k} {s_val.lower()} {tbl} {tword} with {mlabel} >= {thr} ordered by {dcol} {ord_dir.lower()}",
            f"Find {k} {tbl} dated {tword}, {cfg['status_col']}={s_val}, min {metric} {thr} ({ord_dir.lower()})",
            f"List up to {k} {tbl} records {tword} where {cfg['status_col']} is {s_val} and {metric} at least {thr}",
        )
        return SyntheticCandidate(spec.domain, dialect, "date", "date_after_before", phrases[pidx % len(phrases)], st, sm, sql, None, f"date_ab_{spec.domain}_{tbl}", pidx)

    if mode == "date_range":
        d1, d2 = _random_date_pair(rng)
        d_val = rng.choice(cfg["dims"])
        s_val = rng.choice(cfg["statuses"])
        k = rng.choice(_LIMITS)
        ord_dir = rng.choice(("DESC", "ASC"))
        cols = ", ".join(cfg["cols"])
        base = (
            f"SELECT {cols}\nFROM {tbl}\n"
            f"WHERE {dcol} >= {_fmt_date_lit(d1, dialect)} AND {dcol} < {_fmt_date_lit(d2, dialect)} "
            f"AND {_pred_expr(cfg['dim_col'], d_val)} AND {_pred_expr(cfg['status_col'], s_val)}\n"
            f"ORDER BY {metric} {ord_dir}"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Show {k} {tbl} for {cfg['dim_col']} {d_val} and {cfg['status_col']} {s_val} from {d1} up to {d2} sorted by {metric} {ord_dir.lower()}",
            f"Fetch top {k} {d_val} {s_val.lower()} {tbl} between {d1} and {d2} ordered {ord_dir.lower()} by {mlabel}",
            f"Retrieve {k} {tbl} rows in window [{d1}, {d2}) matching {d_val}/{s_val}, {metric} {ord_dir.lower()}",
        )
        return SyntheticCandidate(spec.domain, dialect, "date", "date_range", phrases[pidx % len(phrases)], st, sm, sql, None, f"date_range_{spec.domain}_{tbl}", pidx)

    # date_year_agg
    d1, d2 = _random_date_pair(rng)
    agg_fn, agg_word = rng.choice(_AGGS)
    gcol = rng.choice((cfg["dim_col"], cfg["dim2_col"], cfg["status_col"]))
    sql = (
        f"SELECT {gcol}, COUNT(*) AS row_count, {agg_fn}({metric}) AS metric_val\n"
        f"FROM {tbl}\n"
        f"WHERE {dcol} >= {_fmt_date_lit(d1, dialect)} AND {dcol} < {_fmt_date_lit(d2, dialect)}\n"
        f"GROUP BY {gcol}\n"
        f"ORDER BY metric_val DESC"
    )
    phrases = (
        f"Breakdown of {agg_word} {mlabel} by {gcol} in {tbl} between {d1} and {d2}",
        f"Show count and {agg_word} {metric} per {gcol} for {tbl} dated {d1} through {d2}",
        f"Summarize {tbl} by {gcol} from {d1} to {d2} with {agg_word} {mlabel}",
    )
    return SyntheticCandidate(spec.domain, dialect, "date", "date_year_agg", phrases[pidx % len(phrases)], st, sm, sql, None, f"date_agg_{spec.domain}_{tbl}", pidx)


def _gen_analytic(rng: random.Random, spec: DomainSpec, dialect: str, pidx: int) -> SyntheticCandidate:
    # Choose analytic category respecting dialect rules (QUALIFY=Teradata, CONNECT BY=Oracle)
    if dialect == "teradata":
        mode = rng.choices(("qualify", "analytic_window"), weights=(0.55, 0.45), k=1)[0]
    elif dialect == "oracle":
        mode = rng.choices(("top_n_per_group", "analytic_window", "connect_by"), weights=(0.40, 0.35, 0.25), k=1)[0]
    else:
        mode = rng.choices(("top_n_per_group", "analytic_window"), weights=(0.50, 0.50), k=1)[0]

    if mode == "connect_by":
        h = spec.hierarchy
        st, sm = _sub_schema(spec, h.table)
        variant = rng.choice(("all_tree", "by_status", "by_region", "limited_depth"))
        extra_where = ""
        extra_txt = ""
        sqlite_extra = ""
        max_lvl = rng.choice((2, 3))
        if variant == "by_status":
            extra_where = "\nWHERE status = 'ACTIVE'"
            extra_txt = " filtering to ACTIVE rows"
            sqlite_extra = " WHERE status = 'ACTIVE'"
        elif variant == "by_region":
            reg_vals = spec.catalog.tables[h.table].get_column(h.extra_col).sample_values  # type: ignore[union-attr]
            rv = rng.choice(reg_vals)
            extra_where = f"\nWHERE {h.extra_col} = '{rv}'"
            extra_txt = f" for {h.extra_col} {rv}"
            sqlite_extra = f" WHERE {h.extra_col} = '{rv}'"
        elif variant == "limited_depth":
            extra_where = f"\nWHERE LEVEL <= {max_lvl}"
            extra_txt = f" up to depth {max_lvl}"
            sqlite_extra = f" WHERE org_level <= {max_lvl}"

        k = rng.choice((5, 8, 10, 12, 15, 20, 24))
        use_root = rng.random() < 0.35
        start_val = f"{h.id_col} = {rng.choice((1, 2))}" if use_root else f"{h.parent_col} IS NULL"
        start_txt = f"starting at {start_val}" if use_root else "starting from root nodes"

        gold_sql = (
            f"SELECT {h.id_col}, {h.name_col}, {h.parent_col}, LEVEL AS org_level\n"
            f"FROM {h.table}"
            f"{extra_where}\n"
            f"START WITH {start_val}\n"
            f"CONNECT BY PRIOR {h.id_col} = {h.parent_col}\n"
            f"ORDER BY org_level ASC, {h.id_col} ASC\n"
            f"FETCH FIRST {k} ROWS ONLY"
        )
        # Note: in Oracle WHERE filters post-CONNECT BY; apply same semantics in outer SELECT of recursive CTE
        sqlite_sql = (
            f"WITH RECURSIVE tree AS (\n"
            f"  SELECT {h.id_col}, {h.name_col}, {h.parent_col}, {h.extra_col}, status, 1 AS org_level\n"
            f"  FROM {h.table}\n"
            f"  WHERE {start_val}\n"
            f"  UNION ALL\n"
            f"  SELECT c.{h.id_col}, c.{h.name_col}, c.{h.parent_col}, c.{h.extra_col}, c.status, t.org_level + 1\n"
            f"  FROM {h.table} c\n"
            f"  INNER JOIN tree t ON c.{h.parent_col} = t.{h.id_col}\n"
            f"  WHERE t.org_level < 10\n"
            f")\n"
            f"SELECT {h.id_col}, {h.name_col}, {h.parent_col}, org_level\n"
            f"FROM tree"
            f"{sqlite_extra}\n"
            f"ORDER BY org_level ASC, {h.id_col} ASC\n"
            f"LIMIT {k}"
        )
        phrases = (
            f"Traverse the {h.table} hierarchy using CONNECT BY {start_txt}{extra_txt}, limit {k} rows",
            f"Show up to {k} {h.table} rows with hierarchy depth LEVEL via CONNECT BY {start_txt}{extra_txt}",
            f"Build Oracle hierarchical tree over {h.table} {start_txt}{extra_txt} (first {k} rows)",
        )
        return SyntheticCandidate(spec.domain, "oracle", "analytic", "connect_by", phrases[pidx % len(phrases)], st, sm, gold_sql, sqlite_sql, f"ana_connect_by_{spec.domain}_{h.table}", pidx)

    cfg = rng.choice(_ANALYTIC_CFGS[spec.domain])
    tbl = cfg["table"]
    st, sm = _sub_schema(spec, tbl)
    pcol = rng.choice(cfg["part_dims"])
    metric = cfg["metric"]
    id_col = cfg["id_col"]
    ord_dir, ord_word = rng.choice(_DIRECTIONS)
    use_status = bool(cfg["status_col"]) and rng.random() < 0.70
    w_preds: list[str] = []
    w_txts: list[str] = []
    if use_status:
        sv = rng.choice(cfg["statuses"])
        w_preds.append(_pred_expr(cfg["status_col"], sv))
        w_txts.append(f"{cfg['status_col']}={sv}")
    if cfg["date_col"] and rng.random() < 0.65:
        d1, d2 = _random_date_pair(rng)
        w_preds.append(f"{cfg['date_col']} >= {_fmt_date_lit(d1, dialect)} AND {cfg['date_col']} < {_fmt_date_lit(d2, dialect)}")
        w_txts.append(f"from {d1} to {d2}")
    where_sql = f"\nWHERE {' AND '.join(w_preds)}" if w_preds else ""
    where_txt = f" ({', '.join(w_txts)})" if w_txts else ""

    if mode == "qualify":
        n_val = rng.choice((1, 2, 3, 4))
        win_fn = rng.choice(("ROW_NUMBER", "RANK", "DENSE_RANK"))
        ord_by_col = rng.choice((metric, cfg["date_col"])) if cfg["date_col"] else metric
        sql = (
            f"SELECT {id_col}, {pcol}, {ord_by_col}, {metric}\n"
            f"FROM {tbl}"
            f"{where_sql}\n"
            f"QUALIFY {win_fn}() OVER (PARTITION BY {pcol} ORDER BY {ord_by_col} {ord_dir}, {id_col} ASC) <= {n_val}\n"
            f"ORDER BY {pcol} ASC, {ord_by_col} {ord_dir}"
        )
        # Avoid duplicate column if ord_by_col == metric
        if ord_by_col == metric:
            sql = (
                f"SELECT {id_col}, {pcol}, {metric}\n"
                f"FROM {tbl}"
                f"{where_sql}\n"
                f"QUALIFY {win_fn}() OVER (PARTITION BY {pcol} ORDER BY {metric} {ord_dir}, {id_col} ASC) <= {n_val}\n"
                f"ORDER BY {pcol} ASC, {metric} {ord_dir}"
            )
        phrases = (
            f"Using Teradata QUALIFY {win_fn}, keep top {n_val} {ord_word} {ord_by_col} rows per {pcol} in {tbl}{where_txt}",
            f"For each {pcol} in {tbl}{where_txt}, select top {n_val} rows by {ord_by_col} {ord_dir.lower()} using QUALIFY {win_fn}",
            f"Top {n_val} per {pcol} from {tbl}{where_txt} ranked {ord_dir.lower()} on {ord_by_col} (Teradata QUALIFY)",
        )
        return SyntheticCandidate(spec.domain, "teradata", "analytic", "qualify", phrases[pidx % len(phrases)], st, sm, sql, None, f"ana_qualify_{spec.domain}_{tbl}", pidx)

    if mode == "top_n_per_group":
        n_val = rng.choice((1, 2, 3, 4))
        win_fn = rng.choice(("ROW_NUMBER", "RANK", "DENSE_RANK"))
        ord_by_col = rng.choice((metric, cfg["date_col"])) if cfg["date_col"] else metric
        proj = f"{id_col}, {pcol}, {metric}" if ord_by_col == metric else f"{id_col}, {pcol}, {ord_by_col}, {metric}"
        base = (
            f"WITH ranked_rows AS (\n"
            f"  SELECT {proj},\n"
            f"         {win_fn}() OVER (PARTITION BY {pcol} ORDER BY {ord_by_col} {ord_dir}, {id_col} ASC) AS rn\n"
            f"  FROM {tbl}"
            f"{where_sql}\n"
            f")\n"
            f"SELECT {proj}\n"
            f"FROM ranked_rows\n"
            f"WHERE rn <= {n_val}\n"
            f"ORDER BY {pcol} ASC, {ord_by_col} {ord_dir}"
        )
        phrases = (
            f"Top {n_val} {tbl} per {pcol} ranked by {ord_by_col} {ord_dir.lower()} using {win_fn}{where_txt}",
            f"Find the {n_val} {ord_word} {ord_by_col} records in each {pcol} of {tbl}{where_txt} ({win_fn})",
            f"Using a CTE and {win_fn}, return up to {n_val} {tbl} rows per {pcol}{where_txt} ordered by {ord_by_col} {ord_dir.lower()}",
        )
        return SyntheticCandidate(spec.domain, dialect, "analytic", "top_n_per_group", phrases[pidx % len(phrases)], st, sm, base, None, f"ana_topn_{spec.domain}_{tbl}", pidx)

    # analytic_window (running sum / partition avg / rank)
    win_kind = rng.choice(("running_sum", "partition_avg", "rank_metric"))
    k = rng.choice((5, 8, 10, 12, 15, 20))
    if win_kind == "running_sum":
        ord_col = cfg["date_col"] or id_col
        base = (
            f"SELECT {id_col}, {pcol}, {metric},\n"
            f"       SUM({metric}) OVER (PARTITION BY {pcol} ORDER BY {ord_col} ASC, {id_col} ASC) AS running_total\n"
            f"FROM {tbl}"
            f"{where_sql}\n"
            f"ORDER BY {pcol} ASC, {ord_col} ASC, {id_col} ASC"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Calculate running total of {metric} partitioned by {pcol} ordered by {ord_col} in {tbl}{where_txt}, first {k} rows",
            f"Show cumulative {metric} per {pcol} across {ord_col} in {tbl}{where_txt} (limit {k})",
            f"Compute window SUM({metric}) over {pcol} by {ord_col} from {tbl}{where_txt}, top {k}",
        )
    elif win_kind == "partition_avg":
        base = (
            f"SELECT {id_col}, {pcol}, {metric},\n"
            f"       AVG({metric}) OVER (PARTITION BY {pcol}) AS group_avg\n"
            f"FROM {tbl}"
            f"{where_sql}\n"
            f"ORDER BY {metric} {ord_dir}, {id_col} ASC"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Show {tbl} {metric} alongside partition average per {pcol}{where_txt} ({ord_dir.lower()}, top {k})",
            f"Compare each {tbl} row's {metric} against AVG({metric}) within its {pcol}{where_txt}, return {k}",
            f"Attach window average {metric} by {pcol} to {tbl}{where_txt}, sorted {ord_dir.lower()} limit {k}",
        )
    else:
        win_fn = rng.choice(("RANK", "DENSE_RANK"))
        base = (
            f"SELECT {id_col}, {pcol}, {metric},\n"
            f"       {win_fn}() OVER (PARTITION BY {pcol} ORDER BY {metric} {ord_dir}) AS metric_rank\n"
            f"FROM {tbl}"
            f"{where_sql}\n"
            f"ORDER BY {pcol} ASC, metric_rank ASC, {id_col} ASC"
        )
        sql = _wrap_limit(base, k, dialect)
        phrases = (
            f"Assign {win_fn} of {metric} ({ord_word} first) within each {pcol} in {tbl}{where_txt}, first {k} rows",
            f"Rank {tbl} rows by {metric} {ord_dir.lower()} per {pcol} using {win_fn}{where_txt} (limit {k})",
            f"Compute {win_fn} over {pcol} ordered by {metric} {ord_dir.lower()} on {tbl}{where_txt}, top {k}",
        )
    return SyntheticCandidate(spec.domain, dialect, "analytic", "analytic_window", phrases[pidx % len(phrases)], st, sm, sql, None, f"ana_win_{spec.domain}_{tbl}_{win_kind}", pidx)


def generate_candidates(
    complexity: str,
    *,
    seed: int = 42,
    domains: tuple[str, ...] = ("banking", "telecom", "retail"),
) -> Iterator[SyntheticCandidate]:
    """Infinite deterministic stream of parameterized SQL + question candidates for a complexity stratum."""
    rng = random.Random(f"data_gen:{complexity}:{seed}")
    specs = [get_domain_catalog(d) for d in domains]
    gen_fn = {
        "basic": _gen_basic,
        "join": _gen_join,
        "date": _gen_date,
        "analytic": _gen_analytic,
    }.get(complexity)
    if gen_fn is None:
        raise ValueError(f"Unsupported complexity {complexity!r}.")
    idx = 0
    while True:
        spec = specs[idx % len(specs)]
        dialect = _pick_dialect(rng)
        yield gen_fn(rng, spec, dialect, idx)
        idx += 1
