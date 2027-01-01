"""Enterprise Oracle/Teradata-flavoured domain schemas and deterministic SQLite fixture databases."""

from __future__ import annotations

import datetime
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from micro_llm.context_pack import ColumnMeta, ForeignKeyEdge, SchemaCatalog, TableMeta

DOMAINS: tuple[str, ...] = ("banking", "telecom", "retail")


@dataclass(frozen=True)
class HierarchyInfo:
    table: str
    id_col: str
    name_col: str
    parent_col: str
    extra_col: str


@dataclass
class DomainSpec:
    domain: str
    catalog: SchemaCatalog
    schema_tables: dict[str, list[str]]
    metadata: dict[str, dict[str, Any]]
    hierarchy: HierarchyInfo
    schema_prefix: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _build_banking_catalog(schema_prefix: str | None = None) -> tuple[SchemaCatalog, HierarchyInfo]:
    sch = schema_prefix
    tables: dict[str, TableMeta] = {
        "branches": TableMeta(
            name="branches",
            schema=sch,
            comment="Bank branch hierarchy and regional footprint",
            row_count=1_250,
            primary_index=["branch_id"],
            stats_fresh=True,
            synonyms=["office", "bank_branches"],
            columns=[
                ColumnMeta("branch_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("branch_name", "VARCHAR2(80)"),
                ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC", "LATAM")),
                ColumnMeta("country", "VARCHAR2(40)", sample_values=("US", "UK", "DE", "SG")),
                ColumnMeta("parent_branch_id", "INTEGER", is_fk=True, fk_target="branches.branch_id", nullable=True),
                ColumnMeta("opened_date", "DATE"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "CLOSED")),
            ],
        ),
        "customers": TableMeta(
            name="customers",
            schema=sch,
            comment="Retail and institutional banking clients",
            row_count=2_400_000,
            primary_index=["customer_id"],
            stats_fresh=True,
            synonyms=["clients", "account_holders"],
            columns=[
                ColumnMeta("customer_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("full_name", "VARCHAR2(120)"),
                ColumnMeta("segment", "VARCHAR2(20)", sample_values=("ENTERPRISE", "RETAIL", "VIP", "SMB")),
                ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC", "LATAM")),
                ColumnMeta("branch_id", "INTEGER", is_fk=True, fk_target="branches.branch_id"),
                ColumnMeta("kyc_status", "VARCHAR2(16)", sample_values=("ACTIVE", "PENDING", "FROZEN")),
                ColumnMeta("onboarded_date", "DATE"),
                ColumnMeta("credit_score", "INTEGER"),
            ],
        ),
        "accounts": TableMeta(
            name="accounts",
            schema=sch,
            comment="Deposit, savings, and treasury bank accounts",
            row_count=4_800_000,
            primary_index=["account_id"],
            partition_columns=["opened_date"],
            stats_fresh=True,
            synonyms=["bank_accounts", "deposits"],
            columns=[
                ColumnMeta("account_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("customer_id", "INTEGER", is_fk=True, fk_target="customers.customer_id"),
                ColumnMeta("branch_id", "INTEGER", is_fk=True, fk_target="branches.branch_id"),
                ColumnMeta("account_type", "VARCHAR2(20)", sample_values=("CHECKING", "SAVINGS", "TREASURY", "CD")),
                ColumnMeta("balance", "DECIMAL(16,2)"),
                ColumnMeta("currency", "CHAR(3)", sample_values=("USD", "EUR", "GBP")),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "CLOSED", "FROZEN")),
                ColumnMeta("opened_date", "DATE", is_partition_key=True),
            ],
        ),
        "cards": TableMeta(
            name="cards",
            schema=sch,
            comment="Debit and credit cards issued against accounts",
            row_count=3_100_000,
            primary_index=["card_id"],
            partition_columns=["issued_date"],
            stats_fresh=True,
            synonyms=["payment_cards", "debit_cards", "credit_cards"],
            columns=[
                ColumnMeta("card_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("account_id", "INTEGER", is_fk=True, fk_target="accounts.account_id"),
                ColumnMeta("customer_id", "INTEGER", is_fk=True, fk_target="customers.customer_id"),
                ColumnMeta("card_network", "VARCHAR2(16)", sample_values=("VISA", "MASTERCARD", "AMEX")),
                ColumnMeta("card_type", "VARCHAR2(16)", sample_values=("DEBIT", "CREDIT")),
                ColumnMeta("credit_limit", "DECIMAL(14,2)"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "FROZEN", "CLOSED")),
                ColumnMeta("issued_date", "DATE", is_partition_key=True),
            ],
        ),
        "transactions": TableMeta(
            name="transactions",
            schema=sch,
            comment="High-volume banking ledger transactions",
            row_count=185_000_000,
            primary_index=["account_id"],
            partition_columns=["txn_date"],
            stats_fresh=True,
            synonyms=["ledger", "txns", "movements"],
            columns=[
                ColumnMeta("txn_id", "BIGINT", is_pk=True),
                ColumnMeta("account_id", "INTEGER", is_fk=True, fk_target="accounts.account_id", is_primary_index=True),
                ColumnMeta("card_id", "INTEGER", is_fk=True, fk_target="cards.card_id", nullable=True),
                ColumnMeta("txn_date", "DATE", is_partition_key=True),
                ColumnMeta("txn_type", "VARCHAR2(16)", sample_values=("DEBIT", "CREDIT", "WIRE", "FEE")),
                ColumnMeta("channel", "VARCHAR2(16)", sample_values=("WEB", "MOBILE", "BRANCH", "POS")),
                ColumnMeta("amount", "DECIMAL(14,2)"),
                ColumnMeta("currency", "CHAR(3)", sample_values=("USD", "EUR", "GBP")),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("COMPLETED", "PENDING", "REVERSED")),
            ],
        ),
        "loans": TableMeta(
            name="loans",
            schema=sch,
            comment="Mortgage, auto, and commercial loan portfolio",
            row_count=920_000,
            primary_index=["loan_id"],
            partition_columns=["origination_date"],
            stats_fresh=False,
            synonyms=["mortgages", "credit_facilities"],
            columns=[
                ColumnMeta("loan_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("customer_id", "INTEGER", is_fk=True, fk_target="customers.customer_id"),
                ColumnMeta("branch_id", "INTEGER", is_fk=True, fk_target="branches.branch_id"),
                ColumnMeta("loan_type", "VARCHAR2(20)", sample_values=("MORTGAGE", "AUTO", "COMMERCIAL", "PERSONAL")),
                ColumnMeta("principal_amount", "DECIMAL(16,2)"),
                ColumnMeta("interest_rate", "DECIMAL(6,3)"),
                ColumnMeta("origination_date", "DATE", is_partition_key=True),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "CLOSED", "DELINQUENT")),
            ],
        ),
    }
    fks = [
        ForeignKeyEdge("branches", "parent_branch_id", "branches", "branch_id"),
        ForeignKeyEdge("customers", "branch_id", "branches", "branch_id"),
        ForeignKeyEdge("accounts", "customer_id", "customers", "customer_id"),
        ForeignKeyEdge("accounts", "branch_id", "branches", "branch_id"),
        ForeignKeyEdge("cards", "account_id", "accounts", "account_id"),
        ForeignKeyEdge("cards", "customer_id", "customers", "customer_id"),
        ForeignKeyEdge("transactions", "account_id", "accounts", "account_id"),
        ForeignKeyEdge("transactions", "card_id", "cards", "card_id"),
        ForeignKeyEdge("loans", "customer_id", "customers", "customer_id"),
        ForeignKeyEdge("loans", "branch_id", "branches", "branch_id"),
    ]
    cat = SchemaCatalog(tables=tables, foreign_keys=fks, glossary={"AUM": "Sum of active account balances"})
    hier = HierarchyInfo("branches", "branch_id", "branch_name", "parent_branch_id", "region")
    return cat, hier


def _build_telecom_catalog(schema_prefix: str | None = None) -> tuple[SchemaCatalog, HierarchyInfo]:
    sch = schema_prefix
    tables: dict[str, TableMeta] = {
        "regions": TableMeta(
            name="regions",
            schema=sch,
            comment="Hierarchical telecom network region tree",
            row_count=340,
            primary_index=["region_id"],
            stats_fresh=True,
            synonyms=["network_regions", "markets"],
            columns=[
                ColumnMeta("region_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("region_name", "VARCHAR2(64)"),
                ColumnMeta("market_code", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC", "LATAM")),
                ColumnMeta("parent_region_id", "INTEGER", is_fk=True, fk_target="regions.region_id", nullable=True),
                ColumnMeta("launch_date", "DATE"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "MAINTENANCE")),
            ],
        ),
        "plans": TableMeta(
            name="plans",
            schema=sch,
            comment="Mobile and broadband tariff plans",
            row_count=210,
            primary_index=["plan_id"],
            stats_fresh=True,
            synonyms=["tariffs", "rate_plans"],
            columns=[
                ColumnMeta("plan_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("plan_name", "VARCHAR2(64)"),
                ColumnMeta("plan_tier", "VARCHAR2(16)", sample_values=("PREPAID", "POSTPAID", "ENTERPRISE", "VIP")),
                ColumnMeta("monthly_fee", "DECIMAL(10,2)"),
                ColumnMeta("data_cap_gb", "INTEGER"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "RETIRED")),
            ],
        ),
        "subscribers": TableMeta(
            name="subscribers",
            schema=sch,
            comment="Telecom subscriber accounts",
            row_count=18_500_000,
            primary_index=["subscriber_id"],
            stats_fresh=True,
            synonyms=["customers", "msisdn_accounts"],
            columns=[
                ColumnMeta("subscriber_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("subscriber_name", "VARCHAR2(100)"),
                ColumnMeta("region_id", "INTEGER", is_fk=True, fk_target="regions.region_id"),
                ColumnMeta("segment", "VARCHAR2(16)", sample_values=("RETAIL", "ENTERPRISE", "VIP", "SMB")),
                ColumnMeta("channel", "VARCHAR2(16)", sample_values=("WEB", "MOBILE", "BRANCH", "POS")),
                ColumnMeta("activated_date", "DATE"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "SUSPENDED", "CHURNED")),
            ],
        ),
        "subscriptions": TableMeta(
            name="subscriptions",
            schema=sch,
            comment="Subscriber-to-plan service enrollments",
            row_count=24_000_000,
            primary_index=["subscriber_id"],
            partition_columns=["start_date"],
            stats_fresh=True,
            synonyms=["enrollments", "contracts"],
            columns=[
                ColumnMeta("subscription_id", "INTEGER", is_pk=True),
                ColumnMeta("subscriber_id", "INTEGER", is_fk=True, fk_target="subscribers.subscriber_id", is_primary_index=True),
                ColumnMeta("plan_id", "INTEGER", is_fk=True, fk_target="plans.plan_id"),
                ColumnMeta("start_date", "DATE", is_partition_key=True),
                ColumnMeta("monthly_charge", "DECIMAL(10,2)"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "PENDING", "CANCELLED")),
            ],
        ),
        "usage_events": TableMeta(
            name="usage_events",
            schema=sch,
            comment="Call, SMS, and mobile data usage CDR summary",
            row_count=640_000_000,
            primary_index=["subscriber_id"],
            partition_columns=["event_date"],
            stats_fresh=True,
            synonyms=["cdrs", "telemetry"],
            columns=[
                ColumnMeta("event_id", "BIGINT", is_pk=True),
                ColumnMeta("subscriber_id", "INTEGER", is_fk=True, fk_target="subscribers.subscriber_id", is_primary_index=True),
                ColumnMeta("region_id", "INTEGER", is_fk=True, fk_target="regions.region_id"),
                ColumnMeta("event_date", "DATE", is_partition_key=True),
                ColumnMeta("event_type", "VARCHAR2(16)", sample_values=("DATA", "VOICE", "SMS", "ROAMING")),
                ColumnMeta("duration_sec", "INTEGER"),
                ColumnMeta("charge_amount", "DECIMAL(12,2)"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("BILLED", "PENDING", "WAIVED")),
            ],
        ),
        "billing_invoices": TableMeta(
            name="billing_invoices",
            schema=sch,
            comment="Monthly telecom subscriber billing invoices",
            row_count=120_000_000,
            primary_index=["subscriber_id"],
            partition_columns=["invoice_date"],
            stats_fresh=False,
            synonyms=["invoices", "bills"],
            columns=[
                ColumnMeta("invoice_id", "INTEGER", is_pk=True),
                ColumnMeta("subscriber_id", "INTEGER", is_fk=True, fk_target="subscribers.subscriber_id", is_primary_index=True),
                ColumnMeta("subscription_id", "INTEGER", is_fk=True, fk_target="subscriptions.subscription_id"),
                ColumnMeta("invoice_date", "DATE", is_partition_key=True),
                ColumnMeta("due_amount", "DECIMAL(12,2)"),
                ColumnMeta("paid_amount", "DECIMAL(12,2)"),
                ColumnMeta("payment_method", "VARCHAR2(16)", sample_values=("CARD", "BANK", "AUTOPAY", "CASH")),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("PAID", "PENDING", "OVERDUE")),
            ],
        ),
    }
    fks = [
        ForeignKeyEdge("regions", "parent_region_id", "regions", "region_id"),
        ForeignKeyEdge("subscribers", "region_id", "regions", "region_id"),
        ForeignKeyEdge("subscriptions", "subscriber_id", "subscribers", "subscriber_id"),
        ForeignKeyEdge("subscriptions", "plan_id", "plans", "plan_id"),
        ForeignKeyEdge("usage_events", "subscriber_id", "subscribers", "subscriber_id"),
        ForeignKeyEdge("usage_events", "region_id", "regions", "region_id"),
        ForeignKeyEdge("billing_invoices", "subscriber_id", "subscribers", "subscriber_id"),
        ForeignKeyEdge("billing_invoices", "subscription_id", "subscriptions", "subscription_id"),
    ]
    cat = SchemaCatalog(tables=tables, foreign_keys=fks, glossary={"ARPU": "Average revenue per active subscriber"})
    hier = HierarchyInfo("regions", "region_id", "region_name", "parent_region_id", "market_code")
    return cat, hier


def _build_retail_catalog(schema_prefix: str | None = None) -> tuple[SchemaCatalog, HierarchyInfo]:
    sch = schema_prefix
    tables: dict[str, TableMeta] = {
        "categories": TableMeta(
            name="categories",
            schema=sch,
            comment="Merchandise category taxonomy tree",
            row_count=480,
            primary_index=["category_id"],
            stats_fresh=True,
            synonyms=["product_categories", "departments"],
            columns=[
                ColumnMeta("category_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("category_name", "VARCHAR2(64)"),
                ColumnMeta("department_code", "VARCHAR2(16)", sample_values=("TECH", "HOME", "APPAREL", "FOOD")),
                ColumnMeta("parent_category_id", "INTEGER", is_fk=True, fk_target="categories.category_id", nullable=True),
                ColumnMeta("created_date", "DATE"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "ARCHIVED")),
            ],
        ),
        "stores": TableMeta(
            name="stores",
            schema=sch,
            comment="Physical and e-commerce retail stores",
            row_count=2_150,
            primary_index=["store_id"],
            stats_fresh=True,
            synonyms=["locations", "outlets"],
            columns=[
                ColumnMeta("store_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("store_name", "VARCHAR2(80)"),
                ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC", "LATAM")),
                ColumnMeta("channel", "VARCHAR2(16)", sample_values=("WEB", "MOBILE", "BRANCH", "POS")),
                ColumnMeta("opened_date", "DATE"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "CLOSED")),
            ],
        ),
        "customers": TableMeta(
            name="customers",
            schema=sch,
            comment="Retail loyalty and guest shoppers",
            row_count=9_200_000,
            primary_index=["customer_id"],
            stats_fresh=True,
            synonyms=["shoppers", "buyers"],
            columns=[
                ColumnMeta("customer_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("customer_name", "VARCHAR2(100)"),
                ColumnMeta("segment", "VARCHAR2(16)", sample_values=("RETAIL", "VIP", "SMB", "ENTERPRISE")),
                ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC", "LATAM")),
                ColumnMeta("signup_date", "DATE"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "INACTIVE")),
            ],
        ),
        "products": TableMeta(
            name="products",
            schema=sch,
            comment="Retail SKU catalog",
            row_count=145_000,
            primary_index=["product_id"],
            stats_fresh=True,
            synonyms=["items", "skus"],
            columns=[
                ColumnMeta("product_id", "INTEGER", is_pk=True, is_primary_index=True),
                ColumnMeta("product_name", "VARCHAR2(100)"),
                ColumnMeta("category_id", "INTEGER", is_fk=True, fk_target="categories.category_id"),
                ColumnMeta("brand", "VARCHAR2(40)", sample_values=("NORTHSTAR", "APEX", "CREST", "NOVA")),
                ColumnMeta("unit_price", "DECIMAL(10,2)"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "DISCONTINUED")),
            ],
        ),
        "orders": TableMeta(
            name="orders",
            schema=sch,
            comment="Customer purchase orders",
            row_count=78_000_000,
            primary_index=["customer_id"],
            partition_columns=["order_date"],
            stats_fresh=True,
            synonyms=["purchases", "sales_orders"],
            columns=[
                ColumnMeta("order_id", "INTEGER", is_pk=True),
                ColumnMeta("customer_id", "INTEGER", is_fk=True, fk_target="customers.customer_id", is_primary_index=True),
                ColumnMeta("store_id", "INTEGER", is_fk=True, fk_target="stores.store_id"),
                ColumnMeta("order_date", "DATE", is_partition_key=True),
                ColumnMeta("channel", "VARCHAR2(16)", sample_values=("WEB", "MOBILE", "BRANCH", "POS")),
                ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC", "LATAM")),
                ColumnMeta("total_amount", "DECIMAL(14,2)"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("COMPLETED", "PENDING", "CANCELLED")),
            ],
        ),
        "order_items": TableMeta(
            name="order_items",
            schema=sch,
            comment="Line items within retail orders",
            row_count=230_000_000,
            primary_index=["order_id"],
            stats_fresh=True,
            synonyms=["line_items", "basket_items"],
            columns=[
                ColumnMeta("item_id", "BIGINT", is_pk=True),
                ColumnMeta("order_id", "INTEGER", is_fk=True, fk_target="orders.order_id", is_primary_index=True),
                ColumnMeta("product_id", "INTEGER", is_fk=True, fk_target="products.product_id"),
                ColumnMeta("quantity", "INTEGER"),
                ColumnMeta("line_amount", "DECIMAL(12,2)"),
                ColumnMeta("discount_pct", "DECIMAL(5,2)"),
            ],
        ),
        "returns": TableMeta(
            name="returns",
            schema=sch,
            comment="Order returns and refunds",
            row_count=6_400_000,
            primary_index=["order_id"],
            partition_columns=["return_date"],
            stats_fresh=False,
            synonyms=["refunds", "rma"],
            columns=[
                ColumnMeta("return_id", "INTEGER", is_pk=True),
                ColumnMeta("order_id", "INTEGER", is_fk=True, fk_target="orders.order_id", is_primary_index=True),
                ColumnMeta("return_date", "DATE", is_partition_key=True),
                ColumnMeta("reason", "VARCHAR2(24)", sample_values=("DAMAGED", "WRONG_SIZE", "CHANGED_MIND", "LATE")),
                ColumnMeta("refund_amount", "DECIMAL(12,2)"),
                ColumnMeta("status", "VARCHAR2(16)", sample_values=("APPROVED", "PENDING", "REJECTED")),
            ],
        ),
    }
    fks = [
        ForeignKeyEdge("categories", "parent_category_id", "categories", "category_id"),
        ForeignKeyEdge("products", "category_id", "categories", "category_id"),
        ForeignKeyEdge("orders", "customer_id", "customers", "customer_id"),
        ForeignKeyEdge("orders", "store_id", "stores", "store_id"),
        ForeignKeyEdge("order_items", "order_id", "orders", "order_id"),
        ForeignKeyEdge("order_items", "product_id", "products", "product_id"),
        ForeignKeyEdge("returns", "order_id", "orders", "order_id"),
    ]
    cat = SchemaCatalog(tables=tables, foreign_keys=fks, glossary={"GMV": "Sum of completed order total_amount"})
    hier = HierarchyInfo("categories", "category_id", "category_name", "parent_category_id", "department_code")
    return cat, hier


def get_domain_catalog(domain: str, schema_prefix: str | None = None) -> DomainSpec:
    """Return full DomainSpec for 'banking', 'telecom', or 'retail'."""
    d = domain.lower().strip()
    if d == "banking":
        cat, hier = _build_banking_catalog(schema_prefix)
    elif d == "telecom":
        cat, hier = _build_telecom_catalog(schema_prefix)
    elif d == "retail":
        cat, hier = _build_retail_catalog(schema_prefix)
    else:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {DOMAINS}.")

    schema_tables = cat.to_schema_tables()
    metadata: dict[str, dict[str, Any]] = {}
    for tname, tmeta in cat.tables.items():
        metadata[tname] = {
            "primary_index": list(tmeta.primary_index),
            "partition_columns": list(tmeta.partition_columns),
            "row_count": tmeta.row_count,
            "stats_fresh": tmeta.stats_fresh,
            "synonyms": list(tmeta.synonyms),
            "comment": tmeta.comment,
        }
    return DomainSpec(
        domain=d,
        catalog=cat,
        schema_tables=schema_tables,
        metadata=metadata,
        hierarchy=hier,
        schema_prefix=schema_prefix,
    )


def sample_domain_schema(
    domain: str,
    rng: random.Random,
    *,
    schema_prefix: str | None = None,
) -> DomainSpec:
    """Sample a domain schema spec with optional randomized dialect-appropriate schema prefix."""
    spec = get_domain_catalog(domain, schema_prefix=schema_prefix)
    # Shuffle table insertion order only in metadata copy to keep schema sampling varied
    items = list(spec.schema_tables.items())
    rng.shuffle(items)
    spec.schema_tables = dict(items)
    return spec


def _rand_date(rng: random.Random, start: datetime.date, end: datetime.date) -> str:
    delta = (end - start).days
    return (start + datetime.timedelta(days=rng.randint(0, delta))).isoformat()


def _seed_banking_db(conn: sqlite3.Connection, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE branches (
            branch_id INTEGER PRIMARY KEY,
            branch_name TEXT NOT NULL,
            region TEXT NOT NULL,
            country TEXT NOT NULL,
            parent_branch_id INTEGER,
            opened_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            segment TEXT NOT NULL,
            region TEXT NOT NULL,
            branch_id INTEGER NOT NULL,
            kyc_status TEXT NOT NULL,
            onboarded_date TEXT NOT NULL,
            credit_score INTEGER NOT NULL
        );
        CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            branch_id INTEGER NOT NULL,
            account_type TEXT NOT NULL,
            balance REAL NOT NULL,
            currency TEXT NOT NULL,
            status TEXT NOT NULL,
            opened_date TEXT NOT NULL
        );
        CREATE TABLE cards (
            card_id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            customer_id INTEGER NOT NULL,
            card_network TEXT NOT NULL,
            card_type TEXT NOT NULL,
            credit_limit REAL NOT NULL,
            status TEXT NOT NULL,
            issued_date TEXT NOT NULL
        );
        CREATE TABLE transactions (
            txn_id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            card_id INTEGER,
            txn_date TEXT NOT NULL,
            txn_type TEXT NOT NULL,
            channel TEXT NOT NULL,
            amount REAL NOT NULL,
            currency TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE loans (
            loan_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            branch_id INTEGER NOT NULL,
            loan_type TEXT NOT NULL,
            principal_amount REAL NOT NULL,
            interest_rate REAL NOT NULL,
            origination_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """
    )
    start_d = datetime.date(2022, 1, 1)
    end_d = datetime.date(2026, 6, 30)
    regions = ("NA", "EMEA", "APAC", "LATAM")
    countries = {"NA": "US", "EMEA": "UK", "APAC": "SG", "LATAM": "BR"}

    # 3-level branch hierarchy (2 roots -> 6 regional hubs -> 16 local branches = 24)
    branches = []
    bid = 1
    roots = []
    for rname, reg in (("Global HQ West", "NA"), ("Global HQ East", "EMEA")):
        branches.append((bid, rname, reg, countries[reg], None, "2010-01-15", "ACTIVE"))
        roots.append((bid, reg))
        bid += 1
    hubs = []
    for i in range(6):
        parent_id, _ = roots[i % len(roots)]
        reg = regions[i % len(regions)]
        branches.append((bid, f"Hub Branch {i + 1}", reg, countries[reg], parent_id, _rand_date(rng, datetime.date(2015, 1, 1), datetime.date(2020, 12, 31)), "ACTIVE"))
        hubs.append((bid, reg))
        bid += 1
    for i in range(16):
        parent_id, reg = hubs[i % len(hubs)]
        status = "ACTIVE" if i % 5 != 0 else "CLOSED"
        branches.append((bid, f"Local Branch {i + 1}", reg, countries[reg], parent_id, _rand_date(rng, datetime.date(2018, 1, 1), end_d), status))
        bid += 1
    conn.executemany("INSERT INTO branches VALUES (?, ?, ?, ?, ?, ?, ?)", branches)

    segments = ("ENTERPRISE", "RETAIL", "VIP", "SMB")
    kyc_statuses = ("ACTIVE", "ACTIVE", "ACTIVE", "PENDING", "FROZEN")
    customers = [
        (
            cid,
            f"Client {cid:03d}",
            segments[cid % len(segments)],
            regions[cid % len(regions)],
            rng.randint(1, len(branches)),
            kyc_statuses[cid % len(kyc_statuses)],
            _rand_date(rng, datetime.date(2019, 1, 1), end_d),
            rng.randint(560, 845),
        )
        for cid in range(1, 41)
    ]
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", customers)

    # Leave customers 34..40 without accounts or loans (~17.5%) for anti-join tests
    acct_types = ("CHECKING", "SAVINGS", "TREASURY", "CD")
    currencies = ("USD", "EUR", "GBP")
    acct_statuses = ("ACTIVE", "ACTIVE", "ACTIVE", "CLOSED", "FROZEN")
    accounts = []
    for aid in range(1, 56):
        cid = ((aid - 1) % 33) + 1
        accounts.append(
            (
                aid,
                cid,
                rng.randint(1, len(branches)),
                acct_types[aid % len(acct_types)],
                round(rng.uniform(250.0, 250_000.0), 2),
                currencies[aid % len(currencies)],
                acct_statuses[aid % len(acct_statuses)],
                _rand_date(rng, start_d, end_d),
            )
        )
    conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", accounts)

    # Leave accounts 46..55 without cards or transactions for anti-join tests
    networks = ("VISA", "MASTERCARD", "AMEX")
    card_types = ("DEBIT", "CREDIT")
    card_statuses = ("ACTIVE", "ACTIVE", "FROZEN", "CLOSED")
    cards = []
    acct_to_card: dict[int, int] = {}
    for kid in range(1, 46):
        aid = kid
        cid = accounts[aid - 1][1]
        cards.append(
            (
                kid,
                aid,
                cid,
                networks[kid % len(networks)],
                card_types[kid % len(card_types)],
                round(rng.uniform(2_000.0, 75_000.0), 2),
                card_statuses[kid % len(card_statuses)],
                _rand_date(rng, start_d, end_d),
            )
        )
        acct_to_card[aid] = kid
    conn.executemany("INSERT INTO cards VALUES (?, ?, ?, ?, ?, ?, ?, ?)", cards)

    txn_types = ("DEBIT", "CREDIT", "WIRE", "FEE")
    channels = ("WEB", "MOBILE", "BRANCH", "POS")
    txn_statuses = ("COMPLETED", "COMPLETED", "COMPLETED", "PENDING", "REVERSED")
    txns = []
    for tid in range(1, 281):
        aid = ((tid - 1) % 45) + 1
        txns.append(
            (
                tid,
                aid,
                acct_to_card.get(aid) if tid % 4 != 0 else None,
                _rand_date(rng, start_d, end_d),
                txn_types[tid % len(txn_types)],
                channels[tid % len(channels)],
                round(rng.uniform(15.0, 18_500.0), 2),
                currencies[tid % len(currencies)],
                txn_statuses[tid % len(txn_statuses)],
            )
        )
    conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", txns)

    loan_types = ("MORTGAGE", "AUTO", "COMMERCIAL", "PERSONAL")
    loan_statuses = ("ACTIVE", "ACTIVE", "CLOSED", "DELINQUENT")
    loans = [
        (
            lid,
            ((lid - 1) % 28) + 1,
            rng.randint(1, len(branches)),
            loan_types[lid % len(loan_types)],
            round(rng.uniform(8_000.0, 650_000.0), 2),
            round(rng.uniform(2.9, 8.75), 3),
            _rand_date(rng, start_d, end_d),
            loan_statuses[lid % len(loan_statuses)],
        )
        for lid in range(1, 41)
    ]
    conn.executemany("INSERT INTO loans VALUES (?, ?, ?, ?, ?, ?, ?, ?)", loans)


def _seed_telecom_db(conn: sqlite3.Connection, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE regions (
            region_id INTEGER PRIMARY KEY,
            region_name TEXT NOT NULL,
            market_code TEXT NOT NULL,
            parent_region_id INTEGER,
            launch_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE plans (
            plan_id INTEGER PRIMARY KEY,
            plan_name TEXT NOT NULL,
            plan_tier TEXT NOT NULL,
            monthly_fee REAL NOT NULL,
            data_cap_gb INTEGER NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE subscribers (
            subscriber_id INTEGER PRIMARY KEY,
            subscriber_name TEXT NOT NULL,
            region_id INTEGER NOT NULL,
            segment TEXT NOT NULL,
            channel TEXT NOT NULL,
            activated_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE subscriptions (
            subscription_id INTEGER PRIMARY KEY,
            subscriber_id INTEGER NOT NULL,
            plan_id INTEGER NOT NULL,
            start_date TEXT NOT NULL,
            monthly_charge REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE usage_events (
            event_id INTEGER PRIMARY KEY,
            subscriber_id INTEGER NOT NULL,
            region_id INTEGER NOT NULL,
            event_date TEXT NOT NULL,
            event_type TEXT NOT NULL,
            duration_sec INTEGER NOT NULL,
            charge_amount REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE billing_invoices (
            invoice_id INTEGER PRIMARY KEY,
            subscriber_id INTEGER NOT NULL,
            subscription_id INTEGER NOT NULL,
            invoice_date TEXT NOT NULL,
            due_amount REAL NOT NULL,
            paid_amount REAL NOT NULL,
            payment_method TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """
    )
    start_d = datetime.date(2022, 1, 1)
    end_d = datetime.date(2026, 6, 30)
    markets = ("NA", "EMEA", "APAC", "LATAM")

    regions = [
        (1, "Global Core North", "NA", None, "2012-01-01", "ACTIVE"),
        (2, "Global Core East", "EMEA", None, "2012-06-01", "ACTIVE"),
    ]
    rid = 3
    mids = []
    for i in range(6):
        regions.append((rid, f"Zone {i + 1}", markets[i % 4], 1 if i % 2 == 0 else 2, "2017-01-01", "ACTIVE"))
        mids.append((rid, markets[i % 4]))
        rid += 1
    for i in range(12):
        pid, mk = mids[i % len(mids)]
        regions.append((rid, f"Metro Cluster {i + 1}", mk, pid, _rand_date(rng, datetime.date(2019, 1, 1), end_d), "ACTIVE" if i % 6 != 0 else "MAINTENANCE"))
        rid += 1
    conn.executemany("INSERT INTO regions VALUES (?, ?, ?, ?, ?, ?)", regions)

    tiers = ("PREPAID", "POSTPAID", "ENTERPRISE", "VIP")
    plans = [
        (
            p,
            f"Plan {tiers[p % 4]} {p}",
            tiers[p % 4],
            round(rng.uniform(19.99, 199.99), 2),
            rng.choice([10, 25, 50, 100, 250]),
            "ACTIVE" if p % 5 != 0 else "RETIRED",
        )
        for p in range(1, 17)
    ]
    conn.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?, ?)", plans)

    segments = ("RETAIL", "ENTERPRISE", "VIP", "SMB")
    channels = ("WEB", "MOBILE", "BRANCH", "POS")
    sub_statuses = ("ACTIVE", "ACTIVE", "ACTIVE", "SUSPENDED", "CHURNED")
    subscribers = [
        (
            sid,
            f"Subscriber {sid:03d}",
            rng.randint(1, len(regions)),
            segments[sid % 4],
            channels[sid % 4],
            _rand_date(rng, datetime.date(2019, 1, 1), end_d),
            sub_statuses[sid % len(sub_statuses)],
        )
        for sid in range(1, 41)
    ]
    conn.executemany("INSERT INTO subscribers VALUES (?, ?, ?, ?, ?, ?, ?)", subscribers)

    # Leave subscribers 34..40 without subscriptions/invoices/usage
    enroll_statuses = ("ACTIVE", "ACTIVE", "PENDING", "CANCELLED")
    subscriptions = [
        (
            x,
            ((x - 1) % 33) + 1,
            rng.randint(1, len(plans)),
            _rand_date(rng, start_d, end_d),
            round(rng.uniform(20.0, 220.0), 2),
            enroll_statuses[x % 4],
        )
        for x in range(1, 46)
    ]
    conn.executemany("INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?)", subscriptions)

    ev_types = ("DATA", "VOICE", "SMS", "ROAMING")
    ev_statuses = ("BILLED", "BILLED", "PENDING", "WAIVED")
    usage = [
        (
            eid,
            ((eid - 1) % 30) + 1,
            rng.randint(1, len(regions)),
            _rand_date(rng, start_d, end_d),
            ev_types[eid % 4],
            rng.randint(30, 3600),
            round(rng.uniform(0.5, 48.0), 2),
            ev_statuses[eid % 4],
        )
        for eid in range(1, 261)
    ]
    conn.executemany("INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", usage)

    pay_methods = ("CARD", "BANK", "AUTOPAY", "CASH")
    inv_statuses = ("PAID", "PAID", "PENDING", "OVERDUE")
    invoices = []
    for iid in range(1, 201):
        sub_row = subscriptions[(iid - 1) % 38]
        due = round(rng.uniform(25.0, 350.0), 2)
        st = inv_statuses[iid % 4]
        paid = due if st == "PAID" else (0.0 if st == "OVERDUE" else round(due * 0.5, 2))
        invoices.append((iid, sub_row[1], sub_row[0], _rand_date(rng, start_d, end_d), due, paid, pay_methods[iid % 4], st))
    conn.executemany("INSERT INTO billing_invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?)", invoices)


def _seed_retail_db(conn: sqlite3.Connection, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY,
            category_name TEXT NOT NULL,
            department_code TEXT NOT NULL,
            parent_category_id INTEGER,
            created_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE stores (
            store_id INTEGER PRIMARY KEY,
            store_name TEXT NOT NULL,
            region TEXT NOT NULL,
            channel TEXT NOT NULL,
            opened_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            customer_name TEXT NOT NULL,
            segment TEXT NOT NULL,
            region TEXT NOT NULL,
            signup_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category_id INTEGER NOT NULL,
            brand TEXT NOT NULL,
            unit_price REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            store_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            channel TEXT NOT NULL,
            region TEXT NOT NULL,
            total_amount REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            line_amount REAL NOT NULL,
            discount_pct REAL NOT NULL
        );
        CREATE TABLE returns (
            return_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            return_date TEXT NOT NULL,
            reason TEXT NOT NULL,
            refund_amount REAL NOT NULL,
            status TEXT NOT NULL
        );
        """
    )
    start_d = datetime.date(2022, 1, 1)
    end_d = datetime.date(2026, 6, 30)
    depts = ("TECH", "HOME", "APPAREL", "FOOD")
    regions = ("NA", "EMEA", "APAC", "LATAM")
    channels = ("WEB", "MOBILE", "BRANCH", "POS")

    cats = [
        (1, "Electronics", "TECH", None, "2018-01-01", "ACTIVE"),
        (2, "Living", "HOME", None, "2018-01-01", "ACTIVE"),
    ]
    cid = 3
    mids = []
    for i in range(6):
        cats.append((cid, f"Subcat {i + 1}", depts[i % 4], 1 if i % 2 == 0 else 2, "2019-01-01", "ACTIVE"))
        mids.append((cid, depts[i % 4]))
        cid += 1
    for i in range(12):
        pid, dp = mids[i % len(mids)]
        cats.append((cid, f"Leaf Cat {i + 1}", dp, pid, "2020-01-01", "ACTIVE" if i % 6 != 0 else "ARCHIVED"))
        cid += 1
    conn.executemany("INSERT INTO categories VALUES (?, ?, ?, ?, ?, ?)", cats)

    stores = [
        (sid, f"Store {sid:02d}", regions[sid % 4], channels[sid % 4], _rand_date(rng, datetime.date(2016, 1, 1), end_d), "ACTIVE" if sid % 6 != 0 else "CLOSED")
        for sid in range(1, 21)
    ]
    conn.executemany("INSERT INTO stores VALUES (?, ?, ?, ?, ?, ?)", stores)

    segments = ("RETAIL", "VIP", "SMB", "ENTERPRISE")
    customers = [
        (
            cu,
            f"Shopper {cu:03d}",
            segments[cu % 4],
            regions[cu % 4],
            _rand_date(rng, datetime.date(2019, 1, 1), end_d),
            "ACTIVE" if cu % 5 != 0 else "INACTIVE",
        )
        for cu in range(1, 41)
    ]
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", customers)

    brands = ("NORTHSTAR", "APEX", "CREST", "NOVA")
    products = [
        (pr, f"SKU-{pr:03d}", rng.randint(1, len(cats)), brands[pr % 4], round(rng.uniform(9.5, 899.0), 2), "ACTIVE" if pr % 7 != 0 else "DISCONTINUED")
        for pr in range(1, 31)
    ]
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)", products)

    # Leave customers 34..40 without orders for anti-join tests
    ord_statuses = ("COMPLETED", "COMPLETED", "COMPLETED", "PENDING", "CANCELLED")
    orders = [
        (
            oid,
            ((oid - 1) % 33) + 1,
            rng.randint(1, len(stores)),
            _rand_date(rng, start_d, end_d),
            channels[oid % 4],
            regions[oid % 4],
            round(rng.uniform(25.0, 4_500.0), 2),
            ord_statuses[oid % len(ord_statuses)],
        )
        for oid in range(1, 201)
    ]
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)", orders)

    # Leave orders 166..200 without returns and 181..200 without order_items
    items = [
        (
            it,
            ((it - 1) % 180) + 1,
            rng.randint(1, len(products)),
            rng.randint(1, 6),
            round(rng.uniform(15.0, 1_200.0), 2),
            round(rng.choice([0.0, 5.0, 10.0, 15.0]), 2),
        )
        for it in range(1, 261)
    ]
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", items)

    reasons = ("DAMAGED", "WRONG_SIZE", "CHANGED_MIND", "LATE")
    ret_statuses = ("APPROVED", "APPROVED", "PENDING", "REJECTED")
    returns = [
        (
            rt,
            ((rt - 1) % 110) + 1,
            _rand_date(rng, start_d, end_d),
            reasons[rt % 4],
            round(rng.uniform(10.0, 450.0), 2),
            ret_statuses[rt % 4],
        )
        for rt in range(1, 56)
    ]
    conn.executemany("INSERT INTO returns VALUES (?, ?, ?, ?, ?, ?)", returns)


def create_domain_fixture_db(
    domain: str,
    db_path: str | Path = ":memory:",
    *,
    seed: int = 42,
) -> sqlite3.Connection:
    """Create a deterministically seeded, read-only SQLite fixture DB for the requested domain."""
    d = domain.lower().strip()
    if d not in DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {DOMAINS}.")
    conn = sqlite3.connect(str(db_path))
    rng = random.Random(f"{d}:{seed}")
    if d == "banking":
        _seed_banking_db(conn, rng)
    elif d == "telecom":
        _seed_telecom_db(conn, rng)
    else:
        _seed_retail_db(conn, rng)
    conn.commit()
    # Enforce strict read-only mode during SQL execution verification
    conn.execute("PRAGMA query_only = ON;")
    return conn
