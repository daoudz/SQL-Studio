"""Local Enterprise Demo Database & Multi-Dialect Sandbox Runner."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import random
import re
import sqlite3
import time
from typing import Any

from db_connectors.base import (
    BaseDBConnector,
    ColumnSchema,
    ConnectionConfig,
    ExplainPlanResult,
    QueryResult,
    SchemaMetadata,
    TableSchema,
    strip_explain_prefix,
)
from sql_engine.dialects import SQLDialect
from sql_engine.parser import parse_sql
from sql_engine.transpiler import transpile_sql


DEFAULT_SANDBOX_DB = Path(__file__).resolve().parent.parent / "data" / "enterprise_demo.db"

SANDBOX_SCHEMA_VERSION = 2
SANDBOX_SEED_RNG_SEED = 20260401

SANDBOX_TABLE_TARGETS: dict[str, int] = {
    "departments": 25,
    "employees": 250,
    "customers": 1500,
    "products": 150,
    "orders": 6000,
    "order_items": 12000,
    "accounts": 2000,
    "transactions": 10000,
    "vendors": 200,
    "invoices": 3000,
    "warehouses": 30,
    "shipments": 4000,
}

EXPECTED_TOTAL_ROWS = sum(SANDBOX_TABLE_TARGETS.values())  # 39,155

_DDL_SCRIPT = """
CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL,
    cost_center TEXT NOT NULL,
    location TEXT NOT NULL
);

CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    department_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    salary REAL NOT NULL,
    hire_date TEXT NOT NULL,
    manager_id INTEGER,
    FOREIGN KEY (department_id) REFERENCES departments(department_id)
);

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment TEXT NOT NULL,
    region TEXT NOT NULL,
    country TEXT NOT NULL,
    email TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_cost REAL NOT NULL,
    list_price REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    total_amount REAL NOT NULL,
    currency TEXT NOT NULL,
    region TEXT NOT NULL,
    sales_rep_id INTEGER,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (sales_rep_id) REFERENCES employees(employee_id)
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    discount_pct REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    account_type TEXT NOT NULL,
    balance REAL NOT NULL,
    currency TEXT NOT NULL,
    opened_date TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE transactions (
    txn_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    txn_date TEXT NOT NULL,
    txn_type TEXT NOT NULL,
    amount REAL NOT NULL,
    merchant TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE TABLE vendors (
    vendor_id INTEGER PRIMARY KEY,
    vendor_name TEXT NOT NULL,
    category TEXT NOT NULL,
    country TEXT NOT NULL,
    payment_terms TEXT NOT NULL,
    rating REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    vendor_id INTEGER NOT NULL,
    department_id INTEGER NOT NULL,
    invoice_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    net_amount REAL NOT NULL,
    tax_amount REAL NOT NULL,
    currency TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (vendor_id) REFERENCES vendors(vendor_id),
    FOREIGN KEY (department_id) REFERENCES departments(department_id)
);

CREATE TABLE warehouses (
    warehouse_id INTEGER PRIMARY KEY,
    warehouse_code TEXT NOT NULL UNIQUE,
    warehouse_name TEXT NOT NULL,
    region TEXT NOT NULL,
    country TEXT NOT NULL,
    capacity_units INTEGER NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    warehouse_id INTEGER NOT NULL,
    ship_date TEXT NOT NULL,
    delivery_date TEXT,
    freight_cost REAL NOT NULL,
    carrier TEXT NOT NULL,
    tracking_number TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id)
);

CREATE TABLE _sandbox_seed_meta (
    schema_version INTEGER PRIMARY KEY,
    total_rows INTEGER NOT NULL,
    seeded_at TEXT NOT NULL
);

CREATE INDEX idx_orders_customer_date ON orders(customer_id, order_date);
CREATE INDEX idx_order_items_order ON order_items(order_id);
CREATE INDEX idx_transactions_account_date ON transactions(account_id, txn_date);
CREATE INDEX idx_invoices_vendor ON invoices(vendor_id);
CREATE INDEX idx_shipments_order ON shipments(order_id);
"""

# Note: orders(status) is intentionally NOT indexed so EXPLAIN QUERY PLAN
# detects full table scans on status predicates.

_DROP_TABLES_ORDER = (
    "shipments",
    "warehouses",
    "invoices",
    "vendors",
    "transactions",
    "accounts",
    "order_items",
    "orders",
    "products",
    "customers",
    "employees",
    "departments",
    "_sandbox_seed_meta",
)


def _is_schema_current(conn: sqlite3.Connection) -> bool:
    """Fast check (< 1 ms) for whether the sandbox database is already at schema_version >= 2."""
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='_sandbox_seed_meta'"
        )
        if cur.fetchone() is None:
            return False

        cur.execute(
            "SELECT schema_version, total_rows FROM _sandbox_seed_meta "
            "WHERE schema_version >= ? ORDER BY schema_version DESC LIMIT 1",
            (SANDBOX_SCHEMA_VERSION,),
        )
        meta = cur.fetchone()
        if meta is None or int(meta[1]) < EXPECTED_TOTAL_ROWS:
            return False

        placeholders = ", ".join("?" for _ in SANDBOX_TABLE_TARGETS)
        cur.execute(
            f"SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ({placeholders})",
            tuple(SANDBOX_TABLE_TARGETS.keys()),
        )
        if int(cur.fetchone()[0]) != len(SANDBOX_TABLE_TARGETS):
            return False

        cur.execute("SELECT 1 FROM orders LIMIT 1 OFFSET ?", (SANDBOX_TABLE_TARGETS["orders"] - 1,))
        return cur.fetchone() is not None
    except sqlite3.Error:
        return False
    finally:
        cur.close()


def _rand_date(rng: random.Random, start: date, end: date, exclude: str | None = None) -> str:
    span = (end - start).days
    while True:
        val = (start + timedelta(days=rng.randint(0, span))).isoformat()
        if exclude is None or val != exclude:
            return val


def _generate_seed_data() -> dict[str, list[tuple[Any, ...]]]:
    """Deterministically generate all 39,155 rows across 12 enterprise tables."""
    rng = random.Random(SANDBOX_SEED_RNG_SEED)

    # 1. Departments (25 rows; anchors: 10..60)
    departments: list[tuple[Any, ...]] = [
        (10, "Engineering", "CC-100", "San Francisco"),
        (20, "Enterprise Sales", "CC-200", "New York"),
        (30, "Data Platform", "CC-300", "London"),
        (40, "Finance & Risk", "CC-400", "Frankfurt"),
        (50, "Customer Success", "CC-500", "Singapore"),
        (60, "Security Operations", "CC-600", "Toronto"),
    ]
    dept_names = [
        "Cloud Infrastructure", "Product Management", "Revenue Operations",
        "Legal & Compliance", "Supply Chain Ops", "Global Procurement",
        "Partner Alliances", "Enterprise Support", "AI Research",
        "Platform Reliability", "Treasury Operations", "Internal Audit",
        "Corporate Strategy", "Field Marketing", "Solutions Engineering",
        "Database Engineering", "Quality Assurance", "Billing Operations",
        "Regional Logistics",
    ]
    dept_locations = [
        "San Francisco", "New York", "London", "Frankfurt", "Singapore",
        "Toronto", "Tokyo", "Austin", "Dublin", "Sydney", "Chicago", "Zurich",
    ]
    for idx, dname in enumerate(dept_names):
        dept_id = 70 + idx * 10
        departments.append(
            (dept_id, dname, f"CC-{700 + idx * 10}", dept_locations[idx % len(dept_locations)])
        )
    dept_ids = [d[0] for d in departments]

    # 2. Employees (250 rows; anchors: 101..112)
    employees: list[tuple[Any, ...]] = [
        (101, "Alice Morgan", 20, "VP Sales", 215000.0, "2020-03-15", None),
        (102, "Marcus Chen", 10, "Principal Architect", 205000.0, "2019-07-01", None),
        (103, "Priya Nair", 30, "Director Data Eng", 192000.0, "2021-01-12", None),
        (104, "David Weber", 40, "Finance Director", 184000.0, "2020-11-04", None),
        (105, "Sofia Alvarez", 20, "Enterprise AE", 148000.0, "2022-05-18", 101),
        (106, "Liam O'Connor", 20, "Enterprise AE", 152000.0, "2021-09-22", 101),
        (107, "Mei Lin", 30, "Staff SQL Engineer", 168000.0, "2022-02-10", 103),
        (108, "Omar Hassan", 10, "Senior Systems Eng", 159000.0, "2023-01-16", 102),
        (109, "Hannah Brooks", 50, "Solutions Architect", 142000.0, "2023-06-05", None),
        (110, "Kenji Sato", 60, "Security Lead", 174000.0, "2021-04-28", None),
        (111, "Elena Rossi", 40, "Risk Analyst", 121000.0, "2024-02-19", 104),
        (112, "Carlos Mendez", 20, "Account Executive", 131000.0, "2024-08-12", 101),
    ]
    first_names = [
        "James", "Olivia", "Noah", "Emma", "Lucas", "Mia", "Ethan", "Ava",
        "Daniel", "Chloe", "Benjamin", "Isabella", "Samuel", "Nadia", "Vikram",
        "Zoe", "Gabriel", "Hannah", "Mateo", "Leah", "Tariq", "Yuki", "Sven",
        "Clara", "Arjun", "Freya", "Henrik", "Maya", "Rafael", "Kira",
    ]
    last_names = [
        "Patel", "Kim", "Fischer", "Silva", "Dubois", "Tanaka", "Jensen",
        "Kowalski", "Wright", "Lopez", "Murphy", "Novak", "Singh", "Park",
        "Johansson", "Moreau", "Schmidt", "Garcia", "Takahashi", "Bennett",
        "Keller", "Reyes", "Vargas", "Costa", "Russo", "Sorensen", "Ali", "Cho",
    ]
    titles = [
        "Software Engineer", "Senior Software Engineer", "Staff Engineer",
        "Data Engineer", "Analytics Engineer", "Account Executive",
        "Enterprise AE", "Solutions Architect", "Financial Analyst",
        "Risk Manager", "Product Manager", "Security Engineer",
        "Database Administrator", "Operations Lead", "Customer Success Mgr",
    ]
    emp_start = date(2018, 1, 1)
    emp_end = date(2025, 12, 15)
    manager_pool = [101, 102, 103, 104, 109, 110]
    for emp_id in range(113, 351):
        full_name = f"{rng.choice(first_names)} {rng.choice(last_names)}"
        dept_id = rng.choice(dept_ids)
        title = rng.choice(titles)
        salary = round(rng.uniform(88000.0, 225000.0), 2)
        hire_dt = _rand_date(rng, emp_start, emp_end)
        mgr_id = None if emp_id <= 122 else rng.choice(manager_pool)
        employees.append((emp_id, full_name, dept_id, title, salary, hire_dt, mgr_id))
    sales_rep_ids = [e[0] for e in employees if e[2] == 20 or "AE" in e[3] or "Account" in e[3]]

    # 3. Customers (1,500 rows; anchors: 1..12 incl. 11 INACTIVE)
    customers: list[tuple[Any, ...]] = [
        (1, "Acme Financial Corp", "Enterprise", "NA", "USA", "ops@acmefin.com", "2022-01-15", "ACTIVE"),
        (2, "Nordic Telecom AB", "Enterprise", "EMEA", "Sweden", "data@nordictel.se", "2022-04-10", "ACTIVE"),
        (3, "Pacific Logistics Ltd", "Enterprise", "APAC", "Singapore", "it@paclog.sg", "2022-08-22", "ACTIVE"),
        (4, "Helios Energy GmbH", "Enterprise", "EMEA", "Germany", "bi@helios.de", "2023-01-09", "ACTIVE"),
        (5, "Summit Healthcare", "Enterprise", "NA", "USA", "analytics@summithc.com", "2023-03-14", "ACTIVE"),
        (6, "Andes Retail Group", "Mid-Market", "LATAM", "Chile", "erp@andesretail.cl", "2023-05-29", "ACTIVE"),
        (7, "Sakura FinTech KK", "Enterprise", "APAC", "Japan", "eng@sakurafin.jp", "2023-07-11", "ACTIVE"),
        (8, "Thames Insurance PLC", "Enterprise", "EMEA", "UK", "dba@thamesins.co.uk", "2023-09-03", "ACTIVE"),
        (9, "Redwood Manufacturing", "Mid-Market", "NA", "Canada", "ops@redwoodmfg.ca", "2024-01-20", "ACTIVE"),
        (10, "Atlas Airlines", "Enterprise", "EMEA", "France", "data@atlasair.fr", "2024-03-18", "ACTIVE"),
        (11, "Solstice Media", "SMB", "NA", "USA", "tech@solsticemedia.io", "2024-06-02", "INACTIVE"),
        (12, "Boreal Mining Corp", "Mid-Market", "NA", "Canada", "it@borealmining.ca", "2024-09-15", "ACTIVE"),
    ]
    company_prefixes = [
        "Apex", "Vertex", "Horizon", "Quantum", "Pinnacle", "Vanguard", "Stratos",
        "Meridian", "Cobalt", "Aether", "Catalyst", "Nimbus", "Beacon", "Orion",
        "Silverline", "Ironclad", "Crestview", "Keystone", "Halcyon", "Vector",
    ]
    company_sectors = [
        "Systems", "Capital", "Logistics", "Industries", "Dynamics", "Analytics",
        "Networks", "Holdings", "Commerce", "Robotics", "BioTech", "Energy",
        "Ventures", "Payments", "Freight", "Cloud", "Telecom", "Materials",
    ]
    company_suffixes = ["Corp", "Inc", "Ltd", "GmbH", "PLC", "Group", "AG", "SA"]
    region_countries: dict[str, tuple[str, ...]] = {
        "NA": ("USA", "Canada", "Mexico"),
        "EMEA": ("UK", "Germany", "France", "Sweden", "Netherlands", "Switzerland"),
        "APAC": ("Singapore", "Japan", "Australia", "South Korea", "India"),
        "LATAM": ("Brazil", "Chile", "Colombia", "Argentina"),
    }
    segments = ("Enterprise", "Enterprise", "Mid-Market", "Mid-Market", "SMB")
    cust_start = date(2021, 1, 1)
    cust_end = date(2026, 2, 15)
    for cust_id in range(13, 1501):
        region = rng.choice(("NA", "NA", "EMEA", "EMEA", "APAC", "LATAM"))
        country = rng.choice(region_countries[region])
        segment = rng.choice(segments)
        cname = f"{rng.choice(company_prefixes)} {rng.choice(company_sectors)} {rng.choice(company_suffixes)} #{cust_id}"
        slug = f"corp{cust_id}"
        email = f"data@{slug}.example.com"
        created_at = _rand_date(rng, cust_start, cust_end)
        status = "INACTIVE" if rng.random() < 0.08 else "ACTIVE"
        customers.append((cust_id, cname, segment, region, country, email, created_at, status))

    # 4. Products (150 rows; anchors: 1..8)
    products: list[tuple[Any, ...]] = [
        (1, "DB-ENT-01", "Enterprise Query Hub", "Database", 420.0, 2400.0, 1),
        (2, "AN-PRO-02", "Real-Time Analytics Engine", "Analytics", 650.0, 3800.0, 1),
        (3, "SEC-GRD-03", "SQL Governance & Audit Suite", "Security", 310.0, 1950.0, 1),
        (4, "CLD-CON-04", "Multi-Cloud Warehouse Connector", "Cloud", 280.0, 1600.0, 1),
        (5, "AI-OPT-05", "Micro-LLM Query Optimizer", "Analytics", 500.0, 3200.0, 1),
        (6, "ETL-PIP-06", "High-Throughput CDC Pipeline", "Cloud", 390.0, 2150.0, 1),
        (7, "SEC-VLT-07", "Zero-Trust Credential Vault", "Security", 190.0, 1250.0, 1),
        (8, "DB-MIG-08", "Oracle-to-Cloud Migration Pack", "Database", 450.0, 2750.0, 1),
    ]
    prod_categories = ["Database", "Analytics", "Security", "Cloud", "Governance", "Streaming"]
    prod_adjectives = ["Enterprise", "Managed", "Adaptive", "Federated", "Automated", "Distributed", "Elastic", "Core"]
    prod_nouns = ["Catalog", "Replication", "Profiler", "Masking", "Mesh", "Gateway", "Monitor", "Scheduler", "Bridge", "Accelerator"]
    for prod_id in range(9, 151):
        cat = prod_categories[(prod_id - 1) % len(prod_categories)]
        sku = f"{cat[:3].upper()}-PRD-{prod_id:03d}"
        pname = f"{rng.choice(prod_adjectives)} {cat} {rng.choice(prod_nouns)} v{(prod_id % 4) + 1}"
        unit_cost = round(rng.uniform(120.0, 1400.0), 2)
        list_price = round(unit_cost * rng.uniform(2.2, 5.5), 2)
        is_active = 0 if rng.random() < 0.07 else 1
        products.append((prod_id, sku, pname, cat, unit_cost, list_price, is_active))
    product_prices = {p[0]: p[5] for p in products}

    # 5. Orders (6,000 rows; anchors: 1001..1022 incl. 1007 on 2025-01-17)
    # Generated orders (order_id > 1022) MUST avoid order_date = '2025-01-17'.
    orders: list[tuple[Any, ...]] = [
        (1001, 1, "2024-02-14", "COMPLETED", 48200.00, "USD", "NA", 105),
        (1002, 2, "2024-03-21", "COMPLETED", 61500.00, "EUR", "EMEA", 106),
        (1003, 3, "2024-05-08", "COMPLETED", 34900.00, "USD", "APAC", 105),
        (1004, 4, "2024-07-19", "COMPLETED", 72400.00, "EUR", "EMEA", 106),
        (1005, 5, "2024-09-11", "CANCELLED", 18500.00, "USD", "NA", 112),
        (1006, 6, "2024-11-03", "COMPLETED", 22100.00, "USD", "LATAM", 112),
        (1007, 1, "2025-01-17", "COMPLETED", 95400.00, "USD", "NA", 105),
        (1008, 2, "2025-02-09", "COMPLETED", 54800.00, "EUR", "EMEA", 106),
        (1009, 7, "2025-03-04", "COMPLETED", 83200.00, "USD", "APAC", 105),
        (1010, 8, "2025-03-27", "COMPLETED", 67900.00, "GBP", "EMEA", 106),
        (1011, 3, "2025-04-15", "COMPLETED", 41300.00, "USD", "APAC", 105),
        (1012, 4, "2025-05-22", "COMPLETED", 112000.00, "EUR", "EMEA", 106),
        (1013, 5, "2025-06-18", "PENDING", 39600.00, "USD", "NA", 112),
        (1014, 9, "2025-07-09", "COMPLETED", 28750.00, "CAD", "NA", 112),
        (1015, 10, "2025-08-25", "COMPLETED", 88400.00, "EUR", "EMEA", 106),
        (1016, 1, "2025-10-11", "COMPLETED", 124500.00, "USD", "NA", 105),
        (1017, 7, "2025-11-19", "COMPLETED", 76100.00, "USD", "APAC", 105),
        (1018, 6, "2025-12-05", "PENDING", 19800.00, "USD", "LATAM", 112),
        (1019, 8, "2026-01-14", "COMPLETED", 91200.00, "GBP", "EMEA", 106),
        (1020, 10, "2026-02-08", "COMPLETED", 105600.00, "EUR", "EMEA", 106),
        (1021, 12, "2026-02-22", "PENDING", 31400.00, "CAD", "NA", 112),
        (1022, 1, "2026-03-01", "COMPLETED", 138000.00, "USD", "NA", 105),
    ]
    cust_region_map = {c[0]: c[3] for c in customers}
    cust_country_map = {c[0]: c[4] for c in customers}
    ord_start = date(2023, 1, 1)
    ord_end = date(2026, 3, 25)
    order_statuses = ("COMPLETED", "COMPLETED", "COMPLETED", "COMPLETED", "PENDING", "PROCESSING", "CANCELLED")
    region_currency = {"NA": "USD", "EMEA": "EUR", "APAC": "USD", "LATAM": "USD"}
    order_dates_map: dict[int, str] = {o[0]: o[2] for o in orders}

    for order_id in range(1023, 7001):
        cust_id = rng.randint(1, 1500)
        region = cust_region_map[cust_id]
        country = cust_country_map[cust_id]
        if country == "UK":
            currency = "GBP"
        elif country == "Canada":
            currency = "CAD"
        elif country == "Japan":
            currency = "JPY"
        else:
            currency = region_currency[region]
        odt = _rand_date(rng, ord_start, ord_end, exclude="2025-01-17")
        status = rng.choice(order_statuses)
        total_amount = round(rng.uniform(3500.0, 165000.0), 2)
        rep_id = rng.choice(sales_rep_ids)
        orders.append((order_id, cust_id, odt, status, total_amount, currency, region, rep_id))
        order_dates_map[order_id] = odt

    # 6. Order Items (12,000 rows; anchors: 1..16)
    order_items: list[tuple[Any, ...]] = [
        (1, 1001, 1, 10, 2400.0, 0.05),
        (2, 1001, 5, 8, 3200.0, 0.0),
        (3, 1002, 2, 12, 3800.0, 0.05),
        (4, 1002, 3, 10, 1950.0, 0.10),
        (5, 1007, 2, 15, 3800.0, 0.0),
        (6, 1007, 5, 12, 3200.0, 0.0),
        (7, 1009, 1, 18, 2400.0, 0.05),
        (8, 1009, 8, 16, 2750.0, 0.05),
        (9, 1012, 2, 20, 3800.0, 0.0),
        (10, 1012, 6, 16, 2150.0, 0.0),
        (11, 1016, 5, 25, 3200.0, 0.0),
        (12, 1016, 8, 16, 2750.0, 0.0),
        (13, 1019, 3, 24, 1950.0, 0.05),
        (14, 1019, 4, 28, 1600.0, 0.0),
        (15, 1022, 2, 25, 3800.0, 0.0),
        (16, 1022, 5, 15, 3200.0, 0.05),
    ]
    discounts = (0.0, 0.0, 0.05, 0.10, 0.15)
    for item_id in range(17, 12001):
        # Spread across orders 1023..7000 (~2 items per order)
        order_id = 1023 + ((item_id - 17) % 5978)
        prod_id = rng.randint(1, 150)
        qty = rng.randint(1, 30)
        unit_price = product_prices[prod_id]
        disc = rng.choice(discounts)
        order_items.append((item_id, order_id, prod_id, qty, unit_price, disc))

    # 7. Accounts (2,000 rows; anchors: 5001..5008)
    accounts: list[tuple[Any, ...]] = [
        (5001, 1, "CORPORATE_TREASURY", 1450000.00, "USD", "2022-01-20", "ACTIVE"),
        (5002, 2, "OPERATING", 820000.00, "EUR", "2022-04-15", "ACTIVE"),
        (5003, 3, "OPERATING", 510000.00, "USD", "2022-09-01", "ACTIVE"),
        (5004, 4, "CORPORATE_TREASURY", 1980000.00, "EUR", "2023-01-12", "ACTIVE"),
        (5005, 5, "SETTLEMENT", 430000.00, "USD", "2023-03-20", "ACTIVE"),
        (5006, 7, "CORPORATE_TREASURY", 1120000.00, "USD", "2023-07-18", "ACTIVE"),
        (5007, 8, "SETTLEMENT", 760000.00, "GBP", "2023-09-10", "ACTIVE"),
        (5008, 10, "OPERATING", 940000.00, "EUR", "2024-03-25", "ACTIVE"),
    ]
    account_types = ("CORPORATE_TREASURY", "OPERATING", "SETTLEMENT", "ESCROW")
    acct_statuses = ("ACTIVE", "ACTIVE", "ACTIVE", "FROZEN", "CLOSED")
    acct_start = date(2021, 2, 1)
    acct_end = date(2026, 2, 1)
    for acct_id in range(5009, 7001):
        cust_id = rng.randint(1, 1500)
        region = cust_region_map[cust_id]
        country = cust_country_map[cust_id]
        currency = "GBP" if country == "UK" else ("CAD" if country == "Canada" else region_currency[region])
        acct_type = rng.choice(account_types)
        balance = round(rng.uniform(25000.0, 2800000.0), 2)
        opened = _rand_date(rng, acct_start, acct_end)
        status = rng.choice(acct_statuses)
        accounts.append((acct_id, cust_id, acct_type, balance, currency, opened, status))

    # 8. Transactions (10,000 rows; anchors: 9001..9012)
    transactions: list[tuple[Any, ...]] = [
        (9001, 5001, "2025-01-18", "WIRE_IN", 95400.00, "Acme Treasury", "POSTED"),
        (9002, 5001, "2025-02-12", "ACH_OUT", -14200.00, "Cloud Compute Billing", "POSTED"),
        (9003, 5002, "2025-02-10", "WIRE_IN", 54800.00, "Nordic Settlement", "POSTED"),
        (9004, 5004, "2025-05-23", "WIRE_IN", 112000.00, "Helios Clearing", "POSTED"),
        (9005, 5006, "2025-03-05", "WIRE_IN", 83200.00, "SakuraFX", "POSTED"),
        (9006, 5007, "2025-03-28", "WIRE_IN", 67900.00, "Thames Clearing", "POSTED"),
        (9007, 5001, "2025-10-12", "WIRE_IN", 124500.00, "Acme Treasury", "POSTED"),
        (9008, 5008, "2025-08-26", "WIRE_IN", 88400.00, "Atlas Clearing", "POSTED"),
        (9009, 5007, "2026-01-15", "WIRE_IN", 91200.00, "Thames Clearing", "POSTED"),
        (9010, 5008, "2026-02-09", "WIRE_IN", 105600.00, "Atlas Clearing", "POSTED"),
        (9011, 5001, "2026-03-02", "WIRE_IN", 138000.00, "Acme Treasury", "POSTED"),
        (9012, 5005, "2025-06-19", "ACH_OUT", -8900.00, "Data Center Ops", "PENDING"),
    ]
    txn_types = ("WIRE_IN", "WIRE_OUT", "ACH_IN", "ACH_OUT", "FX_SETTLEMENT", "FEE")
    merchants = (
        "Global Clearing House", "Cloud Compute Billing", "EuroClear FX",
        "FedWire Settlement", "APAC Liquidity Pool", "Data Center Ops",
        "Enterprise Payroll", "Treasury Sweep", "Vendor AP Clearing",
        "Cross-Border FX Desk",
    )
    txn_statuses = ("POSTED", "POSTED", "POSTED", "POSTED", "PENDING", "REVERSED")
    txn_start = date(2024, 1, 1)
    txn_end = date(2026, 3, 25)
    for txn_id in range(9013, 19001):
        acct_id = 5001 + ((txn_id - 9013) % 2000)
        ttype = rng.choice(txn_types)
        amt = round(rng.uniform(500.0, 150000.0), 2)
        if ttype in ("WIRE_OUT", "ACH_OUT", "FEE"):
            amt = -amt
        tdt = _rand_date(rng, txn_start, txn_end)
        transactions.append(
            (txn_id, acct_id, tdt, ttype, amt, rng.choice(merchants), rng.choice(txn_statuses))
        )

    # 9. Vendors (200 rows; 1..200)
    vendors: list[tuple[Any, ...]] = []
    vendor_categories = ("Cloud Infrastructure", "Security", "Logistics", "Consulting", "Hardware", "Data Feeds")
    vendor_countries = ("USA", "UK", "Germany", "Singapore", "Canada", "Japan", "France", "Netherlands")
    payment_terms = ("NET_15", "NET_30", "NET_45", "NET_60")
    for vendor_id in range(1, 201):
        vname = f"{rng.choice(company_prefixes)} {rng.choice(vendor_categories)} Partners #{vendor_id}"
        vendors.append(
            (
                vendor_id,
                vname,
                vendor_categories[(vendor_id - 1) % len(vendor_categories)],
                rng.choice(vendor_countries),
                rng.choice(payment_terms),
                round(rng.uniform(3.2, 5.0), 2),
                "ACTIVE" if rng.random() > 0.06 else "SUSPENDED",
            )
        )

    # 10. Invoices (3,000 rows; 1..3000)
    invoices: list[tuple[Any, ...]] = []
    inv_statuses = ("PAID", "PAID", "PAID", "APPROVED", "PENDING", "DISPUTED")
    inv_currencies = ("USD", "EUR", "GBP", "CAD")
    inv_start = date(2023, 6, 1)
    inv_end = date(2026, 3, 15)
    for inv_id in range(1, 3001):
        vendor_id = rng.randint(1, 200)
        dept_id = rng.choice(dept_ids)
        inv_date_obj = inv_start + timedelta(days=rng.randint(0, (inv_end - inv_start).days))
        due_date_obj = inv_date_obj + timedelta(days=rng.choice((15, 30, 45, 60)))
        net_amt = round(rng.uniform(850.0, 95000.0), 2)
        tax_amt = round(net_amt * rng.choice((0.0, 0.07, 0.085, 0.19, 0.20)), 2)
        invoices.append(
            (
                inv_id,
                vendor_id,
                dept_id,
                inv_date_obj.isoformat(),
                due_date_obj.isoformat(),
                net_amt,
                tax_amt,
                rng.choice(inv_currencies),
                rng.choice(inv_statuses),
            )
        )

    # 11. Warehouses (30 rows; 1..30)
    warehouses: list[tuple[Any, ...]] = []
    wh_hubs = [
        ("NA", "USA", "Newark Hub"), ("NA", "USA", "Dallas Hub"), ("NA", "USA", "Seattle Hub"),
        ("NA", "Canada", "Toronto Hub"), ("NA", "Mexico", "Monterrey Hub"),
        ("EMEA", "UK", "London Gateway"), ("EMEA", "Germany", "Frankfurt Hub"),
        ("EMEA", "Netherlands", "Rotterdam Port"), ("EMEA", "France", "Lyon Depot"),
        ("EMEA", "Sweden", "Gothenburg Hub"),
        ("APAC", "Singapore", "Jurong Hub"), ("APAC", "Japan", "Tokyo Bay"),
        ("APAC", "Australia", "Sydney West"), ("APAC", "South Korea", "Incheon Hub"),
        ("LATAM", "Chile", "Santiago Hub"), ("LATAM", "Brazil", "Sao Paulo Hub"),
    ]
    for wh_id in range(1, 31):
        reg, ctry, hub_name = wh_hubs[(wh_id - 1) % len(wh_hubs)]
        code = f"WH-{reg}-{wh_id:02d}"
        wname = f"{hub_name} #{(wh_id - 1) // len(wh_hubs) + 1}"
        capacity = rng.randint(15000, 120000)
        warehouses.append((wh_id, code, wname, reg, ctry, capacity, 1 if wh_id != 29 else 0))

    # 12. Shipments (4,000 rows; 1..4000)
    shipments: list[tuple[Any, ...]] = []
    carriers = ("DHL Express", "FedEx Freight", "UPS Supply Chain", "Maersk Logistics", "Kuehne+Nagel")
    ship_statuses = ("DELIVERED", "DELIVERED", "DELIVERED", "IN_TRANSIT", "PENDING", "DELAYED")
    for ship_id in range(1, 4001):
        order_id = 1001 + ((ship_id - 1) * 3) % 6000
        wh_id = rng.randint(1, 30)
        base_dt = date.fromisoformat(order_dates_map[order_id])
        ship_dt_obj = base_dt + timedelta(days=rng.randint(1, 5))
        status = rng.choice(ship_statuses)
        if status in ("PENDING", "IN_TRANSIT"):
            deliv_dt: str | None = None
        else:
            deliv_dt = (ship_dt_obj + timedelta(days=rng.randint(2, 12))).isoformat()
        freight = round(rng.uniform(45.0, 2400.0), 2)
        carrier = rng.choice(carriers)
        tracking = f"{carrier[:3].upper()}{ship_id:08d}"
        shipments.append(
            (
                ship_id,
                order_id,
                wh_id,
                ship_dt_obj.isoformat(),
                deliv_dt,
                freight,
                carrier,
                tracking,
                status,
            )
        )

    return {
        "departments": departments,
        "employees": employees,
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "accounts": accounts,
        "transactions": transactions,
        "vendors": vendors,
        "invoices": invoices,
        "warehouses": warehouses,
        "shipments": shipments,
    }


def ensure_demo_database(db_path: str | Path | None = None, force: bool = False) -> Path:
    """Create, upgrade, and deterministically seed the 12-table (39,155-row) Enterprise SQLite database."""
    path = Path(db_path) if db_path else DEFAULT_SANDBOX_DB
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        if not force and _is_schema_current(conn):
            return path

        data = _generate_seed_data()
        total_rows = sum(len(rows) for rows in data.values())
        seeded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN IMMEDIATE;")
        if not force and _is_schema_current(conn):
            conn.rollback()
            return path

        for tbl in _DROP_TABLES_ORDER:
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')

        # executescript issues an implicit COMMIT, so run DDL statements individually inside our transaction
        for stmt in _DDL_SCRIPT.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                conn.execute(cleaned)

        conn.execute("PRAGMA foreign_keys = ON;")

        insert_specs = (
            ("departments", 4),
            ("employees", 7),
            ("customers", 8),
            ("products", 7),
            ("orders", 8),
            ("order_items", 6),
            ("accounts", 7),
            ("transactions", 7),
            ("vendors", 7),
            ("invoices", 9),
            ("warehouses", 7),
            ("shipments", 9),
        )
        cur = conn.cursor()
        try:
            for tbl, ncols in insert_specs:
                placeholders = ", ".join("?" for _ in range(ncols))
                cur.executemany(f'INSERT INTO "{tbl}" VALUES ({placeholders})', data[tbl])
            cur.execute(
                "INSERT INTO _sandbox_seed_meta (schema_version, total_rows, seeded_at) VALUES (?, ?, ?)",
                (SANDBOX_SCHEMA_VERSION, total_rows, seeded_at),
            )
        finally:
            cur.close()

        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()
    return path


_PLACEHOLDER_OUTSIDE_QUOTES_RE = re.compile(r"('(?:''|[^'])*')|(%s)|(?<!:):(\d+)\b")


def _normalize_sqlite_placeholders(sql: str, params: Any) -> str:
    """Adapt %s or positional :1 placeholders to '?' when executing sequences against SQLite."""
    if not isinstance(params, (list, tuple)):
        return sql

    def _repl(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(1)
        return "?"

    return _PLACEHOLDER_OUTSIDE_QUOTES_RE.sub(_repl, sql)


class SQLiteConnector(BaseDBConnector):
    """Native SQLite connector with optional multi-dialect sandbox emulation (Oracle/Teradata/MSSQL/MySQL)."""

    def __init__(self, config: ConnectionConfig, db_path: str | Path | None = None) -> None:
        super().__init__(config)
        if db_path:
            self.db_path = Path(db_path)
        elif config.database and config.database != ":memory:":
            self.db_path = Path(config.database)
        else:
            self.db_path = ensure_demo_database()

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            ensure_demo_database(self.db_path)
        conn = sqlite3.connect(str(self.db_path), timeout=self.config.timeout_seconds)
        conn.execute("PRAGMA foreign_keys = ON;")
        if self.config.read_only:
            conn.execute("PRAGMA query_only = ON;")
        return conn

    def test_connection(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        conn: sqlite3.Connection | None = None
        cur: sqlite3.Cursor | None = None
        try:
            conn = self._connect()
            cur = conn.cursor()
            ver = cur.execute("SELECT sqlite_version()").fetchone()[0]
            tbl_cnt = cur.execute(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '\\_sandbox\\_%' ESCAPE '\\'"
            ).fetchone()[0]
            return {
                "connected": True,
                "engine": self.config.engine.value,
                "dialect_emulated": self.config.use_sandbox_emulation and self.config.engine != SQLDialect.SQLITE,
                "server_version": f"SQLite {ver}" + (f" ({self.config.engine.value.upper()} Sandbox Emulator)" if self.config.use_sandbox_emulation else ""),
                "table_count": tbl_cnt,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "message": "Connection succeeded.",
            }
        except Exception as exc:
            return {
                "connected": False,
                "engine": self.config.engine.value,
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def health_check(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        conn: sqlite3.Connection | None = None
        cur: sqlite3.Cursor | None = None
        try:
            conn = self._connect()
            cur = conn.cursor()
            ver = cur.execute("SELECT sqlite_version()").fetchone()[0]
            tables = [
                str(r[0])
                for r in cur.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '\\_sandbox\\_%' ESCAPE '\\' "
                    "ORDER BY name"
                ).fetchall()
            ]
            total_rows = 0
            for tbl in tables:
                total_rows += int(cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            emulated = self.config.use_sandbox_emulation and self.config.engine != SQLDialect.SQLITE
            return {
                "connected": True,
                "engine": self.config.engine.value,
                "dialect_emulated": emulated,
                "server_version": f"SQLite {ver}" + (f" ({self.config.engine.value.upper()} Sandbox Emulator)" if emulated else ""),
                "table_count": len(tables),
                "total_rows": total_rows,
                "read_only": bool(self.config.read_only),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {
                "connected": False,
                "engine": self.config.engine.value,
                "read_only": bool(self.config.read_only),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc),
                "error_detail": {
                    "category": "CONNECTION_ERROR",
                    "code": None,
                    "retryable": False,
                    "message": str(exc),
                },
            }
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def execute_query(self, sql: str, max_rows: int | None = None, params: Any = None) -> QueryResult:
        t0 = time.perf_counter()
        parsed = parse_sql(sql)
        limit = max_rows or self.config.max_rows or 500
        warnings: list[str] = []
        dialect_emulated = False
        exec_sql = sql.strip().rstrip(";")

        if self.config.use_sandbox_emulation and self.config.engine != SQLDialect.SQLITE:
            trans = transpile_sql(exec_sql, source_dialect=self.config.engine, target_dialect=SQLDialect.SQLITE, pretty=False)
            exec_sql = trans.translated_sql
            dialect_emulated = True
            if trans.transformations:
                warnings.append(f"Sandbox emulated {self.config.engine.value.upper()} -> SQLite: " + "; ".join(trans.transformations[:3]))

        has_params = params is not None and (not isinstance(params, (list, tuple, dict)) or len(params) > 0)
        if has_params and dialect_emulated:
            exec_sql = _normalize_sqlite_placeholders(exec_sql, params)

        timeout_s = max(0.05, float(self.config.timeout_seconds or 30))
        deadline = time.monotonic() + timeout_s
        timed_out = False

        def _progress_handler() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        conn: sqlite3.Connection | None = None
        cur: sqlite3.Cursor | None = None
        try:
            conn = self._connect()
            conn.set_progress_handler(_progress_handler, 5000)
            cur = conn.cursor()
            if has_params:
                cur.execute(exec_sql, params)
            else:
                cur.execute(exec_sql)

            if cur.description is not None:
                columns = [desc[0] for desc in cur.description]
                fetched = cur.fetchmany(limit + 1)
                truncated = len(fetched) > limit
                rows = [list(r) for r in fetched[:limit]]
                return QueryResult(
                    success=True,
                    engine=self.config.engine.value,
                    statement_type=parsed.statement_type,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    truncated=truncated,
                    execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    executed_sql=exec_sql,
                    dialect_emulated=dialect_emulated,
                    warnings=warnings,
                )
            else:
                conn.commit()
                return QueryResult(
                    success=True,
                    engine=self.config.engine.value,
                    statement_type=parsed.statement_type,
                    rows_affected=max(0, cur.rowcount),
                    execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    executed_sql=exec_sql,
                    dialect_emulated=dialect_emulated,
                    warnings=warnings,
                )
        except Exception as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            err_msg = f"Query timed out after {timeout_s:.2f}s ({exc})" if timed_out else str(exc)
            return QueryResult(
                success=False,
                engine=self.config.engine.value,
                statement_type=parsed.statement_type,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                executed_sql=exec_sql,
                dialect_emulated=dialect_emulated,
                warnings=warnings,
                error=err_msg,
            )
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.set_progress_handler(None, 0)
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass

    def explain_query(self, sql: str) -> ExplainPlanResult:
        t0 = time.perf_counter()
        warnings: list[str] = []
        dialect_emulated = False
        exec_sql = strip_explain_prefix(sql)
        if not exec_sql:
            return ExplainPlanResult(
                success=False,
                engine=self.config.engine.value,
                error="SQL query is empty.",
            )

        if self.config.use_sandbox_emulation and self.config.engine != SQLDialect.SQLITE:
            trans = transpile_sql(exec_sql, source_dialect=self.config.engine, target_dialect=SQLDialect.SQLITE, pretty=False)
            exec_sql = trans.translated_sql
            dialect_emulated = True
            if trans.transformations:
                warnings.append(
                    f"Sandbox emulated {self.config.engine.value.upper()} -> SQLite: "
                    + "; ".join(trans.transformations[:3])
                )

        conn: sqlite3.Connection | None = None
        cur: sqlite3.Cursor | None = None
        try:
            conn = self._connect()
            cur = conn.cursor()
            rows = cur.execute(f"EXPLAIN QUERY PLAN {exec_sql}").fetchall()
            plan_rows: list[dict[str, Any]] = []
            plan_lines: list[str] = []
            for row in rows:
                step_id = int(row[0]) if len(row) > 0 else 0
                parent_id = int(row[1]) if len(row) > 1 else 0
                detail = str(row[3]) if len(row) > 3 else str(row[-1])
                plan_rows.append({"id": step_id, "parent": parent_id, "detail": detail})
                plan_lines.append(f"[{step_id} -> {parent_id}] {detail}")

                du = detail.upper()
                if du.startswith("SCAN ") and "USING INDEX" not in du and "USING COVERING INDEX" not in du and "CONSTANT ROW" not in du and "SUBQUERY" not in du:
                    warnings.append(f"Full table scan detected ({detail}): consider adding an index on filter/join columns.")
                elif "USE TEMP B-TREE" in du:
                    warnings.append(f"Temporary B-Tree sort/group detected ({detail}): consider a composite index matching ORDER BY/GROUP BY.")
                elif "AUTOMATIC" in du and "INDEX" in du:
                    warnings.append(f"Transient automatic index built at runtime ({detail}): consider creating a permanent index.")

            return ExplainPlanResult(
                success=True,
                engine=self.config.engine.value,
                plan_lines=plan_lines,
                plan_rows=plan_rows,
                warnings=warnings,
                executed_sql=exec_sql,
                dialect_emulated=dialect_emulated,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return ExplainPlanResult(
                success=False,
                engine=self.config.engine.value,
                warnings=warnings,
                executed_sql=exec_sql,
                dialect_emulated=dialect_emulated,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=str(exc),
            )
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def introspect_schema(self) -> SchemaMetadata:
        conn: sqlite3.Connection | None = None
        cur: sqlite3.Cursor | None = None
        tables: list[TableSchema] = []
        try:
            conn = self._connect()
            cur = conn.cursor()
            rows = cur.execute(
                "SELECT name, type FROM sqlite_master "
                "WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' "
                "AND name NOT LIKE '\\_sandbox\\_%' ESCAPE '\\' "
                "ORDER BY name"
            ).fetchall()
            for tbl_name, tbl_type in rows:
                col_rows = cur.execute(f'PRAGMA table_info("{tbl_name}")').fetchall()
                cols = [
                    ColumnSchema(
                        name=str(c[1]),
                        data_type=str(c[2] or "TEXT"),
                        nullable=(c[3] == 0),
                        is_primary_key=(c[5] > 0),
                    )
                    for c in col_rows
                ]
                cnt = None
                try:
                    cnt = int(cur.execute(f'SELECT COUNT(*) FROM "{tbl_name}"').fetchone()[0])
                except Exception:
                    cnt = None
                schema_label = {
                    SQLDialect.ORACLE: "ERP_PROD",
                    SQLDialect.TERADATA: "EDW_PRD",
                    SQLDialect.MSSQL: "dbo",
                    SQLDialect.MYSQL: "enterprise_db",
                    SQLDialect.SQLITE: "main",
                }.get(self.config.engine, "main")
                tables.append(
                    TableSchema(
                        name=str(tbl_name),
                        schema_name=schema_label,
                        table_type=str(tbl_type).upper(),
                        row_count_estimate=cnt,
                        columns=cols,
                    )
                )
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return SchemaMetadata(
            connection_id=self.config.id,
            engine=self.config.engine.value,
            database=self.config.database or self.db_path.name,
            tables=tables,
        )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Sandbox Demo Database Seeder & Diagnostics")
    parser.add_argument("--reseed", action="store_true", help="Force rebuild and reseed the enterprise demo database.")
    parser.add_argument("--db-path", type=str, default=None, help="Optional target SQLite database path.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    db_path = ensure_demo_database(args.db_path, force=bool(args.reseed))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    conn = sqlite3.connect(str(db_path))
    try:
        counts = {
            tbl: int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            for tbl in SANDBOX_TABLE_TARGETS
        }
        fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        conn.close()

    total = sum(counts.values())
    print(f"Sandbox DB: {db_path}")
    print(f"Schema version: {SANDBOX_SCHEMA_VERSION} | Tables: {len(counts)} | Total rows: {total:,} | FK issues: {len(fk_issues)} | Time: {elapsed_ms:.1f} ms")
    for tbl, cnt in counts.items():
        print(f"  - {tbl}: {cnt:,}")


if __name__ == "__main__":
    _main()
