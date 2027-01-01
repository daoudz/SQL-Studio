"""Deterministic Read-Only SQLite Fixture Database for Team Golden-Query Evaluation."""

from __future__ import annotations

import sqlite3
from pathlib import Path


FIXTURE_SCHEMA: dict[str, list[str]] = {
    "customers": ["customer_id", "customer_name", "segment", "region", "country", "email", "created_at", "status"],
    "orders": ["order_id", "customer_id", "order_date", "status", "total_amount", "currency", "region", "sales_rep_id"],
    "order_items": ["item_id", "order_id", "product_id", "quantity", "unit_price", "discount_pct"],
    "products": ["product_id", "sku", "product_name", "category", "unit_cost", "list_price", "is_active"],
    "employees": ["employee_id", "full_name", "department_id", "title", "salary", "hire_date", "manager_id"],
    "departments": ["department_id", "department_name", "cost_center", "location"],
    "accounts": ["account_id", "customer_id", "account_type", "balance", "currency", "opened_date", "status"],
    "transactions": ["txn_id", "account_id", "txn_date", "txn_type", "amount", "merchant", "status"],
}


def create_fixture_db(db_path: str | Path) -> Path:
    """Create and seed a deterministic SQLite fixture database for reproducible execution-match evaluation."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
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
                manager_id INTEGER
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
                sku TEXT NOT NULL,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_cost REAL NOT NULL,
                list_price REAL NOT NULL,
                is_active INTEGER NOT NULL
            );
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_date TEXT NOT NULL,
                status TEXT NOT NULL,
                total_amount REAL NOT NULL,
                currency TEXT NOT NULL,
                region TEXT NOT NULL,
                sales_rep_id INTEGER NOT NULL
            );
            CREATE TABLE order_items (
                item_id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                discount_pct REAL NOT NULL
            );
            CREATE TABLE accounts (
                account_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                account_type TEXT NOT NULL,
                balance REAL NOT NULL,
                currency TEXT NOT NULL,
                opened_date TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE transactions (
                txn_id INTEGER PRIMARY KEY,
                account_id INTEGER NOT NULL,
                txn_date TEXT NOT NULL,
                txn_type TEXT NOT NULL,
                amount REAL NOT NULL,
                merchant TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )

        conn.executemany(
            "INSERT INTO departments VALUES (?, ?, ?, ?)",
            [
                (10, "Engineering", "CC-100", "New York"),
                (20, "Finance", "CC-200", "London"),
                (30, "Sales", "CC-300", "Singapore"),
                (40, "Risk", "CC-400", "Frankfurt"),
            ],
        )

        conn.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "Alice Morgan", 10, "VP Engineering", 210000.0, "2018-03-12", None),
                (2, "Bob Chen", 10, "Principal Engineer", 185000.0, "2021-06-01", 1),
                (3, "Carol Diaz", 20, "Finance Director", 195000.0, "2019-11-20", None),
                (4, "David Kim", 20, "Senior Analyst", 132000.0, "2022-02-14", 3),
                (5, "Eva Rossi", 30, "Account Executive", 160000.0, "2020-07-15", None),
                (6, "Frank Weber", 30, "Sales Lead", 172000.0, "2023-01-10", 5),
                (7, "Grace Patel", 40, "Risk Manager", 168000.0, "2024-04-05", 3),
                (8, "Henry Brooks", 10, "Staff Engineer", 178000.0, "2020-12-15", 1),
            ],
        )

        conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (101, "Acme Corp", "ENTERPRISE", "NA", "US", "ops@acme.example", "2021-01-10", "ACTIVE"),
                (102, "Nordic Bank", "ENTERPRISE", "EMEA", "SE", "it@nordic.example", "2022-05-18", "ACTIVE"),
                (103, "Pacific Telco", "MIDMARKET", "APAC", "SG", "data@pacific.example", "2023-08-22", "ACTIVE"),
                (104, "Andes Retail", "SMB", "LATAM", "CL", "bi@andes.example", "2024-02-11", "INACTIVE"),
                (105, "Alpine Fin", "ENTERPRISE", "EMEA", "CH", "sql@alpine.example", "2022-10-03", "ACTIVE"),
            ],
        )

        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "SKU-100", "Core Ledger", "SOFTWARE", 120.0, 500.0, 1),
                (2, "SKU-200", "Risk Engine", "SOFTWARE", 250.0, 900.0, 1),
                (3, "SKU-300", "Audit Pack", "SERVICES", 80.0, 300.0, 1),
                (4, "SKU-400", "Legacy Bridge", "HARDWARE", 400.0, 1200.0, 0),
            ],
        )

        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1001, 101, "2025-01-15", "COMPLETED", 12000.0, "USD", "NA", 5),
                (1002, 102, "2025-01-22", "COMPLETED", 24500.0, "EUR", "EMEA", 6),
                (1003, 103, "2025-02-10", "PENDING", 8400.0, "SGD", "APAC", 6),
                (1004, 101, "2025-02-19", "COMPLETED", 19000.0, "USD", "NA", 5),
                (1005, 105, "2025-03-04", "COMPLETED", 31200.0, "CHF", "EMEA", 6),
                (1006, 102, "2025-03-18", "CANCELLED", 5200.0, "EUR", "EMEA", 5),
                (1007, 104, "2024-06-11", "COMPLETED", 7100.0, "USD", "LATAM", 5),
                (1008, 103, "2025-03-27", "COMPLETED", 15600.0, "SGD", "APAC", 6),
                (1009, 105, "2025-04-09", "PENDING", 9800.0, "CHF", "EMEA", 6),
                (1010, 101, "2025-04-21", "COMPLETED", 27400.0, "USD", "NA", 5),
                (1011, 102, "2024-11-30", "COMPLETED", 14300.0, "EUR", "EMEA", 6),
                (1012, 105, "2025-05-05", "COMPLETED", 22100.0, "CHF", "EMEA", 6),
            ],
        )

        conn.executemany(
            "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, 1001, 1, 20, 500.0, 0.0),
                (2, 1001, 3, 10, 300.0, 0.1),
                (3, 1002, 2, 25, 900.0, 0.0),
                (4, 1004, 2, 20, 900.0, 0.0),
                (5, 1005, 1, 40, 500.0, 0.05),
                (6, 1008, 3, 52, 300.0, 0.0),
            ],
        )

        conn.executemany(
            "INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (501, 101, "CHECKING", 145000.0, "USD", "2021-01-15", "OPEN"),
                (502, 102, "TREASURY", 820000.0, "EUR", "2022-05-20", "OPEN"),
                (503, 103, "CHECKING", 93000.0, "SGD", "2023-09-01", "OPEN"),
                (504, 104, "SAVINGS", 12000.0, "USD", "2024-02-15", "CLOSED"),
                (505, 105, "TREASURY", 610000.0, "CHF", "2022-10-10", "OPEN"),
            ],
        )

        conn.executemany(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (9001, 501, "2025-01-10", "CREDIT", 50000.0, "WireDesk", "POSTED"),
                (9002, 501, "2025-02-05", "DEBIT", 12500.0, "CloudHost", "POSTED"),
                (9003, 502, "2025-02-14", "CREDIT", 120000.0, "EuroClear", "POSTED"),
                (9004, 503, "2025-03-01", "DEBIT", 4800.0, "TelcoOps", "PENDING"),
                (9005, 505, "2025-03-19", "CREDIT", 88000.0, "SwissPay", "POSTED"),
            ],
        )

        conn.commit()
    finally:
        conn.close()
    return path
