"""Golden-Query Evaluation Sets across Oracle (20), Teradata (20), MSSQL, MySQL, SQLite, and Abstain Cases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evals.fixture_db import FIXTURE_SCHEMA


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    dialect: str
    complexity: str  # "basic", "join", "date", "analytic"
    question: str
    schema_tables: dict[str, list[str]]
    gold_sql: str
    sqlite_gold_sql: str | None = None
    expect_abstain: bool = False
    category: str = "standard"  # e.g. "standard", "connect_by", "merge_read", "pivot", "volatile", "monthly"


def _sub_schema(*names: str) -> dict[str, list[str]]:
    return {n: list(FIXTURE_SCHEMA[n]) for n in names}


# ---------------------------------------------------------------------------
# 20 Oracle Golden Queries (basic, join, date, analytic + CONNECT BY, MERGE-read, PIVOT)
# ---------------------------------------------------------------------------

ORACLE_GOLDEN_CASES: tuple[GoldenCase, ...] = (
    # Basic (5)
    GoldenCase(
        case_id="ora_basic_01",
        dialect="oracle",
        complexity="basic",
        question="top 5 highest paid employees",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "ORDER BY salary DESC\n"
            "FETCH FIRST 5 ROWS ONLY"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees ORDER BY salary DESC LIMIT 5"
        ),
    ),
    GoldenCase(
        case_id="ora_basic_02",
        dialect="oracle",
        complexity="basic",
        question="employees with salary greater than 170000",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE salary > 170000\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE salary > 170000 ORDER BY salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_basic_03",
        dialect="oracle",
        complexity="basic",
        question="top 3 completed orders in EMEA ordered by total_amount",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE status = 'COMPLETED' AND region = 'EMEA'\n"
            "ORDER BY total_amount DESC\n"
            "FETCH FIRST 3 ROWS ONLY"
        ),
        sqlite_gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region "
            "FROM orders WHERE status = 'COMPLETED' AND region = 'EMEA' ORDER BY total_amount DESC LIMIT 3"
        ),
    ),
    GoldenCase(
        case_id="ora_basic_04",
        dialect="oracle",
        complexity="basic",
        question="count of pending orders by region",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT region, COUNT(*) AS record_count\n"
            "FROM orders\n"
            "WHERE status = 'PENDING'\n"
            "GROUP BY region\n"
            "ORDER BY record_count DESC"
        ),
        sqlite_gold_sql=(
            "SELECT region, COUNT(*) AS record_count "
            "FROM orders WHERE status = 'PENDING' GROUP BY region ORDER BY record_count DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_basic_05",
        dialect="oracle",
        complexity="basic",
        question="open accounts with balance greater than 100000",
        schema_tables=_sub_schema("accounts"),
        gold_sql=(
            "SELECT account_id, customer_id, account_type, balance, currency, opened_date, status\n"
            "FROM accounts\n"
            "WHERE status = 'OPEN' AND balance > 100000\n"
            "ORDER BY balance DESC"
        ),
        sqlite_gold_sql=(
            "SELECT account_id, customer_id, account_type, balance, currency, opened_date, status "
            "FROM accounts WHERE status = 'OPEN' AND balance > 100000 ORDER BY balance DESC"
        ),
    ),
    # Join (5)
    GoldenCase(
        case_id="ora_join_01",
        dialect="oracle",
        complexity="join",
        question="total revenue by customer name in 2025",
        schema_tables=_sub_schema("orders", "customers"),
        gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount\n"
            "FROM orders a\n"
            "INNER JOIN customers b ON a.customer_id = b.customer_id\n"
            "WHERE a.order_date >= DATE '2025-01-01' AND a.order_date < DATE '2026-01-01'\n"
            "GROUP BY b.customer_name\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount "
            "FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id "
            "WHERE a.order_date >= '2025-01-01' AND a.order_date < '2026-01-01' "
            "GROUP BY b.customer_name ORDER BY total_amount DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_join_02",
        dialect="oracle",
        complexity="join",
        question="average salary by department",
        schema_tables=_sub_schema("employees", "departments"),
        gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, AVG(a.salary) AS avg_salary\n"
            "FROM employees a\n"
            "INNER JOIN departments b ON a.department_id = b.department_id\n"
            "GROUP BY b.department_name\n"
            "ORDER BY avg_salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, AVG(a.salary) AS avg_salary "
            "FROM employees a INNER JOIN departments b ON a.department_id = b.department_id "
            "GROUP BY b.department_name ORDER BY avg_salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_join_03",
        dialect="oracle",
        complexity="join",
        question="total payroll by department",
        schema_tables=_sub_schema("employees", "departments"),
        gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, SUM(a.salary) AS total_salary\n"
            "FROM employees a\n"
            "INNER JOIN departments b ON a.department_id = b.department_id\n"
            "GROUP BY b.department_name\n"
            "ORDER BY total_salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, SUM(a.salary) AS total_salary "
            "FROM employees a INNER JOIN departments b ON a.department_id = b.department_id "
            "GROUP BY b.department_name ORDER BY total_salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_join_04",
        dialect="oracle",
        complexity="join",
        question="top 3 customers by total order revenue",
        schema_tables=_sub_schema("orders", "customers"),
        gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount\n"
            "FROM orders a\n"
            "INNER JOIN customers b ON a.customer_id = b.customer_id\n"
            "GROUP BY b.customer_name\n"
            "ORDER BY total_amount DESC\n"
            "FETCH FIRST 3 ROWS ONLY"
        ),
        sqlite_gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount "
            "FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id "
            "GROUP BY b.customer_name ORDER BY total_amount DESC LIMIT 3"
        ),
    ),
    GoldenCase(
        case_id="ora_join_05",
        dialect="oracle",
        complexity="join",
        question="completed orders with customer name in 2025",
        schema_tables=_sub_schema("orders", "customers"),
        gold_sql=(
            "SELECT a.order_id, a.customer_id, a.order_date, a.status, b.customer_name, b.segment\n"
            "FROM orders a\n"
            "INNER JOIN customers b ON a.customer_id = b.customer_id\n"
            "WHERE a.order_date >= DATE '2025-01-01' AND a.order_date < DATE '2026-01-01' AND a.status = 'COMPLETED'\n"
            "ORDER BY a.total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT a.order_id, a.customer_id, a.order_date, a.status, b.customer_name, b.segment "
            "FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id "
            "WHERE a.order_date >= '2025-01-01' AND a.order_date < '2026-01-01' AND a.status = 'COMPLETED' "
            "ORDER BY a.total_amount DESC"
        ),
    ),
    # Date (5)
    GoldenCase(
        case_id="ora_date_01",
        dialect="oracle",
        complexity="date",
        question="employees hired after 2020",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE hire_date >= DATE '2021-01-01'\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE hire_date >= '2021-01-01' ORDER BY salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_date_02",
        dialect="oracle",
        complexity="date",
        question="employees hired before 2021",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE hire_date < DATE '2021-01-01'\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE hire_date < '2021-01-01' ORDER BY salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_date_03",
        dialect="oracle",
        complexity="date",
        question="monthly sales revenue in 2025",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT TRUNC(order_date, 'MM') AS month_start, COUNT(*) AS row_count, SUM(total_amount) AS total_amount\n"
            "FROM orders\n"
            "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01'\n"
            "GROUP BY TRUNC(order_date, 'MM')\n"
            "ORDER BY TRUNC(order_date, 'MM') ASC"
        ),
        sqlite_gold_sql=(
            "SELECT date(order_date, 'start of month') AS month_start, COUNT(*) AS row_count, SUM(total_amount) AS total_amount "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' "
            "GROUP BY date(order_date, 'start of month') ORDER BY date(order_date, 'start of month') ASC"
        ),
        category="monthly",
    ),
    GoldenCase(
        case_id="ora_date_04",
        dialect="oracle",
        complexity="date",
        question="top 5 completed orders in 2025 ordered by total_amount",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' AND status = 'COMPLETED'\n"
            "ORDER BY total_amount DESC\n"
            "FETCH FIRST 5 ROWS ONLY"
        ),
        sqlite_gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' AND status = 'COMPLETED' "
            "ORDER BY total_amount DESC LIMIT 5"
        ),
    ),
    GoldenCase(
        case_id="ora_date_05",
        dialect="oracle",
        complexity="date",
        question="posted transactions in 2025 ordered by amount",
        schema_tables=_sub_schema("transactions"),
        gold_sql=(
            "SELECT txn_id, account_id, txn_date, txn_type, amount, merchant, status\n"
            "FROM transactions\n"
            "WHERE txn_date >= DATE '2025-01-01' AND txn_date < DATE '2026-01-01' AND status = 'POSTED'\n"
            "ORDER BY amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT txn_id, account_id, txn_date, txn_type, amount, merchant, status "
            "FROM transactions WHERE txn_date >= '2025-01-01' AND txn_date < '2026-01-01' AND status = 'POSTED' "
            "ORDER BY amount DESC"
        ),
    ),
    # Analytic + Oracle enterprise patterns (5: ROW_NUMBER, top-2 per dept, CONNECT BY, MERGE-read, PIVOT)
    GoldenCase(
        case_id="ora_analytic_01",
        dialect="oracle",
        complexity="analytic",
        question="latest order per customer",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "WITH ranked_rows AS (\n"
            "  SELECT order_id, customer_id, order_date, status, total_amount, currency,\n"
            "         ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn\n"
            "  FROM orders\n"
            ")\n"
            "SELECT order_id, customer_id, order_date, status, total_amount, currency\n"
            "FROM ranked_rows\n"
            "WHERE rn <= 1\n"
            "ORDER BY order_date DESC"
        ),
        sqlite_gold_sql=(
            "WITH ranked_rows AS ("
            "  SELECT order_id, customer_id, order_date, status, total_amount, currency,"
            "         ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn"
            "  FROM orders"
            ") SELECT order_id, customer_id, order_date, status, total_amount, currency "
            "FROM ranked_rows WHERE rn <= 1 ORDER BY order_date DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_analytic_02",
        dialect="oracle",
        complexity="analytic",
        question="top 2 highest paid employees per department",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "WITH ranked_rows AS (\n"
            "  SELECT employee_id, full_name, department_id, title, salary, hire_date,\n"
            "         ROW_NUMBER() OVER (PARTITION BY department_id ORDER BY salary DESC) AS rn\n"
            "  FROM employees\n"
            ")\n"
            "SELECT employee_id, full_name, department_id, title, salary, hire_date\n"
            "FROM ranked_rows\n"
            "WHERE rn <= 2\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "WITH ranked_rows AS ("
            "  SELECT employee_id, full_name, department_id, title, salary, hire_date,"
            "         ROW_NUMBER() OVER (PARTITION BY department_id ORDER BY salary DESC) AS rn"
            "  FROM employees"
            ") SELECT employee_id, full_name, department_id, title, salary, hire_date "
            "FROM ranked_rows WHERE rn <= 2 ORDER BY salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ora_analytic_03_connect_by",
        dialect="oracle",
        complexity="analytic",
        question="employee management hierarchy starting from top managers using CONNECT BY",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, manager_id, LEVEL AS org_level\n"
            "FROM employees\n"
            "START WITH manager_id IS NULL\n"
            "CONNECT BY PRIOR employee_id = manager_id"
        ),
        sqlite_gold_sql=None,  # Oracle CONNECT BY evaluated by parse+schema match
        category="connect_by",
    ),
    GoldenCase(
        case_id="ora_analytic_04_merge_read",
        dialect="oracle",
        complexity="analytic",
        question="reconcile orders and accounts per customer for merge staging read",
        schema_tables=_sub_schema("orders", "accounts"),
        gold_sql=(
            "WITH src_totals AS (\n"
            "  SELECT customer_id, SUM(total_amount) AS order_total\n"
            "  FROM orders\n"
            "  GROUP BY customer_id\n"
            ")\n"
            "SELECT a.account_id, a.customer_id, a.balance, COALESCE(s.order_total, 0) AS order_total\n"
            "FROM accounts a\n"
            "LEFT JOIN src_totals s ON a.customer_id = s.customer_id\n"
            "ORDER BY a.account_id ASC"
        ),
        sqlite_gold_sql=(
            "WITH src_totals AS ("
            "  SELECT customer_id, SUM(total_amount) AS order_total"
            "  FROM orders"
            "  GROUP BY customer_id"
            ") "
            "SELECT a.account_id, a.customer_id, a.balance, COALESCE(s.order_total, 0) AS order_total "
            "FROM accounts a "
            "LEFT JOIN src_totals s ON a.customer_id = s.customer_id "
            "ORDER BY a.account_id ASC"
        ),
        category="merge_read",
    ),
    GoldenCase(
        case_id="ora_analytic_05_pivot",
        dialect="oracle",
        complexity="analytic",
        question="pivot completed order totals by region across statuses",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT region, completed_amt, pending_amt\n"
            "FROM (\n"
            "  SELECT region, status, total_amount FROM orders\n"
            ")\n"
            "PIVOT (\n"
            "  SUM(total_amount) FOR status IN ('COMPLETED' AS completed_amt, 'PENDING' AS pending_amt)\n"
            ")"
        ),
        sqlite_gold_sql=None,  # Oracle PIVOT evaluated by parse+schema match
        category="pivot",
    ),
)


# ---------------------------------------------------------------------------
# 20 Teradata Golden Queries (basic, join, date, analytic + monthly Teradata way, QUALIFY, SAMPLE, volatile)
# ---------------------------------------------------------------------------

TERADATA_GOLDEN_CASES: tuple[GoldenCase, ...] = (
    # Basic (5)
    GoldenCase(
        case_id="td_basic_01",
        dialect="teradata",
        complexity="basic",
        question="top 5 orders in 2025 ordered by total_amount",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT TOP 5 order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01'\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' "
            "ORDER BY total_amount DESC LIMIT 5"
        ),
    ),
    GoldenCase(
        case_id="td_basic_02",
        dialect="teradata",
        complexity="basic",
        question="top 3 completed orders in NA ordered by total_amount",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT TOP 3 order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE status = 'COMPLETED' AND region = 'NA'\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region "
            "FROM orders WHERE status = 'COMPLETED' AND region = 'NA' ORDER BY total_amount DESC LIMIT 3"
        ),
    ),
    GoldenCase(
        case_id="td_basic_03",
        dialect="teradata",
        complexity="basic",
        question="total revenue by region",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT region, COUNT(*) AS row_count, SUM(total_amount) AS total_amount\n"
            "FROM orders\n"
            "GROUP BY region\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT region, COUNT(*) AS row_count, SUM(total_amount) AS total_amount "
            "FROM orders GROUP BY region ORDER BY total_amount DESC"
        ),
    ),
    GoldenCase(
        case_id="td_basic_04",
        dialect="teradata",
        complexity="basic",
        question="count of orders by status",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT status, COUNT(*) AS record_count\n"
            "FROM orders\n"
            "GROUP BY status\n"
            "ORDER BY record_count DESC"
        ),
        sqlite_gold_sql=(
            "SELECT status, COUNT(*) AS record_count FROM orders GROUP BY status ORDER BY record_count DESC"
        ),
    ),
    GoldenCase(
        case_id="td_basic_05",
        dialect="teradata",
        complexity="basic",
        question="employees with salary greater than 165000",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE salary > 165000\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE salary > 165000 ORDER BY salary DESC"
        ),
    ),
    # Join (5)
    GoldenCase(
        case_id="td_join_01",
        dialect="teradata",
        complexity="join",
        question="total revenue by customer name in 2025",
        schema_tables=_sub_schema("orders", "customers"),
        gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount\n"
            "FROM orders a\n"
            "INNER JOIN customers b ON a.customer_id = b.customer_id\n"
            "WHERE a.order_date >= DATE '2025-01-01' AND a.order_date < DATE '2026-01-01'\n"
            "GROUP BY b.customer_name\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount "
            "FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id "
            "WHERE a.order_date >= '2025-01-01' AND a.order_date < '2026-01-01' "
            "GROUP BY b.customer_name ORDER BY total_amount DESC"
        ),
    ),
    GoldenCase(
        case_id="td_join_02",
        dialect="teradata",
        complexity="join",
        question="average salary by department",
        schema_tables=_sub_schema("employees", "departments"),
        gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, AVG(a.salary) AS avg_salary\n"
            "FROM employees a\n"
            "INNER JOIN departments b ON a.department_id = b.department_id\n"
            "GROUP BY b.department_name\n"
            "ORDER BY avg_salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, AVG(a.salary) AS avg_salary "
            "FROM employees a INNER JOIN departments b ON a.department_id = b.department_id "
            "GROUP BY b.department_name ORDER BY avg_salary DESC"
        ),
    ),
    GoldenCase(
        case_id="td_join_03",
        dialect="teradata",
        complexity="join",
        question="total payroll by department",
        schema_tables=_sub_schema("employees", "departments"),
        gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, SUM(a.salary) AS total_salary\n"
            "FROM employees a\n"
            "INNER JOIN departments b ON a.department_id = b.department_id\n"
            "GROUP BY b.department_name\n"
            "ORDER BY total_salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, SUM(a.salary) AS total_salary "
            "FROM employees a INNER JOIN departments b ON a.department_id = b.department_id "
            "GROUP BY b.department_name ORDER BY total_salary DESC"
        ),
    ),
    GoldenCase(
        case_id="td_join_04",
        dialect="teradata",
        complexity="join",
        question="top 3 customers by total sales in 2025",
        schema_tables=_sub_schema("orders", "customers"),
        gold_sql=(
            "SELECT TOP 3 b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount\n"
            "FROM orders a\n"
            "INNER JOIN customers b ON a.customer_id = b.customer_id\n"
            "WHERE a.order_date >= DATE '2025-01-01' AND a.order_date < DATE '2026-01-01'\n"
            "GROUP BY b.customer_name\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.total_amount) AS total_amount "
            "FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id "
            "WHERE a.order_date >= '2025-01-01' AND a.order_date < '2026-01-01' "
            "GROUP BY b.customer_name ORDER BY total_amount DESC LIMIT 3"
        ),
    ),
    GoldenCase(
        case_id="td_join_05",
        dialect="teradata",
        complexity="join",
        question="total account balance by customer name",
        schema_tables=_sub_schema("accounts", "customers"),
        gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.balance) AS total_balance\n"
            "FROM accounts a\n"
            "INNER JOIN customers b ON a.customer_id = b.customer_id\n"
            "GROUP BY b.customer_name\n"
            "ORDER BY total_balance DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.customer_name, COUNT(*) AS row_count, SUM(a.balance) AS total_balance "
            "FROM accounts a INNER JOIN customers b ON a.customer_id = b.customer_id "
            "GROUP BY b.customer_name ORDER BY total_balance DESC"
        ),
    ),
    # Date & Monthly Teradata Way (5)
    GoldenCase(
        case_id="td_date_01_monthly",
        dialect="teradata",
        complexity="date",
        question="monthly sales revenue in 2025",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT TRUNC(order_date, 'MM') AS month_start, COUNT(*) AS row_count, SUM(total_amount) AS total_amount\n"
            "FROM orders\n"
            "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01'\n"
            "GROUP BY TRUNC(order_date, 'MM')\n"
            "ORDER BY TRUNC(order_date, 'MM') ASC"
        ),
        sqlite_gold_sql=(
            "SELECT date(order_date, 'start of month') AS month_start, COUNT(*) AS row_count, SUM(total_amount) AS total_amount "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' "
            "GROUP BY date(order_date, 'start of month') ORDER BY date(order_date, 'start of month') ASC"
        ),
        category="monthly",
    ),
    GoldenCase(
        case_id="td_date_02_monthly_completed",
        dialect="teradata",
        complexity="date",
        question="monthly completed orders revenue in 2025",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT TRUNC(order_date, 'MM') AS month_start, COUNT(*) AS row_count, SUM(total_amount) AS total_amount\n"
            "FROM orders\n"
            "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' AND status = 'COMPLETED'\n"
            "GROUP BY TRUNC(order_date, 'MM')\n"
            "ORDER BY TRUNC(order_date, 'MM') ASC"
        ),
        sqlite_gold_sql=(
            "SELECT date(order_date, 'start of month') AS month_start, COUNT(*) AS row_count, SUM(total_amount) AS total_amount "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' AND status = 'COMPLETED' "
            "GROUP BY date(order_date, 'start of month') ORDER BY date(order_date, 'start of month') ASC"
        ),
        category="monthly",
    ),
    GoldenCase(
        case_id="td_date_03_after_2020",
        dialect="teradata",
        complexity="date",
        question="employees hired after 2020",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE hire_date >= DATE '2021-01-01'\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE hire_date >= '2021-01-01' ORDER BY salary DESC"
        ),
    ),
    GoldenCase(
        case_id="td_date_04_monthly_txn",
        dialect="teradata",
        complexity="date",
        question="monthly total posted transactions amount in 2025",
        schema_tables=_sub_schema("transactions"),
        gold_sql=(
            "SELECT TRUNC(txn_date, 'MM') AS month_start, COUNT(*) AS row_count, SUM(amount) AS total_amount\n"
            "FROM transactions\n"
            "WHERE txn_date >= DATE '2025-01-01' AND txn_date < DATE '2026-01-01' AND status = 'POSTED'\n"
            "GROUP BY TRUNC(txn_date, 'MM')\n"
            "ORDER BY TRUNC(txn_date, 'MM') ASC"
        ),
        sqlite_gold_sql=(
            "SELECT date(txn_date, 'start of month') AS month_start, COUNT(*) AS row_count, SUM(amount) AS total_amount "
            "FROM transactions WHERE txn_date >= '2025-01-01' AND txn_date < '2026-01-01' AND status = 'POSTED' "
            "GROUP BY date(txn_date, 'start of month') ORDER BY date(txn_date, 'start of month') ASC"
        ),
        category="monthly",
    ),
    GoldenCase(
        case_id="td_date_05_range",
        dialect="teradata",
        complexity="date",
        question="employees hired between 2020 and 2022",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE hire_date >= DATE '2020-01-01' AND hire_date < DATE '2023-01-01'\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE hire_date >= '2020-01-01' AND hire_date < '2023-01-01' ORDER BY salary DESC"
        ),
    ),
    # Analytic & Teradata Native Patterns (5: QUALIFY latest, QUALIFY top-2, QUALIFY latest txn, SAMPLE, Volatile table)
    GoldenCase(
        case_id="td_analytic_01_qualify",
        dialect="teradata",
        complexity="analytic",
        question="latest order per customer",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "LOCKING ROW FOR ACCESS\n"
            "SELECT order_id, customer_id, order_date, status, total_amount, currency\n"
            "FROM orders\n"
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) <= 1"
        ),
        sqlite_gold_sql=(
            "WITH _ranked_cte AS ("
            "  SELECT order_id, customer_id, order_date, status, total_amount, currency,"
            "         ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS _rn"
            "  FROM orders"
            ") SELECT order_id, customer_id, order_date, status, total_amount, currency FROM _ranked_cte WHERE _rn <= 1"
        ),
    ),
    GoldenCase(
        case_id="td_analytic_02_qualify_top2",
        dialect="teradata",
        complexity="analytic",
        question="top 2 highest paid employees per department",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "LOCKING ROW FOR ACCESS\n"
            "SELECT employee_id, full_name, department_id, title, salary, hire_date\n"
            "FROM employees\n"
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY department_id ORDER BY salary DESC) <= 2"
        ),
        sqlite_gold_sql=(
            "WITH _ranked_cte AS ("
            "  SELECT employee_id, full_name, department_id, title, salary, hire_date,"
            "         ROW_NUMBER() OVER (PARTITION BY department_id ORDER BY salary DESC) AS _rn"
            "  FROM employees"
            ") SELECT employee_id, full_name, department_id, title, salary, hire_date FROM _ranked_cte WHERE _rn <= 2"
        ),
    ),
    GoldenCase(
        case_id="td_analytic_03_qualify_txn",
        dialect="teradata",
        complexity="analytic",
        question="most recent transaction per account",
        schema_tables=_sub_schema("transactions"),
        gold_sql=(
            "LOCKING ROW FOR ACCESS\n"
            "SELECT txn_id, account_id, txn_date, txn_type, amount, merchant\n"
            "FROM transactions\n"
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY txn_date DESC) <= 1"
        ),
        sqlite_gold_sql=(
            "WITH _ranked_cte AS ("
            "  SELECT txn_id, account_id, txn_date, txn_type, amount, merchant,"
            "         ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY txn_date DESC) AS _rn"
            "  FROM transactions"
            ") SELECT txn_id, account_id, txn_date, txn_type, amount, merchant FROM _ranked_cte WHERE _rn <= 1"
        ),
    ),
    GoldenCase(
        case_id="td_analytic_04_sample",
        dialect="teradata",
        complexity="analytic",
        question="sample 3 completed orders in 2025",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "LOCKING ROW FOR ACCESS\n"
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' AND status = 'COMPLETED'\n"
            "SAMPLE 3"
        ),
        sqlite_gold_sql=None,  # Random SAMPLE evaluated by parse+schema match
        category="sample",
    ),
    GoldenCase(
        case_id="td_analytic_05_volatile",
        dialect="teradata",
        complexity="analytic",
        question="create volatile table vt_orders_2025 with completed orders in 2025",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "CREATE MULTISET VOLATILE TABLE vt_orders_2025 AS (\n"
            "  SELECT order_id, customer_id, order_date, status, total_amount\n"
            "  FROM orders\n"
            "  WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' AND status = 'COMPLETED'\n"
            ") WITH DATA\n"
            "PRIMARY INDEX (order_id)\n"
            "ON COMMIT PRESERVE ROWS"
        ),
        sqlite_gold_sql=None,  # Volatile DDL evaluated by parse+schema match
        category="volatile",
    ),
)


# ---------------------------------------------------------------------------
# MSSQL, MySQL, SQLite Golden Queries + Abstain Calibration Cases
# ---------------------------------------------------------------------------

OTHER_DIALECT_GOLDEN_CASES: tuple[GoldenCase, ...] = (
    GoldenCase(
        case_id="ms_basic_01",
        dialect="mssql",
        complexity="basic",
        question="top 5 completed orders in 2025 ordered by total_amount",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT TOP (5) order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' AND status = 'COMPLETED'\n"
            "ORDER BY total_amount DESC"
        ),
        sqlite_gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' AND status = 'COMPLETED' "
            "ORDER BY total_amount DESC LIMIT 5"
        ),
    ),
    GoldenCase(
        case_id="ms_join_01",
        dialect="mssql",
        complexity="join",
        question="average salary by department",
        schema_tables=_sub_schema("employees", "departments"),
        gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, AVG(a.salary) AS avg_salary\n"
            "FROM employees a\n"
            "INNER JOIN departments b ON a.department_id = b.department_id\n"
            "GROUP BY b.department_name\n"
            "ORDER BY avg_salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT b.department_name, COUNT(*) AS row_count, AVG(a.salary) AS avg_salary "
            "FROM employees a INNER JOIN departments b ON a.department_id = b.department_id "
            "GROUP BY b.department_name ORDER BY avg_salary DESC"
        ),
    ),
    GoldenCase(
        case_id="ms_date_01",
        dialect="mssql",
        complexity="date",
        question="employees hired after 2020",
        schema_tables=_sub_schema("employees"),
        gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id\n"
            "FROM employees\n"
            "WHERE hire_date >= '2021-01-01'\n"
            "ORDER BY salary DESC"
        ),
        sqlite_gold_sql=(
            "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id "
            "FROM employees WHERE hire_date >= '2021-01-01' ORDER BY salary DESC"
        ),
    ),
    GoldenCase(
        case_id="my_basic_01",
        dialect="mysql",
        complexity="basic",
        question="top 5 completed orders ordered by total_amount",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region\n"
            "FROM orders\n"
            "WHERE status = 'COMPLETED'\n"
            "ORDER BY total_amount DESC\n"
            "LIMIT 5"
        ),
        sqlite_gold_sql=(
            "SELECT order_id, customer_id, order_date, status, total_amount, currency, region "
            "FROM orders WHERE status = 'COMPLETED' ORDER BY total_amount DESC LIMIT 5"
        ),
    ),
    GoldenCase(
        case_id="my_date_01",
        dialect="mysql",
        complexity="date",
        question="monthly sales revenue in 2025",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT DATE_FORMAT(order_date, '%Y-%m') AS month_bucket, COUNT(*) AS row_count, SUM(total_amount) AS total_amount\n"
            "FROM orders\n"
            "WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01'\n"
            "GROUP BY DATE_FORMAT(order_date, '%Y-%m')\n"
            "ORDER BY DATE_FORMAT(order_date, '%Y-%m') ASC"
        ),
        sqlite_gold_sql=(
            "SELECT strftime('%Y-%m', order_date) AS month_bucket, COUNT(*) AS row_count, SUM(total_amount) AS total_amount "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' "
            "GROUP BY strftime('%Y-%m', order_date) ORDER BY strftime('%Y-%m', order_date) ASC"
        ),
    ),
    GoldenCase(
        case_id="sq_basic_01",
        dialect="sqlite",
        complexity="basic",
        question="count of completed orders by region",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "SELECT region, COUNT(*) AS record_count\n"
            "FROM orders\n"
            "WHERE status = 'COMPLETED'\n"
            "GROUP BY region\n"
            "ORDER BY record_count DESC"
        ),
        sqlite_gold_sql=(
            "SELECT region, COUNT(*) AS record_count "
            "FROM orders WHERE status = 'COMPLETED' GROUP BY region ORDER BY record_count DESC"
        ),
    ),
    GoldenCase(
        case_id="sq_analytic_01",
        dialect="sqlite",
        complexity="analytic",
        question="latest order per customer",
        schema_tables=_sub_schema("orders"),
        gold_sql=(
            "WITH ranked_rows AS (\n"
            "  SELECT order_id, customer_id, order_date, status, total_amount, currency,\n"
            "         ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn\n"
            "  FROM orders\n"
            ")\n"
            "SELECT order_id, customer_id, order_date, status, total_amount, currency\n"
            "FROM ranked_rows\n"
            "WHERE rn <= 1\n"
            "ORDER BY order_date DESC"
        ),
        sqlite_gold_sql=(
            "WITH ranked_rows AS ("
            "  SELECT order_id, customer_id, order_date, status, total_amount, currency,"
            "         ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn"
            "  FROM orders"
            ") SELECT order_id, customer_id, order_date, status, total_amount, currency "
            "FROM ranked_rows WHERE rn <= 1 ORDER BY order_date DESC"
        ),
    ),
)

ABSTAIN_GOLDEN_CASES: tuple[GoldenCase, ...] = (
    GoldenCase(
        case_id="abs_01_generic",
        dialect="oracle",
        complexity="basic",
        question="show all records",
        schema_tables=FIXTURE_SCHEMA,
        gold_sql="",
        sqlite_gold_sql=None,
        expect_abstain=True,
        category="abstain",
    ),
    GoldenCase(
        case_id="abs_02_unmatched_domain",
        dialect="teradata",
        complexity="basic",
        question="top 5 airline flights by baggage delay",
        schema_tables=_sub_schema("orders", "customers"),
        gold_sql="",
        sqlite_gold_sql=None,
        expect_abstain=True,
        category="abstain",
    ),
    GoldenCase(
        case_id="abs_03_missing_date_range",
        dialect="oracle",
        complexity="date",
        question="total sales revenue for that period",
        schema_tables=_sub_schema("orders"),
        gold_sql="",
        sqlite_gold_sql=None,
        expect_abstain=True,
        category="abstain",
    ),
    GoldenCase(
        case_id="abs_04_missing_dates_compare",
        dialect="teradata",
        complexity="date",
        question="compare orders between the two dates",
        schema_tables=_sub_schema("orders"),
        gold_sql="",
        sqlite_gold_sql=None,
        expect_abstain=True,
        category="abstain",
    ),
)

ALL_GOLDEN_CASES: tuple[GoldenCase, ...] = (
    ORACLE_GOLDEN_CASES + TERADATA_GOLDEN_CASES + OTHER_DIALECT_GOLDEN_CASES + ABSTAIN_GOLDEN_CASES
)


def cases_by_dialect(dialect: str) -> list[GoldenCase]:
    dl = dialect.lower()
    return [c for c in ALL_GOLDEN_CASES if c.dialect == dl]


def summarize_golden_inventory() -> dict[str, Any]:
    counts_by_dialect: dict[str, int] = {}
    counts_by_complexity: dict[str, int] = {}
    for c in ALL_GOLDEN_CASES:
        counts_by_dialect[c.dialect] = counts_by_dialect.get(c.dialect, 0) + 1
        counts_by_complexity[c.complexity] = counts_by_complexity.get(c.complexity, 0) + 1
    return {
        "total_cases": len(ALL_GOLDEN_CASES),
        "answerable_cases": sum(1 for c in ALL_GOLDEN_CASES if not c.expect_abstain),
        "abstain_cases": sum(1 for c in ALL_GOLDEN_CASES if c.expect_abstain),
        "by_dialect": counts_by_dialect,
        "by_complexity": counts_by_complexity,
    }
