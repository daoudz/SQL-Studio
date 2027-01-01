"""Tests for Prompt 2: Context Pack v1 (200-table schema linking, FK join-graph expansion, 1-char type compression, enrichments, 256-token budget)."""

from __future__ import annotations

from pathlib import Path

from micro_llm.context_pack import (
    ColumnMeta,
    ForeignKeyEdge,
    SchemaCatalog,
    TableMeta,
    build_context_pack,
    encode_type_code,
    format_row_count_magnitude,
)
from micro_llm.tokenizer import MicroSQLTokenizer


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _build_200_table_enterprise_catalog() -> SchemaCatalog:
    """Build a realistic 200-table enterprise catalog with FKs, types, comments, samples, partitions, PI, and glossary."""
    tables: dict[str, TableMeta] = {}
    fks: list[ForeignKeyEdge] = []

    # Core connected tables (orders -> customers, order_items -> orders & products, employees -> departments)
    tables["customers"] = TableMeta(
        name="customers",
        comment="Master customer accounts and regional segmentation",
        row_count=250_000,
        primary_index=["customer_id"],
        columns=[
            ColumnMeta("customer_id", "INTEGER", is_pk=True, is_primary_index=True),
            ColumnMeta("customer_name", "VARCHAR2(120)"),
            ColumnMeta("segment", "VARCHAR2(30)", sample_values=("ENTERPRISE", "MIDMARKET", "SMB")),
            ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC")),
            ColumnMeta("status", "VARCHAR2(16)", sample_values=("ACTIVE", "INACTIVE")),
            ColumnMeta("email", "VARCHAR2(200)"),
            ColumnMeta("created_at", "TIMESTAMP"),
            ColumnMeta("notes_blob", "CLOB"),
        ],
    )
    tables["orders"] = TableMeta(
        name="orders",
        comment="Sales order transactions",
        row_count=12_500_000,
        partition_columns=["order_date"],
        primary_index=["order_id"],
        columns=[
            ColumnMeta("order_id", "INTEGER", is_pk=True, is_primary_index=True),
            ColumnMeta("customer_id", "INTEGER", is_fk=True, fk_target="customers.customer_id"),
            ColumnMeta("order_date", "DATE", is_partition_key=True),
            ColumnMeta("status", "VARCHAR2(20)", sample_values=("COMPLETED", "PENDING", "CANCELLED")),
            ColumnMeta("total_amount", "DECIMAL(14,2)", comment="Gross order revenue"),
            ColumnMeta("currency", "CHAR(3)", sample_values=("USD", "EUR", "GBP")),
            ColumnMeta("region", "VARCHAR2(16)", sample_values=("NA", "EMEA", "APAC")),
            ColumnMeta("audit_note", "VARCHAR2(500)"),
        ],
    )
    tables["order_items"] = TableMeta(
        name="order_items",
        comment="Order line items linking orders and products",
        row_count=45_000_000,
        columns=[
            ColumnMeta("item_id", "BIGINT", is_pk=True),
            ColumnMeta("order_id", "INTEGER", is_fk=True, fk_target="orders.order_id"),
            ColumnMeta("product_id", "INTEGER", is_fk=True, fk_target="products.product_id"),
            ColumnMeta("quantity", "INTEGER"),
            ColumnMeta("unit_price", "DECIMAL(12,2)"),
        ],
    )
    tables["products"] = TableMeta(
        name="products",
        comment="Product catalog SKUs",
        row_count=18_000,
        columns=[
            ColumnMeta("product_id", "INTEGER", is_pk=True),
            ColumnMeta("sku", "VARCHAR2(40)"),
            ColumnMeta("product_name", "VARCHAR2(120)"),
            ColumnMeta("category", "VARCHAR2(40)", sample_values=("SOFTWARE", "SERVICES", "HARDWARE")),
            ColumnMeta("list_price", "DECIMAL(12,2)"),
            ColumnMeta("is_active", "BOOLEAN"),
        ],
    )
    tables["employees"] = TableMeta(
        name="employees",
        comment="HR employee directory and payroll",
        row_count=8_500,
        columns=[
            ColumnMeta("employee_id", "INTEGER", is_pk=True),
            ColumnMeta("full_name", "VARCHAR2(100)"),
            ColumnMeta("department_id", "INTEGER", is_fk=True, fk_target="departments.department_id"),
            ColumnMeta("salary", "NUMBER(12,2)"),
            ColumnMeta("hire_date", "DATE"),
        ],
    )
    tables["departments"] = TableMeta(
        name="departments",
        comment="Corporate cost centers and departments",
        row_count=45,
        columns=[
            ColumnMeta("department_id", "INTEGER", is_pk=True),
            ColumnMeta("department_name", "VARCHAR2(80)"),
            ColumnMeta("location", "VARCHAR2(60)"),
        ],
    )

    fks.extend(
        [
            ForeignKeyEdge("orders", "customer_id", "customers", "customer_id"),
            ForeignKeyEdge("order_items", "order_id", "orders", "order_id"),
            ForeignKeyEdge("order_items", "product_id", "products", "product_id"),
            ForeignKeyEdge("employees", "department_id", "departments", "department_id"),
        ]
    )

    # Add 194 unrelated distractor enterprise tables -> total = 200 tables
    domains = ("logistics", "telemetry", "compliance", "billing", "warehouse", "marketing", "support", "infra")
    for idx in range(194):
        dom = domains[idx % len(domains)]
        tname = f"{dom}_archive_{idx:03d}"
        tables[tname] = TableMeta(
            name=tname,
            comment=f"Historical {dom} staging table {idx}",
            row_count=5_000 + idx * 100,
            columns=[
                ColumnMeta(f"{dom}_rec_{idx}_id", "INTEGER", is_pk=True),
                ColumnMeta(f"{dom}_code_{idx}", "VARCHAR2(32)"),
                ColumnMeta(f"{dom}_metric_{idx}", "DECIMAL(10,2)"),
                ColumnMeta(f"{dom}_ts_{idx}", "TIMESTAMP"),
            ],
        )

    glossary = {
        "GMV": "Gross Merchandise Value computed as SUM(orders.total_amount) for COMPLETED orders",
        "ARR": "Annual Recurring Revenue on active ENTERPRISE customers",
    }
    return SchemaCatalog(tables=tables, foreign_keys=fks, glossary=glossary, dialect="teradata")


def test_200_table_schema_two_table_question_fits_256_token_budget() -> None:
    catalog = _build_200_table_enterprise_catalog()
    assert len(catalog.tables) == 200

    tok = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")
    question = "total GMV revenue by customer_name for completed orders in EMEA in 2025"
    pack = build_context_pack(question, catalog, tokenizer=tok, max_total_tokens=256)

    # Selected tables are exactly orders and customers (0 unrelated distractor tables)
    assert set(pack.selected_tables) == {"orders", "customers"}
    assert pack.bridge_tables == []
    assert pack.dropped_tables_count == 198

    # Join path connects orders and customers via customer_id
    assert len(pack.join_paths) == 1
    assert "customer_id" in pack.join_paths[0]

    # Fits strictly inside 256-token budget including question + prompt framing
    assert pack.token_count <= pack.token_budget
    full_prompt = tok.format_prompt("generate", "teradata", question, schema_hint=pack.compact_text)
    full_ids = tok.encode(full_prompt, add_bos=True)
    assert len(full_ids) <= 256, f"Full prompt exceeded 256 tokens: {len(full_ids)}"

    # Compression & enrichment assertions
    assert pack.type_legend  # 1-char type legend present
    assert "T:" in pack.compact_text
    assert "J:" in pack.compact_text
    assert "GMV" in pack.matched_glossary
    assert "Context Pack Summary" in pack.report
    assert "198 dropped" in pack.report
    assert "Join Paths:" in pack.report


def test_200_table_schema_multihop_join_graph_expansion() -> None:
    catalog = _build_200_table_enterprise_catalog()
    tok = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")

    # Question touches customers and products (requires bridge through orders + order_items!)
    question = "total list_price of products bought by customer_name in EMEA"
    pack = build_context_pack(question, catalog, tokenizer=tok, max_total_tokens=256)

    assert "customers" in pack.selected_tables
    assert "products" in pack.selected_tables
    # Join graph expansion must pull in connecting bridge tables
    assert "order_items" in pack.selected_tables
    assert "orders" in pack.selected_tables
    assert len(pack.join_paths) >= 2
    assert pack.token_count <= pack.token_budget


def test_type_codes_row_magnitudes_and_empty_catalog_edge_case() -> None:
    assert encode_type_code("INTEGER") == "I"
    assert encode_type_code("NUMBER(10,0)") == "I"
    assert encode_type_code("DECIMAL(12,2)") == "N"
    assert encode_type_code("VARCHAR2(64)") == "S"
    assert encode_type_code("DATE") == "D"
    assert encode_type_code("TIMESTAMP") == "T"
    assert encode_type_code("BOOLEAN") == "B"
    assert encode_type_code("BLOB") == "O"

    assert format_row_count_magnitude(450) == "~450"
    assert format_row_count_magnitude(12_000) == "~12K"
    assert format_row_count_magnitude(3_500_000) == "~3.5M"
    assert format_row_count_magnitude(2_000_000_000) == "~2B"

    empty_pack = build_context_pack("top 5 orders", SchemaCatalog())
    assert empty_pack.selected_tables == []
    assert empty_pack.token_count == 0
    assert empty_pack.link_margin == 0.0


def test_adversarial_context_pack_never_overflows_256_token_budget_and_handles_cycles() -> None:
    tok = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")

    # 1. Long table/column names + 115+ token question MUST still stay <= 256 total tokens
    long_tables: dict[str, TableMeta] = {}
    for i in range(10):
        t = f"enterprise_global_financial_reporting_ledger_table_{i:02d}"
        long_tables[t] = TableMeta(
            name=t,
            columns=[
                ColumnMeta(f"ledger_primary_identifier_col_{i}", "INTEGER", is_pk=True),
                ColumnMeta(f"accounting_period_fiscal_date_{i}", "DATE"),
                ColumnMeta(f"transaction_gross_settlement_amount_{i}", "DECIMAL(18,2)"),
                ColumnMeta(f"business_unit_cost_center_code_{i}", "VARCHAR2(64)", sample_values=("CORP_NA", "CORP_EMEA", "CORP_APAC")),
            ],
        )
    long_cat = SchemaCatalog(tables=long_tables)
    long_q = (
        "Compare transaction_gross_settlement_amount across "
        "enterprise_global_financial_reporting_ledger_table_00 and "
        "enterprise_global_financial_reporting_ledger_table_01 and "
        "enterprise_global_financial_reporting_ledger_table_02 and "
        "enterprise_global_financial_reporting_ledger_table_03 for CORP_EMEA fiscal year 2025"
    )
    pack = build_context_pack(long_q, long_cat, tokenizer=tok, max_total_tokens=256)
    assert pack.token_count <= pack.token_budget
    full_prompt = tok.format_prompt("generate", "oracle", long_q, schema_hint=pack.compact_text)
    assert len(tok.encode(full_prompt, add_bos=True)) <= 256

    # 2. Extremely long question (>240 tokens) yields 0-token pack without overflow crash
    huge_q = " ".join(["orders customers revenue"] * 85)
    pack_huge = build_context_pack(huge_q, long_cat, tokenizer=tok, max_total_tokens=256)
    assert pack_huge.token_count <= pack_huge.token_budget

    # 3. 200 tables with identical generic columns (`id`, `status`, `created_at`), cyclic FKs, disconnected selections
    cyc_tables: dict[str, TableMeta] = {}
    for i in range(200):
        tname = f"module_table_{i:03d}"
        cyc_tables[tname] = TableMeta(
            name=tname,
            columns=[
                ColumnMeta("id", "INTEGER", is_pk=True),
                ColumnMeta("status", "VARCHAR2(20)"),
                ColumnMeta("created_at", "TIMESTAMP"),
                ColumnMeta(f"parent_ref_{i}", "INTEGER", is_fk=True),
            ],
        )
    cyc_fks = [
        ForeignKeyEdge("module_table_000", "parent_ref_0", "module_table_001", "id"),
        ForeignKeyEdge("module_table_001", "parent_ref_1", "module_table_002", "id"),
        ForeignKeyEdge("module_table_002", "parent_ref_2", "module_table_000", "id"),
    ]
    cyc_cat = SchemaCatalog(tables=cyc_tables, foreign_keys=cyc_fks)
    pack_cyc = build_context_pack(
        "compare module_table_000 and module_table_002 and module_table_050",
        cyc_cat,
        tokenizer=tok,
        max_total_tokens=256,
    )
    assert {"module_table_000", "module_table_002", "module_table_050"} <= set(pack_cyc.selected_tables)
    assert pack_cyc.token_count <= pack_cyc.token_budget


def test_client_generate_prunes_200_table_plain_dict_schema() -> None:
    from micro_llm.sdk import MicroSQLClient

    plain_schema: dict[str, list[str]] = {
        "customers": ["customer_id", "customer_name", "segment", "region", "status"],
        "orders": ["order_id", "customer_id", "order_date", "status", "total_amount", "region"],
    }
    domains = ("logistics", "telemetry", "compliance", "billing", "warehouse", "marketing", "support", "infra")
    for idx in range(198):
        dom = domains[idx % len(domains)]
        plain_schema[f"{dom}_archive_{idx:03d}"] = [
            f"{dom}_rec_{idx}_id",
            f"{dom}_code_{idx}",
            f"{dom}_metric_{idx}",
            f"{dom}_ts_{idx}",
        ]
    assert len(plain_schema) == 200

    client = MicroSQLClient(mode="hybrid")
    res = client.generate(
        "total revenue by customer_name for completed orders in EMEA in 2025",
        dialect="oracle",
        schema_tables=plain_schema,
    )
    assert res["abstained"] is False
    assert res["validation"]["valid"] is True
    cp = res["context_pack"]
    assert cp["total_catalog_tables"] == 200
    assert cp["dropped_tables_count"] == 198
    assert set(cp["selected_tables"]) == {"orders", "customers"}
    assert set(cp["schema_tables"].keys()) == {"orders", "customers"}
    assert cp["token_count"] <= cp["token_budget"]
    assert "orders" in res["sql"].lower()
    assert "customers" in res["sql"].lower()


def test_wide_200_table_plain_dict_preserves_filters_and_metrics() -> None:
    """Wide tables (>10 cols) in a 200-table plain dict must never silently drop filters or sum PKs."""
    from micro_llm.sdk import MicroSQLClient

    wide_plain: dict[str, list[str]] = {
        "orders": [
            "order_id", "customer_id", "sales_rep_id", "warehouse_id", "channel",
            "currency", "discount_pct", "order_date", "status", "region", "total_amount",
        ],
        "accounts": [
            "account_id", "customer_id", "branch_id", "product_code", "currency",
            "opened_date", "closed_date", "status", "balance",
        ],
    }
    for idx in range(198):
        wide_plain[f"staging_tbl_{idx:03d}"] = [f"stg_{idx}_id", f"code_{idx}", f"note_{idx}", f"amt_{idx}"]
    assert len(wide_plain) == 200

    client = MicroSQLClient(mode="hybrid")

    # 1. Completed + EMEA + 2025 filters MUST NOT be silently dropped
    r1 = client.generate(
        "top 5 completed orders in EMEA in 2025 ordered by total_amount",
        dialect="oracle",
        schema_tables=wide_plain,
    )
    assert r1["abstained"] is False
    assert r1["validation"]["valid"] is True
    sql1 = r1["sql"].upper()
    assert "STATUS = 'COMPLETED'" in sql1
    assert "REGION = 'EMEA'" in sql1
    assert "2025-01-01" in sql1
    assert "FETCH FIRST 5 ROWS ONLY" in sql1
    # Context pack itself also prioritizes status, region, order_date, and total_amount
    cp1_cols = set(r1["context_pack"]["schema_tables"]["orders"])
    assert {"status", "region", "order_date", "total_amount"} <= cp1_cols

    # 2. Open accounts filter MUST NOT be silently dropped
    r2 = client.generate(
        "open accounts with balance greater than 100000",
        dialect="oracle",
        schema_tables=wide_plain,
    )
    assert r2["abstained"] is False
    assert r2["validation"]["valid"] is True
    assert "STATUS = 'OPEN'" in r2["sql"].upper()
    assert "BALANCE > 100000" in r2["sql"].upper()

    # 3. Merge reconciliation MUST sum total_amount (never order_id!)
    r3 = client.generate(
        "reconcile orders and accounts per customer for merge staging read",
        dialect="oracle",
        schema_tables=wide_plain,
    )
    assert r3["abstained"] is False
    assert r3["validation"]["valid"] is True
    sql3 = r3["sql"].upper()
    assert "SUM(TOTAL_AMOUNT)" in sql3
    assert "SUM(ORDER_ID)" not in sql3
    assert "LEFT JOIN" in sql3
    assert set(r3["tables_used"]) == {"orders", "accounts"}
