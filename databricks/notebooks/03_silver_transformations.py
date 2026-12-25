# Databricks notebook source

from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType, IntegerType


# ============================================================
# BANKING TRANSACTION RECONCILIATION PLATFORM
# SILVER LAYER TRANSFORMATIONS
# ============================================================

print("\n============================================")
print("STARTING SILVER DATA TRANSFORMATIONS")
print("============================================")


# ============================================================
# HELPER FUNCTION 1: VALIDATE SILVER DATA
# ============================================================

def validate_silver(df, table_name, expected_rows, required_columns, unique_key):

    print(f"\n========== {table_name.upper()} VALIDATION ==========")

    # Check total rows
    total_rows = df.count()

    print("Total rows:", total_rows)

    if total_rows != expected_rows:
        raise ValueError(
            f"{table_name}: Expected {expected_rows} rows, got {total_rows}"
        )

    # Check null values in required columns
    null_counts = df.select([
        F.count(
            F.when(F.col(c).isNull(), 1)
        ).alias(c)
        for c in required_columns
    ])

    print("\nNull counts:")
    null_counts.show(truncate=False)

    null_values = null_counts.first().asDict()

    if any(value > 0 for value in null_values.values()):
        raise ValueError(
            f"{table_name}: Null values found in required columns"
        )

    # Check duplicate business key
    duplicate_count = (
        df.groupBy(unique_key)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    print("Duplicate", unique_key, "records:", duplicate_count)

    if duplicate_count > 0:
        raise ValueError(
            f"{table_name}: Duplicate {unique_key} values found"
        )

    print(f"{table_name} validation passed!")


# ============================================================
# HELPER FUNCTION 2: WRITE SILVER DELTA TABLE
# ============================================================

def write_silver(df, table_name):

    full_table_name = f"workspace.recon.{table_name}"

    df.write \
        .format("delta") \
        .mode("overwrite") \
        .saveAsTable(full_table_name)

    saved_df = spark.table(full_table_name)

    print(f"\nSuccessfully saved: {full_table_name}")
    print("Saved rows:", saved_df.count())


# ============================================================
# 1. GATEWAY TRANSFORMATION
# ============================================================

print("\n========== 1. GATEWAY TRANSFORMATION ==========")

gateway_bronze = spark.table("workspace.recon.bronze_gateway")

print("Bronze Gateway rows:", gateway_bronze.count())

gateway_silver = (
    gateway_bronze

    # Clean identifier columns
    .withColumn("txn_id", F.trim(F.col("txn_id")))
    .withColumn("account_id", F.trim(F.col("account_id")))
    .withColumn("customer_id", F.trim(F.col("customer_id")))
    .withColumn("merchant_id", F.trim(F.col("merchant_id")))

    # Standardize text values
    .withColumn("currency", F.upper(F.trim(F.col("currency"))))
    .withColumn("status", F.upper(F.trim(F.col("status"))))

    # Convert amount to decimal
    .withColumn(
        "amount",
        F.col("amount").cast(DecimalType(18, 2))
    )

    # Convert event time to timestamp
    .withColumn(
        "event_time",
        F.to_timestamp(
            "event_time",
            "yyyy-MM-dd'T'HH:mm:ssX"
        )
    )
)

validate_silver(
    gateway_silver,
    "silver_gateway",
    20000,
    [
        "txn_id",
        "account_id",
        "customer_id",
        "merchant_id",
        "amount",
        "currency",
        "status",
        "event_time"
    ],
    "txn_id"
)


# ============================================================
# 2. LEDGER TRANSFORMATION
# ============================================================

print("\n========== 2. LEDGER TRANSFORMATION ==========")

ledger_bronze = spark.table("workspace.recon.bronze_ledger")

print("Bronze Ledger rows:", ledger_bronze.count())

ledger_silver = (
    ledger_bronze

    # Clean identifier columns
    .withColumn("ledger_ref", F.trim(F.col("ledger_ref")))
    .withColumn("external_ref", F.trim(F.col("external_ref")))
    .withColumn("acct", F.trim(F.col("acct")))
    .withColumn("customer_id", F.trim(F.col("customer_id")))

    # Convert posted amount to decimal
    .withColumn(
        "posted_amount",
        F.col("posted_amount").cast(DecimalType(18, 2))
    )

    # Convert posting date from dd/MM/yyyy to DATE
    .withColumn(
        "posting_date",
        F.to_date("posting_date", "dd/MM/yyyy")
    )
)

validate_silver(
    ledger_silver,
    "silver_ledger",
    19139,
    [
        "ledger_ref",
        "external_ref",
        "acct",
        "customer_id",
        "posted_amount",
        "posting_date"
    ],
    "ledger_ref"
)

# IMPORTANT:
# Repeated external_ref values represent intentional duplicate
# ledger postings. We must preserve these records.

repeated_ledger_refs = (
    ledger_silver
    .groupBy("external_ref")
    .count()
    .filter(F.col("count") > 1)
)

print("\nRepeated Ledger external references:")
print("Number of repeated transaction references:",
      repeated_ledger_refs.count())

repeated_ledger_refs.show(10, truncate=False)


# ============================================================
# 3. SETTLEMENT TRANSFORMATION
# ============================================================

print("\n========== 3. SETTLEMENT TRANSFORMATION ==========")

settlement_bronze = spark.table("workspace.recon.bronze_settlement")

print("Bronze Settlement rows:", settlement_bronze.count())

settlement_silver = (
    settlement_bronze

    # Clean identifier columns
    .withColumn("settlement_ref", F.trim(F.col("settlement_ref")))
    .withColumn("gateway_ref", F.trim(F.col("gateway_ref")))
    .withColumn("merchant", F.trim(F.col("merchant")))
    .withColumn("customer_id", F.trim(F.col("customer_id")))

    # Convert financial amounts to decimals
    .withColumn(
        "gross_amount",
        F.col("gross_amount").cast(DecimalType(18, 2))
    )

    .withColumn(
        "fee",
        F.col("fee").cast(DecimalType(18, 2))
    )

    .withColumn(
        "net_amount",
        F.col("net_amount").cast(DecimalType(18, 2))
    )

    # Convert yyyyMMdd string to DATE
    .withColumn(
        "settled_on",
        F.to_date("settled_on", "yyyyMMdd")
    )
)

validate_silver(
    settlement_silver,
    "silver_settlement",
    18899,
    [
        "settlement_ref",
        "gateway_ref",
        "merchant",
        "customer_id",
        "gross_amount",
        "fee",
        "net_amount",
        "settled_on"
    ],
    "settlement_ref"
)


# ============================================================
# 4. MERCHANT TRANSFORMATION
# ============================================================

print("\n========== 4. MERCHANT TRANSFORMATION ==========")

merchants_bronze = spark.table("workspace.recon.bronze_merchants")

print("Bronze Merchant rows:", merchants_bronze.count())

merchants_silver = (
    merchants_bronze

    # Clean merchant ID
    .withColumn("merchant_id", F.trim(F.col("merchant_id")))

    # Convert fee rate to decimal
    .withColumn(
        "fee_rate",
        F.col("fee_rate").cast(DecimalType(6, 4))
    )
)

validate_silver(
    merchants_silver,
    "silver_merchants",
    50,
    [
        "merchant_id",
        "fee_rate"
    ],
    "merchant_id"
)


# ============================================================
# 5. CUSTOMER TRANSFORMATION
# ============================================================

print("\n========== 5. CUSTOMER TRANSFORMATION ==========")

customers_bronze = spark.table("workspace.recon.bronze_customers")

print("Bronze Customer rows:", customers_bronze.count())

customers_silver = (
    customers_bronze

    # Clean customer ID
    .withColumn("customer_id", F.trim(F.col("customer_id")))

    # Standardize categorical columns
    .withColumn(
        "customer_type",
        F.upper(F.trim(F.col("customer_type")))
    )

    .withColumn(
        "customer_segment",
        F.upper(F.trim(F.col("customer_segment")))
    )

    .withColumn(
        "risk_tier",
        F.upper(F.trim(F.col("risk_tier")))
    )

    .withColumn(
        "home_country",
        F.upper(F.trim(F.col("home_country")))
    )

    .withColumn(
        "home_region",
        F.upper(F.trim(F.col("home_region")))
    )

    .withColumn(
        "preferred_channel",
        F.upper(F.trim(F.col("preferred_channel")))
    )

    # Convert customer_since to DATE
    .withColumn(
        "customer_since",
        F.to_date("customer_since", "yyyy-MM-dd")
    )

    # Convert expected monthly transactions to INTEGER
    .withColumn(
        "expected_monthly_transactions",
        F.col("expected_monthly_transactions").cast(IntegerType())
    )

    # Convert expected monthly spend to DECIMAL
    .withColumn(
        "expected_monthly_spend",
        F.col("expected_monthly_spend").cast(DecimalType(18, 2))
    )
)

validate_silver(
    customers_silver,
    "silver_customers",
    1500,
    [
        "customer_id",
        "customer_type",
        "customer_segment",
        "risk_tier",
        "home_country",
        "home_region",
        "preferred_channel",
        "customer_since",
        "expected_monthly_transactions",
        "expected_monthly_spend"
    ],
    "customer_id"
)


# ============================================================
# 6. ACCOUNT TRANSFORMATION
# ============================================================

print("\n========== 6. ACCOUNT TRANSFORMATION ==========")

accounts_bronze = spark.table("workspace.recon.bronze_accounts")

print("Bronze Account rows:", accounts_bronze.count())

accounts_silver = (
    accounts_bronze

    # Clean identifier columns
    .withColumn("account_id", F.trim(F.col("account_id")))
    .withColumn("customer_id", F.trim(F.col("customer_id")))

    # Standardize categorical columns
    .withColumn(
        "account_type",
        F.upper(F.trim(F.col("account_type")))
    )

    .withColumn(
        "account_status",
        F.upper(F.trim(F.col("account_status")))
    )

    .withColumn(
        "currency",
        F.upper(F.trim(F.col("currency")))
    )

    # Convert account opening date to DATE
    .withColumn(
        "account_opened",
        F.to_date("account_opened", "yyyy-MM-dd")
    )

    # Convert starting balance to DECIMAL
    .withColumn(
        "starting_balance",
        F.col("starting_balance").cast(DecimalType(18, 2))
    )
)

validate_silver(
    accounts_silver,
    "silver_accounts",
    2000,
    [
        "account_id",
        "customer_id",
        "account_type",
        "account_status",
        "account_opened",
        "starting_balance",
        "currency"
    ],
    "account_id"
)

# Validate customer relationships
unknown_account_customers = (
    accounts_silver
    .join(
        customers_silver.select("customer_id"),
        on="customer_id",
        how="left_anti"
    )
)

unknown_customer_count = unknown_account_customers.count()

print("\nAccounts with unknown customer IDs:", unknown_customer_count)

if unknown_customer_count > 0:
    raise ValueError("Unknown customer IDs found in Silver Accounts")


# ============================================================
# 7. RECONCILIATION LABELS TRANSFORMATION
# ============================================================

print("\n========== 7. RECONCILIATION LABELS TRANSFORMATION ==========")

labels_bronze = spark.table("workspace.recon.bronze_labels")

print("Bronze Labels rows:", labels_bronze.count())

labels_silver = (
    labels_bronze

    # Clean transaction ID
    .withColumn("txn_id", F.trim(F.col("txn_id")))

    # Standardize break type
    .withColumn(
        "break_type",
        F.upper(F.trim(F.col("break_type")))
    )
)

validate_silver(
    labels_silver,
    "silver_labels",
    720,
    [
        "txn_id",
        "break_type"
    ],
    "txn_id"
)

# Inspect break type distribution
print("\nReconciliation break type distribution:")

labels_silver.groupBy("break_type") \
    .count() \
    .orderBy("break_type") \
    .show(truncate=False)


# ============================================================
# 8. WRITE ALL SILVER DELTA TABLES
# ============================================================

print("\n============================================")
print("WRITING SILVER DELTA TABLES")
print("============================================")

write_silver(gateway_silver, "silver_gateway")

write_silver(ledger_silver, "silver_ledger")

write_silver(settlement_silver, "silver_settlement")

write_silver(merchants_silver, "silver_merchants")

write_silver(customers_silver, "silver_customers")

write_silver(accounts_silver, "silver_accounts")

write_silver(labels_silver, "silver_labels")


# ============================================================
# 9. FINAL SILVER TABLE VERIFICATION
# ============================================================

print("\n============================================")
print("FINAL SILVER TABLE VERIFICATION")
print("============================================")

silver_tables = [
    "silver_gateway",
    "silver_ledger",
    "silver_settlement",
    "silver_merchants",
    "silver_customers",
    "silver_accounts",
    "silver_labels"
]

for table_name in silver_tables:

    full_table_name = f"workspace.recon.{table_name}"

    df = spark.table(full_table_name)

    print(f"{table_name}: {df.count()} rows")


print("\n============================================")
print("ALL SILVER TRANSFORMATIONS COMPLETED")
print("============================================")


# COMMAND ----------
