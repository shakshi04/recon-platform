# Databricks notebook source
from pyspark.sql import functions as F

# ============================================================
# 1. LOAD BRONZE GATEWAY TABLE
# ============================================================

gateway = spark.table("workspace.recon.bronze_gateway")


# ============================================================
# 2. BASIC ROW COUNT
# ============================================================

print("========== GATEWAY DATA QUALITY ==========")

print("Total rows:", gateway.count())


# ============================================================
# 3. CHECK NULL AND EMPTY VALUES
# ============================================================

print("\nNull counts:")

gateway.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in gateway.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# ============================================================
# 4. CHECK DUPLICATE TRANSACTION IDS
# ============================================================

print("\nDuplicate transaction IDs:")

gateway.groupBy("txn_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# ============================================================
# 5. CHECK TRANSACTION STATUSES
# ============================================================

print("\nTransaction statuses:")

gateway.groupBy("status") \
    .count() \
    .show()


# ============================================================
# 6. VIEW SAMPLE RECORDS
# ============================================================

print("\nSample records:")

gateway.show(5, truncate=False)

# COMMAND ----------


from pyspark.sql import functions as F

# ============================================================
# SILVER LAYER - DATA QUALITY INSPECTION
# Project: Financial Transaction Reconciliation Platform
# Purpose: Inspect Bronze source data before Silver processing
# ============================================================


# ============================================================
# 1. GATEWAY DATA QUALITY INSPECTION
# ============================================================

gateway = spark.table("workspace.recon.bronze_gateway")

print("\n========== GATEWAY DATA QUALITY ==========")

print("Total rows:", gateway.count())


# Check null and empty values
print("\nGateway null counts:")

gateway.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in gateway.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate transaction IDs
print("\nDuplicate gateway transaction IDs:")

gateway.groupBy("txn_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Check transaction statuses
print("\nGateway transaction statuses:")

gateway.groupBy("status") \
    .count() \
    .show()


# Display sample records
print("\nSample gateway records:")

gateway.show(5, truncate=False)


# ============================================================
# 2. LEDGER DATA QUALITY INSPECTION
# ============================================================

ledger = spark.table("workspace.recon.bronze_ledger")

print("\n========== LEDGER DATA QUALITY ==========")

print("Total rows:", ledger.count())


# Check null and empty values
print("\nLedger null counts:")

ledger.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in ledger.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate ledger references
print("\nDuplicate ledger references:")

ledger.groupBy("ledger_ref") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Check repeated gateway transaction references
print("\nRepeated external references:")

ledger.groupBy("external_ref") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Display sample records
print("\nSample ledger records:")

ledger.show(5, truncate=False)


# ============================================================
# END OF GATEWAY AND LEDGER INSPECTION
# ============================================================



# ============================================================
# 3. SETTLEMENT DATA QUALITY INSPECTION
# ============================================================

settlement = spark.table("workspace.recon.bronze_settlement")

print("\n========== SETTLEMENT DATA QUALITY ==========")

print("Total rows:", settlement.count())


# Check null and empty values
print("\nSettlement null counts:")

settlement.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in settlement.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate settlement reference IDs
print("\nDuplicate settlement references:")

settlement.groupBy("settlement_ref") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Check repeated gateway references
print("\nRepeated gateway references:")

settlement.groupBy("gateway_ref") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Display sample records
print("\nSample settlement records:")

settlement.show(5, truncate=False)

# ============================================================
# 4. MERCHANT DATA QUALITY INSPECTION
# ============================================================

merchants = spark.table("workspace.recon.bronze_merchants")

print("\n========== MERCHANT DATA QUALITY ==========")

print("Total rows:", merchants.count())


# Check null and empty values
print("\nMerchant null counts:")

merchants.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in merchants.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate merchant IDs
print("\nDuplicate merchant IDs:")

merchants.groupBy("merchant_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Inspect fee rate values
print("\nMerchant fee rate statistics:")

merchants.select(
    F.min("fee_rate").alias("minimum_fee_rate"),
    F.max("fee_rate").alias("maximum_fee_rate"),
    F.avg(F.col("fee_rate").cast("double")).alias("average_fee_rate")
).show()


# Display sample records
print("\nSample merchant records:")

merchants.show(5, truncate=False)



# ============================================================
# 5. RECONCILIATION LABELS DATA QUALITY INSPECTION
# ============================================================

labels = spark.table("workspace.recon.bronze_labels")

print("\n========== LABELS DATA QUALITY ==========")

print("Total rows:", labels.count())


# Check null and empty values
print("\nLabels null counts:")

labels.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in labels.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate transaction IDs
print("\nDuplicate labelled transaction IDs:")

labels.groupBy("txn_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Count each reconciliation break type
print("\nBreak type distribution:")

labels.groupBy("break_type") \
    .count() \
    .orderBy("break_type") \
    .show(truncate=False)


# Display sample records
print("\nSample label records:")

labels.show(5, truncate=False)


# ============================================================
# 6. CUSTOMER DATA QUALITY INSPECTION
# ============================================================

customers = spark.table("workspace.recon.bronze_customers")

print("\n========== CUSTOMER DATA QUALITY ==========")

print("Total rows:", customers.count())


# Check null and empty values
print("\nCustomer null counts:")

customers.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in customers.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate customer IDs
print("\nDuplicate customer IDs:")

customers.groupBy("customer_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Inspect customer categories
print("\nCustomer type distribution:")
customers.groupBy("customer_type").count().show()

print("\nCustomer segment distribution:")
customers.groupBy("customer_segment").count().show()

print("\nCustomer risk tier distribution:")
customers.groupBy("risk_tier").count().show()


# Display sample records
print("\nSample customer records:")

customers.show(5, truncate=False)



# ============================================================
# 7. ACCOUNT DATA QUALITY INSPECTION
# ============================================================

accounts = spark.table("workspace.recon.bronze_accounts")

print("\n========== ACCOUNT DATA QUALITY ==========")

print("Total rows:", accounts.count())


# Check null and empty values
print("\nAccount null counts:")

accounts.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            c
        )
    ).alias(c)
    for c in accounts.columns
    if c not in ["_ingest_ts", "_source_file"]
]).show(truncate=False)


# Check duplicate account IDs
print("\nDuplicate account IDs:")

accounts.groupBy("account_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .show(10, truncate=False)


# Account status distribution
print("\nAccount status distribution:")

accounts.groupBy("account_status") \
    .count() \
    .show(truncate=False)


# Account type distribution
print("\nAccount type distribution:")

accounts.groupBy("account_type") \
    .count() \
    .show(truncate=False)


# Validate customer relationships
print("\nAccounts with unknown customer IDs:")

accounts.join(
    customers.select("customer_id"),
    on="customer_id",
    how="left_anti"
).show(10, truncate=False)


# Display sample records
print("\nSample account records:")

accounts.show(5, truncate=False)


# COMMAND ----------
