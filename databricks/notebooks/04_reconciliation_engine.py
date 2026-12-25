# Databricks notebook source

# ============================================================
# BANKING TRANSACTION RECONCILIATION ENGINE
# File: 04_reconciliation_engine.py
#
# Purpose:
# Match Gateway, Ledger and Settlement transactions,
# identify reconciliation discrepancies, and validate
# the results against independent test labels.
#
# Input:
# workspace.recon.silver_gateway
# workspace.recon.silver_ledger
# workspace.recon.silver_settlement
# workspace.recon.silver_labels
#
# Output:
# reconciliation_results (Spark DataFrame)
#
# Gold table will be created in a later step.
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

from pyspark.sql import functions as F


print("\n" + "=" * 60)
print("STARTING RECONCILIATION ENGINE")
print("=" * 60)


# ============================================================
# STEP 2: LOAD SILVER TABLES
# ============================================================

gateway = spark.table("workspace.recon.silver_gateway")

ledger = spark.table("workspace.recon.silver_ledger")

settlement = spark.table("workspace.recon.silver_settlement")

labels = spark.table("workspace.recon.silver_labels")


# ============================================================
# STEP 3: INSPECT SOURCE TABLES
# ============================================================

print("\n========== SOURCE TABLE ROW COUNTS ==========")

gateway_count = gateway.count()
ledger_count = ledger.count()
settlement_count = settlement.count()
labels_count = labels.count()

print("Gateway rows:", gateway_count)
print("Ledger rows:", ledger_count)
print("Settlement rows:", settlement_count)
print("Label rows:", labels_count)


print("\n========== GATEWAY SCHEMA ==========")
gateway.printSchema()

print("\n========== LEDGER SCHEMA ==========")
ledger.printSchema()

print("\n========== SETTLEMENT SCHEMA ==========")
settlement.printSchema()


# ============================================================
# STEP 4: VALIDATE TRANSACTION REFERENCES
# ============================================================

print("\n========== TRANSACTION REFERENCE CHECK ==========")

duplicate_gateway_ids = (
    gateway
    .groupBy("txn_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

duplicate_ledger_refs = (
    ledger
    .groupBy("external_ref")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

duplicate_settlement_refs = (
    settlement
    .groupBy("gateway_ref")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print("Duplicate Gateway transaction IDs:", duplicate_gateway_ids)
print("Duplicate Ledger external references:", duplicate_ledger_refs)
print("Duplicate Settlement gateway references:", duplicate_settlement_refs)

if duplicate_gateway_ids > 0:
    raise ValueError("Duplicate Gateway transaction IDs detected!")

if duplicate_settlement_refs > 0:
    raise ValueError("Duplicate Settlement transaction references detected!")

# Ledger duplicates are intentionally preserved.
# They will be handled through aggregation.


# ============================================================
# STEP 5: PREPARE GATEWAY DATA
# ============================================================

gateway_base = gateway.select(
    "txn_id",
    "account_id",
    "customer_id",
    "merchant_id",
    "amount",
    "currency",
    "status",
    "event_time"
)


# ============================================================
# STEP 6: PREPARE LEDGER DATA
# ============================================================

ledger_base = ledger.select(
    F.col("external_ref").alias("ledger_txn_id"),
    "ledger_ref",
    F.col("acct").alias("ledger_account_id"),
    F.col("customer_id").alias("ledger_customer_id"),
    "posted_amount",
    "posting_date"
)


# ============================================================
# STEP 7: PREPARE SETTLEMENT DATA
# ============================================================

settlement_base = settlement.select(
    F.col("gateway_ref").alias("settlement_txn_id"),
    "settlement_ref",
    F.col("customer_id").alias("settlement_customer_id"),
    "gross_amount",
    "fee",
    "net_amount",
    "settled_on"
)


# ============================================================
# STEP 8: INITIAL TRANSACTION MATCHING
# ============================================================

print("\n========== TRANSACTION MATCHING ==========")

# Match Gateway transactions with Ledger records.
gateway_ledger = gateway_base.join(
    ledger_base,
    gateway_base.txn_id == ledger_base.ledger_txn_id,
    "left"
)

# Match the resulting records with Settlement.
matched_transactions = gateway_ledger.join(
    settlement_base,
    gateway_ledger.txn_id == settlement_base.settlement_txn_id,
    "left"
)

matched_transactions = (
    matched_transactions
    .withColumn(
        "exists_in_ledger",
        F.col("ledger_txn_id").isNotNull()
    )
    .withColumn(
        "exists_in_settlement",
        F.col("settlement_txn_id").isNotNull()
    )
)

print("Matched transaction rows:", matched_transactions.count())

print("\nInitial transaction presence summary:")

matched_transactions.groupBy(
    "exists_in_ledger",
    "exists_in_settlement"
).count().show()


# Important:
# This initial join can produce more than one row per Gateway
# transaction because the Ledger intentionally contains
# duplicate postings.
#
# We will aggregate Ledger records before final reconciliation.


# ============================================================
# STEP 9: AGGREGATE LEDGER RECORDS
# ============================================================

print("\n========== LEDGER AGGREGATION ==========")

ledger_summary = (
    ledger
    .groupBy("external_ref")
    .agg(
        F.count("*").alias("ledger_record_count"),
        F.sum("posted_amount").alias("ledger_total_amount"),
        F.max("posted_amount").alias("ledger_posted_amount"),
        F.collect_list("ledger_ref").alias("ledger_refs"),
        F.max("posting_date").alias("posting_date")
    )
    .withColumnRenamed(
        "external_ref",
        "ledger_txn_id"
    )
)

print("Aggregated Ledger transaction references:",
      ledger_summary.count())

print("\nLedger record count distribution:")

ledger_summary.groupBy(
    "ledger_record_count"
).count().show()


# ============================================================
# STEP 10: CREATE TRANSACTION-LEVEL RECONCILIATION DATA
# ============================================================

print("\n========== TRANSACTION-LEVEL RECONCILIATION ==========")

# Start with one row per Gateway transaction.
reconciliation_base = gateway_base.join(
    ledger_summary,
    gateway_base.txn_id == ledger_summary.ledger_txn_id,
    "left"
)

# Join Settlement records.
reconciliation_base = reconciliation_base.join(
    settlement_base,
    reconciliation_base.txn_id == settlement_base.settlement_txn_id,
    "left"
)

# Create system presence indicators.
reconciliation_base = (
    reconciliation_base
    .withColumn(
        "ledger_record_count",
        F.coalesce(
            F.col("ledger_record_count"),
            F.lit(0)
        )
    )
    .withColumn(
        "exists_in_ledger",
        F.col("ledger_txn_id").isNotNull()
    )
    .withColumn(
        "exists_in_settlement",
        F.col("settlement_txn_id").isNotNull()
    )
    .withColumn(
        "is_duplicate_ledger",
        F.col("ledger_record_count") > 1
    )
)

# Check row counts.
print("Gateway transactions:", gateway_count)
print("Reconciliation rows:", reconciliation_base.count())

print("\nLedger duplicate summary:")

reconciliation_base.groupBy(
    "is_duplicate_ledger"
).count().show()

print("\nSystem presence summary:")

reconciliation_base.groupBy(
    "exists_in_ledger",
    "exists_in_settlement"
).count().show()

# Verify one row per Gateway transaction.
duplicate_transaction_rows = (
    reconciliation_base
    .groupBy("txn_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print("Duplicate transaction rows:", duplicate_transaction_rows)

if reconciliation_base.count() != gateway_count:
    raise ValueError(
        "Reconciliation row count does not match Gateway!"
    )

if duplicate_transaction_rows > 0:
    raise ValueError(
        "Multiple reconciliation rows found per transaction!"
    )

print("\nTransaction-level reconciliation created successfully!")


# ============================================================
# STEP 11: CLASSIFY RECONCILIATION RESULTS
# ============================================================

print("\n========== RECONCILIATION CLASSIFICATION ==========")

# Expected settlement date:
# One calendar day after the Gateway transaction date.

expected_settlement_date = F.date_add(
    F.to_date(F.col("event_time")),
    1
)

# Assign exactly one status to every transaction.
#
# The order matters:
# We check more specific discrepancies before MATCHED.

reconciliation_results = (
    reconciliation_base
    .withColumn(
        "reconciliation_status",

        # A declined transaction should not appear in Ledger.
        F.when(
            (F.col("status") == "DECLINED") &
            (F.col("ledger_record_count") > 0),
            "STATUS_MISMATCH"
        )

        # Approved transaction is missing from Ledger.
        .when(
            (F.col("status") == "APPROVED") &
            (F.col("ledger_record_count") == 0),
            "MISSING_IN_LEDGER"
        )

        # Approved transaction is missing from Settlement.
        .when(
            (F.col("status") == "APPROVED") &
            (~F.col("exists_in_settlement")),
            "MISSING_IN_SETTLEMENT"
        )

        # More than one Ledger record exists.
        .when(
            (F.col("status") == "APPROVED") &
            (F.col("ledger_record_count") > 1),
            "DUPLICATE_POSTING"
        )

        # Compare amounts only when exactly one Ledger record exists.
        .when(
            (F.col("status") == "APPROVED") &
            (F.col("ledger_record_count") == 1) &
            (
                F.col("ledger_posted_amount") !=
                F.col("amount")
            ),
            "AMOUNT_MISMATCH"
        )

        # Check whether Settlement date is incorrect.
        .when(
            (F.col("status") == "APPROVED") &
            (F.col("exists_in_settlement")) &
            (
                F.col("settled_on") !=
                expected_settlement_date
            ),
            "TIMING_BREAK"
        )

        # No discrepancy detected.
        .otherwise("MATCHED")
    )
)

# Display classification counts.
status_counts = (
    reconciliation_results
    .groupBy("reconciliation_status")
    .count()
    .orderBy("reconciliation_status")
)

print("\nReconciliation status counts:")

status_counts.show(truncate=False)

total_results = reconciliation_results.count()

print("Total reconciliation results:", total_results)

if total_results != gateway_count:
    raise ValueError(
        "Unexpected reconciliation result count!"
    )

# Confirm all six discrepancy categories exist.
expected_break_types = {
    "STATUS_MISMATCH",
    "MISSING_IN_LEDGER",
    "MISSING_IN_SETTLEMENT",
    "DUPLICATE_POSTING",
    "AMOUNT_MISMATCH",
    "TIMING_BREAK"
}

actual_break_types = {
    row["reconciliation_status"]
    for row in status_counts.collect()
    if row["reconciliation_status"] != "MATCHED"
}

if actual_break_types != expected_break_types:
    raise ValueError(
        "One or more expected break categories are missing!"
    )

print("\nReconciliation classification completed successfully!")


# ============================================================
# STEP 12: VALIDATE AGAINST INDEPENDENT LABELS
# ============================================================

print("\n========== RECONCILIATION VALIDATION ==========")

# Labels are used only for evaluation.
# They are not used to generate reconciliation classifications.

validation_results = (
    reconciliation_results
    .join(
        labels.select(
            "txn_id",
            F.col("break_type").alias("expected_status")
        ),
        on="txn_id",
        how="left"
    )
    .withColumn(
        "expected_status",
        F.coalesce(
            F.col("expected_status"),
            F.lit("MATCHED")
        )
    )
)

# Compare expected and detected classifications.
validation_results = validation_results.withColumn(
    "is_correct",
    F.col("reconciliation_status") ==
    F.col("expected_status")
)

print(
    "Total transactions checked:",
    validation_results.count()
)

print("\nClassification comparison:")

validation_results.groupBy(
    "expected_status",
    "reconciliation_status"
).count().orderBy(
    "expected_status",
    "reconciliation_status"
).show(50, truncate=False)

# Calculate classification accuracy.
correct_count = (
    validation_results
    .filter(F.col("is_correct"))
    .count()
)

total_count = validation_results.count()

incorrect_count = total_count - correct_count

accuracy = (
    correct_count / total_count * 100
    if total_count > 0
    else 0
)

print("Correct classifications:", correct_count)
print("Incorrect classifications:", incorrect_count)
print(f"Classification accuracy: {accuracy:.2f}%")

if incorrect_count > 0:
    raise ValueError(
        "Some reconciliation classifications do not match labels!"
    )

print("\nALL RECONCILIATION CLASSIFICATIONS VALIDATED!")


# ============================================================
# STEP 13: INSPECT FINAL RECONCILIATION OUTPUT
# ============================================================

print("\n========== FINAL RECONCILIATION SCHEMA ==========")

reconciliation_results.printSchema()

print("\nSample final records:")

reconciliation_results.show(
    5,
    truncate=False
)


# ============================================================
# STEP 14: FINAL ENGINE SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("RECONCILIATION ENGINE SUMMARY")
print("=" * 60)

print("Gateway transactions:", gateway_count)
print("Ledger source records:", ledger_count)
print("Settlement source records:", settlement_count)
print("Reconciliation output rows:", total_results)

print("Correct classifications:", correct_count)
print("Incorrect classifications:", incorrect_count)

print(f"Classification accuracy: {accuracy:.2f}%")

print("\nDetected discrepancy categories:")

status_counts.show(truncate=False)

print("=" * 60)
print("RECONCILIATION ENGINE COMPLETED SUCCESSFULLY")
print("=" * 60)


# ============================================================

# END OF RECONCILIATION ENGINE
# ============================================================



# ============================================================
# STEP 15: SAVE RECONCILIATION RESULTS TO GOLD
# ============================================================

print("\n========== SAVING GOLD RECONCILIATION TABLE ==========")

gold_table = "workspace.recon.gold_reconciliation_results"

# Check whether the Gold table already exists.
if spark.catalog.tableExists(gold_table):

    raise ValueError(
        f"Table {gold_table} already exists. "
        "No changes have been made."
    )

# Save reconciliation results as a Delta table.
(
    reconciliation_results
    .write
    .format("delta")
    .saveAsTable(gold_table)
)

print("\nGold reconciliation table created successfully!")
print("Table name:", gold_table)

# Read the saved Gold table.
gold_results = spark.table(gold_table)

# Verify the saved data.
gold_count = gold_results.count()

print("\n========== GOLD TABLE VALIDATION ==========")

print("Expected rows:", total_results)
print("Actual Gold rows:", gold_count)

if gold_count != total_results:
    raise ValueError("Gold table row count does not match!")

# Check transaction uniqueness.
duplicate_gold_transactions = (
    gold_results
    .groupBy("txn_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print("Duplicate transaction IDs:", duplicate_gold_transactions)

if duplicate_gold_transactions > 0:
    raise ValueError("Duplicate transactions found in Gold table!")

# Display reconciliation status counts.
print("\nGold reconciliation status counts:")

gold_results.groupBy(
    "reconciliation_status"
).count().orderBy(
    "reconciliation_status"
).show(truncate=False)

print("\nGOLD TABLE VALIDATION PASSED!")


# COMMAND ----------
