# Databricks notebook source

# ============================================================
# BANKING TRANSACTION RECONCILIATION & FRAUD DETECTION PLATFORM
# NOTEBOOK: 05_CUSTOMER_360_ANALYTICS
#
# OBJECTIVE:
# Build a consolidated Customer 360 dataset by combining
# customer profiles, bank accounts, gateway transactions,
# and reconciliation results.
#
# TECHNOLOGIES:
# PySpark | Spark SQL | Delta Lake | Databricks
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES AND LOAD SOURCE TABLES
# ============================================================

from pyspark.sql import functions as F

print("\n========== STEP 1: LOAD SOURCE TABLES ==========")

customers = spark.table("workspace.recon.silver_customers")

accounts = spark.table("workspace.recon.silver_accounts")

gateway = spark.table("workspace.recon.silver_gateway")

reconciliation = spark.table(
    "workspace.recon.gold_reconciliation_results"
)

print("Customers:", customers.count())
print("Accounts:", accounts.count())
print("Gateway transactions:", gateway.count())
print("Gold reconciliation records:", reconciliation.count())

print("\nAll source tables loaded successfully!")


# ============================================================
# STEP 2: INSPECT SOURCE TABLE SCHEMAS
# ============================================================

print("\n========== STEP 2: SOURCE TABLE SCHEMAS ==========")

print("\nCUSTOMERS")
customers.printSchema()

print("\nACCOUNTS")
accounts.printSchema()

print("\nGATEWAY")
gateway.printSchema()

print("\nGOLD RECONCILIATION")
reconciliation.printSchema()


# ============================================================
# STEP 3: VALIDATE CUSTOMER-ACCOUNT RELATIONSHIPS
# ============================================================

print("\n========== STEP 3: CUSTOMER-ACCOUNT VALIDATION ==========")

# Check account IDs are unique
total_accounts = accounts.count()

unique_account_ids = (
    accounts.select("account_id").distinct().count()
)

# Check missing customer IDs
missing_customer_ids = (
    accounts.filter(F.col("customer_id").isNull()).count()
)

# Check accounts linked to nonexistent customers
invalid_customer_links = (
    accounts
    .join(
        customers.select("customer_id"),
        on="customer_id",
        how="left_anti"
    )
)

invalid_link_count = invalid_customer_links.count()

# Count customers with multiple accounts
customer_account_counts = (
    accounts
    .groupBy("customer_id")
    .agg(
        F.countDistinct("account_id").alias("account_count")
    )
)

multiple_account_customers = (
    customer_account_counts
    .filter(F.col("account_count") > 1)
    .count()
)

# Find customers without accounts
customers_without_accounts = (
    customers
    .join(
        accounts.select("customer_id").distinct(),
        on="customer_id",
        how="left_anti"
    )
)

customers_without_account_count = (
    customers_without_accounts.count()
)

print("Total accounts:", total_accounts)
print("Unique account IDs:", unique_account_ids)
print("Missing customer IDs:", missing_customer_ids)
print("Unknown customer links:", invalid_link_count)
print("Customers with multiple accounts:", multiple_account_customers)
print("Customers without accounts:", customers_without_account_count)

# Stop if account relationships are invalid
if total_accounts != unique_account_ids:
    raise ValueError("Duplicate account IDs detected!")

if missing_customer_ids > 0:
    raise ValueError("Accounts have missing customer IDs!")

if invalid_link_count > 0:
    raise ValueError("Accounts linked to unknown customers!")

print("\nCustomer-account validation passed!")


# ============================================================
# STEP 4: CUSTOMER-LEVEL ACCOUNT AGGREGATION
# ============================================================

print("\n========== STEP 4: ACCOUNT AGGREGATION ==========")

customer_account_summary = (
    accounts
    .groupBy("customer_id")
    .agg(

        F.countDistinct("account_id").alias(
            "total_accounts"
        ),

        F.sum(
            F.when(
                F.col("account_status") == "ACTIVE", 1
            ).otherwise(0)
        ).alias("active_accounts"),

        F.sum(
            F.when(
                F.col("account_status") == "DORMANT", 1
            ).otherwise(0)
        ).alias("dormant_accounts"),

        F.sum(
            F.when(
                F.col("account_status") == "CLOSED", 1
            ).otherwise(0)
        ).alias("closed_accounts"),

        F.sum(
            F.when(
                F.col("account_type") == "CHEQUING", 1
            ).otherwise(0)
        ).alias("chequing_accounts"),

        F.sum(
            F.when(
                F.col("account_type") == "SAVINGS", 1
            ).otherwise(0)
        ).alias("savings_accounts"),

        F.sum(
            F.when(
                F.col("account_type") == "BUSINESS", 1
            ).otherwise(0)
        ).alias("business_accounts"),

        F.sum("starting_balance").alias(
            "total_starting_balance"
        )
    )
)

print(
    "Customers with accounts:",
    customer_account_summary.count()
)

print("\nAccount summary sample:")

customer_account_summary.orderBy(
    "customer_id"
).show(10, truncate=False)


# ============================================================
# STEP 5: CUSTOMER-LEVEL TRANSACTION AGGREGATION
# ============================================================

print("\n========== STEP 5: TRANSACTION AGGREGATION ==========")

customer_transaction_summary = (
    gateway
    .groupBy("customer_id")
    .agg(

        F.countDistinct("txn_id").alias(
            "total_transactions"
        ),

        F.sum(
            F.when(
                F.col("status") == "APPROVED", 1
            ).otherwise(0)
        ).alias("approved_transactions"),

        F.sum(
            F.when(
                F.col("status") == "DECLINED", 1
            ).otherwise(0)
        ).alias("declined_transactions"),

        F.sum("amount").alias(
            "total_transaction_amount"
        ),

        F.avg("amount").alias(
            "average_transaction_amount"
        ),

        F.max("amount").alias(
            "maximum_transaction_amount"
        ),

        F.min("amount").alias(
            "minimum_transaction_amount"
        ),

        F.min("event_time").alias(
            "first_transaction_time"
        ),

        F.max("event_time").alias(
            "last_transaction_time"
        )
    )
)

print(
    "Customers with transactions:",
    customer_transaction_summary.count()
)

print("\nTransaction summary sample:")

customer_transaction_summary.orderBy(
    "customer_id"
).show(10, truncate=False)


# ============================================================
# STEP 6: CUSTOMER-LEVEL RECONCILIATION AGGREGATION
# ============================================================

print("\n========== STEP 6: RECONCILIATION AGGREGATION ==========")

customer_reconciliation_summary = (
    reconciliation
    .groupBy("customer_id")
    .agg(

        F.countDistinct("txn_id").alias(
            "reconciliation_transactions"
        ),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "MATCHED", 1
            ).otherwise(0)
        ).alias("matched_transactions"),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "MISSING_IN_LEDGER", 1
            ).otherwise(0)
        ).alias("missing_in_ledger"),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "MISSING_IN_SETTLEMENT", 1
            ).otherwise(0)
        ).alias("missing_in_settlement"),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "DUPLICATE_POSTING", 1
            ).otherwise(0)
        ).alias("duplicate_postings"),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "AMOUNT_MISMATCH", 1
            ).otherwise(0)
        ).alias("amount_mismatches"),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "TIMING_BREAK", 1
            ).otherwise(0)
        ).alias("timing_breaks"),

        F.sum(
            F.when(
                F.col("reconciliation_status") == "STATUS_MISMATCH", 1
            ).otherwise(0)
        ).alias("status_mismatches")
    )
    .withColumn(
        "total_discrepancies",
        F.col("reconciliation_transactions")
        - F.col("matched_transactions")
    )
)

print(
    "Customers with reconciliation records:",
    customer_reconciliation_summary.count()
)

print("\nReconciliation summary sample:")

customer_reconciliation_summary.orderBy(
    "customer_id"
).show(10, truncate=False)


# ============================================================
# STEP 7: COMBINE EVERYTHING INTO CUSTOMER 360
# ============================================================

print("\n========== STEP 7: BUILD CUSTOMER 360 ==========")

customer_360 = (
    customers

    .join(
        customer_account_summary,
        on="customer_id",
        how="left"
    )

    .join(
        customer_transaction_summary,
        on="customer_id",
        how="left"
    )

    .join(
        customer_reconciliation_summary,
        on="customer_id",
        how="left"
    )
)

print("Customer 360 rows:", customer_360.count())

print("\nCustomer 360 schema:")
customer_360.printSchema()


# ============================================================
# STEP 8: HANDLE MISSING NUMERIC VALUES
# ============================================================

print("\n========== STEP 8: HANDLE NULL VALUES ==========")

zero_columns = [

    "total_accounts",
    "active_accounts",
    "dormant_accounts",
    "closed_accounts",

    "chequing_accounts",
    "savings_accounts",
    "business_accounts",

    "total_starting_balance",

    "total_transactions",
    "approved_transactions",
    "declined_transactions",

    "total_transaction_amount",
    "average_transaction_amount",
    "maximum_transaction_amount",
    "minimum_transaction_amount",

    "reconciliation_transactions",
    "matched_transactions",

    "missing_in_ledger",
    "missing_in_settlement",
    "duplicate_postings",
    "amount_mismatches",
    "timing_breaks",
    "status_mismatches",
    "total_discrepancies"
]

customer_360 = customer_360.fillna(
    0,
    subset=zero_columns
)

print("Missing numeric summary values replaced with zero.")

print(
    "Customer 360 rows after NULL handling:",
    customer_360.count()
)


# ============================================================
# STEP 9: FINAL CUSTOMER 360 VALIDATION
# ============================================================

print("\n========== STEP 9: FINAL VALIDATION ==========")

total_customers = customers.count()

customer_360_count = customer_360.count()

unique_customer_ids = (
    customer_360
    .select("customer_id")
    .distinct()
    .count()
)

duplicate_customer_ids = (
    customer_360
    .groupBy("customer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

missing_customer_ids = (
    customer_360
    .filter(F.col("customer_id").isNull())
    .count()
)

# Check total account counts are preserved
account_count_before = accounts.count()

account_count_after = (
    customer_360
    .agg(F.sum("total_accounts").alias("total"))
    .first()["total"]
)

# Check transaction counts are preserved
transaction_count_before = gateway.count()

transaction_count_after = (
    customer_360
    .agg(F.sum("total_transactions").alias("total"))
    .first()["total"]
)

# Check reconciliation counts are preserved
reconciliation_count_before = reconciliation.count()

reconciliation_count_after = (
    customer_360
    .agg(F.sum("reconciliation_transactions").alias("total"))
    .first()["total"]
)

print("Original customers:", total_customers)
print("Customer 360 rows:", customer_360_count)
print("Unique customer IDs:", unique_customer_ids)
print("Duplicate customer IDs:", duplicate_customer_ids)
print("Missing customer IDs:", missing_customer_ids)

print("\nAccount count before:", account_count_before)
print("Account count in Customer 360:", account_count_after)

print("\nTransaction count before:", transaction_count_before)
print("Transaction count in Customer 360:", transaction_count_after)

print("\nReconciliation count before:", reconciliation_count_before)
print("Reconciliation count in Customer 360:", reconciliation_count_after)


# ============================================================
# STEP 10: VALIDATION ASSERTIONS
# ============================================================

if customer_360_count != total_customers:
    raise ValueError("Customer 360 row count is incorrect!")

if unique_customer_ids != total_customers:
    raise ValueError("Customer IDs are not unique!")

if duplicate_customer_ids > 0:
    raise ValueError("Duplicate customers detected!")

if missing_customer_ids > 0:
    raise ValueError("Missing customer IDs detected!")

if account_count_after != account_count_before:
    raise ValueError("Account counts do not match!")

if transaction_count_after != transaction_count_before:
    raise ValueError("Transaction counts do not match!")

if reconciliation_count_after != reconciliation_count_before:
    raise ValueError("Reconciliation counts do not match!")

print("\nALL CUSTOMER 360 VALIDATION CHECKS PASSED!")


# ============================================================
# STEP 11: DISPLAY CUSTOMER 360 RESULTS
# ============================================================

print("\n========== CUSTOMER 360 FINAL OUTPUT ==========")

customer_360.select(
    "customer_id",
    "customer_type",
    "customer_segment",
    "risk_tier",

    "total_accounts",
    "active_accounts",
    "dormant_accounts",

    "total_transactions",
    "approved_transactions",
    "declined_transactions",

    "total_transaction_amount",
    "average_transaction_amount",

    "matched_transactions",
    "total_discrepancies"
).orderBy(
    "customer_id"
).show(20, truncate=False)


# ============================================================
# STEP 12: CUSTOMER 360 BUSINESS SUMMARY
# ============================================================

print("\n========== CUSTOMER 360 BUSINESS SUMMARY ==========")

customer_360.select(
    F.count("*").alias("total_customers"),

    F.sum("total_accounts").alias("total_accounts"),

    F.sum("total_transactions").alias("total_transactions"),

    F.sum("approved_transactions").alias(
        "approved_transactions"
    ),

    F.sum("declined_transactions").alias(
        "declined_transactions"
    ),

    F.sum("total_discrepancies").alias(
        "total_discrepancies"
    )
).show(truncate=False)

print("\nCUSTOMER 360 ANALYTICS COMPLETED SUCCESSFULLY!")


# Check whether Customer 360 Gold table already exists

table_name = "workspace.recon.gold_customer_360"

if spark.catalog.tableExists(table_name):
    print("Table already exists:", table_name)
    print("We should inspect it before making changes.")
else:
    print("Table does not exist yet.")
    print("Safe to create the Customer 360 Gold table.")


# COMMAND ----------

# Save Customer 360 as a permanent Gold Delta table

table_name = "workspace.recon.gold_customer_360"

customer_360.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(table_name)

print("Customer 360 Gold table saved successfully!")
print("Table name:", table_name)

# COMMAND ----------

# Load the saved Customer 360 Gold table
customer_360_gold = spark.table(
    "workspace.recon.gold_customer_360"
)

# Check row count
total_rows = customer_360_gold.count()

# Check unique customer IDs
unique_customers = customer_360_gold.select(
    "customer_id"
).distinct().count()

# Check duplicate customer IDs
duplicate_customers = (
    customer_360_gold
    .groupBy("customer_id")
    .count()
    .filter("count > 1")
    .count()
)

# Display validation results
print("========== CUSTOMER 360 GOLD VALIDATION ==========")
print("Total rows:", total_rows)
print("Unique customers:", unique_customers)
print("Duplicate customer IDs:", duplicate_customers)

# Final checks
assert total_rows == 1500, "Incorrect row count!"
assert unique_customers == 1500, "Incorrect unique customer count!"
assert duplicate_customers == 0, "Duplicate customers found!"

print("\nCUSTOMER 360 GOLD TABLE VALIDATED SUCCESSFULLY!")

# COMMAND ----------

display(dbutils.fs.ls("/Volumes/workspace/recon/raw/fraud_transfers"))

# COMMAND ----------

fraud_transfers_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/Volumes/workspace/recon/raw/fraud_transfers/fraud_transfers.csv")
)

print("Total rows:", fraud_transfers_df.count())
print("Total columns:", len(fraud_transfers_df.columns))
print("Columns:", fraud_transfers_df.columns)

display(fraud_transfers_df.limit(5))

# COMMAND ----------

fraud_transfers_df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

print("Total rows:", fraud_transfers_df.count())

print(
    "Duplicate transfer IDs:",
    fraud_transfers_df.groupBy("transfer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

null_checks = fraud_transfers_df.select([
    F.count(
        F.when(F.col(c).isNull(), c)
    ).alias(c)
    for c in fraud_transfers_df.columns
])

display(null_checks)

# COMMAND ----------

fraud_table_name = "workspace.recon.bronze_fraud_transfers"

if not spark.catalog.tableExists(fraud_table_name):
    (
        fraud_transfers_df.write
        .format("delta")
        .saveAsTable(fraud_table_name)
    )
    print("Bronze fraud transfers table created successfully.")
else:
    print("Bronze fraud transfers table already exists. No changes made.")

# COMMAND ----------

bronze_fraud_df = spark.table("workspace.recon.bronze_fraud_transfers")

print("Total rows:", bronze_fraud_df.count())
print("Total columns:", len(bronze_fraud_df.columns))

display(bronze_fraud_df.limit(5))

# COMMAND ----------

display(dbutils.fs.ls("/Volumes/workspace/recon/raw/fraud_labels"))

# COMMAND ----------

fraud_labels_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/Volumes/workspace/recon/raw/fraud_labels/fraud_scenario_labels.csv")
)

print("Total rows:", fraud_labels_df.count())
print("Total columns:", len(fraud_labels_df.columns))
print("Columns:", fraud_labels_df.columns)

display(fraud_labels_df.limit(5))

# COMMAND ----------

fraud_labels_df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

print("Total rows:", fraud_labels_df.count())

print(
    "Duplicate transfer IDs:",
    fraud_labels_df.groupBy("transfer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

display(
    fraud_labels_df.groupBy("scenario_type")
    .count()
    .orderBy("scenario_type")
)

display(
    fraud_labels_df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in fraud_labels_df.columns
    ])
)

# COMMAND ----------

fraud_labels_table = "workspace.recon.bronze_fraud_labels"

if not spark.catalog.tableExists(fraud_labels_table):
    (
        fraud_labels_df.write
        .format("delta")
        .saveAsTable(fraud_labels_table)
    )
    print("Bronze fraud labels table created successfully.")
else:
    print("Bronze fraud labels table already exists. No changes made.")

# COMMAND ----------

bronze_fraud_labels_df = spark.table(
    "workspace.recon.bronze_fraud_labels"
)

print("Total rows:", bronze_fraud_labels_df.count())
print("Total columns:", len(bronze_fraud_labels_df.columns))

display(bronze_fraud_labels_df.limit(5))

# COMMAND ----------
