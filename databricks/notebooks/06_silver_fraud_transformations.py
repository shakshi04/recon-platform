# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql import types as T

# Load Bronze fraud transfer data
bronze_fraud_transfers = spark.table(
    "workspace.recon.bronze_fraud_transfers"
)

# Load Bronze fraud scenario labels
bronze_fraud_labels = spark.table(
    "workspace.recon.bronze_fraud_labels"
)

print("Bronze fraud transfers:", bronze_fraud_transfers.count())
print("Bronze fraud labels:", bronze_fraud_labels.count())

print("\nTransfer schema:")
bronze_fraud_transfers.printSchema()

print("\nLabel schema:")
bronze_fraud_labels.printSchema()

# COMMAND ----------

# Create cleaned Silver fraud transfers DataFrame

silver_fraud_transfers = (
    bronze_fraud_transfers

    # Trim whitespace from identifier columns
    .withColumn("transfer_id", F.trim(F.col("transfer_id")))
    .withColumn("sender_account_id", F.trim(F.col("sender_account_id")))
    .withColumn("sender_customer_id", F.trim(F.col("sender_customer_id")))
    .withColumn("beneficiary_id", F.trim(F.col("beneficiary_id")))
    .withColumn("beneficiary_customer_id", F.trim(F.col("beneficiary_customer_id")))
    .withColumn("device_id", F.trim(F.col("device_id")))
    .withColumn("device_customer_id", F.trim(F.col("device_customer_id")))

    # Standardize categorical columns
    .withColumn("channel", F.upper(F.trim(F.col("channel"))))
    .withColumn("transfer_status", F.upper(F.trim(F.col("transfer_status"))))
    .withColumn("scenario_type", F.upper(F.trim(F.col("scenario_type"))))

    # Standardize monetary precision
    .withColumn("amount", F.col("amount").cast(T.DecimalType(18, 2)))
)

print("Silver fraud transfers created.")
print("Total rows:", silver_fraud_transfers.count())

silver_fraud_transfers.printSchema()

display(silver_fraud_transfers.limit(5))

# COMMAND ----------

# Check total records
print("Total rows:", silver_fraud_transfers.count())

# Check duplicate transfer IDs
print(
    "Duplicate transfer IDs:",
    silver_fraud_transfers
    .groupBy("transfer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

# Check missing values in every column
null_checks = silver_fraud_transfers.select([
    F.count(
        F.when(F.col(c).isNull(), c)
    ).alias(c)
    for c in silver_fraud_transfers.columns
])

display(null_checks)

# Check invalid or non-positive amounts
print(
    "Invalid amounts:",
    silver_fraud_transfers
    .filter(
        F.col("amount").isNull() |
        (F.col("amount") <= 0)
    )
    .count()
)

# Check transfer status distribution
display(
    silver_fraud_transfers
    .groupBy("transfer_status")
    .count()
)

# COMMAND ----------

silver_transfers_table = "workspace.recon.silver_fraud_transfers"

if not spark.catalog.tableExists(silver_transfers_table):
    (
        silver_fraud_transfers.write
        .format("delta")
        .saveAsTable(silver_transfers_table)
    )
    print("Silver fraud transfers table created successfully.")
else:
    print("Silver fraud transfers table already exists. No changes made.")

# COMMAND ----------

# Clean and standardize fraud scenario labels

silver_fraud_labels = (
    bronze_fraud_labels

    # Trim transaction identifiers
    .withColumn("transfer_id", F.trim(F.col("transfer_id")))

    # Standardize scenario names
    .withColumn("scenario_type", F.upper(F.trim(F.col("scenario_type"))))

    # Clean scenario descriptions
    .withColumn(
        "scenario_description",
        F.trim(F.col("scenario_description"))
    )
)

print("Silver fraud labels created.")
print("Total rows:", silver_fraud_labels.count())

silver_fraud_labels.printSchema()

display(silver_fraud_labels.limit(5))

# COMMAND ----------

# Check total records
print("Total rows:", silver_fraud_labels.count())

# Check duplicate transfer IDs
print(
    "Duplicate transfer IDs:",
    silver_fraud_labels
    .groupBy("transfer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

# Check missing values
display(
    silver_fraud_labels.select([
        F.count(
            F.when(F.col(c).isNull(), c)
        ).alias(c)
        for c in silver_fraud_labels.columns
    ])
)

# Check scenario distribution
display(
    silver_fraud_labels
    .groupBy("scenario_type")
    .count()
    .orderBy("scenario_type")
)

# Check suspicious label values
display(
    silver_fraud_labels
    .groupBy("is_suspicious")
    .count()
)

# COMMAND ----------

silver_labels_table = "workspace.recon.silver_fraud_labels"

if not spark.catalog.tableExists(silver_labels_table):
    (
        silver_fraud_labels.write
        .format("delta")
        .saveAsTable(silver_labels_table)
    )
    print("Silver fraud labels table created successfully.")
else:
    print("Silver fraud labels table already exists. No changes made.")

# COMMAND ----------

for table in spark.catalog.listTables("workspace.recon"):
    print(table.name)

# COMMAND ----------

dbutils.fs.mkdirs("/Volumes/workspace/recon/raw/devices")

# COMMAND ----------

dbutils.fs.mkdirs("/Volumes/workspace/recon/raw/devices")

# COMMAND ----------

display(
    dbutils.fs.ls("/Volumes/workspace/recon/raw/devices")
)

# COMMAND ----------

bronze_devices_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/Volumes/workspace/recon/raw/devices/devices.csv")
)

print("Total rows:", bronze_devices_df.count())
print("Total columns:", len(bronze_devices_df.columns))
print("Columns:", bronze_devices_df.columns)

bronze_devices_df.printSchema()

display(bronze_devices_df.limit(5))

# COMMAND ----------

# Check total records
print("Total rows:", bronze_devices_df.count())

# Check duplicate device IDs
print(
    "Duplicate device IDs:",
    bronze_devices_df
    .groupBy("device_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

# Check missing values
display(
    bronze_devices_df.select([
        F.count(
            F.when(F.col(c).isNull(), c)
        ).alias(c)
        for c in bronze_devices_df.columns
    ])
)

# Check trusted vs untrusted devices
display(
    bronze_devices_df
    .groupBy("is_trusted")
    .count()
)

# COMMAND ----------

devices_table = "workspace.recon.bronze_devices"

if not spark.catalog.tableExists(devices_table):
    (
        bronze_devices_df.write
        .format("delta")
        .saveAsTable(devices_table)
    )
    print("Bronze devices table created successfully.")
else:
    print("Bronze devices table already exists. No changes made.")

# COMMAND ----------

bronze_devices_check = spark.table("workspace.recon.bronze_devices")

print("Total rows:", bronze_devices_check.count())
print("Total columns:", len(bronze_devices_check.columns))

display(bronze_devices_check.limit(5))

# COMMAND ----------

# Load Bronze devices
bronze_devices = spark.table("workspace.recon.bronze_devices")

# Clean and standardize device data
silver_devices = (
    bronze_devices

    # Trim whitespace from identifiers
    .withColumn("device_id", F.trim(F.col("device_id")))
    .withColumn("customer_id", F.trim(F.col("customer_id")))

    # Standardize categorical columns
    .withColumn("device_type", F.upper(F.trim(F.col("device_type"))))
    .withColumn("operating_system", F.upper(F.trim(F.col("operating_system"))))
    .withColumn("device_country", F.upper(F.trim(F.col("device_country"))))
)

print("Silver devices transformation completed.")
print("Total rows:", silver_devices.count())

silver_devices.printSchema()

display(silver_devices.limit(5))

# COMMAND ----------

print("Total rows:", silver_devices.count())

print(
    "Duplicate device IDs:",
    silver_devices
    .groupBy("device_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print("Invalid device IDs:", silver_devices.filter(
    F.col("device_id").isNull() | (F.col("device_id") == "")
).count())

print("Missing customer IDs:", silver_devices.filter(
    F.col("customer_id").isNull() | (F.col("customer_id") == "")
).count())

display(
    silver_devices
    .groupBy("is_trusted")
    .count()
)

# COMMAND ----------

silver_devices_table = "workspace.recon.silver_devices"

if not spark.catalog.tableExists(silver_devices_table):
    (
        silver_devices.write
        .format("delta")
        .saveAsTable(silver_devices_table)
    )
    print("Silver devices table created successfully.")
else:
    print("Silver devices table already exists. No changes made.")

# COMMAND ----------

dbutils.fs.mkdirs("/Volumes/workspace/recon/raw/beneficiaries")

# COMMAND ----------

display(
    dbutils.fs.ls("/Volumes/workspace/recon/raw/beneficiaries")
)

# COMMAND ----------

bronze_beneficiaries_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/Volumes/workspace/recon/raw/beneficiaries/beneficiaries.csv")
)

print("Total rows:", bronze_beneficiaries_df.count())
print("Total columns:", len(bronze_beneficiaries_df.columns))
print("Columns:", bronze_beneficiaries_df.columns)

bronze_beneficiaries_df.printSchema()

display(bronze_beneficiaries_df.limit(5))

# COMMAND ----------

# Total records
print("Total rows:", bronze_beneficiaries_df.count())

# Duplicate beneficiary IDs
print(
    "Duplicate beneficiary IDs:",
    bronze_beneficiaries_df
    .groupBy("beneficiary_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

# Missing values
display(
    bronze_beneficiaries_df.select([
        F.count(
            F.when(F.col(c).isNull(), c)
        ).alias(c)
        for c in bronze_beneficiaries_df.columns
    ])
)

# Risk category distribution
display(
    bronze_beneficiaries_df
    .groupBy("risk_category")
    .count()
    .orderBy("risk_category")
)

# COMMAND ----------

beneficiaries_table = "workspace.recon.bronze_beneficiaries"

if not spark.catalog.tableExists(beneficiaries_table):
    (
        bronze_beneficiaries_df.write
        .format("delta")
        .saveAsTable(beneficiaries_table)
    )
    print("Bronze beneficiaries table created successfully.")
else:
    print("Bronze beneficiaries table already exists. No changes made.")

# COMMAND ----------

bronze_beneficiaries_check = spark.table(
    "workspace.recon.bronze_beneficiaries"
)

print("Total rows:", bronze_beneficiaries_check.count())
print("Total columns:", len(bronze_beneficiaries_check.columns))

display(bronze_beneficiaries_check.limit(5))

# COMMAND ----------

# Load Bronze beneficiaries
bronze_beneficiaries = spark.table(
    "workspace.recon.bronze_beneficiaries"
)

# Clean and standardize beneficiary data
silver_beneficiaries = (
    bronze_beneficiaries

    # Trim whitespace from identifiers
    .withColumn("beneficiary_id", F.trim(F.col("beneficiary_id")))
    .withColumn("customer_id", F.trim(F.col("customer_id")))

    # Standardize categorical columns
    .withColumn(
        "beneficiary_type",
        F.upper(F.trim(F.col("beneficiary_type")))
    )
    .withColumn(
        "beneficiary_country",
        F.upper(F.trim(F.col("beneficiary_country")))
    )
    .withColumn(
        "risk_category",
        F.upper(F.trim(F.col("risk_category")))
    )
)

print("Silver beneficiaries transformation completed.")
print("Total rows:", silver_beneficiaries.count())

silver_beneficiaries.printSchema()

display(silver_beneficiaries.limit(5))

# COMMAND ----------

# Check total records
print("Total rows:", silver_beneficiaries.count())

# Check duplicate beneficiary IDs
print(
    "Duplicate beneficiary IDs:",
    silver_beneficiaries
    .groupBy("beneficiary_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

# Check invalid beneficiary IDs
print(
    "Invalid beneficiary IDs:",
    silver_beneficiaries.filter(
        F.col("beneficiary_id").isNull() |
        (F.col("beneficiary_id") == "")
    ).count()
)

# Check missing customer IDs
print(
    "Missing customer IDs:",
    silver_beneficiaries.filter(
        F.col("customer_id").isNull() |
        (F.col("customer_id") == "")
    ).count()
)

# Check risk category distribution
display(
    silver_beneficiaries
    .groupBy("risk_category")
    .count()
    .orderBy("risk_category")
)

# COMMAND ----------

table_name = "workspace.recon.silver_beneficiaries"

if not spark.catalog.tableExists(table_name):
    (
        silver_beneficiaries.write
        .format("delta")
        .mode("error")
        .saveAsTable(table_name)
    )
    print("Silver beneficiaries table created.")
else:
    print("Table already exists. No changes made.")

# COMMAND ----------

saved_beneficiaries = spark.table(
    "workspace.recon.silver_beneficiaries"
)

print("Saved table rows:", saved_beneficiaries.count())
print("Saved table columns:", len(saved_beneficiaries.columns))

display(saved_beneficiaries.limit(5))

# COMMAND ----------
