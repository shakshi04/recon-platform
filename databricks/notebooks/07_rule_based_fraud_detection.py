# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Load validated Silver tables
transfers_df = spark.table("workspace.recon.silver_fraud_transfers")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")
accounts_df = spark.table("workspace.recon.silver_accounts")
customers_df = spark.table("workspace.recon.silver_customers")

# Display row counts
print("Transfers:", transfers_df.count())
print("Devices:", devices_df.count())
print("Beneficiaries:", beneficiaries_df.count())
print("Accounts:", accounts_df.count())
print("Customers:", customers_df.count())

# COMMAND ----------

# Display transfer schema
transfers_df.printSchema()

# Display 5 sample transactions
display(transfers_df.limit(5))

# COMMAND ----------

# Define a 15-minute rolling window for each sender
velocity_window = (
    Window
    .partitionBy("sender_customer_id")
    .orderBy(F.col("transfer_timestamp").cast("long"))
    .rangeBetween(-900, 0)
)

# Calculate the number of transfers within the previous 15 minutes
velocity_df = (
    transfers_df
    .withColumn(
        "transfers_in_15_minutes",
        F.count("transfer_id").over(velocity_window)
    )
    .withColumn(
        "unusual_velocity_flag",
        F.col("transfers_in_15_minutes") >= 10
    )
)

# Display suspicious velocity records
display(
    velocity_df
    .filter(F.col("unusual_velocity_flag") == True)
    .select(
        "transfer_id",
        "sender_customer_id",
        "transfer_timestamp",
        "transfers_in_15_minutes",
        "unusual_velocity_flag"
    )
    .orderBy(
        "sender_customer_id",
        "transfer_timestamp"
    )
)

# COMMAND ----------

# Count flagged transactions
flagged_transfers = velocity_df.filter(
    F.col("unusual_velocity_flag") == True
)

print("Total flagged transfers:", flagged_transfers.count())

print(
    "Distinct flagged customers:",
    flagged_transfers.select("sender_customer_id").distinct().count()
)

# Show the maximum transfer count within 15 minutes
print(
    "Maximum transfers in 15 minutes:",
    velocity_df.agg(
        F.max("transfers_in_15_minutes")
    ).first()[0]
)

# COMMAND ----------

# Define the demonstration threshold
UNUSUAL_AMOUNT_THRESHOLD = 5000.00

# Apply unusual amount rule
amount_df = (
    transfers_df
    .withColumn(
        "unusual_amount_flag",
        F.col("amount") >= UNUSUAL_AMOUNT_THRESHOLD
    )
)

# Display flagged transfers
display(
    amount_df
    .filter(F.col("unusual_amount_flag") == True)
    .select(
        "transfer_id",
        "sender_customer_id",
        "amount",
        "transfer_timestamp",
        "unusual_amount_flag"
    )
    .orderBy(F.col("amount").desc())
)

# COMMAND ----------

# Count flagged transfers
flagged_amounts = amount_df.filter(
    F.col("unusual_amount_flag") == True
)

print("Total flagged transfers:", flagged_amounts.count())

print(
    "Distinct flagged customers:",
    flagged_amounts.select("sender_customer_id").distinct().count()
)

print(
    "Minimum flagged amount:",
    flagged_amounts.agg(F.min("amount")).first()[0]
)

print(
    "Maximum flagged amount:",
    flagged_amounts.agg(F.max("amount")).first()[0]
)

# COMMAND ----------

# Select the required device information
device_lookup = devices_df.select(
    "device_id",
    F.col("is_trusted").alias("device_is_trusted")
)

# Join transfers with device information
device_risk_df = (
    transfers_df
    .join(device_lookup, on="device_id", how="left")
    .withColumn(
        "untrusted_device_flag",
        F.col("device_is_trusted") == False
    )
)

# Display transfers using untrusted devices
display(
    device_risk_df
    .filter(F.col("untrusted_device_flag") == True)
    .select(
        "transfer_id",
        "sender_customer_id",
        "device_id",
        "device_is_trusted",
        "amount",
        "transfer_timestamp",
        "untrusted_device_flag"
    )
)

# COMMAND ----------

# Count transfers flagged for using untrusted devices
flagged_devices = device_risk_df.filter(
    F.col("untrusted_device_flag") == True
)

print("Total flagged transfers:", flagged_devices.count())

print(
    "Distinct flagged customers:",
    flagged_devices.select("sender_customer_id").distinct().count()
)

print(
    "Distinct untrusted devices:",
    flagged_devices.select("device_id").distinct().count()
)

# Confirm all flagged devices are untrusted
print(
    "Trusted devices among flagged transfers:",
    flagged_devices.filter(
        F.col("device_is_trusted") == True
    ).count()
)

# COMMAND ----------

# Select beneficiary risk information
beneficiary_lookup = beneficiaries_df.select(
    "beneficiary_id",
    F.col("risk_category").alias("beneficiary_risk_category")
)

# Join transfers with beneficiary information
beneficiary_risk_df = (
    transfers_df
    .join(
        beneficiary_lookup,
        on="beneficiary_id",
        how="left"
    )
    .withColumn(
        "high_risk_beneficiary_flag",
        F.col("beneficiary_risk_category") == "HIGH"
    )
)

# Display transfers sent to high-risk beneficiaries
display(
    beneficiary_risk_df
    .filter(F.col("high_risk_beneficiary_flag") == True)
    .select(
        "transfer_id",
        "sender_customer_id",
        "beneficiary_id",
        "beneficiary_risk_category",
        "amount",
        "transfer_timestamp",
        "high_risk_beneficiary_flag"
    )
)

# COMMAND ----------

flagged_beneficiaries = beneficiary_risk_df.filter(
    F.col("high_risk_beneficiary_flag") == True
)

print("Total flagged transfers:", flagged_beneficiaries.count())

print(
    "Distinct flagged customers:",
    flagged_beneficiaries.select("sender_customer_id").distinct().count()
)

print(
    "Distinct high-risk beneficiaries:",
    flagged_beneficiaries.select("beneficiary_id").distinct().count()
)

print(
    "Non-HIGH beneficiaries among flagged transfers:",
    flagged_beneficiaries.filter(
        F.col("beneficiary_risk_category") != "HIGH"
    ).count()
)

# COMMAND ----------

rapid_movement_window = (
    Window
    .partitionBy("sender_customer_id")
    .orderBy(F.col("transfer_timestamp").cast("long"))
    .rangeBetween(-300, 0)
)

rapid_movement_df = (
    transfers_df
    .withColumn(
        "transfers_in_5_minutes",
        F.count("transfer_id").over(rapid_movement_window)
    )
    .withColumn(
        "rapid_fund_movement_flag",
        F.col("transfers_in_5_minutes") >= 10
    )
)

display(
    rapid_movement_df
    .filter(F.col("rapid_fund_movement_flag") == True)
    .select(
        "transfer_id",
        "sender_customer_id",
        "beneficiary_id",
        "transfer_timestamp",
        "transfers_in_5_minutes",
        "rapid_fund_movement_flag"
    )
    .orderBy("sender_customer_id", "transfer_timestamp")
)

# COMMAND ----------

flagged_rapid_movement = rapid_movement_df.filter(
    F.col("rapid_fund_movement_flag") == True
)

print(
    "Total flagged transfers:",
    flagged_rapid_movement.count()
)

print(
    "Distinct flagged customers:",
    flagged_rapid_movement.select("sender_customer_id").distinct().count()
)

print(
    "Maximum transfers in 5 minutes:",
    flagged_rapid_movement.agg(
        F.max("transfers_in_5_minutes")
    ).first()[0]
)

print(
    "Transfers below threshold among flagged:",
    flagged_rapid_movement.filter(
        F.col("transfers_in_5_minutes") < 10
    ).count()
)

# COMMAND ----------

# Create an account lookup with account status
account_lookup = accounts_df.select(
    "account_id",
    F.col("account_status").alias("sender_account_status")
)

# Join transfers with account information
dormant_activity_df = (
    transfers_df
    .join(
        account_lookup,
        transfers_df.sender_account_id == account_lookup.account_id,
        "left"
    )
    .withColumn(
        "dormant_account_activity_flag",
        F.col("sender_account_status") == "DORMANT"
    )
)

# Display transfers originating from dormant accounts
display(
    dormant_activity_df
    .filter(F.col("dormant_account_activity_flag") == True)
    .select(
        "transfer_id",
        "sender_customer_id",
        "sender_account_id",
        "sender_account_status",
        "amount",
        "transfer_timestamp",
        "dormant_account_activity_flag"
    )
    .orderBy("sender_customer_id", "transfer_timestamp")
)

# COMMAND ----------

# Keep only transfers flagged by the dormant account rule
dormant_flagged = dormant_activity_df.filter(
    F.col("dormant_account_activity_flag") == True
)

print(
    "Total flagged transfers:",
    dormant_flagged.count()
)

print(
    "Distinct flagged customers:",
    dormant_flagged.select("sender_customer_id").distinct().count()
)

print(
    "Distinct dormant accounts:",
    dormant_flagged.select("sender_account_id").distinct().count()
)

print(
    "Non-dormant accounts among flagged transfers:",
    dormant_flagged.filter(
        F.col("sender_account_status") != "DORMANT"
    ).count()
)

# COMMAND ----------

# Define the 15-minute rolling window
velocity_window = (
    Window
    .partitionBy("sender_customer_id")
    .orderBy(F.col("transfer_timestamp").cast("long"))
    .rangeBetween(-900, 0)
)

# Define the 5-minute rolling window
rapid_movement_window = (
    Window
    .partitionBy("sender_customer_id")
    .orderBy(F.col("transfer_timestamp").cast("long"))
    .rangeBetween(-300, 0)
)

# Start with transfer data and enrich it
fraud_features_df = (
    transfers_df

    # Add device trust information
    .join(
        devices_df.select(
            "device_id",
            F.col("is_trusted").alias("device_is_trusted")
        ),
        on="device_id",
        how="left"
    )

    # Add beneficiary risk information
    .join(
        beneficiaries_df.select(
            "beneficiary_id",
            F.col("risk_category").alias("beneficiary_risk_category")
        ),
        on="beneficiary_id",
        how="left"
    )

    # Add sender account status
    .join(
        accounts_df.select(
            F.col("account_id").alias("lookup_account_id"),
            F.col("account_status").alias("sender_account_status")
        ),
        F.col("sender_account_id") == F.col("lookup_account_id"),
        "left"
    )
    .drop("lookup_account_id")
)

# Calculate rolling transaction counts
fraud_features_df = (
    fraud_features_df

    .withColumn(
        "transfers_in_15_minutes",
        F.count("transfer_id").over(velocity_window)
    )

    .withColumn(
        "transfers_in_5_minutes",
        F.count("transfer_id").over(rapid_movement_window)
    )
)

# Calculate all six detection flags
fraud_features_df = (
    fraud_features_df

    .withColumn(
        "unusual_velocity_flag",
        F.col("transfers_in_15_minutes") >= 10
    )

    .withColumn(
        "unusual_amount_flag",
        F.col("amount") >= UNUSUAL_AMOUNT_THRESHOLD
    )

    .withColumn(
        "untrusted_device_flag",
        F.col("device_is_trusted") == False
    )

    .withColumn(
        "high_risk_beneficiary_flag",
        F.col("beneficiary_risk_category") == "HIGH"
    )

    .withColumn(
        "rapid_fund_movement_flag",
        F.col("transfers_in_5_minutes") >= 10
    )

    .withColumn(
        "dormant_account_activity_flag",
        F.col("sender_account_status") == "DORMANT"
    )
)

display(fraud_features_df.limit(10))

# COMMAND ----------

print("Total rows:", fraud_features_df.count())

print(
    "Distinct transfer IDs:",
    fraud_features_df.select("transfer_id").distinct().count()
)

print(
    "Duplicate transfer rows:",
    fraud_features_df.count()
    - fraud_features_df.select("transfer_id").distinct().count()
)

print("Total columns:", len(fraud_features_df.columns))

# COMMAND ----------

fraud_rule_flags = [
    "unusual_velocity_flag",
    "unusual_amount_flag",
    "untrusted_device_flag",
    "high_risk_beneficiary_flag",
    "rapid_fund_movement_flag",
    "dormant_account_activity_flag"
]

fraud_features_df = fraud_features_df.withColumn(
    "total_risk_flags",
    sum(
        F.when(F.col(flag) == True, 1).otherwise(0)
        for flag in fraud_rule_flags
    )
)

display(
    fraud_features_df
    .groupBy("total_risk_flags")
    .count()
    .orderBy("total_risk_flags")
)

# COMMAND ----------

fraud_features_df = fraud_features_df.withColumn(
    "risk_level",
    F.when(
        F.col("total_risk_flags") >= 2, "HIGH"
    )
    .when(
        F.col("total_risk_flags") == 1, "MEDIUM"
    )
    .otherwise("LOW")
)

display(
    fraud_features_df
    .groupBy("risk_level")
    .count()
    .orderBy("risk_level")
)

# COMMAND ----------

display(
    fraud_features_df
    .filter(F.col("risk_level") == "HIGH")
    .select(
        "transfer_id",
        "sender_customer_id",
        "sender_account_id",
        "beneficiary_id",
        "amount",
        "total_risk_flags",
        "unusual_velocity_flag",
        "unusual_amount_flag",
        "untrusted_device_flag",
        "high_risk_beneficiary_flag",
        "rapid_fund_movement_flag",
        "dormant_account_activity_flag",
        "risk_level"
    )
    .orderBy(
        F.col("total_risk_flags").desc(),
        F.col("amount").desc()
    )
)

# COMMAND ----------

display(
    fraud_features_df
    .filter(F.col("risk_level") == "HIGH")
    .groupBy(
        *fraud_rule_flags,
        "total_risk_flags"
    )
    .count()
    .orderBy(
        F.col("total_risk_flags").desc(),
        F.col("count").desc()
    )
)

# COMMAND ----------

display(
    fraud_features_df
    .filter(F.col("risk_level") == "HIGH")
    .groupBy(*fraud_rule_flags)
    .agg(
        F.count("*").alias("transfer_count"),
        F.max("total_risk_flags").alias("max_risk_flags")
    )
    .orderBy(
        F.col("max_risk_flags").desc(),
        F.col("transfer_count").desc()
    )
)

# COMMAND ----------

display(
    fraud_features_df
    .filter(F.col("risk_level") == "HIGH")
    .groupBy(*fraud_rule_flags)
    .count()
    .orderBy(F.col("count").desc())
)

# COMMAND ----------

print("Available columns:")
print(fraud_features_df.columns)

print(
    "Dormant flag exists:",
    "dormant_account_activity_flag" in fraud_features_df.columns
)

# COMMAND ----------

high_risk_summary = (
    fraud_features_df
    .filter(F.col("risk_level") == "HIGH")
    .groupBy(*fraud_rule_flags)
    .count()
    .orderBy(F.col("count").desc())
)

high_risk_summary.show(50, truncate=False)

# COMMAND ----------

print("Total rows:", fraud_features_df.count())

print(
    "Distinct transfer IDs:",
    fraud_features_df.select("transfer_id").distinct().count()
)

print(
    "Duplicate transfer IDs:",
    fraud_features_df.count()
    - fraud_features_df.select("transfer_id").distinct().count()
)

print("\nNull counts in important columns:")

validation_columns = (
    fraud_rule_flags
    + ["total_risk_flags", "risk_level"]
)

fraud_features_df.select([
    F.count(
        F.when(F.col(column).isNull(), 1)
    ).alias(column)
    for column in validation_columns
]).show(truncate=False)

# COMMAND ----------


gold_fraud_detection_df = fraud_features_df.drop(
    "scenario_type",
    "is_suspicious"
)

print("Gold output rows:", gold_fraud_detection_df.count())
print("Gold output columns:", len(gold_fraud_detection_df.columns))

print("Excluded evaluation columns:")
print(
    "scenario_type" not in gold_fraud_detection_df.columns
    and "is_suspicious" not in gold_fraud_detection_df.columns
)

display(gold_fraud_detection_df.limit(5))

# COMMAND ----------

table_name = "workspace.recon.gold_fraud_detection_results"

if spark.catalog.tableExists(table_name):
    print("Table already exists. Do not overwrite it.")
else:
    print("Table does not exist. Safe to create.")

# COMMAND ----------

gold_fraud_detection_df.write \
    .format("delta") \
    .saveAsTable("workspace.recon.gold_fraud_detection_results")

print("Gold fraud detection results saved successfully.")

# COMMAND ----------

saved_fraud_df = spark.table(
    "workspace.recon.gold_fraud_detection_results"
)

print("Saved rows:", saved_fraud_df.count())

print(
    "Distinct transfer IDs:",
    saved_fraud_df.select("transfer_id").distinct().count()
)

print("Total columns:", len(saved_fraud_df.columns))

print("\nRisk level distribution:")

saved_fraud_df.groupBy("risk_level").count().show()

# COMMAND ----------

fraud_labels_df = spark.table(
    "workspace.recon.silver_fraud_labels"
)

print("Label rows:", fraud_labels_df.count())
fraud_labels_df.printSchema()

# COMMAND ----------

print("Total label records:", fraud_labels_df.count())

print(
    "Distinct labeled transfers:",
    fraud_labels_df.select("transfer_id").distinct().count()
)

print("\nSuspicious label distribution:")

fraud_labels_df.groupBy("is_suspicious").count().show()

print("\nScenario distribution:")

fraud_labels_df.groupBy("scenario_type").count().orderBy(
    "scenario_type"
).show(truncate=False)

# COMMAND ----------

evaluation_df = (
    saved_fraud_df
    .join(
        fraud_labels_df.select(
            "transfer_id",
            "scenario_type",
            "is_suspicious"
        ),
        on="transfer_id",
        how="left"
    )
    .withColumn(
        "is_detected",
        F.col("total_risk_flags") > 0
    )
    .withColumn(
        "is_true_positive",
        (F.col("is_suspicious") == True) &
        (F.col("is_detected") == True)
    )
)

print("Evaluation rows:", evaluation_df.count())

print(
    "Labeled transfers found:",
    evaluation_df.filter(F.col("is_suspicious") == True).count()
)

print(
    "Labeled transfers detected:",
    evaluation_df.filter(F.col("is_true_positive") == True).count()
)

# COMMAND ----------

display(
    evaluation_df
    .filter(F.col("is_suspicious") == True)
    .groupBy("scenario_type")
    .agg(
        F.count("*").alias("total_labeled"),
        F.sum(
            F.col("is_detected").cast("int")
        ).alias("detected"),
        F.sum(
            (~F.col("is_detected")).cast("int")
        ).alias("missed")
    )
    .orderBy("scenario_type")
)

# COMMAND ----------

display(
    evaluation_df
    .filter(
        (F.col("scenario_type") == "UNUSUAL_VELOCITY") &
        (F.col("is_detected") == False)
    )
    .select(
        "transfer_id",
        "sender_customer_id",
        "transfer_timestamp",
        "transfers_in_15_minutes",
        "unusual_velocity_flag"
    )
    .orderBy("sender_customer_id", "transfer_timestamp")
    .limit(20)
)

# COMMAND ----------

(
    evaluation_df
    .filter(
        F.col("scenario_type").isin(
            "UNUSUAL_VELOCITY",
            "RAPID_FUND_MOVEMENT"
        )
    )
    .groupBy("scenario_type", "sender_customer_id")
    .agg(
        F.count("*").alias("transfer_count"),
        F.min("transfer_timestamp").alias("first_transfer"),
        F.max("transfer_timestamp").alias("last_transfer")
    )
    .orderBy("scenario_type", "sender_customer_id")
    .show(30, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(
        F.col("scenario_type").isin(
            "UNUSUAL_VELOCITY",
            "RAPID_FUND_MOVEMENT"
        )
    )
    .groupBy("scenario_type", "sender_customer_id")
    .agg(
        F.count("*").alias("total_transfers"),
        F.sum(
            F.col("is_detected").cast("int")
        ).alias("detected_transfers")
    )
    .withColumn(
        "group_detected",
        F.col("detected_transfers") > 0
    )
    .orderBy("scenario_type", "sender_customer_id")
    .show(30, truncate=False)
)

# COMMAND ----------

group_evaluation_df = (
    evaluation_df
    .filter(F.col("is_suspicious") == True)
    .groupBy("scenario_type", "sender_customer_id")
    .agg(
        F.count("*").alias("total_transfers"),
        F.sum(
            F.col("is_detected").cast("int")
        ).alias("detected_transfers")
    )
    .withColumn(
        "group_detected",
        F.col("detected_transfers") > 0
    )
)

group_evaluation_df.groupBy("scenario_type").agg(
    F.count("*").alias("total_groups"),
    F.sum(
        F.col("group_detected").cast("int")
    ).alias("detected_groups")
).withColumn(
    "missed_groups",
    F.col("total_groups") - F.col("detected_groups")
).orderBy("scenario_type").show(truncate=False)

# COMMAND ----------

confusion_matrix_df = (
    evaluation_df
    .withColumn(
        "actual_class",
        F.when(F.col("is_suspicious") == True, "POSITIVE")
        .otherwise("NEGATIVE")
    )
    .withColumn(
        "predicted_class",
        F.when(F.col("is_detected") == True, "POSITIVE")
        .otherwise("NEGATIVE")
    )
    .groupBy("actual_class", "predicted_class")
    .count()
    .orderBy("actual_class", "predicted_class")
)

confusion_matrix_df.show(truncate=False)

# COMMAND ----------

tp = 455
fp = 3773
tn = 15627
fn = 145

precision = tp / (tp + fp)
recall = tp / (tp + fn)
specificity = tn / (tn + fp)
accuracy = (tp + tn) / (tp + fp + tn + fn)
f1_score = 2 * precision * recall / (precision + recall)

print(f"Precision:    {precision:.2%}")
print(f"Recall:       {recall:.2%}")
print(f"Specificity:  {specificity:.2%}")
print(f"Accuracy:     {accuracy:.2%}")
print(f"F1 Score:     {f1_score:.2%}")

# COMMAND ----------

rule_contribution = []

for flag in fraud_rule_flags:
    result = (
        evaluation_df
        .filter(F.col(flag) == True)
        .agg(
            F.count("*").alias("total_flagged"),
            F.sum(
                F.col("is_suspicious").cast("int")
            ).alias("labeled_suspicious")
        )
        .first()
    )

    rule_contribution.append(
        (
            flag,
            result["total_flagged"],
            result["labeled_suspicious"]
        )
    )

for rule, total, labeled in rule_contribution:
    print(
        f"{rule}: "
        f"Total flagged = {total}, "
        f"Labeled suspicious = {labeled}"
    )

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("untrusted_device_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("untrusted_device_flag") == True)
    .groupBy("risk_level")
    .agg(
        F.count("*").alias("total_alerts"),
        F.sum(
            F.col("is_suspicious").cast("int")
        ).alias("labeled_suspicious")
    )
    .orderBy("risk_level")
    .show(truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(
        (F.col("untrusted_device_flag") == True) &
        (F.col("risk_level") == "HIGH")
    )
    .groupBy(*fraud_rule_flags)
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("high_risk_beneficiary_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("unusual_amount_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("dormant_account_activity_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)


# COMMAND ----------

(
    evaluation_df
    .filter(F.col("unusual_velocity_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("rapid_fund_movement_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("untrusted_device_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

(
    evaluation_df
    .filter(F.col("high_risk_beneficiary_flag") == True)
    .groupBy("scenario_type")
    .count()
    .orderBy(F.col("count").desc())
    .show(20, truncate=False)
)

# COMMAND ----------

print("Total transfers:", evaluation_df.count())

print(
    "Labeled suspicious transfers:",
    evaluation_df.filter(F.col("is_suspicious") == True).count()
)

print(
    "Detected labeled transfers:",
    evaluation_df.filter(F.col("is_true_positive") == True).count()
)

print(
    "Total detected transfers:",
    evaluation_df.filter(F.col("is_detected") == True).count()
)

# COMMAND ----------

confusion_df = (
    evaluation_df
    .agg(
        F.sum(
            ((F.col("is_suspicious") == True) &
             (F.col("is_detected") == True)).cast("int")
        ).alias("TP"),

        F.sum(
            ((F.col("is_suspicious") == True) &
             (F.col("is_detected") == False)).cast("int")
        ).alias("FN"),

        F.sum(
            ((F.col("is_suspicious").isNull()) &
             (F.col("is_detected") == True)).cast("int")
        ).alias("FP"),

        F.sum(
            ((F.col("is_suspicious").isNull()) &
             (F.col("is_detected") == False)).cast("int")
        ).alias("TN")
    )
)

confusion_df.show(truncate=False)

# COMMAND ----------

metrics_df = confusion_df.select(
    (
        F.col("TP") / (F.col("TP") + F.col("FP"))
    ).alias("precision"),

    (
        F.col("TP") / (F.col("TP") + F.col("FN"))
    ).alias("recall"),

    (
        F.col("TN") / (F.col("TN") + F.col("FP"))
    ).alias("specificity"),

    (
        (F.col("TP") + F.col("TN")) /
        (F.col("TP") + F.col("TN") + F.col("FP") + F.col("FN"))
    ).alias("accuracy"),

    (
        2 * F.col("TP") /
        (2 * F.col("TP") + F.col("FP") + F.col("FN"))
    ).alias("f1_score")
)

metrics_df.select(
    *[
        F.round(F.col(c) * 100, 2).alias(c + "_percent")
        for c in metrics_df.columns
    ]
).show(truncate=False)

# COMMAND ----------

spark.catalog.tableExists(
    "workspace.recon.gold_fraud_evaluation_metrics"
)

# COMMAND ----------

gold_fraud_evaluation_df = (
    confusion_df
    .crossJoin(metrics_df)
    .withColumn("evaluation_date", F.current_timestamp())
    .withColumn("total_transfers", F.lit(20000))
    .withColumn("labeled_suspicious_transfers", F.lit(600))
    .withColumn("evaluation_type", F.lit("SYNTHETIC_SCENARIO_EVALUATION"))
)

gold_fraud_evaluation_df.printSchema()
gold_fraud_evaluation_df.show(truncate=False)

# COMMAND ----------

existing_eval_df = spark.table(
    "workspace.recon.gold_fraud_evaluation_metrics"
)

print("Rows:", existing_eval_df.count())
existing_eval_df.printSchema()
existing_eval_df.show(truncate=False)

# COMMAND ----------

for table_name in [
    "gold_customer_360",
    "gold_fraud_detection_results",
    "gold_fraud_evaluation_metrics",
    "silver_customers",
    "silver_accounts",
    "silver_devices",
    "silver_beneficiaries"
]:
    print(f"\n--- {table_name} ---")
    spark.table(f"workspace.recon.{table_name}").printSchema()

# COMMAND ----------

entity_tables = {
    "customers": ("silver_customers", "customer_id"),
    "accounts": ("silver_accounts", "account_id"),
    "devices": ("silver_devices", "device_id"),
    "beneficiaries": ("silver_beneficiaries", "beneficiary_id")
}

for entity, (table_name, id_column) in entity_tables.items():

    df = spark.table(f"workspace.recon.{table_name}")

    total_rows = df.count()
    missing_ids = df.filter(
        F.col(id_column).isNull()
    ).count()

    duplicate_ids = (
        df.groupBy(id_column)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    print(f"\n{entity.upper()}")
    print("Total rows:", total_rows)
    print("Missing IDs:", missing_ids)
    print("Duplicate IDs:", duplicate_ids)

# COMMAND ----------

customers_df = spark.table("workspace.recon.silver_customers")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

customer_ids_df = customers_df.select("customer_id").distinct()

relationship_tables = {
    "ACCOUNTS": accounts_df,
    "DEVICES": devices_df,
    "BENEFICIARIES": beneficiaries_df
}

for entity, df in relationship_tables.items():

    invalid_relationships = (
        df.join(
            customer_ids_df,
            on="customer_id",
            how="left_anti"
        ).count()
    )

    missing_customer_ids = df.filter(
        F.col("customer_id").isNull()
    ).count()

    print(f"\n{entity}")
    print("Missing customer IDs:", missing_customer_ids)
    print("References to unknown customers:", invalid_relationships)

# COMMAND ----------

from pyspark.sql import functions as F

devices_df = spark.table("workspace.recon.silver_devices")

print("Devices loaded:", devices_df.count())

# COMMAND ----------

shared_devices_df = (
    devices_df
    .groupBy("device_id")
    .agg(
        F.countDistinct("customer_id").alias("customer_count"),
        F.collect_set("customer_id").alias("connected_customers")
    )
    .filter(F.col("customer_count") > 1)
    .orderBy(F.col("customer_count").desc())
)

print("Shared devices:", shared_devices_df.count())

shared_devices_df.show(20, truncate=False)

# COMMAND ----------

fraud_relationships_df = spark.table(
    "workspace.recon.gold_fraud_detection_results"
)

customer_transfers_df = fraud_relationships_df.filter(
    F.col("sender_customer_id") !=
    F.col("beneficiary_customer_id")
)

print(
    "Transfers between different customers:",
    customer_transfers_df.count()
)

print(
    "Distinct sender customers:",
    customer_transfers_df.select("sender_customer_id").distinct().count()
)

print(
    "Distinct beneficiary customers:",
    customer_transfers_df.select("beneficiary_customer_id").distinct().count()
)

print(
    "Distinct customer-to-customer pairs:",
    customer_transfers_df.select(
        "sender_customer_id",
        "beneficiary_customer_id"
    ).distinct().count()
)

# COMMAND ----------

customer_pair_df = (
    customer_transfers_df
    .groupBy(
        "sender_customer_id",
        "beneficiary_customer_id"
    )
    .agg(
        F.count("transfer_id").alias("total_transfers"),
        F.sum("amount").alias("total_amount"),
        F.avg("amount").alias("average_amount"),
        F.max("transfer_timestamp").alias("last_transfer_time")
    )
    .orderBy(F.col("total_transfers").desc())
)

print("Total customer pairs:", customer_pair_df.count())

print(
    "Repeated customer pairs:",
    customer_pair_df.filter(
        F.col("total_transfers") > 1
    ).count()
)

customer_pair_df.show(20, truncate=False)

# COMMAND ----------

(
    customer_pair_df
    .groupBy("total_transfers")
    .count()
    .withColumnRenamed("count", "customer_pair_count")
    .orderBy("total_transfers")
    .show(truncate=False)
)

# COMMAND ----------

from pyspark.sql import functions as F

fraud_relationships_df = spark.table(
    "workspace.recon.gold_fraud_detection_results"
)

customer_transfers_df = fraud_relationships_df.filter(
    F.col("sender_customer_id") !=
    F.col("beneficiary_customer_id")
)

print("Customer-to-customer transfers:", customer_transfers_df.count())

# COMMAND ----------

customer_relationship_risk_df = (
    customer_transfers_df
    .groupBy(
        "sender_customer_id",
        "beneficiary_customer_id"
    )
    .agg(
        F.count("transfer_id").alias("total_transfers"),

        F.sum("amount").alias("total_amount_transferred"),

        F.sum(
            (F.col("total_risk_flags") > 0).cast("int")
        ).alias("flagged_transfers"),

        F.sum(
            (F.col("risk_level") == "HIGH").cast("int")
        ).alias("high_risk_transfers"),

        F.countDistinct("device_id").alias("distinct_devices"),

        F.min("transfer_timestamp").alias("first_transfer_time"),

        F.max("transfer_timestamp").alias("last_transfer_time")
    )
)

print(
    "Total customer relationships:",
    customer_relationship_risk_df.count()
)

customer_relationship_risk_df.orderBy(
    F.col("flagged_transfers").desc(),
    F.col("high_risk_transfers").desc()
).show(20, truncate=False)

# COMMAND ----------

print("Total customer relationships:", customer_relationship_risk_df.count())

print(
    "Relationships with flagged transfers:",
    customer_relationship_risk_df.filter(
        F.col("flagged_transfers") > 0
    ).count()
)

print(
    "Relationships with HIGH-risk transfers:",
    customer_relationship_risk_df.filter(
        F.col("high_risk_transfers") > 0
    ).count()
)

print(
    "Total flagged transfers across relationships:",
    customer_relationship_risk_df.agg(
        F.sum("flagged_transfers")
    ).first()[0]
)

# COMMAND ----------

self_transfers_df = fraud_relationships_df.filter(
    F.col("sender_customer_id") ==
    F.col("beneficiary_customer_id")
)

print("Same-customer transfers:", self_transfers_df.count())

print(
    "Flagged same-customer transfers:",
    self_transfers_df.filter(
        F.col("total_risk_flags") > 0
    ).count()
)

self_transfers_df.filter(
    F.col("total_risk_flags") > 0
).select(
    "transfer_id",
    "sender_customer_id",
    "beneficiary_customer_id",
    "total_risk_flags",
    "risk_level"
).show(truncate=False)

# COMMAND ----------

customer_edges_df = (
    customer_relationship_risk_df
    .select(
        F.col("sender_customer_id").alias("source_customer_id"),
        F.col("beneficiary_customer_id").alias("target_customer_id"),
        F.lit("TRANSFERRED_TO").alias("relationship_type"),
        "total_transfers",
        "total_amount_transferred",
        "flagged_transfers",
        "high_risk_transfers",
        "distinct_devices",
        "first_transfer_time",
        "last_transfer_time"
    )
)

print("Customer relationship edges:", customer_edges_df.count())

customer_edges_df.printSchema()

customer_edges_df.show(10, truncate=False)

# COMMAND ----------

print("Total edges:", customer_edges_df.count())

print(
    "Self-referencing edges:",
    customer_edges_df.filter(
        F.col("source_customer_id") == F.col("target_customer_id")
    ).count()
)

print(
    "Duplicate customer pairs:",
    customer_edges_df
    .groupBy("source_customer_id", "target_customer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print(
    "Missing source customers:",
    customer_edges_df.join(
        customers_df.select(
            F.col("customer_id").alias("source_customer_id")
        ),
        on="source_customer_id",
        how="left_anti"
    ).count()
)

print(
    "Missing target customers:",
    customer_edges_df.join(
        customers_df.select(
            F.col("customer_id").alias("target_customer_id")
        ),
        on="target_customer_id",
        how="left_anti"
    ).count()
)

# COMMAND ----------

customers_df = spark.table("workspace.recon.silver_customers")

print("Customers loaded:", customers_df.count())

# COMMAND ----------

print(
    "Missing source customers:",
    customer_edges_df.join(
        customers_df.select(
            F.col("customer_id").alias("source_customer_id")
        ),
        on="source_customer_id",
        how="left_anti"
    ).count()
)

print(
    "Missing target customers:",
    customer_edges_df.join(
        customers_df.select(
            F.col("customer_id").alias("target_customer_id")
        ),
        on="target_customer_id",
        how="left_anti"
    ).count()
)

# COMMAND ----------

customer_nodes_df = (
    customers_df
    .select(
        F.col("customer_id").alias("node_id"),
        F.lit("CUSTOMER").alias("node_type"),
        "customer_type",
        "customer_segment",
        "risk_tier",
        "home_country",
        "home_region",
        "customer_since"
    )
)

print("Customer nodes:", customer_nodes_df.count())

print(
    "Unique customer nodes:",
    customer_nodes_df.select("node_id").distinct().count()
)

customer_nodes_df.show(10, truncate=False)

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

accounts_df = spark.table("workspace.recon.silver_accounts")

account_nodes_df = (
    accounts_df
    .select(
        F.col("account_id").alias("node_id"),
        F.lit("ACCOUNT").alias("node_type"),
        F.col("customer_id").alias("owner_customer_id"),
        "account_type",
        "account_status",
        "currency",
        "account_opened"
    )
)

print("Account nodes:", account_nodes_df.count())

print(
    "Unique account nodes:",
    account_nodes_df.select("node_id").distinct().count()
)

account_nodes_df.show(10, truncate=False)

# COMMAND ----------

customer_account_edges_df = (
    account_nodes_df
    .select(
        F.col("owner_customer_id").alias("source_customer_id"),
        F.col("node_id").alias("target_account_id"),
        F.lit("OWNS_ACCOUNT").alias("relationship_type"),
        "account_type",
        "account_status"
    )
)

print("Customer-account edges:", customer_account_edges_df.count())

print(
    "Unique account connections:",
    customer_account_edges_df.select("target_account_id").distinct().count()
)

customer_account_edges_df.show(10, truncate=False)

# COMMAND ----------

print(
    "Missing customers:",
    customer_account_edges_df.join(
        customers_df.select(
            F.col("customer_id").alias("source_customer_id")
        ),
        on="source_customer_id",
        how="left_anti"
    ).count()
)

print(
    "Missing accounts:",
    customer_account_edges_df.join(
        account_nodes_df.select(
            F.col("node_id").alias("target_account_id")
        ),
        on="target_account_id",
        how="left_anti"
    ).count()
)

print(
    "Accounts with multiple owners:",
    customer_account_edges_df
    .groupBy("target_account_id")
    .agg(F.countDistinct("source_customer_id").alias("owners"))
    .filter(F.col("owners") > 1)
    .count()
)

# COMMAND ----------

customers_df = spark.table("workspace.recon.silver_customers")

print("Customers loaded:", customers_df.count())

# COMMAND ----------

print(
    "Missing customers:",
    customer_account_edges_df.join(
        customers_df.select(
            F.col("customer_id").alias("source_customer_id")
        ),
        on="source_customer_id",
        how="left_anti"
    ).count()
)

print(
    "Missing accounts:",
    customer_account_edges_df.join(
        account_nodes_df.select(
            F.col("node_id").alias("target_account_id")
        ),
        on="target_account_id",
        how="left_anti"
    ).count()
)

print(
    "Accounts with multiple owners:",
    customer_account_edges_df
    .groupBy("target_account_id")
    .agg(F.countDistinct("source_customer_id").alias("owners"))
    .filter(F.col("owners") > 1)
    .count()
)

# COMMAND ----------

devices_df = spark.table("workspace.recon.silver_devices")

device_nodes_df = (
    devices_df
    .select(
        F.col("device_id").alias("node_id"),
        F.lit("DEVICE").alias("node_type"),
        F.col("customer_id").alias("owner_customer_id"),
        "device_type",
        "operating_system",
        "device_country",
        "is_trusted",
        "first_seen"
    )
)

print("Device nodes:", device_nodes_df.count())

print(
    "Unique device nodes:",
    device_nodes_df.select("node_id").distinct().count()
)

device_nodes_df.show(10, truncate=False)

# COMMAND ----------

customer_device_edges_df = (
    device_nodes_df
    .select(
        F.col("owner_customer_id").alias("source_customer_id"),
        F.col("node_id").alias("target_device_id"),
        F.lit("USES_DEVICE").alias("relationship_type"),
        "device_type",
        "operating_system",
        "device_country",
        "is_trusted"
    )
)

print("Customer-device edges:", customer_device_edges_df.count())

print(
    "Unique device connections:",
    customer_device_edges_df.select("target_device_id").distinct().count()
)

customer_device_edges_df.show(10, truncate=False)

# COMMAND ----------

beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

beneficiary_nodes_df = (
    beneficiaries_df
    .select(
        F.col("beneficiary_id").alias("node_id"),
        F.lit("BENEFICIARY").alias("node_type"),
        F.col("customer_id").alias("owner_customer_id"),
        "beneficiary_type",
        "beneficiary_country",
        "is_verified",
        "risk_category",
        "date_added"
    )
)

print("Beneficiary nodes:", beneficiary_nodes_df.count())

print(
    "Unique beneficiary nodes:",
    beneficiary_nodes_df.select("node_id").distinct().count()
)

beneficiary_nodes_df.show(10, truncate=False)

# COMMAND ----------

customer_beneficiary_edges_df = (
    beneficiary_nodes_df
    .select(
        F.col("owner_customer_id").alias("source_customer_id"),
        F.col("node_id").alias("target_beneficiary_id"),
        F.lit("HAS_BENEFICIARY").alias("relationship_type"),
        "beneficiary_type",
        "beneficiary_country",
        "is_verified",
        "risk_category"
    )
)

print(
    "Customer-beneficiary edges:",
    customer_beneficiary_edges_df.count()
)

print(
    "Unique beneficiary connections:",
    customer_beneficiary_edges_df
    .select("target_beneficiary_id")
    .distinct()
    .count()
)

customer_beneficiary_edges_df.show(10, truncate=False)

# COMMAND ----------

from pyspark.sql import functions as F

customers_df = spark.table("workspace.recon.silver_customers")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

customer_nodes_df = customers_df.select(
    F.col("customer_id").alias("node_id"),
    F.lit("CUSTOMER").alias("node_type"),
    "customer_type",
    "customer_segment",
    "risk_tier",
    "home_country",
    "home_region",
    "customer_since"
)

account_nodes_df = accounts_df.select(
    F.col("account_id").alias("node_id"),
    F.lit("ACCOUNT").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "account_type",
    "account_status",
    "currency",
    F.col("account_opened").alias("account_opened")
)

device_nodes_df = devices_df.select(
    F.col("device_id").alias("node_id"),
    F.lit("DEVICE").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "device_type",
    "operating_system",
    "device_country",
    "is_trusted",
    "first_seen"
)

beneficiary_nodes_df = beneficiaries_df.select(
    F.col("beneficiary_id").alias("node_id"),
    F.lit("BENEFICIARY").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "beneficiary_type",
    "beneficiary_country",
    "is_verified",
    "risk_category",
    "date_added"
)

print("Customer nodes:", customer_nodes_df.count())
print("Account nodes:", account_nodes_df.count())
print("Device nodes:", device_nodes_df.count())
print("Beneficiary nodes:", beneficiary_nodes_df.count())

# COMMAND ----------

graph_nodes_df = (
    customer_nodes_df
    .unionByName(account_nodes_df, allowMissingColumns=True)
    .unionByName(device_nodes_df, allowMissingColumns=True)
    .unionByName(beneficiary_nodes_df, allowMissingColumns=True)
)

print("Total graph nodes:", graph_nodes_df.count())

print(
    "Unique node IDs:",
    graph_nodes_df.select("node_id").distinct().count()
)

print("\nNode type distribution:")

graph_nodes_df.groupBy("node_type").count().orderBy("node_type").show()

print("\nGraph node schema:")
graph_nodes_df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

# Load source tables
fraud_df = spark.table(
    "workspace.recon.gold_fraud_detection_results"
)

accounts_df = spark.table(
    "workspace.recon.silver_accounts"
)

devices_df = spark.table(
    "workspace.recon.silver_devices"
)

beneficiaries_df = spark.table(
    "workspace.recon.silver_beneficiaries"
)

# 1. Customer-to-customer transfer relationships
customer_edges_df = (
    fraud_df
    .filter(
        F.col("sender_customer_id") !=
        F.col("beneficiary_customer_id")
    )
    .groupBy(
        "sender_customer_id",
        "beneficiary_customer_id"
    )
    .agg(
        F.count("transfer_id").alias("total_transfers"),
        F.sum("amount").alias("total_amount_transferred"),
        F.sum(
            (F.col("total_risk_flags") > 0).cast("int")
        ).alias("flagged_transfers"),
        F.sum(
            (F.col("risk_level") == "HIGH").cast("int")
        ).alias("high_risk_transfers"),
        F.countDistinct("device_id").alias("distinct_devices"),
        F.min("transfer_timestamp").alias("first_transfer_time"),
        F.max("transfer_timestamp").alias("last_transfer_time")
    )
    .select(
        F.col("sender_customer_id").alias("source_node_id"),
        F.col("beneficiary_customer_id").alias("target_node_id"),
        F.lit("TRANSFERRED_TO").alias("relationship_type"),
        "total_transfers",
        "total_amount_transferred",
        "flagged_transfers",
        "high_risk_transfers",
        "distinct_devices",
        "first_transfer_time",
        "last_transfer_time"
    )
)

# 2. Customer-to-account ownership relationships
customer_account_edges_df = (
    accounts_df
    .select(
        F.col("customer_id").alias("source_node_id"),
        F.col("account_id").alias("target_node_id"),
        F.lit("OWNS_ACCOUNT").alias("relationship_type"),
        "account_type",
        "account_status"
    )
)

# 3. Customer-to-device relationships
customer_device_edges_df = (
    devices_df
    .select(
        F.col("customer_id").alias("source_node_id"),
        F.col("device_id").alias("target_node_id"),
        F.lit("USES_DEVICE").alias("relationship_type"),
        "device_type",
        "operating_system",
        "device_country",
        "is_trusted"
    )
)

# 4. Customer-to-beneficiary relationships
customer_beneficiary_edges_df = (
    beneficiaries_df
    .select(
        F.col("customer_id").alias("source_node_id"),
        F.col("beneficiary_id").alias("target_node_id"),
        F.lit("HAS_BENEFICIARY").alias("relationship_type"),
        "beneficiary_type",
        "beneficiary_country",
        "is_verified",
        "risk_category"
    )
)

# Combine all relationship types
graph_edges_df = (
    customer_edges_df
    .unionByName(customer_account_edges_df, allowMissingColumns=True)
    .unionByName(customer_device_edges_df, allowMissingColumns=True)
    .unionByName(customer_beneficiary_edges_df, allowMissingColumns=True)
)

print("Total graph edges:", graph_edges_df.count())

print("\nRelationship type distribution:")

graph_edges_df.groupBy(
    "relationship_type"
).count().orderBy(
    "relationship_type"
).show()

print("\nUnique source-target pairs:",
      graph_edges_df.select(
          "source_node_id", "target_node_id"
      ).distinct().count())

print("\nGraph edge schema:")
graph_edges_df.printSchema()

# COMMAND ----------

# Get all valid node IDs
valid_nodes_df = graph_nodes_df.select("node_id").distinct()

# Check missing source nodes
missing_sources = graph_edges_df.join(
    valid_nodes_df,
    graph_edges_df.source_node_id == valid_nodes_df.node_id,
    "left_anti"
).count()

# Check missing target nodes
missing_targets = graph_edges_df.join(
    graph_edges_df.target_node_id == valid_nodes_df.node_id,
    "left_anti"
).count()

# Check null endpoints
null_sources = graph_edges_df.filter(
    F.col("source_node_id").isNull()
).count()

null_targets = graph_edges_df.filter(
    F.col("target_node_id").isNull()
).count()

print("Missing source nodes:", missing_sources)
print("Missing target nodes:", missing_targets)
print("Null source IDs:", null_sources)
print("Null target IDs:", null_targets)

# COMMAND ----------

from pyspark.sql import functions as F

graph_nodes_df = spark.table(
    "workspace.recon.silver_customers"
).select(
    F.col("customer_id").alias("node_id"),
    F.lit("CUSTOMER").alias("node_type")
)

print("Active Spark session:", spark)

print("Customer nodes loaded:", graph_nodes_df.count())

# COMMAND ----------

from pyspark.sql import functions as F

# Load all four entity tables in the current Spark session
customers_df = spark.table("workspace.recon.silver_customers")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

# Customer nodes
customer_nodes_df = customers_df.select(
    F.col("customer_id").alias("node_id"),
    F.lit("CUSTOMER").alias("node_type"),
    "customer_type",
    "customer_segment",
    "risk_tier",
    "home_country",
    "home_region",
    "customer_since"
)

# Account nodes
account_nodes_df = accounts_df.select(
    F.col("account_id").alias("node_id"),
    F.lit("ACCOUNT").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "account_type",
    "account_status",
    "currency",
    "account_opened"
)

# Device nodes
device_nodes_df = devices_df.select(
    F.col("device_id").alias("node_id"),
    F.lit("DEVICE").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "device_type",
    "operating_system",
    "device_country",
    "is_trusted",
    "first_seen"
)

# Beneficiary nodes
beneficiary_nodes_df = beneficiaries_df.select(
    F.col("beneficiary_id").alias("node_id"),
    F.lit("BENEFICIARY").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "beneficiary_type",
    "beneficiary_country",
    "is_verified",
    "risk_category",
    "date_added"
)

# Combine all nodes
graph_nodes_df = (
    customer_nodes_df
    .unionByName(account_nodes_df, allowMissingColumns=True)
    .unionByName(device_nodes_df, allowMissingColumns=True)
    .unionByName(beneficiary_nodes_df, allowMissingColumns=True)
)

print("Total graph nodes:", graph_nodes_df.count())
print("Unique node IDs:", graph_nodes_df.select("node_id").distinct().count())

# COMMAND ----------

from pyspark.sql import functions as F

# Load source tables in the active Spark session
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

# 1. Customer-to-customer transfer relationships
customer_edges_df = (
    fraud_df
    .filter(F.col("sender_customer_id") != F.col("beneficiary_customer_id"))
    .groupBy("sender_customer_id", "beneficiary_customer_id")
    .agg(
        F.count("*").alias("total_transfers"),
        F.sum("amount").alias("total_amount_transferred"),
        F.sum(
            F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)
        ).alias("flagged_transfers"),
        F.sum(
            F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)
        ).alias("high_risk_transfers"),
        F.countDistinct("device_id").alias("distinct_devices"),
        F.min("transfer_timestamp").alias("first_transfer_time"),
        F.max("transfer_timestamp").alias("last_transfer_time")
    )
    .select(
        F.col("sender_customer_id").alias("source_node_id"),
        F.col("beneficiary_customer_id").alias("target_node_id"),
        F.lit("TRANSFERRED_TO").alias("relationship_type"),
        "total_transfers",
        "total_amount_transferred",
        "flagged_transfers",
        "high_risk_transfers",
        "distinct_devices",
        "first_transfer_time",
        "last_transfer_time"
    )
)

# 2. Customer-to-account relationships
customer_account_edges_df = accounts_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("account_id").alias("target_node_id"),
    F.lit("OWNS_ACCOUNT").alias("relationship_type"),
    "account_type",
    "account_status"
)

# 3. Customer-to-device relationships
customer_device_edges_df = devices_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("device_id").alias("target_node_id"),
    F.lit("USES_DEVICE").alias("relationship_type"),
    "device_type",
    "operating_system",
    "device_country",
    "is_trusted"
)

# 4. Customer-to-beneficiary relationships
customer_beneficiary_edges_df = beneficiaries_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("beneficiary_id").alias("target_node_id"),
    F.lit("HAS_BENEFICIARY").alias("relationship_type"),
    "beneficiary_type",
    "beneficiary_country",
    "is_verified",
    "risk_category"
)

# Combine all relationship types
graph_edges_df = (
    customer_edges_df
    .unionByName(customer_account_edges_df, allowMissingColumns=True)
    .unionByName(customer_device_edges_df, allowMissingColumns=True)
    .unionByName(customer_beneficiary_edges_df, allowMissingColumns=True)
)

print("Total graph edges:", graph_edges_df.count())

graph_edges_df.groupBy("relationship_type").count().orderBy(
    "relationship_type"
).show()

# COMMAND ----------

# Get all valid node IDs
valid_nodes_df = graph_nodes_df.select("node_id").distinct()

# Check source nodes
missing_sources = graph_edges_df.join(
    valid_nodes_df,
    graph_edges_df.source_node_id == valid_nodes_df.node_id,
    "left_anti"
).count()

# Check target nodes
missing_targets = graph_edges_df.join(
    graph_edges_df.target_node_id == valid_nodes_df.node_id,
    "left_anti"
).count()

# Check null endpoints
null_sources = graph_edges_df.filter(
    F.col("source_node_id").isNull()
).count()

null_targets = graph_edges_df.filter(
    F.col("target_node_id").isNull()
).count()

print("Missing source nodes:", missing_sources)
print("Missing target nodes:", missing_targets)
print("Null source IDs:", null_sources)
print("Null target IDs:", null_targets)

# COMMAND ----------

from pyspark.sql import functions as F

# Reload source tables in the current Spark session
customers_df = spark.table("workspace.recon.silver_customers")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")

# Rebuild valid node IDs
valid_nodes_df = (
    customers_df.select(F.col("customer_id").alias("node_id"))
    .unionByName(accounts_df.select(F.col("account_id").alias("node_id")))
    .unionByName(devices_df.select(F.col("device_id").alias("node_id")))
    .unionByName(beneficiaries_df.select(F.col("beneficiary_id").alias("node_id")))
    .distinct()
)

# Rebuild edge endpoints from the same session
customer_edges_check = (
    fraud_df
    .filter(F.col("sender_customer_id") != F.col("beneficiary_customer_id"))
    .select(
        F.col("sender_customer_id").alias("source_node_id"),
        F.col("beneficiary_customer_id").alias("target_node_id")
    )
    .distinct()
)

account_edges_check = accounts_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("account_id").alias("target_node_id")
)

device_edges_check = devices_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("device_id").alias("target_node_id")
)

beneficiary_edges_check = beneficiaries_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("beneficiary_id").alias("target_node_id")
)

edges_check_df = (
    customer_edges_check
    .unionByName(account_edges_check)
    .unionByName(device_edges_check)
    .unionByName(beneficiary_edges_check)
)

# Validate endpoints
missing_sources = edges_check_df.join(
    valid_nodes_df,
    edges_check_df.source_node_id == valid_nodes_df.node_id,
    "left_anti"
).count()

missing_targets = edges_check_df.join(
    valid_nodes_df,
    edges_check_df.target_node_id == valid_nodes_df.node_id,
    "left_anti"
).count()

null_sources = edges_check_df.filter(
    F.col("source_node_id").isNull()
).count()

null_targets = edges_check_df.filter(
    F.col("target_node_id").isNull()
).count()

print("Valid nodes:", valid_nodes_df.count())
print("Edges checked:", edges_check_df.count())
print("Missing source nodes:", missing_sources)
print("Missing target nodes:", missing_targets)
print("Null source IDs:", null_sources)
print("Null target IDs:", null_targets)

# COMMAND ----------

from pyspark.sql import functions as F

customer_360_df = spark.table("workspace.recon.gold_customer_360")
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")

print("Customer 360 schema:")
customer_360_df.printSchema()

print("Fraud detection schema:")
fraud_df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

# Reload source tables in the active Spark session
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")

# Aggregate outgoing transfer activity by sender
outgoing_risk_df = (
    fraud_df
    .groupBy("sender_customer_id")
    .agg(
        F.countDistinct("transfer_id").alias("transfers_sent"),
        F.sum("amount").alias("total_amount_sent"),
        F.sum(
            F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)
        ).alias("flagged_transfers_sent"),
        F.sum(
            F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)
        ).alias("high_risk_transfers_sent"),
        F.countDistinct("beneficiary_id").alias("distinct_beneficiaries"),
        F.sum(
            F.when(F.col("untrusted_device_flag") == True, 1).otherwise(0)
        ).alias("untrusted_device_transfers")
    )
    .withColumnRenamed("sender_customer_id", "customer_id")
)

print("Customers with outgoing transfers:", outgoing_risk_df.count())

outgoing_risk_df.show(5, truncate=False)

# COMMAND ----------

incoming_risk_df = (
    fraud_df
    .filter(F.col("beneficiary_customer_id").isNotNull())
    .groupBy("beneficiary_customer_id")
    .agg(
        F.countDistinct("transfer_id").alias("transfers_received"),
        F.sum("amount").alias("total_amount_received"),
        F.sum(
            F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)
        ).alias("flagged_transfers_received"),
        F.sum(
            F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)
        ).alias("high_risk_transfers_received"),
        F.countDistinct("sender_customer_id").alias("distinct_senders")
    )
    .withColumnRenamed("beneficiary_customer_id", "customer_id")
)

print("Customers receiving transfers:", incoming_risk_df.count())

incoming_risk_df.show(5, truncate=False)

# COMMAND ----------

from pyspark.sql import functions as F

customer_360_df = spark.table("workspace.recon.gold_customer_360")
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")

outgoing_risk_df = (
    fraud_df.groupBy("sender_customer_id")
    .agg(
        F.countDistinct("transfer_id").alias("transfers_sent"),
        F.sum("amount").alias("total_amount_sent"),
        F.sum(F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)).alias("flagged_transfers_sent"),
        F.sum(F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)).alias("high_risk_transfers_sent"),
        F.countDistinct("beneficiary_id").alias("distinct_beneficiaries"),
        F.sum(F.when(F.col("untrusted_device_flag") == True, 1).otherwise(0)).alias("untrusted_device_transfers")
    )
    .withColumnRenamed("sender_customer_id", "customer_id")
)

incoming_risk_df = (
    fraud_df.filter(F.col("beneficiary_customer_id").isNotNull())
    .groupBy("beneficiary_customer_id")
    .agg(
        F.countDistinct("transfer_id").alias("transfers_received"),
        F.sum("amount").alias("total_amount_received"),
        F.sum(F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)).alias("flagged_transfers_received"),
        F.sum(F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)).alias("high_risk_transfers_received"),
        F.countDistinct("sender_customer_id").alias("distinct_senders")
    )
    .withColumnRenamed("beneficiary_customer_id", "customer_id")
)

customer_relationship_risk_df = (
    customer_360_df
    .join(outgoing_risk_df, "customer_id", "left")
    .join(incoming_risk_df, "customer_id", "left")
)

metric_columns = [
    "transfers_sent", "total_amount_sent",
    "flagged_transfers_sent", "high_risk_transfers_sent",
    "distinct_beneficiaries", "untrusted_device_transfers",
    "transfers_received", "total_amount_received",
    "flagged_transfers_received", "high_risk_transfers_received",
    "distinct_senders"
]

for column in metric_columns:
    customer_relationship_risk_df = customer_relationship_risk_df.withColumn(
        column, F.coalesce(F.col(column), F.lit(0))
    )

print("Customer relationship risk records:", customer_relationship_risk_df.count())
print("Unique customers:", customer_relationship_risk_df.select("customer_id").distinct().count())

# COMMAND ----------

customer_relationship_risk_df.agg(
    F.sum("transfers_sent").alias("total_sent"),
    F.sum("transfers_received").alias("total_received"),
    F.sum("flagged_transfers_sent").alias("flagged_sent"),
    F.sum("flagged_transfers_received").alias("flagged_received")
).show(truncate=False)


# COMMAND ----------

from pyspark.sql import functions as F

# Reload sources in the active Spark session
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")

# 1. Distinct connected customers
outgoing_connections_df = (
    fraud_df
    .filter(F.col("beneficiary_customer_id") != F.col("sender_customer_id"))
    .groupBy("sender_customer_id")
    .agg(
        F.countDistinct("beneficiary_customer_id").alias("connected_customers_sent")
    )
    .withColumnRenamed("sender_customer_id", "customer_id")
)

incoming_connections_df = (
    fraud_df
    .filter(F.col("beneficiary_customer_id") != F.col("sender_customer_id"))
    .groupBy("beneficiary_customer_id")
    .agg(
        F.countDistinct("sender_customer_id").alias("connected_customers_received")
    )
    .withColumnRenamed("beneficiary_customer_id", "customer_id")
)

# 2. High-risk beneficiaries associated with outgoing transfers
high_risk_beneficiaries_df = (
    fraud_df
    .filter(F.col("beneficiary_risk_category") == "HIGH")
    .groupBy("sender_customer_id")
    .agg(
        F.countDistinct("beneficiary_id").alias("high_risk_beneficiaries")
    )
    .withColumnRenamed("sender_customer_id", "customer_id")
)

# 3. Untrusted devices owned by each customer
untrusted_devices_df = (
    devices_df
    .filter(F.col("is_trusted") == False)
    .groupBy("customer_id")
    .agg(
        F.countDistinct("device_id").alias("untrusted_devices")
    )
)

# 4. Dormant accounts owned by each customer
dormant_accounts_df = (
    accounts_df
    .filter(F.upper(F.col("account_status")) == "DORMANT")
    .groupBy("customer_id")
    .agg(
        F.countDistinct("account_id").alias("dormant_accounts_owned")
    )
)

# Combine indicators with the existing customer risk dataset
customer_relationship_risk_df = (
    customer_relationship_risk_df
    .join(outgoing_connections_df, "customer_id", "left")
    .join(incoming_connections_df, "customer_id", "left")
    .join(high_risk_beneficiaries_df, "customer_id", "left")
    .join(untrusted_devices_df, "customer_id", "left")
    .join(dormant_accounts_df, "customer_id", "left")
)

# Replace missing indicator values with zero
new_metrics = [
    "connected_customers_sent",
    "connected_customers_received",
    "high_risk_beneficiaries",
    "untrusted_devices",
    "dormant_accounts_owned"
]

for column in new_metrics:
    customer_relationship_risk_df = customer_relationship_risk_df.withColumn(
        column,
        F.coalesce(F.col(column), F.lit(0))
    )

print("Updated customer records:", customer_relationship_risk_df.count())
print("Unique customers:", customer_relationship_risk_df.select("customer_id").distinct().count())

customer_relationship_risk_df.select(
    "customer_id",
    *new_metrics
).show(5, truncate=False)

# COMMAND ----------

# Validate customer-level relationship risk dataset

total_records = customer_relationship_risk_df.count()

missing_customer_ids = customer_relationship_risk_df.filter(
    F.col("customer_id").isNull()
).count()

duplicate_customer_ids = (
    customer_relationship_risk_df
    .groupBy("customer_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

risk_metric_columns = [
    "transfers_sent",
    "transfers_received",
    "flagged_transfers_sent",
    "flagged_transfers_received",
    "high_risk_transfers_sent",
    "high_risk_transfers_received",
    "connected_customers_sent",
    "connected_customers_received",
    "high_risk_beneficiaries",
    "untrusted_devices",
    "dormant_accounts_owned"
]

null_risk_metrics = sum(
    customer_relationship_risk_df.filter(
        F.col(column).isNull()
    ).count()
    for column in risk_metric_columns
)

print("Total records:", total_records)
print("Missing customer IDs:", missing_customer_ids)
print("Duplicate customer IDs:", duplicate_customer_ids)
print("Null risk metric values:", null_risk_metrics)
print("Total columns:", len(customer_relationship_risk_df.columns))

# COMMAND ----------

tables_to_check = [
    "workspace.recon.gold_customer_relationship_nodes",
    "workspace.recon.gold_customer_relationship_edges",
    "workspace.recon.gold_customer_relationship_risk"
]

for table_name in tables_to_check:
    exists = spark.catalog.tableExists(table_name)
    print(table_name, "EXISTS" if exists else "NOT FOUND")

# COMMAND ----------

(
    graph_nodes_df.write
    .format("delta")
    .saveAsTable("workspace.recon.gold_customer_relationship_nodes")
)

print("Customer relationship nodes saved successfully.")

print(
    "Saved rows:",
    spark.table(
        "workspace.recon.gold_customer_relationship_nodes"
    ).count()
)

# COMMAND ----------

from pyspark.sql import functions as F

# Reload source tables
customers_df = spark.table("workspace.recon.silver_customers")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

# Customer nodes
customer_nodes_df = customers_df.select(
    F.col("customer_id").alias("node_id"),
    F.lit("CUSTOMER").alias("node_type"),
    "customer_type", "customer_segment", "risk_tier",
    "home_country", "home_region", "customer_since"
)

# Account nodes
account_nodes_df = accounts_df.select(
    F.col("account_id").alias("node_id"),
    F.lit("ACCOUNT").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "account_type", "account_status", "currency", "account_opened"
)

# Device nodes
device_nodes_df = devices_df.select(
    F.col("device_id").alias("node_id"),
    F.lit("DEVICE").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "device_type", "operating_system", "device_country",
    "is_trusted", "first_seen"
)

# Beneficiary nodes
beneficiary_nodes_df = beneficiaries_df.select(
    F.col("beneficiary_id").alias("node_id"),
    F.lit("BENEFICIARY").alias("node_type"),
    F.col("customer_id").alias("owner_customer_id"),
    "beneficiary_type", "beneficiary_country",
    "is_verified", "risk_category", "date_added"
)

# Combine all graph nodes
graph_nodes_df = (
    customer_nodes_df
    .unionByName(account_nodes_df, allowMissingColumns=True)
    .unionByName(device_nodes_df, allowMissingColumns=True)
    .unionByName(beneficiary_nodes_df, allowMissingColumns=True)
)

# Save new Gold table
graph_nodes_df.write.format("delta").saveAsTable(
    "workspace.recon.gold_customer_relationship_nodes"
)

print(
    "Saved graph nodes:",
    spark.table("workspace.recon.gold_customer_relationship_nodes").count()
)

# COMMAND ----------

from pyspark.sql import functions as F

# Reload source tables
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")
beneficiaries_df = spark.table("workspace.recon.silver_beneficiaries")

# Customer-to-customer transfer edges
customer_edges_df = (
    fraud_df
    .filter(F.col("sender_customer_id") != F.col("beneficiary_customer_id"))
    .groupBy("sender_customer_id", "beneficiary_customer_id")
    .agg(
        F.count("*").alias("total_transfers"),
        F.sum("amount").alias("total_amount_transferred"),
        F.sum(F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)).alias("flagged_transfers"),
        F.sum(F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)).alias("high_risk_transfers"),
        F.countDistinct("device_id").alias("distinct_devices"),
        F.min("transfer_timestamp").alias("first_transfer_time"),
        F.max("transfer_timestamp").alias("last_transfer_time")
    )
    .select(
        F.col("sender_customer_id").alias("source_node_id"),
        F.col("beneficiary_customer_id").alias("target_node_id"),
        F.lit("TRANSFERRED_TO").alias("relationship_type"),
        "total_transfers",
        "total_amount_transferred",
        "flagged_transfers",
        "high_risk_transfers",
        "distinct_devices",
        "first_transfer_time",
        "last_transfer_time"
    )
)

# Customer-to-account edges
customer_account_edges_df = accounts_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("account_id").alias("target_node_id"),
    F.lit("OWNS_ACCOUNT").alias("relationship_type"),
    "account_type",
    "account_status"
)

# Customer-to-device edges
customer_device_edges_df = devices_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("device_id").alias("target_node_id"),
    F.lit("USES_DEVICE").alias("relationship_type"),
    "device_type",
    "operating_system",
    "device_country",
    "is_trusted"
)

# Customer-to-beneficiary edges
customer_beneficiary_edges_df = beneficiaries_df.select(
    F.col("customer_id").alias("source_node_id"),
    F.col("beneficiary_id").alias("target_node_id"),
    F.lit("HAS_BENEFICIARY").alias("relationship_type"),
    "beneficiary_type",
    "beneficiary_country",
    "is_verified",
    "risk_category"
)

# Combine all edges
graph_edges_df = (
    customer_edges_df
    .unionByName(customer_account_edges_df, allowMissingColumns=True)
    .unionByName(customer_device_edges_df, allowMissingColumns=True)
    .unionByName(customer_beneficiary_edges_df, allowMissingColumns=True)
)

# Save Gold relationship edges
graph_edges_df.write.format("delta").saveAsTable(
    "workspace.recon.gold_customer_relationship_edges"
)

print(
    "Saved graph edges:",
    spark.table("workspace.recon.gold_customer_relationship_edges").count()
)

# COMMAND ----------

from pyspark.sql import functions as F

# Load source tables
customer_360_df = spark.table("workspace.recon.gold_customer_360")
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")
accounts_df = spark.table("workspace.recon.silver_accounts")
devices_df = spark.table("workspace.recon.silver_devices")

# Outgoing metrics
outgoing_risk_df = (
    fraud_df.groupBy("sender_customer_id")
    .agg(
        F.countDistinct("transfer_id").alias("transfers_sent"),
        F.sum("amount").alias("total_amount_sent"),
        F.sum(F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)).alias("flagged_transfers_sent"),
        F.sum(F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)).alias("high_risk_transfers_sent"),
        F.countDistinct("beneficiary_id").alias("distinct_beneficiaries"),
        F.sum(F.when(F.col("untrusted_device_flag") == True, 1).otherwise(0)).alias("untrusted_device_transfers")
    )
    .withColumnRenamed("sender_customer_id", "customer_id")
)

# Incoming metrics
incoming_risk_df = (
    fraud_df.filter(F.col("beneficiary_customer_id").isNotNull())
    .groupBy("beneficiary_customer_id")
    .agg(
        F.countDistinct("transfer_id").alias("transfers_received"),
        F.sum("amount").alias("total_amount_received"),
        F.sum(F.when(F.col("total_risk_flags") > 0, 1).otherwise(0)).alias("flagged_transfers_received"),
        F.sum(F.when(F.col("risk_level") == "HIGH", 1).otherwise(0)).alias("high_risk_transfers_received"),
        F.countDistinct("sender_customer_id").alias("distinct_senders")
    )
    .withColumnRenamed("beneficiary_customer_id", "customer_id")
)

# Distinct outgoing connections
outgoing_connections_df = (
    fraud_df.filter(F.col("beneficiary_customer_id") != F.col("sender_customer_id"))
    .groupBy("sender_customer_id")
    .agg(F.countDistinct("beneficiary_customer_id").alias("connected_customers_sent"))
    .withColumnRenamed("sender_customer_id", "customer_id")
)

# Distinct incoming connections
incoming_connections_df = (
    fraud_df.filter(F.col("beneficiary_customer_id") != F.col("sender_customer_id"))
    .groupBy("beneficiary_customer_id")
    .agg(F.countDistinct("sender_customer_id").alias("connected_customers_received"))
    .withColumnRenamed("beneficiary_customer_id", "customer_id")
)

# High-risk beneficiaries
high_risk_beneficiaries_df = (
    fraud_df.filter(F.col("beneficiary_risk_category") == "HIGH")
    .groupBy("sender_customer_id")
    .agg(F.countDistinct("beneficiary_id").alias("high_risk_beneficiaries"))
    .withColumnRenamed("sender_customer_id", "customer_id")
)

# Untrusted devices owned by customers
untrusted_devices_df = (
    devices_df.filter(F.col("is_trusted") == False)
    .groupBy("customer_id")
    .agg(F.countDistinct("device_id").alias("untrusted_devices"))
)

# Dormant accounts owned by customers
dormant_accounts_df = (
    accounts_df.filter(F.upper(F.col("account_status")) == "DORMANT")
    .groupBy("customer_id")
    .agg(F.countDistinct("account_id").alias("dormant_accounts_owned"))
)

# Combine all customer metrics
customer_relationship_risk_df = (
    customer_360_df
    .join(outgoing_risk_df, "customer_id", "left")
    .join(incoming_risk_df, "customer_id", "left")
    .join(outgoing_connections_df, "customer_id", "left")
    .join(incoming_connections_df, "customer_id", "left")
    .join(high_risk_beneficiaries_df, "customer_id", "left")
    .join(untrusted_devices_df, "customer_id", "left")
    .join(dormant_accounts_df, "customer_id", "left")
)

# Fill missing metrics with zero
metric_columns = [
    "transfers_sent", "total_amount_sent",
    "flagged_transfers_sent", "high_risk_transfers_sent",
    "distinct_beneficiaries", "untrusted_device_transfers",
    "transfers_received", "total_amount_received",
    "flagged_transfers_received", "high_risk_transfers_received",
    "distinct_senders", "connected_customers_sent",
    "connected_customers_received", "high_risk_beneficiaries",
    "untrusted_devices", "dormant_accounts_owned"
]

for column in metric_columns:
    customer_relationship_risk_df = customer_relationship_risk_df.withColumn(
        column, F.coalesce(F.col(column), F.lit(0))
    )

# Save final Gold table
customer_relationship_risk_df.write.format("delta").saveAsTable(
    "workspace.recon.gold_customer_relationship_risk"
)

print(
    "Saved customer relationship risk records:",
    spark.table("workspace.recon.gold_customer_relationship_risk").count()
)


# COMMAND ----------

tables = [
    "gold_customer_relationship_nodes",
    "gold_customer_relationship_edges",
    "gold_customer_relationship_risk"
]

for table_name in tables:
    full_name = f"workspace.recon.{table_name}"
    df = spark.table(full_name)

    print(f"\nTable: {table_name}")
    print("Rows:", df.count())

    if table_name == "gold_customer_relationship_nodes":
        df.groupBy("node_type").count().show()

    elif table_name == "gold_customer_relationship_edges":
        df.groupBy("relationship_type").count().show()

    else:
        print("Unique customers:", df.select("customer_id").distinct().count())

# COMMAND ----------
