# Databricks notebook source
from pyspark.sql import functions as F

base = "/Volumes/workspace/recon/raw"

gateway_raw = (
    spark.read.json(f"{base}/gateway/")
    .withColumn("_ingest_ts", F.current_timestamp())
    .withColumn("_source_file", F.col("_metadata.file_path"))
)

gateway_raw.write.format("delta").mode("overwrite").saveAsTable("workspace.recon.bronze_gateway")

print("rows:", spark.table("workspace.recon.bronze_gateway").count())
display(spark.table("workspace.recon.bronze_gateway").limit(5))

# COMMAND ----------

base = "/Volumes/workspace/recon/raw"

for folder in ["gateway", "ledger", "settlement", "merchants", "labels"]:
    try:
        files = dbutils.fs.ls(f"{base}/{folder}")
        print(folder, [(f.name, f.size) for f in files])
    except Exception as e:
        print(folder, "ERROR:", str(e)[:100])

# COMMAND ----------

display(dbutils.fs.ls("/Volumes/workspace/recon/raw/gateway"))

# COMMAND ----------

def walk(path, depth=0):
    for f in dbutils.fs.ls(path):
        print("  " * depth + f.name, f.size)
        if f.isDir():
            walk(f.path, depth + 1)

walk("/Volumes/workspace/recon/raw")

# COMMAND ----------

print(dbutils.fs.head("/Volumes/workspace/recon/raw/gateway/gateway.jsonl", 300))

# COMMAND ----------

def walk(path, depth=0):
    for f in dbutils.fs.ls(path):
        print("  " * depth + f.name, f.size)
        if f.isDir():
            walk(f.path, depth + 1)

walk("/Volumes/workspace/recon/raw")

# COMMAND ----------

from pyspark.sql import functions as F

base = "/Volumes/workspace/recon/raw"

sources = {
    "gateway":    ("json", f"{base}/gateway/gateway.jsonl"),
    "ledger":     ("csv",  f"{base}/ledger/ledger.csv"),
    "settlement": ("csv",  f"{base}/settlement/settlement.csv"),
    "merchants":  ("csv",  f"{base}/merchants/merchants.csv"),
    "labels":     ("csv",  f"{base}/labels/break_labels.csv"),
    "customers":  ("csv",  f"{base}/customers/customers.csv"),
    "accounts":   ("csv",  f"{base}/accounts/accounts.csv"),
}

for name, (fmt, path) in sources.items():

    if fmt == "json":
        df = spark.read.option(
            "primitivesAsString", "true"
        ).json(path)
    else:
        df = spark.read.option(
            "header", "true"
        ).csv(path)

    df = (
        df.withColumn("_ingest_ts", F.current_timestamp())
          .withColumn("_source_file", F.col("_metadata.file_path"))
    )

    df.write.format("delta").mode("overwrite").saveAsTable(
        f"workspace.recon.bronze_{name}"
    )

    print(
        f"bronze_{name}: "
        f"{spark.table(f'workspace.recon.bronze_{name}').count()} rows"
    )

# COMMAND ----------

display(spark.table("workspace.recon.bronze_ledger").limit(5))
spark.table("workspace.recon.bronze_ledger").printSchema()

# COMMAND ----------

spark.sql("CREATE VOLUME IF NOT EXISTS workspace.recon.checkpoints")
cp = "/Volumes/workspace/recon/checkpoints"

q = (spark.readStream.format("cloudFiles")
     .option("cloudFiles.format", "csv")
     .option("header", "true")
     .option("cloudFiles.schemaLocation", f"{cp}/al_test_schema")
     .load("/Volumes/workspace/recon/raw/merchants/")
     .writeStream
     .option("checkpointLocation", f"{cp}/al_test")
     .trigger(availableNow=True)
     .toTable("workspace.recon.al_test"))

q.awaitTermination()
print("rows:", spark.table("workspace.recon.al_test").count())

# COMMAND ----------

# MAGIC %sql
# MAGIC ALTER TABLE workspace.recon.bronze_gateway
# MAGIC ADD COLUMNS (customer_id STRING);
# MAGIC
# MAGIC ALTER TABLE workspace.recon.bronze_ledger
# MAGIC ADD COLUMNS (customer_id STRING);
# MAGIC
# MAGIC ALTER TABLE workspace.recon.bronze_settlement
# MAGIC ADD COLUMNS (customer_id STRING);

# COMMAND ----------

tables = [
    "bronze_gateway",
    "bronze_ledger",
    "bronze_settlement",
    "bronze_merchants",
    "bronze_labels",
    "bronze_customers",
    "bronze_accounts"
]

for table in tables:
    print(f"\n========== {table.upper()} ==========")

    df = spark.table(f"workspace.recon.{table}")

    print("Rows:", df.count())
    print("Columns:", df.columns)

    df.printSchema()


# COMMAND ----------
