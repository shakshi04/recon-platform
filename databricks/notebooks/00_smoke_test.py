# Databricks notebook source
spark.range(5).show()

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.recon")
spark.sql("CREATE VOLUME IF NOT EXISTS workspace.recon.raw")

# COMMAND ----------

df = spark.createDataFrame([(1, "test")], ["id", "name"])

df.write.format("delta").mode("overwrite").saveAsTable("workspace.recon.smoke_test")

spark.table("workspace.recon.smoke_test").show()

# COMMAND ----------
