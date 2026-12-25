# Databricks notebook source
try:
    import shap
    print("SHAP version:", shap.__version__)
    print("SHAP is available.")
except ImportError:
    print("SHAP is not installed.")

# COMMAND ----------

# MAGIC %pip install shap

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import shap
print("SHAP version:", shap.__version__)
print("SHAP installed successfully!")

# COMMAND ----------

import mlflow

RUN_ID = "404ad6db23234e10b52fdc0506e8d48a"

model_uri = f"runs:/{RUN_ID}/xgboost_fraud_pipeline"

model_pipeline = mlflow.sklearn.load_model(model_uri)

print("Model loaded successfully!")
print("Pipeline steps:", model_pipeline.named_steps.keys())

# COMMAND ----------

# MAGIC %pip install xgboost

# COMMAND ----------

import xgboost
import shap

print("XGBoost version:", xgboost.__version__)
print("SHAP version:", shap.__version__)
print("Both packages are ready!")

# COMMAND ----------

import mlflow
import mlflow.sklearn

RUN_ID = "404ad6db23234e10b52fdc0506e8d48a"

model_uri = f"runs:/{RUN_ID}/xgboost_fraud_pipeline"

model_pipeline = mlflow.sklearn.load_model(model_uri)

print("Model loaded successfully!")
print("Pipeline steps:", list(model_pipeline.named_steps.keys()))

# COMMAND ----------

from pyspark.sql import functions as F

fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")
labels_df = spark.table("workspace.recon.silver_fraud_labels")

positive_df = (
    fraud_df.join(
        labels_df.select("transfer_id", "is_suspicious"),
        on="transfer_id",
        how="inner"
    )
    .withColumn("label", F.col("is_suspicious").cast("int"))
)

negative_df = (
    fraud_df.join(
        labels_df.select("transfer_id"),
        on="transfer_id",
        how="left_anti"
    )
    .orderBy(F.rand(seed=42))
    .limit(600)
    .withColumn("label", F.lit(0))
)

training_df = positive_df.unionByName(
    negative_df,
    allowMissingColumns=True
)

model_df = training_df.select(
    "amount",
    "transfers_in_15_minutes",
    "transfers_in_5_minutes",
    "device_is_trusted",
    "beneficiary_risk_category",
    "sender_account_status",
    "channel",
    "transfer_status",
    F.hour("transfer_timestamp").alias("transaction_hour"),
    F.dayofweek("transfer_timestamp").alias("transaction_day_of_week"),
    "label"
)

print("Prepared records:", model_df.count())

# COMMAND ----------

from sklearn.model_selection import train_test_split

model_pd = model_df.toPandas()

X = model_pd.drop(columns=["label"])
y = model_pd["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("\nTest class distribution:")
print(y_test.value_counts())

# COMMAND ----------

preprocessor = model_pipeline.named_steps["preprocessor"]
classifier = model_pipeline.named_steps["classifier"]

X_test_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

print("Transformed test shape:", X_test_transformed.shape)
print("Number of feature names:", len(feature_names))
print("XGBoost classifier loaded:", type(classifier).__name__)

# COMMAND ----------

import shap
import numpy as np
import pandas as pd

# Convert transformed test data to a dense array
X_test_array = (
    X_test_transformed.toarray()
    if hasattr(X_test_transformed, "toarray")
    else np.asarray(X_test_transformed)
)

# Create SHAP TreeExplainer
explainer = shap.TreeExplainer(classifier)

# Calculate SHAP values
shap_values = explainer.shap_values(X_test_array)

print("SHAP calculation completed!")
print("SHAP values shape:", np.array(shap_values).shape)
print("Explained test records:", X_test_array.shape[0])
print("Explained features:", len(feature_names))

# COMMAND ----------

# Calculate mean absolute SHAP importance
shap_importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": np.abs(shap_values).mean(axis=0)
})

shap_importance = shap_importance.sort_values(
    by="mean_abs_shap",
    ascending=False
)

display(shap_importance)

print("Top 5 most influential features:")
display(shap_importance.head(5))

# COMMAND ----------

import matplotlib.pyplot as plt

shap.summary_plot(
    shap_values,
    X_test_array,
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Summary — XGBoost Fraud Detection")
plt.tight_layout()
plt.show()

# COMMAND ----------

shap.summary_plot(
    shap_values,
    X_test_array,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance — XGBoost Fraud Detection")
plt.tight_layout()
plt.show()

# COMMAND ----------

# Generate predictions using the loaded MLflow model
y_pred = model_pipeline.predict(X_test)
y_prob = model_pipeline.predict_proba(X_test)[:, 1]

print("Prediction testing completed!")
print("Total predictions:", len(y_pred))
print("Suspicious predictions:", (y_pred == 1).sum())
print("Non-suspicious predictions:", (y_pred == 0).sum())
print("Probability range:", y_prob.min(), "to", y_prob.max())

# COMMAND ----------

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

validation_results = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1 Score": f1_score(y_test, y_pred)
}

for metric, value in validation_results.items():
    print(f"{metric}: {value:.4f}")

assert len(y_pred) == len(y_test)
assert set(y_pred).issubset({0, 1})
assert np.isfinite(y_prob).all()
assert ((y_prob >= 0) & (y_prob <= 1)).all()

print("\nAll prediction validation checks passed!")

# COMMAND ----------

import pandas as pd

validation_df = pd.DataFrame([
    {"metric": metric, "value": float(value)}
    for metric, value in validation_results.items()
])

display(validation_df)

print("Final model validation summary prepared.")

# COMMAND ----------

gold_tables = [
    "gold_reconciliation_results",
    "gold_customer_360",
    "gold_fraud_detection_results",
    "gold_fraud_evaluation_metrics",
    "gold_customer_relationship_nodes",
    "gold_customer_relationship_edges",
    "gold_customer_relationship_risk"
]

for table in gold_tables:
    full_name = f"workspace.recon.{table}"
    count = spark.table(full_name).count()
    print(f"{table}: {count:,} rows")

# COMMAND ----------



# COMMAND ----------
