# Databricks notebook source
from pyspark.sql import functions as F

# Load existing Gold fraud results and Silver synthetic labels
fraud_df = spark.table(
    "workspace.recon.gold_fraud_detection_results"
)

labels_df = spark.table(
    "workspace.recon.silver_fraud_labels"
)

# Display schemas
print("Fraud detection columns:")
print(fraud_df.columns)

print("\nSynthetic label columns:")
print(labels_df.columns)

# Check label distribution
print("\nSynthetic label distribution:")
labels_df.groupBy("scenario_type").count().orderBy("scenario_type").show()

# Check record counts
print("Total fraud records:", fraud_df.count())
print("Total synthetic labels:", labels_df.count())

# COMMAND ----------

from pyspark.sql import functions as F

# Keep the 600 injected suspicious transfers
positive_df = (
    fraud_df
    .join(
        labels_df.select("transfer_id", "is_suspicious"),
        on="transfer_id",
        how="inner"
    )
    .withColumn("is_suspicious", F.col("is_suspicious").cast("int"))
)

# Select 600 transfers without injected scenario labels
# These are proxy negatives, not confirmed legitimate transactions.
negative_df = (
    fraud_df
    .join(
        labels_df.select("transfer_id"),
        on="transfer_id",
        how="left_anti"
    )
    .orderBy(F.rand(seed=42))
    .limit(600)
    .withColumn("is_suspicious", F.lit(0))
)

# Combine both classes
training_df = positive_df.unionByName(negative_df)

# Validate the dataset
print("Training dataset distribution:")
training_df.groupBy("is_suspicious").count().show()

print("Total training records:", training_df.count())
print("Unique transfer IDs:", training_df.select("transfer_id").distinct().count())

print("\nTraining dataset schema:")
training_df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

# Create model-ready features
model_df = training_df.select(
    F.col("amount").cast("double").alias("amount"),
    F.col("transfers_in_15_minutes").cast("double").alias("transfers_in_15_minutes"),
    F.col("transfers_in_5_minutes").cast("double").alias("transfers_in_5_minutes"),

    F.col("device_is_trusted").cast("int").alias("device_is_trusted"),

    F.col("beneficiary_risk_category").alias("beneficiary_risk_category"),
    F.col("sender_account_status").alias("sender_account_status"),
    F.col("channel").alias("channel"),
    F.col("transfer_status").alias("transfer_status"),

    F.hour("transfer_timestamp").alias("transaction_hour"),
    F.dayofweek("transfer_timestamp").alias("transaction_day_of_week"),

    F.col("is_suspicious").cast("int").alias("label")
)

# Check the prepared data
print("Model feature columns:")
print(model_df.columns)

print("\nFeature dataset record count:", model_df.count())

print("\nMissing values by column:")
model_df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c)
    for c in model_df.columns
]).show(truncate=False)

print("\nSample model records:")
model_df.show(5, truncate=False)

# COMMAND ----------

# Check required machine-learning libraries
import pandas as pd
import sklearn
import xgboost

print("Pandas version:", pd.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("XGBoost version:", xgboost.__version__)

from sklearn.model_selection import train_test_split

# Convert the prepared Spark DataFrame to Pandas
model_pd = model_df.toPandas()

# Separate features and target
X = model_pd.drop(columns=["label"])
y = model_pd["label"]

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# COMMAND ----------

# MAGIC %pip install xgboost

# COMMAND ----------

import xgboost
import sklearn
import pandas as pd

from sklearn.model_selection import train_test_split

print("XGBoost version:", xgboost.__version__)
print("Scikit-learn version:", sklearn.__version__)

# Convert Spark DataFrame to Pandas
model_pd = model_df.toPandas()

# Separate features and target
X = model_pd.drop(columns=["label"])
y = model_pd["label"]

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

# Identify categorical and numerical columns
categorical_columns = [
    "beneficiary_risk_category",
    "sender_account_status",
    "channel",
    "transfer_status"
]

numerical_columns = [
    "amount",
    "transfers_in_15_minutes",
    "transfers_in_5_minutes",
    "device_is_trusted",
    "transaction_hour",
    "transaction_day_of_week"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_columns
        )
    ]
)

# XGBoost classifier
xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Complete machine-learning pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb_model)
    ]
)

# Train model
model_pipeline.fit(X_train, y_train)

print("XGBoost model training completed successfully.")
print("Training records:", len(X_train))
print("Input features:", len(X.columns))

# COMMAND ----------

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Generate predictions
y_pred = model_pipeline.predict(X_test)
y_probability = model_pipeline.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("XGBoost Model Evaluation")
print("------------------------")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# COMMAND ----------

import mlflow

print("MLflow version:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())

print("MLflow import successful.")

# COMMAND ----------

import mlflow

# Set experiment name
experiment_name = "/Users/" + spark.sql(
    "SELECT current_user()"
).first()[0] + "/banking_fraud_xgboost"

mlflow.set_experiment(experiment_name)

print("MLflow experiment configured:")
print(experiment_name)

# COMMAND ----------

import mlflow
import mlflow.sklearn

# Start MLflow run
with mlflow.start_run(run_name="XGBoost_Fraud_Detection"):

    # Log model parameters
    mlflow.log_params({
        "model": "XGBoost",
        "n_estimators": 150,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "input_features": len(X.columns),
        "random_state": 42
    })

    # Log evaluation metrics
    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc
    })

    # Log trained pipeline
    mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        name="xgboost_fraud_pipeline"
    )

    print("MLflow run ID:", mlflow.active_run().info.run_id)
    print("Model parameters and metrics logged.")
    print("Trained XGBoost pipeline logged.")

# COMMAND ----------

from pyspark.sql import functions as F
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from xgboost import XGBClassifier

# 1. Reload source tables
fraud_df = spark.table("workspace.recon.gold_fraud_detection_results")
labels_df = spark.table("workspace.recon.silver_fraud_labels")

# 2. Rebuild balanced dataset
positive_df = (
    fraud_df.join(labels_df.select("transfer_id", "is_suspicious"),
                  "transfer_id", "inner")
    .withColumn("is_suspicious", F.col("is_suspicious").cast("int"))
)

negative_df = (
    fraud_df.join(labels_df.select("transfer_id"),
                  "transfer_id", "left_anti")
    .orderBy(F.rand(seed=42))
    .limit(600)
    .withColumn("is_suspicious", F.lit(0))
)

training_df = positive_df.unionByName(negative_df)

# 3. Feature engineering
model_df = training_df.select(
    F.col("amount").cast("double").alias("amount"),
    F.col("transfers_in_15_minutes").cast("double").alias("transfers_in_15_minutes"),
    F.col("transfers_in_5_minutes").cast("double").alias("transfers_in_5_minutes"),
    F.col("device_is_trusted").cast("int").alias("device_is_trusted"),
    "beneficiary_risk_category",
    "sender_account_status",
    "channel",
    "transfer_status",
    F.hour("transfer_timestamp").alias("transaction_hour"),
    F.dayofweek("transfer_timestamp").alias("transaction_day_of_week"),
    F.col("is_suspicious").cast("int").alias("label")
)

model_pd = model_df.toPandas()
X = model_pd.drop(columns=["label"])
y = model_pd["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Build preprocessing and model pipeline
categorical_columns = [
    "beneficiary_risk_category",
    "sender_account_status",
    "channel",
    "transfer_status"
]

numerical_columns = [
    "amount",
    "transfers_in_15_minutes",
    "transfers_in_5_minutes",
    "device_is_trusted",
    "transaction_hour",
    "transaction_day_of_week"
]

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ("numerical", SimpleImputer(strategy="median"), numerical_columns)
])

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

# 5. Train and evaluate
model_pipeline.fit(X_train, y_train)

y_pred = model_pipeline.predict(X_test)
y_probability = model_pipeline.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probability)

# 6. Log complete run
with mlflow.start_run(run_name="XGBoost_Fraud_Detection_Complete"):

    mlflow.log_params({
        "model": "XGBoost",
        "n_estimators": 150,
        "max_depth": 4,
        "learning_rate": 0.05,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "input_features": len(X.columns),
        "random_state": 42
    })

    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc
    })

    mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        name="xgboost_fraud_pipeline"
    )

    print("MLflow run ID:", mlflow.active_run().info.run_id)

print("\nModel successfully trained and logged.")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

# COMMAND ----------
