
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 404
N_BENEFICIARIES = 3000

RAW = Path("data/raw")
CUSTOMERS_FILE = RAW / "customers.csv"
OUTPUT_FILE = RAW / "beneficiaries.csv"

rng = np.random.default_rng(SEED)


# ============================================================
# 2. LOAD CUSTOMERS
# ============================================================

print("========== LOADING CUSTOMERS ==========")

customers = pd.read_csv(CUSTOMERS_FILE)

print("Customers loaded:", len(customers))

required_columns = {"customer_id", "home_country"}

if not required_columns.issubset(customers.columns):
    raise ValueError("Required customer columns are missing.")

if customers["customer_id"].isna().any():
    raise ValueError("Customer IDs contain missing values.")


# ============================================================
# 3. GENERATE BENEFICIARY IDS AND CUSTOMER LINKS
# ============================================================

print("\n========== GENERATING BENEFICIARIES ==========")

beneficiary_ids = [
    f"B{number:06d}"
    for number in range(1, N_BENEFICIARIES + 1)
]

beneficiary_customers = rng.choice(
    customers["customer_id"].to_numpy(),
    size=N_BENEFICIARIES,
    replace=True
)

beneficiary_df = pd.DataFrame({
    "beneficiary_id": beneficiary_ids,
    "customer_id": beneficiary_customers
})


# ============================================================
# 4. BENEFICIARY TYPE
# ============================================================

beneficiary_types = ["INDIVIDUAL", "BUSINESS"]

beneficiary_df["beneficiary_type"] = rng.choice(
    beneficiary_types,
    size=N_BENEFICIARIES,
    p=[0.80, 0.20]
)


# ============================================================
# 5. BENEFICIARY COUNTRY
# ============================================================

countries = ["CANADA", "USA", "UK", "INDIA", "OTHER"]

beneficiary_df["beneficiary_country"] = rng.choice(
    countries,
    size=N_BENEFICIARIES,
    p=[0.78, 0.10, 0.05, 0.04, 0.03]
)


# ============================================================
# 6. BENEFICIARY REGISTRATION DATE
# ============================================================

start_date = pd.Timestamp("2025-01-01")
end_date = pd.Timestamp("2026-10-31")

random_days = rng.integers(
    0,
    (end_date - start_date).days + 1,
    size=N_BENEFICIARIES
)

beneficiary_df["date_added"] = (
    start_date + pd.to_timedelta(random_days, unit="D")
)


# ============================================================
# 7. VERIFICATION STATUS
# ============================================================

beneficiary_df["is_verified"] = rng.choice(
    [True, False],
    size=N_BENEFICIARIES,
    p=[0.90, 0.10]
)


# ============================================================
# 8. SYNTHETIC RISK CATEGORY
# ============================================================

risk_categories = ["LOW", "MEDIUM", "HIGH"]

beneficiary_df["risk_category"] = rng.choice(
    risk_categories,
    size=N_BENEFICIARIES,
    p=[0.75, 0.20, 0.05]
)


# ============================================================
# 9. DATA VALIDATION
# ============================================================

print("\n========== BENEFICIARY DATA VALIDATION ==========")

assert len(beneficiary_df) == N_BENEFICIARIES
assert beneficiary_df["beneficiary_id"].nunique() == N_BENEFICIARIES

assert beneficiary_df["customer_id"].isin(
    customers["customer_id"]
).all()

assert beneficiary_df["beneficiary_id"].notna().all()
assert beneficiary_df["customer_id"].notna().all()

assert beneficiary_df["date_added"].notna().all()
assert beneficiary_df["beneficiary_country"].notna().all()

print("Total beneficiaries:", len(beneficiary_df))
print("Unique beneficiary IDs:", beneficiary_df["beneficiary_id"].nunique())
print(
    "Customers represented:",
    beneficiary_df["customer_id"].nunique()
)


# ============================================================
# 10. SAVE DATASET
# ============================================================

beneficiary_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== BENEFICIARY DATA SUMMARY ==========")

print("\nBeneficiary types:")
print(beneficiary_df["beneficiary_type"].value_counts())

print("\nBeneficiary countries:")
print(beneficiary_df["beneficiary_country"].value_counts())

print("\nVerification status:")
print(beneficiary_df["is_verified"].value_counts())

print("\nRisk categories:")
print(beneficiary_df["risk_category"].value_counts())

print("\nSample records:")
print(beneficiary_df.head(10).to_string(index=False))

print("\nSaved file:", OUTPUT_FILE)
print("\nBENEFICIARY DATA GENERATION COMPLETED SUCCESSFULLY!")
