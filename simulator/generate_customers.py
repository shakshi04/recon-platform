
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

SEED = 101
N_CUSTOMERS = 1500

rng = np.random.default_rng(SEED)

RAW = Path("data/raw")


# ============================================================
# 2. GENERATE CUSTOMER IDENTIFIERS
# ============================================================

customer_ids = [
    f"C{i:05d}"
    for i in range(1, N_CUSTOMERS + 1)
]


# ============================================================
# 3. GENERATE CUSTOMER TYPES
# ============================================================

customer_types = rng.choice(
    ["INDIVIDUAL", "BUSINESS"],
    size=N_CUSTOMERS,
    p=[0.90, 0.10]
)


# ============================================================
# 4. GENERATE CUSTOMER SEGMENTS
# ============================================================

customer_segments = rng.choice(
    ["STANDARD", "FREQUENT", "PREMIUM", "SMALL_BUSINESS"],
    size=N_CUSTOMERS,
    p=[0.55, 0.20, 0.15, 0.10]
)


# ============================================================
# 5. GENERATE CUSTOMER RISK TIERS
# ============================================================

risk_tiers = rng.choice(
    ["LOW", "MEDIUM", "HIGH"],
    size=N_CUSTOMERS,
    p=[0.70, 0.23, 0.07]
)


# ============================================================
# 6. GENERATE HOME LOCATIONS
# ============================================================

regions = [
    "ONTARIO",
    "QUEBEC",
    "ALBERTA",
    "BRITISH_COLUMBIA",
    "MANITOBA",
    "SASKATCHEWAN"
]

home_regions = rng.choice(
    regions,
    size=N_CUSTOMERS,
    p=[0.40, 0.20, 0.13, 0.15, 0.07, 0.05]
)

home_countries = np.array(["CANADA"] * N_CUSTOMERS)


# ============================================================
# 7. GENERATE PREFERRED BANKING CHANNELS
# ============================================================

preferred_channels = rng.choice(
    ["MOBILE", "ONLINE", "BRANCH", "CARD"],
    size=N_CUSTOMERS,
    p=[0.45, 0.30, 0.10, 0.15]
)


# ============================================================
# 8. GENERATE CUSTOMER RELATIONSHIP DATES
# ============================================================

start_date = pd.Timestamp("2018-01-01")
end_date = pd.Timestamp("2026-09-30")

total_days = (end_date - start_date).days

customer_since = (
    start_date
    + pd.to_timedelta(
        rng.integers(0, total_days + 1, size=N_CUSTOMERS),
        unit="D"
    )
)


# ============================================================
# 9. GENERATE NORMAL MONTHLY TRANSACTION COUNTS
# ============================================================

segment_transaction_rates = {
    "STANDARD": 12,
    "FREQUENT": 35,
    "PREMIUM": 25,
    "SMALL_BUSINESS": 60
}

expected_monthly_transactions = np.array([
    rng.poisson(segment_transaction_rates[segment])
    for segment in customer_segments
])


# ============================================================
# 10. GENERATE NORMAL MONTHLY SPENDING
# ============================================================

segment_spending_means = {
    "STANDARD": 1200,
    "FREQUENT": 2500,
    "PREMIUM": 5000,
    "SMALL_BUSINESS": 10000
}

expected_monthly_spend = np.array([
    rng.lognormal(
        mean=np.log(segment_spending_means[segment]),
        sigma=0.45
    )
    for segment in customer_segments
])

expected_monthly_spend = np.round(
    expected_monthly_spend,
    2
)


# ============================================================
# 11. BUILD CUSTOMER DATASET
# ============================================================

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "customer_type": customer_types,
    "customer_segment": customer_segments,
    "risk_tier": risk_tiers,
    "home_country": home_countries,
    "home_region": home_regions,
    "preferred_channel": preferred_channels,
    "customer_since": customer_since,
    "expected_monthly_transactions": expected_monthly_transactions,
    "expected_monthly_spend": expected_monthly_spend
})


# ============================================================
# 12. SAVE CUSTOMER DATASET
# ============================================================

RAW.mkdir(parents=True, exist_ok=True)

output_path = RAW / "customers.csv"

customers.to_csv(output_path, index=False)


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

print("Customer dataset generated successfully!")

print(f"\nTotal customers: {len(customers)}")

print("\nCustomer sample:")
print(customers.head())

print("\nCustomer type distribution:")
print(customers["customer_type"].value_counts())

print("\nCustomer risk distribution:")
print(customers["risk_tier"].value_counts())

print(f"\nSaved to: {output_path}")
