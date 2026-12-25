
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 303
N_DEVICES = 3500

RAW = Path("data/raw")
CUSTOMERS_FILE = RAW / "customers.csv"
OUTPUT_FILE = RAW / "devices.csv"

rng = np.random.default_rng(SEED)


# ============================================================
# 2. LOAD EXISTING CUSTOMERS
# ============================================================

print("========== LOADING CUSTOMERS ==========")

customers = pd.read_csv(CUSTOMERS_FILE)

print("Customers loaded:", len(customers))

required_columns = {"customer_id", "home_country", "home_region"}

if not required_columns.issubset(customers.columns):
    raise ValueError("Required customer columns are missing.")

if customers["customer_id"].isna().any():
    raise ValueError("Customer IDs contain missing values.")


# ============================================================
# 3. GENERATE DEVICE IDS
# ============================================================

print("\n========== GENERATING DEVICES ==========")

device_ids = [
    f"D{number:06d}"
    for number in range(1, N_DEVICES + 1)
]

# Assign each device to an existing customer.
# Some customers will have multiple devices.

device_customers = rng.choice(
    customers["customer_id"].to_numpy(),
    size=N_DEVICES,
    replace=True
)

device_df = pd.DataFrame({
    "device_id": device_ids,
    "customer_id": device_customers
})


# ============================================================
# 4. DEVICE ATTRIBUTES
# ============================================================

device_types = ["MOBILE", "DESKTOP", "TABLET"]

device_df["device_type"] = rng.choice(
    device_types,
    size=N_DEVICES,
    p=[0.70, 0.20, 0.10]
)

operating_systems = [
    "ANDROID",
    "IOS",
    "WINDOWS",
    "MACOS"
]

device_df["operating_system"] = rng.choice(
    operating_systems,
    size=N_DEVICES,
    p=[0.40, 0.30, 0.20, 0.10]
)


# ============================================================
# 5. GENERATE SYNTHETIC IP ADDRESSES
# ============================================================

device_df["ip_address"] = [
    f"10.{rng.integers(0, 256)}."
    f"{rng.integers(0, 256)}."
    f"{rng.integers(1, 255)}"
    for _ in range(N_DEVICES)
]


# ============================================================
# 6. DEVICE LOCATION
# ============================================================

countries = ["CANADA", "USA", "UK", "INDIA"]

device_df["device_country"] = rng.choice(
    countries,
    size=N_DEVICES,
    p=[0.85, 0.08, 0.04, 0.03]
)


# ============================================================
# 7. DEVICE REGISTRATION DATE
# ============================================================

start_date = pd.Timestamp("2026-01-01")
end_date = pd.Timestamp("2026-10-31")

start_seconds = int(start_date.timestamp())
end_seconds = int(end_date.timestamp())

random_timestamps = rng.integers(
    start_seconds,
    end_seconds,
    size=N_DEVICES
)

device_df["first_seen"] = pd.to_datetime(
    random_timestamps,
    unit="s"
)


# ============================================================
# 8. TRUST STATUS
# ============================================================

device_df["is_trusted"] = rng.choice(
    [True, False],
    size=N_DEVICES,
    p=[0.85, 0.15]
)


# ============================================================
# 9. DATA VALIDATION
# ============================================================

print("\n========== DEVICE DATA VALIDATION ==========")

assert len(device_df) == N_DEVICES
assert device_df["device_id"].nunique() == N_DEVICES
assert device_df["customer_id"].isin(
    customers["customer_id"]
).all()

assert device_df["device_id"].notna().all()
assert device_df["customer_id"].notna().all()

assert device_df["ip_address"].notna().all()
assert device_df["device_country"].notna().all()

print("Total devices:", len(device_df))
print("Unique device IDs:", device_df["device_id"].nunique())
print(
    "Customers represented:",
    device_df["customer_id"].nunique()
)


# ============================================================
# 10. SAVE DATASET
# ============================================================

device_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== DEVICE DATA SUMMARY ==========")

print("\nDevice types:")
print(device_df["device_type"].value_counts())

print("\nOperating systems:")
print(device_df["operating_system"].value_counts())

print("\nDevice countries:")
print(device_df["device_country"].value_counts())

print("\nTrusted devices:")
print(device_df["is_trusted"].value_counts())

print("\nSample records:")
print(device_df.head(10).to_string(index=False))

print("\nSaved file:", OUTPUT_FILE)
print("\nDEVICE DATA GENERATION COMPLETED SUCCESSFULLY!")
