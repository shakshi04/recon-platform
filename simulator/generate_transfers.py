
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 505
N_TRANSFERS = 20_000

RAW = Path("data/raw")

CUSTOMERS_FILE = RAW / "customers.csv"
ACCOUNTS_FILE = RAW / "accounts.csv"
DEVICES_FILE = RAW / "devices.csv"
BENEFICIARIES_FILE = RAW / "beneficiaries.csv"

OUTPUT_FILE = RAW / "transfers.csv"

rng = np.random.default_rng(SEED)


# ============================================================
# 2. LOAD SOURCE DATA
# ============================================================

print("========== LOADING SOURCE DATA ==========")

customers = pd.read_csv(CUSTOMERS_FILE)
accounts = pd.read_csv(ACCOUNTS_FILE)
devices = pd.read_csv(DEVICES_FILE)
beneficiaries = pd.read_csv(BENEFICIARIES_FILE)

print("Customers:", len(customers))
print("Accounts:", len(accounts))
print("Devices:", len(devices))
print("Beneficiaries:", len(beneficiaries))


# ============================================================
# 3. VALIDATE SOURCE DATA
# ============================================================

required_columns = {
    "customers": ["customer_id"],
    "accounts": [
        "account_id",
        "customer_id",
        "account_status",
    ],
    "devices": [
        "device_id",
        "customer_id",
    ],
    "beneficiaries": [
        "beneficiary_id",
        "customer_id",
    ],
}

source_data = {
    "customers": customers,
    "accounts": accounts,
    "devices": devices,
    "beneficiaries": beneficiaries,
}

for source_name, columns in required_columns.items():

    missing_columns = [
        column
        for column in columns
        if column not in source_data[source_name].columns
    ]

    if missing_columns:
        raise ValueError(
            f"{source_name} is missing columns: {missing_columns}"
        )

if customers["customer_id"].isna().any():
    raise ValueError("Missing customer IDs found.")

if accounts["account_id"].isna().any():
    raise ValueError("Missing account IDs found.")

if devices["device_id"].isna().any():
    raise ValueError("Missing device IDs found.")

if beneficiaries["beneficiary_id"].isna().any():
    raise ValueError("Missing beneficiary IDs found.")

if customers["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs found.")

if accounts["account_id"].duplicated().any():
    raise ValueError("Duplicate account IDs found.")

if devices["device_id"].duplicated().any():
    raise ValueError("Duplicate device IDs found.")

if beneficiaries["beneficiary_id"].duplicated().any():
    raise ValueError("Duplicate beneficiary IDs found.")

valid_customer_ids = set(customers["customer_id"])

for source_name in ["accounts", "devices", "beneficiaries"]:

    invalid_customers = (
        set(source_data[source_name]["customer_id"])
        - valid_customer_ids
    )

    if invalid_customers:
        raise ValueError(
            f"Unknown customer IDs found in {source_name}."
        )

print("\nSource data validation passed!")


# ============================================================
# 4. SELECT ACTIVE ACCOUNTS
# ============================================================

print("\n========== PREPARING TRANSFER SOURCES ==========")

active_accounts = accounts[
    accounts["account_status"]
    .astype(str)
    .str.strip()
    .str.upper()
    == "ACTIVE"
].copy()

print("Active accounts:", len(active_accounts))

if active_accounts.empty:
    raise ValueError("No active accounts available.")


# ============================================================
# 5. KEEP ACCOUNTS WITH REGISTERED DEVICES
# ============================================================

customers_with_devices = set(devices["customer_id"])

eligible_accounts = active_accounts[
    active_accounts["customer_id"].isin(customers_with_devices)
].copy()

print("Eligible active accounts:", len(eligible_accounts))

if eligible_accounts.empty:
    raise ValueError(
        "No active accounts belong to customers with registered devices."
    )


# ============================================================
# 6. SELECT SENDER ACCOUNTS
# ============================================================

selected_account_indices = rng.integers(
    0,
    len(eligible_accounts),
    size=N_TRANSFERS,
)

selected_accounts = (
    eligible_accounts
    .iloc[selected_account_indices]
    .reset_index(drop=True)
)

transfer_df = pd.DataFrame()

transfer_df["transfer_id"] = [
    f"T{number:07d}"
    for number in range(1, N_TRANSFERS + 1)
]

transfer_df["sender_account_id"] = (
    selected_accounts["account_id"]
)

transfer_df["sender_customer_id"] = (
    selected_accounts["customer_id"]
)


# ============================================================
# 7. SELECT BENEFICIARIES
# ============================================================

selected_beneficiary_indices = rng.integers(
    0,
    len(beneficiaries),
    size=N_TRANSFERS,
)

selected_beneficiaries = (
    beneficiaries
    .iloc[selected_beneficiary_indices]
    .reset_index(drop=True)
)

transfer_df["beneficiary_id"] = (
    selected_beneficiaries["beneficiary_id"]
)

transfer_df["beneficiary_customer_id"] = (
    selected_beneficiaries["customer_id"]
)


# ============================================================
# 8. SELECT DEVICES BELONGING TO SENDERS
# ============================================================

# Build a dictionary:
# customer_id -> list of their registered device IDs.

devices_by_customer = (
    devices.groupby("customer_id")["device_id"]
    .apply(list)
    .to_dict()
)

selected_device_ids = []

for customer_id in transfer_df["sender_customer_id"]:

    customer_devices = devices_by_customer.get(customer_id)

    if not customer_devices:
        raise ValueError(
            f"No device found for sender customer: {customer_id}"
        )

    selected_device_ids.append(
        rng.choice(customer_devices)
    )

transfer_df["device_id"] = selected_device_ids

# Store the actual registered owner of each selected device.
device_owner_map = (
    devices.set_index("device_id")["customer_id"]
    .to_dict()
)

transfer_df["device_customer_id"] = (
    transfer_df["device_id"].map(device_owner_map)
)


# ============================================================
# 9. GENERATE TRANSFER AMOUNTS
# ============================================================

amounts = rng.lognormal(
    mean=3.5,
    sigma=1.4,
    size=N_TRANSFERS,
)

amounts = np.clip(
    amounts,
    1.00,
    50_000.00,
)

transfer_df["amount"] = np.round(amounts, 2)


# ============================================================
# 10. GENERATE TRANSFER TIMESTAMPS
# ============================================================

random_seconds = rng.integers(
    0,
    30 * 24 * 60 * 60,
    size=N_TRANSFERS,
)

timestamps = (
    pd.Timestamp("2026-10-01")
    + pd.to_timedelta(random_seconds, unit="s")
)

transfer_df["transfer_timestamp"] = (
    timestamps.strftime("%Y-%m-%d %H:%M:%S")
)


# ============================================================
# 11. GENERATE TRANSFER CHANNELS
# ============================================================

transfer_df["channel"] = rng.choice(
    [
        "MOBILE_APP",
        "ONLINE_BANKING",
        "BRANCH",
    ],
    size=N_TRANSFERS,
    p=[0.65, 0.30, 0.05],
)


# ============================================================
# 12. GENERATE TRANSFER STATUSES
# ============================================================

transfer_df["transfer_status"] = rng.choice(
    [
        "COMPLETED",
        "PENDING",
        "FAILED",
    ],
    size=N_TRANSFERS,
    p=[0.92, 0.05, 0.03],
)


# ============================================================
# 13. VALIDATE GENERATED TRANSFERS
# ============================================================

print("\n========== TRANSFER DATA VALIDATION ==========")

# Expected number of rows.
assert len(transfer_df) == N_TRANSFERS

# Unique transfer IDs.
assert transfer_df["transfer_id"].is_unique

# No missing values.
assert not transfer_df.isnull().any().any()

# All sender accounts must exist.
valid_account_ids = set(accounts["account_id"])

assert set(
    transfer_df["sender_account_id"]
).issubset(valid_account_ids)

# All beneficiary IDs must exist.
valid_beneficiary_ids = set(
    beneficiaries["beneficiary_id"]
)

assert set(
    transfer_df["beneficiary_id"]
).issubset(valid_beneficiary_ids)

# All device IDs must exist.
valid_device_ids = set(devices["device_id"])

assert set(
    transfer_df["device_id"]
).issubset(valid_device_ids)

# Sender customer must own the selected account.
account_owner_map = (
    accounts.set_index("account_id")["customer_id"]
    .to_dict()
)

expected_sender_customers = (
    transfer_df["sender_account_id"]
    .map(account_owner_map)
)

assert (
    expected_sender_customers
    == transfer_df["sender_customer_id"]
).all(), "Sender and account ownership do not match."

# Sender customer must own the selected device.
expected_device_customers = (
    transfer_df["device_id"]
    .map(device_owner_map)
)

assert (
    expected_device_customers
    == transfer_df["sender_customer_id"]
).all(), "Sender and device ownership do not match."

# All amounts must be positive.
assert (transfer_df["amount"] > 0).all()

print("Transfer rows:", len(transfer_df))
print("Unique transfer IDs:", transfer_df["transfer_id"].nunique())
print("Missing values:", transfer_df.isnull().sum().sum())
print("Sender-account ownership: PASSED")
print("Sender-device ownership: PASSED")
print("Beneficiary references: PASSED")
print("Positive transfer amounts: PASSED")

print("\nTransfer status counts:")
print(transfer_df["transfer_status"].value_counts())

print("\nTransfer channel counts:")
print(transfer_df["channel"].value_counts())


# ============================================================
# 14. SAVE TRANSFER DATA
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

transfer_df.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\n========== TRANSFER DATA SAVED ==========")

print("Output file:", OUTPUT_FILE)
print("Total transfers:", len(transfer_df))
print("Minimum amount:", transfer_df["amount"].min())
print("Median amount:", transfer_df["amount"].median())
print("Maximum amount:", transfer_df["amount"].max())

print("\nFirst five transfers:")
print(transfer_df.head())

print("\nSUCCESS: TRANSFER DATA GENERATED AND VALIDATED!")
