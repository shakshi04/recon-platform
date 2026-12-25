
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 606
N_SCENARIOS = 100

RAW = Path("data/raw")

TRANSFERS_FILE = RAW / "transfers.csv"
ACCOUNTS_FILE = RAW / "accounts.csv"
DEVICES_FILE = RAW / "devices.csv"
BENEFICIARIES_FILE = RAW / "beneficiaries.csv"

FRAUD_TRANSFERS_FILE = RAW / "fraud_transfers.csv"
FRAUD_LABELS_FILE = RAW / "fraud_scenario_labels.csv"

rng = np.random.default_rng(SEED)


# ============================================================
# 2. LOAD SOURCE DATA
# ============================================================

print("========== LOADING SOURCE DATA ==========")

transfers = pd.read_csv(TRANSFERS_FILE)
accounts = pd.read_csv(ACCOUNTS_FILE)
devices = pd.read_csv(DEVICES_FILE)
beneficiaries = pd.read_csv(BENEFICIARIES_FILE)

print("Transfers:", len(transfers))
print("Accounts:", len(accounts))
print("Devices:", len(devices))
print("Beneficiaries:", len(beneficiaries))


# ============================================================
# 3. VALIDATE SOURCE DATA
# ============================================================

required_transfer_columns = [
    "transfer_id",
    "sender_account_id",
    "sender_customer_id",
    "beneficiary_id",
    "beneficiary_customer_id",
    "device_id",
    "device_customer_id",
    "amount",
    "transfer_timestamp",
    "channel",
    "transfer_status",
]

required_account_columns = [
    "account_id",
    "customer_id",
    "account_status",
]

required_device_columns = [
    "device_id",
    "customer_id",
    "is_trusted",
]

required_beneficiary_columns = [
    "beneficiary_id",
    "customer_id",
    "risk_category",
]

for column in required_transfer_columns:
    if column not in transfers.columns:
        raise ValueError(f"Missing transfer column: {column}")

for column in required_account_columns:
    if column not in accounts.columns:
        raise ValueError(f"Missing account column: {column}")

for column in required_device_columns:
    if column not in devices.columns:
        raise ValueError(f"Missing device column: {column}")

for column in required_beneficiary_columns:
    if column not in beneficiaries.columns:
        raise ValueError(f"Missing beneficiary column: {column}")

if transfers["transfer_id"].duplicated().any():
    raise ValueError("Duplicate transfer IDs found.")

if transfers.isnull().any().any():
    raise ValueError("Source transfers contain missing values.")

print("\nSource data validation passed!")


# ============================================================
# 4. PREPARE A SEPARATE FRAUD DATASET
# ============================================================

# Work on a copy.
# The original transfers.csv will not be modified.

fraud_transfers = transfers.copy()

fraud_transfers["scenario_type"] = "NONE"
fraud_transfers["is_suspicious"] = False

# Select 600 different transfer records.
# Each of the six scenarios receives 100 records.

all_indices = rng.permutation(fraud_transfers.index)

scenario_groups = {}

scenario_names = [
    "UNUSUAL_VELOCITY",
    "UNUSUAL_AMOUNT",
    "UNTRUSTED_DEVICE",
    "HIGH_RISK_BENEFICIARY",
    "RAPID_FUND_MOVEMENT",
    "DORMANT_ACCOUNT_ACTIVITY",
]

for position, scenario_name in enumerate(scenario_names):

    start = position * N_SCENARIOS
    end = start + N_SCENARIOS

    scenario_groups[scenario_name] = (
        all_indices[start:end].tolist()
    )

print("\nFraud scenario groups prepared.")


# ============================================================
# 5. PREPARE ACCOUNT AND DEVICE LOOKUPS
# ============================================================

accounts["account_status"] = (
    accounts["account_status"]
    .astype(str)
    .str.strip()
    .str.upper()
)

devices["is_trusted"] = (
    devices["is_trusted"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": True, "false": False})
)

beneficiaries["risk_category"] = (
    beneficiaries["risk_category"]
    .astype(str)
    .str.strip()
    .str.upper()
)

active_accounts = accounts[
    accounts["account_status"] == "ACTIVE"
].copy()

dormant_accounts = accounts[
    accounts["account_status"] == "DORMANT"
].copy()

untrusted_devices = devices[
    devices["is_trusted"] == False
].copy()

high_risk_beneficiaries = beneficiaries[
    beneficiaries["risk_category"] == "HIGH"
].copy()

print("\n========== AVAILABLE FRAUD SOURCES ==========")
print("Active accounts:", len(active_accounts))
print("Dormant accounts:", len(dormant_accounts))
print("Untrusted devices:", len(untrusted_devices))
print("High-risk beneficiaries:", len(high_risk_beneficiaries))


# ============================================================
# 6. HELPER: ASSIGN A SENDER ACCOUNT AND DEVICE
# ============================================================

def assign_sender_account_and_device(
    selected_indices,
    account_rows,
    device_rows,
):
    """
    Assign an account and a device belonging to the same customer.

    This preserves the relationship:

    account.customer_id == device.customer_id
    """

    if account_rows.empty:
        raise ValueError("No eligible sender accounts found.")

    if device_rows.empty:
        raise ValueError("No eligible sender devices found.")

    device_groups = (
        device_rows.groupby("customer_id")["device_id"]
        .apply(list)
        .to_dict()
    )

    eligible_accounts = account_rows[
        account_rows["customer_id"].isin(device_groups)
    ].copy()

    if eligible_accounts.empty:
        raise ValueError(
            "No accounts have a matching registered device."
        )

    selected_accounts = eligible_accounts.iloc[
        rng.integers(
            0,
            len(eligible_accounts),
            size=len(selected_indices),
        )
    ].reset_index(drop=True)

    selected_devices = []

    for customer_id in selected_accounts["customer_id"]:

        customer_devices = device_groups.get(customer_id)

        if not customer_devices:
            raise ValueError(
                f"No device found for customer {customer_id}"
            )

        selected_devices.append(
            rng.choice(customer_devices)
        )

    fraud_transfers.loc[
        selected_indices,
        "sender_account_id",
    ] = selected_accounts["account_id"].values

    fraud_transfers.loc[
        selected_indices,
        "sender_customer_id",
    ] = selected_accounts["customer_id"].values

    fraud_transfers.loc[
        selected_indices,
        "device_id",
    ] = selected_devices

    fraud_transfers.loc[
        selected_indices,
        "device_customer_id",
    ] = selected_accounts["customer_id"].values


# ============================================================
# 7. HELPER: CREATE REPEATED TRANSFER PATTERNS
# ============================================================

def create_repeated_transfer_pattern(
    selected_indices,
    scenario_name,
    window_minutes,
):
    """
    Create repeated transfers from the same sender.

    Ten customers will each perform ten transfers
    within a short time window.
    """

    eligible_accounts = active_accounts[
        active_accounts["customer_id"].isin(
            devices["customer_id"]
        )
    ].copy()

    unique_customer_accounts = (
        eligible_accounts
        .drop_duplicates(subset=["customer_id"])
        .reset_index(drop=True)
    )

    if len(unique_customer_accounts) < 10:
        raise ValueError(
            "Not enough active customers with registered devices."
        )

    selected_customer_rows = unique_customer_accounts.iloc[
        rng.choice(
            len(unique_customer_accounts),
            size=10,
            replace=False,
        )
    ].reset_index(drop=True)

    device_groups = (
        devices.groupby("customer_id")["device_id"]
        .apply(list)
        .to_dict()
    )

    for group_number in range(10):

        customer_id = selected_customer_rows.loc[
            group_number, "customer_id"
        ]

        account_id = selected_customer_rows.loc[
            group_number, "account_id"
        ]

        customer_devices = device_groups[customer_id]

        device_id = rng.choice(customer_devices)

        group_indices = selected_indices[
            group_number * 10:(group_number + 1) * 10
        ]

        # All ten transfers belong to the same sender.
        fraud_transfers.loc[
            group_indices,
            "sender_customer_id",
        ] = customer_id

        fraud_transfers.loc[
            group_indices,
            "sender_account_id",
        ] = account_id

        fraud_transfers.loc[
            group_indices,
            "device_id",
        ] = device_id

        fraud_transfers.loc[
            group_indices,
            "device_customer_id",
        ] = customer_id

        # Generate a short sequence of transfer timestamps.
        base_time = (
            pd.Timestamp("2026-10-10")
            + pd.Timedelta(days=group_number)
        )

        random_offsets = rng.integers(
            0,
            window_minutes * 60,
            size=10,
        )

        timestamps = (
            base_time
            + pd.to_timedelta(random_offsets, unit="s")
        )

        fraud_transfers.loc[
            group_indices,
            "transfer_timestamp",
        ] = timestamps.strftime(
            "%Y-%m-%d %H:%M:%S"
        ).tolist()

        fraud_transfers.loc[
            group_indices,
            "channel",
        ] = "MOBILE_APP"

        fraud_transfers.loc[
            group_indices,
            "transfer_status",
        ] = "COMPLETED"


# ============================================================
# 8. SCENARIO 1: UNUSUAL TRANSACTION VELOCITY
# ============================================================

print("\n========== SCENARIO 1: UNUSUAL VELOCITY ==========")

indices = scenario_groups["UNUSUAL_VELOCITY"]

create_repeated_transfer_pattern(
    selected_indices=indices,
    scenario_name="UNUSUAL_VELOCITY",
    window_minutes=15,
)

fraud_transfers.loc[
    indices,
    "scenario_type",
] = "UNUSUAL_VELOCITY"

fraud_transfers.loc[
    indices,
    "is_suspicious",
] = True

print("Transfers assigned:", len(indices))
print("Pattern: 10 transfers per sender within 15 minutes.")


# ============================================================
# 9. SCENARIO 2: UNUSUALLY LARGE TRANSFERS
# ============================================================

print("\n========== SCENARIO 2: UNUSUAL AMOUNT ==========")

indices = scenario_groups["UNUSUAL_AMOUNT"]

fraud_transfers.loc[
    indices,
    "amount",
] = np.round(
    rng.uniform(
        5_000,
        15_000,
        size=len(indices),
    ),
    2,
)

fraud_transfers.loc[
    indices,
    "scenario_type",
] = "UNUSUAL_AMOUNT"

fraud_transfers.loc[
    indices,
    "is_suspicious",
] = True

print("Transfers assigned:", len(indices))
print("Pattern: unusually large transfer amounts.")


# ============================================================
# 10. SCENARIO 3: UNTRUSTED DEVICE
# ============================================================

print("\n========== SCENARIO 3: UNTRUSTED DEVICE ==========")

indices = scenario_groups["UNTRUSTED_DEVICE"]

assign_sender_account_and_device(
    selected_indices=indices,
    account_rows=active_accounts,
    device_rows=untrusted_devices,
)

fraud_transfers.loc[
    indices,
    "scenario_type",
] = "UNTRUSTED_DEVICE"

fraud_transfers.loc[
    indices,
    "is_suspicious",
] = True

print("Transfers assigned:", len(indices))
print("Pattern: transfers made using untrusted devices.")


# ============================================================
# 11. SCENARIO 4: HIGH-RISK BENEFICIARY
# ============================================================

print("\n========== SCENARIO 4: HIGH-RISK BENEFICIARY ==========")

indices = scenario_groups["HIGH_RISK_BENEFICIARY"]

if len(high_risk_beneficiaries) == 0:
    raise ValueError("No high-risk beneficiaries available.")

selected_beneficiary_rows = (
    high_risk_beneficiaries.iloc[
        rng.integers(
            0,
            len(high_risk_beneficiaries),
            size=len(indices),
        )
    ].reset_index(drop=True)
)

fraud_transfers.loc[
    indices,
    "beneficiary_id",
] = selected_beneficiary_rows["beneficiary_id"].values

fraud_transfers.loc[
    indices,
    "beneficiary_customer_id",
] = selected_beneficiary_rows["customer_id"].values

fraud_transfers.loc[
    indices,
    "scenario_type",
] = "HIGH_RISK_BENEFICIARY"

fraud_transfers.loc[
    indices,
    "is_suspicious",
] = True

print("Transfers assigned:", len(indices))
print("Pattern: transfers sent to high-risk beneficiaries.")


# ============================================================
# 12. SCENARIO 5: RAPID FUND MOVEMENT
# ============================================================

print("\n========== SCENARIO 5: RAPID FUND MOVEMENT ==========")

indices = scenario_groups["RAPID_FUND_MOVEMENT"]

create_repeated_transfer_pattern(
    selected_indices=indices,
    scenario_name="RAPID_FUND_MOVEMENT",
    window_minutes=5,
)

# Assign different beneficiaries to the repeated transfers.
# This simulates rapid movement of funds to multiple recipients.

selected_beneficiary_indices = rng.integers(
    0,
    len(beneficiaries),
    size=len(indices),
)

selected_beneficiary_rows = (
    beneficiaries.iloc[
        selected_beneficiary_indices
    ].reset_index(drop=True)
)

fraud_transfers.loc[
    indices,
    "beneficiary_id",
] = selected_beneficiary_rows["beneficiary_id"].values

fraud_transfers.loc[
    indices,
    "beneficiary_customer_id",
] = selected_beneficiary_rows["customer_id"].values

fraud_transfers.loc[
    indices,
    "scenario_type",
] = "RAPID_FUND_MOVEMENT"

fraud_transfers.loc[
    indices,
    "is_suspicious",
] = True

print("Transfers assigned:", len(indices))
print("Pattern: repeated transfers to multiple beneficiaries within 5 minutes.")


# ============================================================
# 13. SCENARIO 6: DORMANT ACCOUNT ACTIVITY
# ============================================================

print("\n========== SCENARIO 6: DORMANT ACCOUNT ACTIVITY ==========")

indices = scenario_groups["DORMANT_ACCOUNT_ACTIVITY"]

assign_sender_account_and_device(
    selected_indices=indices,
    account_rows=dormant_accounts,
    device_rows=devices,
)

fraud_transfers.loc[
    indices,
    "scenario_type",
] = "DORMANT_ACCOUNT_ACTIVITY"

fraud_transfers.loc[
    indices,
    "is_suspicious",
] = True

print("Transfers assigned:", len(indices))
print("Pattern: transfers originating from dormant accounts.")


# ============================================================
# 14. BUILD INDEPENDENT FRAUD LABELS
# ============================================================

fraud_labels = fraud_transfers.loc[
    fraud_transfers["is_suspicious"],
    [
        "transfer_id",
        "scenario_type",
        "is_suspicious",
    ],
].copy()

fraud_labels["scenario_description"] = (
    fraud_labels["scenario_type"].map({
        "UNUSUAL_VELOCITY":
            "Repeated transfers from one sender within 15 minutes.",

        "UNUSUAL_AMOUNT":
            "Transfer amount exceeds the normal synthetic range.",

        "UNTRUSTED_DEVICE":
            "Transfer originated from a device marked untrusted.",

        "HIGH_RISK_BENEFICIARY":
            "Transfer was sent to a beneficiary marked high risk.",

        "RAPID_FUND_MOVEMENT":
            "Multiple transfers were sent to different beneficiaries within 5 minutes.",

        "DORMANT_ACCOUNT_ACTIVITY":
            "Transfer originated from an account marked dormant.",
    })
)


# ============================================================
# 15. VALIDATE FRAUD SCENARIOS
# ============================================================

print("\n========== FRAUD SCENARIO VALIDATION ==========")

# Total records must remain unchanged.
assert len(fraud_transfers) == len(transfers)

# Transfer IDs must remain unique.
assert fraud_transfers["transfer_id"].is_unique

# No missing values.
assert not fraud_transfers.isnull().any().any()

# Exactly 600 injected suspicious records.
assert len(fraud_labels) == 600

# Each scenario must contain 100 records.
scenario_counts = fraud_labels["scenario_type"].value_counts()

for scenario_name in scenario_names:
    assert (
        scenario_counts.get(scenario_name, 0)
        == N_SCENARIOS
    ), f"Incorrect count for {scenario_name}"

# Original transfer IDs must remain unchanged.
assert (
    fraud_transfers["transfer_id"].tolist()
    == transfers["transfer_id"].tolist()
)

# Every sender must own the selected account.
account_owner_map = (
    accounts.set_index("account_id")["customer_id"]
    .to_dict()
)

assert (
    fraud_transfers["sender_account_id"]
    .map(account_owner_map)
    == fraud_transfers["sender_customer_id"]
).all()

# Every sender must own the selected device.
device_owner_map = (
    devices.set_index("device_id")["customer_id"]
    .to_dict()
)

assert (
    fraud_transfers["device_id"]
    .map(device_owner_map)
    == fraud_transfers["sender_customer_id"]
).all()

# Untrusted device scenario must use untrusted devices.
untrusted_device_ids = set(untrusted_devices["device_id"])

untrusted_rows = fraud_transfers[
    fraud_transfers["scenario_type"] == "UNTRUSTED_DEVICE"
]

assert set(
    untrusted_rows["device_id"]
).issubset(untrusted_device_ids)

# High-risk beneficiary scenario must use high-risk beneficiaries.
high_risk_ids = set(
    high_risk_beneficiaries["beneficiary_id"]
)

high_risk_rows = fraud_transfers[
    fraud_transfers["scenario_type"] == "HIGH_RISK_BENEFICIARY"
]

assert set(
    high_risk_rows["beneficiary_id"]
).issubset(high_risk_ids)

# Dormant account scenario must use dormant accounts.
dormant_account_ids = set(
    dormant_accounts["account_id"]
)

dormant_rows = fraud_transfers[
    fraud_transfers["scenario_type"] == "DORMANT_ACCOUNT_ACTIVITY"
]

assert set(
    dormant_rows["sender_account_id"]
).issubset(dormant_account_ids)

print("Total transfer records:", len(fraud_transfers))
print("Suspicious records:", len(fraud_labels))
print("Normal records:", len(fraud_transfers) - len(fraud_labels))
print("Duplicate transfer IDs:", fraud_transfers["transfer_id"].duplicated().sum())
print("Missing values:", fraud_transfers.isnull().sum().sum())

print("\nScenario counts:")
print(scenario_counts.sort_index())

print("\nAll fraud scenario validations passed!")


# ============================================================
# 16. SAVE FRAUD DATASETS
# ============================================================

fraud_transfers.to_csv(
    FRAUD_TRANSFERS_FILE,
    index=False,
)

fraud_labels.to_csv(
    FRAUD_LABELS_FILE,
    index=False,
)

print("\n========== FRAUD DATASETS SAVED ==========")

print("Fraud transfers:", FRAUD_TRANSFERS_FILE)
print("Fraud labels:", FRAUD_LABELS_FILE)

print("\nFraud transfer rows:", len(fraud_transfers))
print("Fraud label rows:", len(fraud_labels))

print("\nSUCCESS: FRAUD SCENARIOS GENERATED AND VALIDATED!")
