
import numpy as np
import pandas as pd
from pathlib import Path

# Reuse the functions from build_sources.py.
from build_sources import (
    load_inputs,
    build_gateway,
    build_ledger,
    build_settlement
)


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

RAW = Path("data/raw")

# Random number generator.
# Using the same seed makes our selections reproducible.
rng = np.random.default_rng(7)

# Number of transactions affected by each error type.
N_EACH = 120


# ============================================================
# 2. LOAD ORIGINAL DATA AND BUILD CLEAN SOURCE SYSTEMS
# ============================================================

truth, merchants = load_inputs()

# Rebuild all three source systems from clean original data.
gateway = build_gateway(truth)
ledger = build_ledger(truth)
settlement = build_settlement(truth, merchants)


# ============================================================
# 3. SELECT TRANSACTIONS FOR EACH ERROR TYPE
# ============================================================

# Select only originally approved transactions.
approved_ids = truth.loc[
    truth["status"] == "APPROVED",
    "txn_id"
].to_numpy()

# Shuffle the approved transaction IDs.
shuffled = rng.permutation(approved_ids)

# Select five separate groups of 120 transactions.
# Each group receives a different reconciliation problem.

# Group 1: Missing from Settlement.
ids_missing_settlement = shuffled[
    0 * N_EACH:1 * N_EACH
]

# Group 2: Missing from Ledger.
ids_missing_ledger = shuffled[
    1 * N_EACH:2 * N_EACH
]

# Group 3: Duplicate Ledger postings.
ids_duplicate = shuffled[
    2 * N_EACH:3 * N_EACH
]

# Group 4: Incorrect Ledger amounts.
ids_amount = shuffled[
    3 * N_EACH:4 * N_EACH
]

# Group 5: Delayed Settlement dates.
ids_timing = shuffled[
    4 * N_EACH:5 * N_EACH
]


# STATUS_MISMATCH uses originally declined transactions.
declined_ids = truth.loc[
    truth["status"] == "DECLINED",
    "txn_id"
].to_numpy()

# Select 120 different declined transactions.
ids_status = rng.choice(
    declined_ids,
    size=N_EACH,
    replace=False
)


# ============================================================
# 4. ERROR TYPE 1: MISSING_IN_SETTLEMENT
# ============================================================

# Business situation:
# Transaction exists in Gateway and Ledger,
# but is missing from Settlement.

settlement = settlement[
    ~settlement["gateway_ref"].isin(ids_missing_settlement)
].copy()


# ============================================================
# 5. ERROR TYPE 2: MISSING_IN_LEDGER
# ============================================================

# Business situation:
# Transaction exists in Gateway and Settlement,
# but its Ledger posting is missing.

ledger = ledger[
    ~ledger["external_ref"].isin(ids_missing_ledger)
].copy()


# ============================================================
# 6. ERROR TYPE 3: DUPLICATE_POSTING
# ============================================================

# Business situation:
# The same transaction is posted twice in Ledger.

# Find the selected Ledger records.
dup = ledger[
    ledger["external_ref"].isin(ids_duplicate)
].copy()

# Give the duplicate records new internal Ledger references.
# Keep external_ref unchanged so both records point
# to the same original transaction.

dup["ledger_ref"] = [
    f"L9{i:06d}"
    for i in range(1, len(dup) + 1)
]

# Add the duplicate records back into Ledger.
ledger = pd.concat(
    [ledger, dup],
    ignore_index=True
)


# ============================================================
# 7. ERROR TYPE 4: AMOUNT_MISMATCH
# ============================================================

# Business situation:
# Ledger amount differs from the original transaction amount.

# Identify the selected Ledger rows.
mask = ledger["external_ref"].isin(ids_amount)

# Randomly select amount adjustment factors.
factor = rng.choice(
    [0.90, 0.95, 1.05, 1.10],
    size=mask.sum()
)

# Modify only the selected Ledger amounts.
ledger.loc[mask, "posted_amount"] = (
    ledger.loc[mask, "posted_amount"] * factor
).round(2)


# ============================================================
# 8. ERROR TYPE 5: TIMING_BREAK
# ============================================================

# Business situation:
# Settlement happens later than the expected T+1 date.

# Identify the selected Settlement records.
mask = settlement["gateway_ref"].isin(ids_timing)

# Convert settlement dates from strings into dates.
base = pd.to_datetime(
    settlement.loc[mask, "settled_on"].astype(str),
    format="%Y%m%d"
)

# Generate delays of 3, 4, 5, or 6 days.
days = rng.integers(
    3,
    7,
    size=mask.sum()
)

# Apply the delays and convert back to YYYYMMDD.
settlement.loc[mask, "settled_on"] = (
    base + pd.to_timedelta(days, unit="D")
).dt.strftime("%Y%m%d")


# ============================================================
# 9. ERROR TYPE 6: STATUS_MISMATCH
# ============================================================

# Business situation:
# A declined Gateway transaction incorrectly appears
# as a posting in the Core Ledger.

# Retrieve the original truth records for selected
# declined transactions.
d = truth[
    truth["txn_id"].isin(ids_status)
]

# Create artificial Ledger records.
ghost = pd.DataFrame({

    # Generate new internal Ledger references.
    "ledger_ref": [
        f"L8{i:06d}"
        for i in range(1, len(d) + 1)
    ],

    # Preserve the original transaction ID.
    "external_ref": d["txn_id"].to_numpy(),

    # Preserve the original account ID.
    "acct": d["account_id"].to_numpy(),

    # IMPORTANT:
    # Preserve the customer relationship.
    "customer_id": d["customer_id"].to_numpy(),

    # Copy the original transaction amount.
    "posted_amount": d["amount"].to_numpy(),

    # Convert the original timestamp into Ledger date format.
    "posting_date": d["txn_ts"].dt.strftime(
        "%d/%m/%Y"
    ).to_numpy(),
})

# Add the artificial Ledger records.
ledger = pd.concat(
    [ledger, ghost],
    ignore_index=True
)


# ============================================================
# 10. CREATE THE ERROR LABEL FILE
# ============================================================

# This file acts as our answer key.
# It records which transaction received which artificial error.

labels = pd.concat([

    # 120 transactions missing from Settlement.
    pd.DataFrame({
        "txn_id": ids_missing_settlement,
        "break_type": "MISSING_IN_SETTLEMENT"
    }),

    # 120 transactions missing from Ledger.
    pd.DataFrame({
        "txn_id": ids_missing_ledger,
        "break_type": "MISSING_IN_LEDGER"
    }),

    # 120 transactions with duplicate Ledger postings.
    pd.DataFrame({
        "txn_id": ids_duplicate,
        "break_type": "DUPLICATE_POSTING"
    }),

    # 120 transactions with incorrect amounts.
    pd.DataFrame({
        "txn_id": ids_amount,
        "break_type": "AMOUNT_MISMATCH"
    }),

    # 120 transactions with delayed Settlement.
    pd.DataFrame({
        "txn_id": ids_timing,
        "break_type": "TIMING_BREAK"
    }),

    # 120 declined transactions incorrectly posted in Ledger.
    pd.DataFrame({
        "txn_id": ids_status,
        "break_type": "STATUS_MISMATCH"
    }),

], ignore_index=True)


# ============================================================
# 11. VALIDATE THE MODIFIED DATA
# ============================================================

print("\n========== CUSTOMER ID VALIDATION ==========")

print(
    "Gateway customer IDs complete:",
    gateway["customer_id"].notna().all()
)

print(
    "Ledger customer IDs complete:",
    ledger["customer_id"].notna().all()
)

print(
    "Settlement customer IDs complete:",
    settlement["customer_id"].notna().all()
)

# Confirm that all six groups contain 120 transactions.
print("\n========== BREAK LABEL VALIDATION ==========")

print("Total labels:", len(labels))
print("Unique labelled transactions:", labels["txn_id"].nunique())

print("\nBreak types:")
print(labels["break_type"].value_counts())

# Stop before saving if something is wrong.
if (
    gateway["customer_id"].isna().any()
    or ledger["customer_id"].isna().any()
    or settlement["customer_id"].isna().any()
):
    raise ValueError(
        "Customer IDs are missing from one or more source systems."
    )

if len(labels) != 6 * N_EACH:
    raise ValueError("Unexpected number of break labels.")

if labels["txn_id"].duplicated().any():
    raise ValueError("A transaction has received multiple break labels.")


# ============================================================
# 12. SAVE THE MODIFIED SOURCE FILES AND LABELS
# ============================================================

# Save Gateway as JSON Lines.
gateway.to_json(
    RAW / "gateway.jsonl",
    orient="records",
    lines=True
)

# Save modified Ledger.
ledger.to_csv(
    RAW / "ledger.csv",
    index=False
)

# Save modified Settlement.
settlement.to_csv(
    RAW / "settlement.csv",
    index=False
)

# Save the answer key.
labels.to_csv(
    RAW / "break_labels.csv",
    index=False
)


# ============================================================
# 13. PRINT FINAL SUMMARY
# ============================================================

n_approved = len(approved_ids)

print("\n========== FINAL SOURCE SYSTEM ROW COUNTS ==========")

print(
    "Gateway rows:   ",
    len(gateway),
    "(expected 20000)"
)

# Ledger:
# Original approved rows
# - 120 missing postings
# + 120 duplicate postings
# + 120 declined transactions incorrectly posted

expected_ledger = n_approved + N_EACH

print(
    "Ledger rows:    ",
    len(ledger),
    "(expected",
    expected_ledger,
    ")"
)

# Settlement:
# Original approved rows - 120 missing settlements.

expected_settlement = n_approved - N_EACH

print(
    "Settlement rows:",
    len(settlement),
    "(expected",
    expected_settlement,
    ")"
)

print("\n========== BREAK LABEL SUMMARY ==========")

print(labels["break_type"].value_counts())

print(
    "\nTotal broken transactions:",
    len(labels),
    "of",
    len(truth)
)

print("\nAll modified source files have been created successfully.")
