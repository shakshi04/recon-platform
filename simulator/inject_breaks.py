
import numpy as np
import pandas as pd
from pathlib import Path

# Import the functions we already created in build_sources.py.
# This lets us reuse the original transaction data and build
# the three clean financial source systems.
from build_sources import (
    load_inputs,
    build_gateway,
    build_ledger,
    build_settlement
)


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

# Folder where our input and output files are stored.
RAW = Path("data/raw")

# Random number generator.
# Seed 7 makes our random selections repeatable when we run
# this script again with the same input data.
rng = np.random.default_rng(7)

# Number of transactions to affect for EACH error type.
# We have 6 error types, so we intend to label 6 * 120 = 720
# different transactions as broken.
N_EACH = 120


# ============================================================
# 2. LOAD ORIGINAL DATA AND BUILD CLEAN SOURCE SYSTEMS
# ============================================================

# Read the original transaction data and merchant information.
# truth contains 20,000 original transactions.
# merchants contains 50 merchants and their fee rates.
truth, merchants = load_inputs()

# Create clean Gateway records.
# Gateway includes both APPROVED and DECLINED transactions.
gateway = build_gateway(truth)

# Create clean Ledger records.
# Ledger includes only APPROVED transactions.
ledger = build_ledger(truth)

# Create clean Settlement records.
# Settlement includes only APPROVED transactions and calculates
# processing fees and net settlement amounts.
settlement = build_settlement(truth, merchants)


# ============================================================
# 3. SELECT TRANSACTIONS FOR EACH ERROR TYPE
# ============================================================

# We want different approved transactions for the first five
# error types. This prevents one transaction from receiving
# multiple artificial errors.

# Select only transaction IDs whose original status is APPROVED.
approved_ids = truth.loc[
    truth["status"] == "APPROVED",
    "txn_id"
].to_numpy()

# Randomly shuffle the approved transaction IDs.
# This changes their order without changing the IDs themselves.
shuffled = rng.permutation(approved_ids)

# Take five separate groups of 120 transaction IDs.
# Each group will be used for a different error type.

# Group 1: transactions that will be missing from Settlement.
ids_missing_settlement = shuffled[0 * N_EACH:1 * N_EACH]

# Group 2: transactions that will be missing from Ledger.
ids_missing_ledger = shuffled[1 * N_EACH:2 * N_EACH]

# Group 3: transactions that will be posted twice in Ledger.
ids_duplicate = shuffled[2 * N_EACH:3 * N_EACH]

# Group 4: transactions whose Ledger amounts will be changed.
ids_amount = shuffled[3 * N_EACH:4 * N_EACH]

# Group 5: transactions whose Settlement dates will be delayed.
ids_timing = shuffled[4 * N_EACH:5 * N_EACH]


# STATUS_MISMATCH is different.
# We need transactions that were originally DECLINED,
# because the error we want to simulate is a declined payment
# incorrectly appearing in the Ledger.

declined_ids = truth.loc[
    truth["status"] == "DECLINED",
    "txn_id"
].to_numpy()

# Randomly select 120 declined transactions.
# replace=False means the same transaction cannot be selected twice.
ids_status = rng.choice(
    declined_ids,
    size=N_EACH,
    replace=False
)


# ============================================================
# 4. ERROR TYPE 1: MISSING_IN_SETTLEMENT
# ============================================================

# Business situation:
# A transaction exists in Gateway and Ledger,
# but the corresponding record is missing from Settlement.

# Find Settlement rows whose gateway_ref matches one of the
# selected transaction IDs.
#
# isin() checks whether each value is present in our selected IDs.
#
# ~ means NOT.
# Therefore, ~isin() keeps rows whose IDs are NOT in our selected
# group, effectively removing the selected transactions.

settlement = settlement[
    ~settlement["gateway_ref"].isin(ids_missing_settlement)
]


# ============================================================
# 5. ERROR TYPE 2: MISSING_IN_LEDGER
# ============================================================

# Business situation:
# A transaction exists in Gateway and Settlement,
# but its financial posting is missing from Ledger.

# Find Ledger rows whose external_ref matches the selected IDs.
# The ~ operator keeps all rows that do NOT match those IDs.
# The selected 120 Ledger records are therefore removed.

ledger = ledger[
    ~ledger["external_ref"].isin(ids_missing_ledger)
]


# ============================================================
# 6. ERROR TYPE 3: DUPLICATE_POSTING
# ============================================================

# Business situation:
# The same financial transaction gets posted twice in Ledger.
#
# This can happen due to processing or retry problems.

# Find the Ledger records belonging to the selected transactions.
#
# .copy() creates an independent copy of those rows.
# This allows us to change their ledger references without
# modifying the original selected rows.

dup = ledger[
    ledger["external_ref"].isin(ids_duplicate)
].copy()

# Give the copied records new, unique internal Ledger references.
# Example: L9000001, L9000002, L9000003.
#
# The external_ref remains unchanged.
# This is important because both Ledger rows should point
# to the same original transaction.

dup["ledger_ref"] = [
    f"L9{i:06d}"
    for i in range(1, len(dup) + 1)
]

# Add the copied records back to the Ledger.
# Now each selected transaction has two Ledger postings.
#
# ignore_index=True creates a fresh row index after combining.
ledger = pd.concat(
    [ledger, dup],
    ignore_index=True
)


# ============================================================
# 7. ERROR TYPE 4: AMOUNT_MISMATCH
# ============================================================

# Business situation:
# The amount recorded in Ledger is different from the amount
# recorded in Gateway.

# Create a Boolean mask.
# True means the Ledger row belongs to one of our selected
# amount-mismatch transactions.
# False means it does not.

mask = ledger["external_ref"].isin(ids_amount)

# Randomly choose a multiplier for each selected Ledger row.
#
# 0.90 means reduce the amount by 10%.
# 0.95 means reduce the amount by 5%.
# 1.05 means increase the amount by 5%.
# 1.10 means increase the amount by 10%.
#
# mask.sum() counts how many rows were selected.

factor = rng.choice(
    [0.90, 0.95, 1.05, 1.10],
    size=mask.sum()
)

# Change only the selected Ledger amounts.
# Multiply each original amount by its selected factor.
# round(2) keeps the result to two decimal places.
#
# All other Ledger records remain unchanged.

ledger.loc[mask, "posted_amount"] = (
    ledger.loc[mask, "posted_amount"] * factor
).round(2)


# ============================================================
# 8. ERROR TYPE 5: TIMING_BREAK
# ============================================================

# Business situation:
# Settlement should normally happen on T+1:
# one day after the original transaction date.
#
# We deliberately delay selected settlements by 3 to 6 days
# instead of settling them on the expected date.

# Identify the selected Settlement records.
mask = settlement["gateway_ref"].isin(ids_timing)

# Extract the selected settlement dates.
#
# astype(str) converts the date values into strings.
# format="%Y%m%d" tells Pandas how to interpret those strings.
# pd.to_datetime() converts them into actual date values.

base = pd.to_datetime(
    settlement.loc[mask, "settled_on"].astype(str),
    format="%Y%m%d"
)

# Generate random delays of 3, 4, 5, or 6 days.
#
# Important: rng.integers(3, 7) includes 3 but excludes 7.
# Therefore, possible results are 3, 4, 5, and 6.

days = rng.integers(
    3,
    7,
    size=mask.sum()
)

# Add the randomly generated delays to the original
# settlement dates.
#
# pd.to_timedelta() converts the day numbers into durations.
# dt.strftime() converts the updated dates back into YYYYMMDD.
#
# Only the selected Settlement records are changed.

settlement.loc[mask, "settled_on"] = (
    base + pd.to_timedelta(days, unit="D")
).dt.strftime("%Y%m%d")


# ============================================================
# 9. ERROR TYPE 6: STATUS_MISMATCH
# ============================================================

# Business situation:
# A payment was DECLINED in Gateway but incorrectly appears
# as a financial posting in Ledger.
#
# We create fake Ledger records for selected declined payments.
# These records are sometimes called "ghost" postings.

# Find the original truth records for the selected declined IDs.
d = truth[
    truth["txn_id"].isin(ids_status)
]

# Create a new DataFrame containing fake Ledger records.
ghost = pd.DataFrame({

    # Generate new internal Ledger references.
    # Example: L8000001, L8000002, L8000003.
    "ledger_ref": [
        f"L8{i:06d}"
        for i in range(1, len(d) + 1)
    ],

    # Keep the original transaction ID.
    # This allows us to connect the fake Ledger record
    # to the declined Gateway transaction.
    "external_ref": d["txn_id"].to_numpy(),

    # Copy the original account ID.
    "acct": d["account_id"].to_numpy(),

    # Copy the original transaction amount.
    "posted_amount": d["amount"].to_numpy(),

    # Convert the original transaction timestamp into
    # the Ledger's posting-date format: DD/MM/YYYY.
    "posting_date": d["txn_ts"].dt.strftime(
        "%d/%m/%Y"
    ).to_numpy(),
})

# Add the fake Ledger records to the existing Ledger.
#
# Now declined payments incorrectly appear in Ledger.
ledger = pd.concat(
    [ledger, ghost],
    ignore_index=True
)


# ============================================================
# 10. CREATE THE ERROR LABEL FILE
# ============================================================

# We create a separate table that tells us which transaction
# received which artificial error.
#
# Think of this as an ANSWER KEY.
#
# Later, we can use these labels to train and evaluate
# a machine-learning model that predicts the break type.

labels = pd.concat([

    # Label the 120 transactions missing from Settlement.
    pd.DataFrame({
        "txn_id": ids_missing_settlement,
        "break_type": "MISSING_IN_SETTLEMENT"
    }),

    # Label the 120 transactions missing from Ledger.
    pd.DataFrame({
        "txn_id": ids_missing_ledger,
        "break_type": "MISSING_IN_LEDGER"
    }),

    # Label the 120 transactions with duplicate Ledger postings.
    pd.DataFrame({
        "txn_id": ids_duplicate,
        "break_type": "DUPLICATE_POSTING"
    }),

    # Label the 120 transactions with different amounts.
    pd.DataFrame({
        "txn_id": ids_amount,
        "break_type": "AMOUNT_MISMATCH"
    }),

    # Label the 120 transactions with delayed Settlement.
    pd.DataFrame({
        "txn_id": ids_timing,
        "break_type": "TIMING_BREAK"
    }),

    # Label the 120 declined transactions incorrectly posted
    # in the Ledger.
    pd.DataFrame({
        "txn_id": ids_status,
        "break_type": "STATUS_MISMATCH"
    }),

], ignore_index=True)


# ============================================================
# 11. SAVE THE MODIFIED SOURCE FILES AND LABELS
# ============================================================

# Save Gateway as JSON Lines.
# Each line is one JSON transaction record.
# orient="records" stores each row as an object.
# lines=True puts each record on a separate line.
gateway.to_json(
    RAW / "gateway.jsonl",
    orient="records",
    lines=True
)

# Save the modified Ledger as CSV.
# index=False prevents Pandas from adding an extra index column.
ledger.to_csv(
    RAW / "ledger.csv",
    index=False
)

# Save the modified Settlement as CSV.
settlement.to_csv(
    RAW / "settlement.csv",
    index=False
)

# Save the answer key for the six error types.
labels.to_csv(
    RAW / "break_labels.csv",
    index=False
)


# ============================================================
# 12. PRINT SUMMARY AND CHECK THE RESULTS
# ============================================================

# Count how many approved transactions existed originally.
n_approved = len(approved_ids)

# Display the final row counts in each source system.
print("gateway rows:   ", len(gateway), "(expected 20000)")

# Ledger calculation:
# Start with 19,019 approved records.
# Remove 120 missing records.
# Add 120 duplicate records.
# Add 120 ghost records for declined payments.
# Expected: 19,019 + 120 = 19,139.

print(
    "ledger rows:    ",
    len(ledger),
    "(expected",
    n_approved + N_EACH,
    ")"
)

# Settlement calculation:
# Start with 19,019 approved records.
# Remove 120 missing settlement records.
# Expected: 18,899.

print(
    "settlement rows:",
    len(settlement),
    "(expected",
    n_approved - N_EACH,
    ")"
)

# Display how many labels were created for each error type.
print("\nLabels:\n", labels["break_type"].value_counts())

# Display the total number of broken transactions.
print(
    "\nTotal broken transactions:",
    len(labels),
    "of",
    len(truth)
)
