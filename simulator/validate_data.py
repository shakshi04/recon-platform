
import pandas as pd
from pathlib import Path


# ============================================================
# 1. LOAD THE DATA FILES
# ============================================================

RAW = Path("data/raw")

truth = pd.read_csv(RAW / "truth.csv")
gateway = pd.read_json(RAW / "gateway.jsonl", lines=True)
ledger = pd.read_csv(RAW / "ledger.csv")
settlement = pd.read_csv(RAW / "settlement.csv")
labels = pd.read_csv(RAW / "break_labels.csv")


# ============================================================
# 2. VALIDATION HELPER
# ============================================================

results = []

def check(description, condition):
    condition = bool(condition)
    results.append(condition)

    status = "PASS" if condition else "FAIL"
    print(f"{status}: {description}")


print("\n========== BASIC DATA VALIDATION ==========")

check("Truth has 20,000 transactions", len(truth) == 20000)
check("Gateway has 20,000 transactions", len(gateway) == 20000)
check("Truth transaction IDs are unique",
      truth["txn_id"].is_unique)
check("All gateway customer IDs are present",
      gateway["customer_id"].notna().all())
check("All ledger customer IDs are present",
      ledger["customer_id"].notna().all())
check("All settlement customer IDs are present",
      settlement["customer_id"].notna().all())


# ============================================================
# 3. VALIDATE THE BREAK LABELS
# ============================================================

print("\n========== BREAK LABEL VALIDATION ==========")

expected_types = [
    "MISSING_IN_SETTLEMENT",
    "MISSING_IN_LEDGER",
    "DUPLICATE_POSTING",
    "AMOUNT_MISMATCH",
    "TIMING_BREAK",
    "STATUS_MISMATCH"
]

check("There are exactly 720 break labels", len(labels) == 720)
check("Every labelled transaction is unique",
      labels["txn_id"].is_unique)

for break_type in expected_types:
    count = (labels["break_type"] == break_type).sum()
    check(f"{break_type}: exactly 120 labels", count == 120)


# ============================================================
# 4. PREPARE TRANSACTION LOOKUPS
# ============================================================

truth_lookup = truth.set_index("txn_id")

gateway_ids = set(gateway["txn_id"])
ledger_ids = set(ledger["external_ref"])
settlement_ids = set(settlement["gateway_ref"])

break_groups = {
    name: set(labels.loc[
        labels["break_type"] == name, "txn_id"
    ])
    for name in expected_types
}


# ============================================================
# 5. CHECK EACH RECONCILIATION BREAK
# ============================================================

print("\n========== RECONCILIATION BREAK VALIDATION ==========")


# A. Missing in settlement
missing_settlement = break_groups["MISSING_IN_SETTLEMENT"]

check(
    "Missing settlement transactions are absent from settlement",
    missing_settlement.isdisjoint(settlement_ids)
)

check(
    "Missing settlement transactions exist in gateway and ledger",
    missing_settlement.issubset(gateway_ids)
    and missing_settlement.issubset(ledger_ids)
)


# B. Missing in ledger
missing_ledger = break_groups["MISSING_IN_LEDGER"]

check(
    "Missing ledger transactions are absent from ledger",
    missing_ledger.isdisjoint(ledger_ids)
)

check(
    "Missing ledger transactions exist in gateway and settlement",
    missing_ledger.issubset(gateway_ids)
    and missing_ledger.issubset(settlement_ids)
)


# C. Duplicate postings
duplicate_ids = break_groups["DUPLICATE_POSTING"]

ledger_counts = ledger.groupby("external_ref").size()

check(
    "Duplicate posting transactions have exactly 2 ledger rows",
    all(ledger_counts.get(txn_id, 0) == 2
        for txn_id in duplicate_ids)
)


# D. Amount mismatches
amount_ids = break_groups["AMOUNT_MISMATCH"]

amount_mismatch_results = []

for txn_id in amount_ids:
    actual_amount = float(
        truth_lookup.loc[txn_id, "amount"]
    )

    posted = ledger.loc[
        ledger["external_ref"] == txn_id, "posted_amount"
    ]

    amount_mismatch_results.append(
        len(posted) == 1
        and float(posted.iloc[0]) != actual_amount
    )

check(
    "Amount mismatch transactions have incorrect ledger amounts",
    all(amount_mismatch_results)
)


# E. Timing breaks
timing_ids = break_groups["TIMING_BREAK"]

timing_results = []

truth_dates = pd.to_datetime(truth_lookup["txn_ts"])

for txn_id in timing_ids:
    transaction_date = truth_dates.loc[txn_id]
    expected_date = (
        transaction_date + pd.Timedelta(days=1)
    ).strftime("%Y%m%d")

    actual_dates = settlement.loc[
        settlement["gateway_ref"] == txn_id, "settled_on"
    ]

    timing_results.append(
        len(actual_dates) == 1
        and str(actual_dates.iloc[0]) != expected_date
    )

check(
    "Timing break transactions have incorrect settlement dates",
    all(timing_results)
)


# F. Status mismatches
status_ids = break_groups["STATUS_MISMATCH"]

status_results = []

for txn_id in status_ids:
    original_status = truth_lookup.loc[txn_id, "status"]

    status_results.append(
        original_status == "DECLINED"
        and txn_id in ledger_ids
    )

check(
    "Status mismatch transactions are declined but appear in ledger",
    all(status_results)
)


# ============================================================
# 6. FINAL RESULT
# ============================================================

print("\n========== FINAL VALIDATION RESULT ==========")

passed = sum(results)
total = len(results)

print(f"Checks passed: {passed}/{total}")

if all(results):
    print("\nSUCCESS: ALL VALIDATION CHECKS PASSED!")
else:
    print("\nWARNING: SOME VALIDATION CHECKS FAILED.")
    print("We will investigate the failed checks before continuing.")
