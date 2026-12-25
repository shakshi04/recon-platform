
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")


# ============================================================
# FUNCTION 1: LOAD AND VALIDATE INPUT FILES
# ============================================================

def load_inputs():

    truth = pd.read_csv(
        RAW / "truth.csv",
        parse_dates=["txn_ts"]
    )

    merchants = pd.read_csv(
        RAW / "merchants.csv"
    )

    # Check that all required transaction columns exist.
    required_truth_columns = {
        "txn_id",
        "account_id",
        "customer_id",
        "merchant_id",
        "amount",
        "currency",
        "txn_ts",
        "status"
    }

    missing_columns = required_truth_columns - set(truth.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in truth.csv: {missing_columns}"
        )

    # Check transaction IDs.
    if truth["txn_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs found.")

    # Check merchant IDs.
    if merchants["merchant_id"].duplicated().any():
        raise ValueError("Duplicate merchant IDs found.")

    if truth.empty or merchants.empty:
        raise ValueError("Input files cannot be empty.")

    # Every transaction must reference a known merchant.
    unknown_merchants = ~truth["merchant_id"].isin(
        merchants["merchant_id"]
    )

    if unknown_merchants.any():
        raise ValueError("Unknown merchant IDs found.")

    return truth, merchants


# ============================================================
# FUNCTION 2: BUILD PAYMENT GATEWAY RECORDS
# ============================================================

def build_gateway(truth: pd.DataFrame) -> pd.DataFrame:

    gateway = pd.DataFrame({

        "txn_id": truth["txn_id"],

        "event_time": truth["txn_ts"].dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),

        "amount": truth["amount"],

        "currency": truth["currency"],

        "merchant_id": truth["merchant_id"],

        "account_id": truth["account_id"],

        # New: connect each transaction to its customer.
        "customer_id": truth["customer_id"],

        "status": truth["status"],
    })

    return gateway


# ============================================================
# FUNCTION 3: BUILD CORE LEDGER RECORDS
# ============================================================

def build_ledger(truth: pd.DataFrame) -> pd.DataFrame:

    approved = truth[
        truth["status"] == "APPROVED"
    ].reset_index(drop=True)

    ledger = pd.DataFrame({

        "ledger_ref": [
            f"L{i:07d}"
            for i in range(1, len(approved) + 1)
        ],

        "external_ref": approved["txn_id"],

        "acct": approved["account_id"],

        # New: connect the ledger entry to its customer.
        "customer_id": approved["customer_id"],

        "posted_amount": approved["amount"],

        "posting_date": approved["txn_ts"].dt.strftime(
            "%d/%m/%Y"
        ),
    })

    return ledger


# ============================================================
# FUNCTION 4: BUILD SETTLEMENT RECORDS
# ============================================================

def build_settlement(
    truth: pd.DataFrame,
    merchants: pd.DataFrame
) -> pd.DataFrame:

    approved = truth[
        truth["status"] == "APPROVED"
    ].copy()

    # Add merchant fee information.
    approved = approved.merge(
        merchants,
        on="merchant_id",
        how="left",
        validate="many_to_one"
    )

    if approved["fee_rate"].isna().any():
        raise ValueError(
            "Some approved transactions have no merchant fee rate."
        )

    approved = approved.reset_index(drop=True)

    # Calculate processing fees.
    fee = (
        approved["amount"] * approved["fee_rate"]
    ).round(2)

    # Settlement occurs one day after the transaction date.
    settle_date = (
        approved["txn_ts"].dt.normalize()
        + pd.Timedelta(days=1)
    )

    settlement = pd.DataFrame({

        "settlement_ref": [
            f"S{i:07d}"
            for i in range(1, len(approved) + 1)
        ],

        "gateway_ref": approved["txn_id"],

        "merchant": approved["merchant_id"],

        # New: retain the customer link.
        "customer_id": approved["customer_id"],

        "gross_amount": approved["amount"],

        "fee": fee,

        "net_amount": (
            approved["amount"] - fee
        ).round(2),

        "settled_on": settle_date.dt.strftime("%Y%m%d"),
    })

    return settlement


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    truth, merchants = load_inputs()

    gateway = build_gateway(truth)

    ledger = build_ledger(truth)

    settlement = build_settlement(truth, merchants)

    # Save the three source files.
    gateway.to_json(
        RAW / "gateway.jsonl",
        orient="records",
        lines=True
    )

    ledger.to_csv(
        RAW / "ledger.csv",
        index=False
    )

    settlement.to_csv(
        RAW / "settlement.csv",
        index=False
    )

    # Display row counts.
    print("\n========== SOURCE SYSTEM ROW COUNTS ==========")

    print("Gateway rows:   ", len(gateway))
    print("Ledger rows:    ", len(ledger))
    print("Settlement rows:", len(settlement))

    # Confirm customer IDs are present.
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

    # Display sample records.
    print("\n========== GATEWAY SAMPLE ==========")
    print(gateway.head(3))

    print("\n========== LEDGER SAMPLE ==========")
    print(ledger.head(3))

    print("\n========== SETTLEMENT SAMPLE ==========")
    print(settlement.head(3))

    print("\nAll three source files have been created successfully.")
