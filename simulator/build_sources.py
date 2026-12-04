
# ============================================================
# BUILD THREE SIMULATED FINANCIAL SOURCE SYSTEMS
# ============================================================
#
# INPUT FILES:
# 1. truth.csv     - Original transaction information
# 2. merchants.csv - Merchant information and fee rates
#
# OUTPUT FILES:
# 1. gateway.jsonl  - Payment gateway records
# 2. ledger.csv     - Core ledger records
# 3. settlement.csv - Settlement records
#
# IMPORTANT:
# At this stage, we are NOT introducing any errors.
# All three systems are generated from the original truth data.
# ============================================================


# Import Pandas to read CSV files and create data tables.
import pandas as pd

# Import Path to work with file and folder locations.
from pathlib import Path


# Define the folder containing our input and output files.
RAW = Path("data/raw")


# ============================================================
# FUNCTION 1: LOAD ORIGINAL INPUT FILES
# ============================================================

def load_inputs():
    """
    Read the original transaction data and merchant information.

    Returns:
        truth: Original transaction table.
        merchants: Merchant information table.
    """

    # Read the original transaction data.
    # parse_dates converts txn_ts into a proper date/time value.
    truth = pd.read_csv(
        RAW / "truth.csv",
        parse_dates=["txn_ts"]
    )

    # Read merchant information and their fee rates.
    merchants = pd.read_csv(
        RAW / "merchants.csv"
    )

    # Return both tables for use by the other functions.
    return truth, merchants


# ============================================================
# FUNCTION 2: BUILD PAYMENT GATEWAY RECORDS
# ============================================================

def build_gateway(truth: pd.DataFrame) -> pd.DataFrame:
    """
    Create payment gateway records from the original transactions.

    The gateway records ALL transactions:
    - APPROVED transactions
    - DECLINED transactions
    """

    # Create a new table using the original transaction data.
    gateway = pd.DataFrame({

        # Keep the original transaction ID.
        "txn_id": truth["txn_id"],

        # Rename txn_ts to event_time.
        # Convert the timestamp into a gateway-style format.
        "event_time": truth["txn_ts"].dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),

        # Copy the transaction amount.
        "amount": truth["amount"],

        # Copy the currency.
        "currency": truth["currency"],

        # Copy the merchant ID.
        "merchant_id": truth["merchant_id"],

        # Copy the customer account ID.
        "account_id": truth["account_id"],

        # Keep the transaction status.
        "status": truth["status"],
    })

    # Return the completed gateway table.
    return gateway


# ============================================================
# FUNCTION 3: BUILD CORE LEDGER RECORDS
# ============================================================

def build_ledger(truth: pd.DataFrame) -> pd.DataFrame:
    """
    Create core ledger records from the original transactions.

    The ledger contains only APPROVED transactions.
    Declined transactions are excluded.
    """

    # Filter the original transactions.
    # Keep only rows where status is APPROVED.
    approved = truth[
        truth["status"] == "APPROVED"
    ].reset_index(drop=True)

    # Create a new ledger table.
    ledger = pd.DataFrame({

        # Generate a unique internal ledger reference.
        # Example: L0000001, L0000002, L0000003.
        "ledger_ref": [
            f"L{i:07d}" for i in range(1, len(approved) + 1)
        ],

        # Keep the original transaction ID as an external reference.
        # This connects the ledger record to the gateway record.
        "external_ref": approved["txn_id"],

        # Rename account_id to acct.
        "acct": approved["account_id"],

        # Rename amount to posted_amount.
        "posted_amount": approved["amount"],

        # Convert the transaction date into DD/MM/YYYY format.
        "posting_date": approved["txn_ts"].dt.strftime("%d/%m/%Y"),
    })

    # Return the completed ledger table.
    return ledger


# ============================================================
# FUNCTION 4: BUILD SETTLEMENT RECORDS
# ============================================================

def build_settlement(
    truth: pd.DataFrame,
    merchants: pd.DataFrame
) -> pd.DataFrame:
    """
    Create settlement records from approved transactions.

    Settlement means the merchant receives the transaction
    amount after the payment processing fee is deducted.

    Example:
        Transaction amount = $100
        Merchant fee rate  = 2%
        Processing fee     = $2
        Net settlement     = $98

    In our simulation, settlement happens on T+1,
    meaning one day after the transaction date.
    """

    # Keep only approved transactions.
    # Declined payments are not settled.
    approved = truth[
        truth["status"] == "APPROVED"
    ]

    # Join approved transactions with merchant information.
    # We use merchant_id because both tables contain this column.
    #
    # This adds the merchant's fee_rate to each transaction.
    approved = approved.merge(
        merchants,
        on="merchant_id",
        how="inner"
    )

    # Reset the row numbering after filtering and joining.
    approved = approved.reset_index(drop=True)

    # Calculate the processing fee for each transaction.
    #
    # Example:
    # Amount = $100
    # Fee rate = 0.02 (2%)
    # Fee = $100 * 0.02 = $2
    #
    # round(2) keeps the fee to two decimal places.
    fee = (
        approved["amount"] * approved["fee_rate"]
    ).round(2)

    # Calculate the settlement date.
    #
    # dt.normalize() removes the time and keeps the date.
    # Timedelta(days=1) adds one day.
    #
    # Example:
    # Transaction date = 2026-10-01
    # Settlement date  = 2026-10-02
    settle_date = (
        approved["txn_ts"].dt.normalize()
        + pd.Timedelta(days=1)
    )

    # Create the settlement table.
    settlement = pd.DataFrame({

        # Generate an internal settlement reference.
        # Example: S0000001, S0000002, S0000003.
        "settlement_ref": [
            f"S{i:07d}" for i in range(1, len(approved) + 1)
        ],

        # Keep the original transaction ID.
        # This connects the settlement record to the gateway.
        "gateway_ref": approved["txn_id"],

        # Store the merchant ID.
        "merchant": approved["merchant_id"],

        # Store the original transaction amount before fees.
        "gross_amount": approved["amount"],

        # Store the calculated processing fee.
        "fee": fee,

        # Calculate the amount received after deducting fees.
        # Net amount = Gross amount - Fee.
        "net_amount": (
            approved["amount"] - fee
        ).round(2),

        # Convert the settlement date into YYYYMMDD format.
        # Example: 20261002.
        "settled_on": settle_date.dt.strftime("%Y%m%d"),
    })

    # Return the completed settlement table.
    return settlement


# ============================================================
# MAIN PROGRAM: RUN ALL FUNCTIONS AND SAVE THE FILES
# ============================================================

if __name__ == "__main__":

    # STEP 1: Load the original transaction and merchant data.
    truth, merchants = load_inputs()

    # STEP 2: Build the payment gateway records.
    gateway = build_gateway(truth)

    # STEP 3: Build the core ledger records.
    ledger = build_ledger(truth)

    # STEP 4: Build the settlement records.
    settlement = build_settlement(truth, merchants)

    # --------------------------------------------------------
    # SAVE ALL THREE OUTPUT FILES
    # --------------------------------------------------------

    # Save gateway records as JSON Lines.
    # Each line represents one transaction.
    gateway.to_json(
        RAW / "gateway.jsonl",
        orient="records",
        lines=True
    )

    # Save ledger records as CSV.
    # index=False prevents Pandas from adding an extra index column.
    ledger.to_csv(
        RAW / "ledger.csv",
        index=False
    )

    # Save settlement records as CSV.
    settlement.to_csv(
        RAW / "settlement.csv",
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY ROW COUNTS
    # --------------------------------------------------------

    print("\n========== SOURCE SYSTEM ROW COUNTS ==========")

    print("Gateway rows:   ", len(gateway))
    print("Ledger rows:    ", len(ledger))
    print("Settlement rows:", len(settlement))

    # --------------------------------------------------------
    # DISPLAY SAMPLE RECORDS
    # --------------------------------------------------------

    print("\n========== GATEWAY SAMPLE ==========")
    print(gateway.head(3))

    print("\n========== LEDGER SAMPLE ==========")
    print(ledger.head(3))

    print("\n========== SETTLEMENT SAMPLE ==========")
    print(settlement.head(3))

    print("\nAll three source files have been created successfully.")
