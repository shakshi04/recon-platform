
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Random seed ensures reproducible synthetic data.
SEED = 42

# Number of financial transactions to generate.
N_TXN = 20000

# Number of fictional merchants.
N_MERCHANTS = 50

# Starting date for simulated transactions.
START = pd.Timestamp("2026-10-01")

# Generate transactions across a 30-day period.
DAYS = 30

# Reusable random-number generator.
rng = np.random.default_rng(SEED)

# Location of generated datasets.
RAW = Path("data/raw")


# ============================================================
# 2. GENERATE MERCHANT MASTER DATA
# ============================================================

def make_merchants() -> pd.DataFrame:
    """
    Creates a merchant master table.

    Each merchant receives:
    - A unique merchant ID.
    - A randomly assigned transaction processing fee rate.

    Merchant fee rates are used later to calculate
    expected settlement amounts.
    """

    return pd.DataFrame({

        # Generate merchant IDs: M0001, M0002, ..., M0050.
        "merchant_id": [
            f"M{i:04d}" for i in range(1, N_MERCHANTS + 1)
        ],

        # Randomly assign processing fee rates.
        "fee_rate": rng.choice(
            [0.015, 0.02, 0.025, 0.029],
            size=N_MERCHANTS
        ),
    })


# ============================================================
# 3. GENERATE GROUND-TRUTH TRANSACTIONS
# ============================================================

def make_truth(
    merchants: pd.DataFrame,
    accounts: pd.DataFrame
) -> pd.DataFrame:
    """
    Creates the original, correct financial transaction dataset.

    Every transaction is assigned to an existing bank account.

    The customer_id is inherited from that account's owner.

    This creates the relationship:

        Transaction -> Account -> Customer
    """

    # --------------------------------------------------------
    # 3.1 VALIDATE ACCOUNT DATA
    # --------------------------------------------------------

    required_columns = {"account_id", "customer_id"}

    missing_columns = required_columns - set(accounts.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required account columns: {missing_columns}"
        )

    if accounts.empty:
        raise ValueError("Account dataset is empty.")

    if accounts["account_id"].isna().any():
        raise ValueError("Account dataset contains missing account IDs.")

    if accounts["customer_id"].isna().any():
        raise ValueError("Account dataset contains missing customer IDs.")

    if accounts["account_id"].duplicated().any():
        raise ValueError("Duplicate account IDs found.")

    if merchants.empty:
        raise ValueError("Merchant dataset is empty.")

    if merchants["merchant_id"].isna().any():
        raise ValueError("Merchant dataset contains missing merchant IDs.")

    if merchants["merchant_id"].duplicated().any():
        raise ValueError("Duplicate merchant IDs found.")

    # --------------------------------------------------------
    # 3.2 GENERATE TRANSACTION TIMESTAMPS
    # --------------------------------------------------------

    # Generate random seconds within the 30-day period.
    # There are 86,400 seconds in one day.

    seconds = rng.integers(
        0,
        DAYS * 86400,
        size=N_TXN
    )

    transaction_timestamps = (
        START + pd.to_timedelta(seconds, unit="s")
    )

    # --------------------------------------------------------
    # 3.3 GENERATE TRANSACTION AMOUNTS
    # --------------------------------------------------------

    # Lognormal distribution generates many smaller transactions
    # and fewer larger transactions.

    amounts = np.clip(
        rng.lognormal(
            mean=3.5,
            sigma=1.0,
            size=N_TXN
        ),
        1,
        5000
    )

    amounts = np.round(amounts, 2)

    # --------------------------------------------------------
    # 3.4 ASSIGN EXISTING BANK ACCOUNTS TO TRANSACTIONS
    # --------------------------------------------------------

    # Randomly select account rows from our account dataset.
    #
    # replace=True allows one account to be used for
    # multiple transactions.
    #
    # We select complete rows so account_id and customer_id
    # always remain connected.

    selected_account_indices = rng.integers(
        0,
        len(accounts),
        size=N_TXN
    )

    selected_accounts = (
        accounts.iloc[selected_account_indices]
        .reset_index(drop=True)
    )

    transaction_account_ids = selected_accounts["account_id"]

    transaction_customer_ids = selected_accounts["customer_id"]

    # --------------------------------------------------------
    # 3.5 ASSIGN MERCHANTS
    # --------------------------------------------------------

    transaction_merchant_ids = rng.choice(
        merchants["merchant_id"].to_numpy(),
        size=N_TXN
    )

    # --------------------------------------------------------
    # 3.6 GENERATE TRANSACTION STATUSES
    # --------------------------------------------------------

    transaction_statuses = rng.choice(
        ["APPROVED", "DECLINED"],
        size=N_TXN,
        p=[0.95, 0.05]
    )

    # --------------------------------------------------------
    # 3.7 BUILD GROUND-TRUTH DATASET
    # --------------------------------------------------------

    truth = pd.DataFrame({

        # Unique transaction identifiers.
        "txn_id": [
            f"T{i:07d}" for i in range(1, N_TXN + 1)
        ],

        # Account selected from the account master dataset.
        "account_id": transaction_account_ids,

        # Customer who owns the selected account.
        "customer_id": transaction_customer_ids,

        # Merchant associated with the transaction.
        "merchant_id": transaction_merchant_ids,

        # Transaction amount rounded to two decimal places.
        "amount": amounts,

        # All transactions use Canadian dollars.
        "currency": "CAD",

        # Transaction timestamp.
        "txn_ts": transaction_timestamps,

        # Transaction approval status.
        "status": transaction_statuses,
    })

    # --------------------------------------------------------
    # 3.8 SORT TRANSACTIONS CHRONOLOGICALLY
    # --------------------------------------------------------

    return truth.sort_values(
        "txn_ts"
    ).reset_index(drop=True)


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    # Create the raw data directory if necessary.
    RAW.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 4.1 LOAD EXISTING ACCOUNT DATA
    # --------------------------------------------------------

    accounts_path = RAW / "accounts.csv"

    if not accounts_path.exists():
        raise FileNotFoundError(
            "accounts.csv not found. "
            "Run generate_accounts.py first."
        )

    accounts = pd.read_csv(accounts_path)

    print("Account dataset loaded successfully.")
    print("Total accounts:", len(accounts))

    # --------------------------------------------------------
    # 4.2 GENERATE MERCHANT DATA
    # --------------------------------------------------------

    merchants = make_merchants()

    # --------------------------------------------------------
    # 4.3 GENERATE GROUND-TRUTH TRANSACTIONS
    # --------------------------------------------------------

    truth = make_truth(
        merchants,
        accounts
    )

    # --------------------------------------------------------
    # 4.4 VALIDATE TRANSACTION RELATIONSHIPS
    # --------------------------------------------------------

    # Every transaction must reference an existing account.
    valid_accounts = truth["account_id"].isin(
        accounts["account_id"]
    ).all()

    # Every transaction must reference an existing customer.
    valid_customers = truth["customer_id"].isin(
        accounts["customer_id"]
    ).all()

    # Verify that each transaction's customer really owns
    # the account assigned to that transaction.

    ownership_check = truth.merge(
        accounts[["account_id", "customer_id"]],
        on="account_id",
        how="left",
        suffixes=("_transaction", "_account")
    )

    correct_ownership = (
        ownership_check["customer_id_transaction"]
        == ownership_check["customer_id_account"]
    ).all()

    if not valid_accounts:
        raise ValueError("Transactions contain unknown account IDs.")

    if not valid_customers:
        raise ValueError("Transactions contain unknown customer IDs.")

    if not correct_ownership:
        raise ValueError("Account and customer ownership mismatch found.")

    if truth["txn_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs found.")

    # --------------------------------------------------------
    # 4.5 SAVE GENERATED DATASETS
    # --------------------------------------------------------

    merchants.to_csv(
        RAW / "merchants.csv",
        index=False
    )

    truth.to_csv(
        RAW / "truth.csv",
        index=False
    )

    # --------------------------------------------------------
    # 4.6 DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nGROUND-TRUTH TRANSACTION PREVIEW:")
    print(truth.head())

    print("\nTotal transactions:", len(truth))

    print("\nUnique transaction IDs:", truth["txn_id"].nunique())

    print("\nUnique accounts used:", truth["account_id"].nunique())

    print("\nUnique customers used:", truth["customer_id"].nunique())

    print("\nTransaction status counts:")
    print(truth["status"].value_counts())

    print("\nTransaction amount statistics:")
    print("Minimum:", truth["amount"].min())
    print("Median:", truth["amount"].median())
    print("Maximum:", truth["amount"].max())

    print("\nRELATIONSHIP VALIDATION:")
    print("All account IDs valid:", valid_accounts)
    print("All customer IDs valid:", valid_customers)
    print("Account ownership correct:", correct_ownership)

    print("\nFiles generated successfully:")
    print(RAW / "truth.csv")
    print(RAW / "merchants.csv")
