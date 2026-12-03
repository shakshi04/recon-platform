
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Random seed ensures that the same random data is generated
# every time we run this script.
# This makes our simulator reproducible.
SEED = 42

# Number of financial transactions we want to generate.
N_TXN = 20000

# Number of unique customer accounts in our simulated data.
N_ACCOUNTS = 2000

# Number of fictional merchants.
N_MERCHANTS = 50

# Starting date for our simulated transactions.
START = pd.Timestamp("2026-10-01")

# Generate transactions across a 30-day period.
DAYS = 30


# Create one random-number generator using our seed.
# We will reuse it whenever we need random values.
rng = np.random.default_rng(SEED)


# ============================================================
# 2. GENERATE MERCHANT MASTER DATA
# ============================================================

def make_merchants() -> pd.DataFrame:
    """
    Creates a merchant master table.

    Each merchant receives:
    - A unique merchant ID.
    - A randomly assigned transaction processing fee rate.

    We need merchant fee rates later to calculate expected
    settlement amounts and identify incorrect fee deductions.
    """

    return pd.DataFrame({

        # Generate merchant IDs such as M0001, M0002, ..., M0050.
        "merchant_id": [
            f"M{i:04d}" for i in range(1, N_MERCHANTS + 1)
        ],

        # Randomly assign a processing fee rate to each merchant.
        # For example, 0.02 represents a 2% processing fee.
        "fee_rate": rng.choice(
            [0.015, 0.02, 0.025, 0.029],
            size=N_MERCHANTS
        ),
    })


# ============================================================
# 3. GENERATE GROUND-TRUTH TRANSACTIONS
# ============================================================

def make_truth(merchants: pd.DataFrame) -> pd.DataFrame:
    """
    Creates the original, correct financial transaction dataset.

    This dataset represents what actually happened before
    records are copied into the gateway, ledger and settlement
    systems.

    We will use it as our reference when identifying
    discrepancies later.
    """

    # Generate a random number of seconds for each transaction
    # within the 30-day simulation period.
    # There are 86,400 seconds in one day.
    seconds = rng.integers(
        0,
        DAYS * 86400,
        size=N_TXN
    )

    # Generate realistic-looking transaction amounts.
    # Lognormal distribution produces many smaller transactions
    # and fewer larger transactions.
    # np.clip keeps amounts between $1 and $5,000.
    amounts = np.clip(
        rng.lognormal(mean=3.5, sigma=1.0, size=N_TXN),
        1,
        5000
    )

    # Build the ground-truth transaction table.
    truth = pd.DataFrame({

        # Generate a unique ID for every original transaction.
        # Example: T0000001, T0000002, T0000003.
        "txn_id": [
            f"T{i:07d}" for i in range(1, N_TXN + 1)
        ],

        # Randomly assign each transaction to one of 2,000 accounts.
        # Example: A00001, A00002.
        "account_id": [
            f"A{n:05d}"
            for n in rng.integers(
                1,
                N_ACCOUNTS + 1,
                size=N_TXN
            )
        ],

        # Randomly assign a merchant to each transaction.
        # The merchant IDs come from our merchant master table.
        "merchant_id": rng.choice(
            merchants["merchant_id"],
            size=N_TXN
        ),

        # Store the transaction amount rounded to two decimal places.
        "amount": np.round(amounts, 2),

        # All simulated transactions use Canadian dollars.
        "currency": "CAD",

        # Convert the random seconds into transaction timestamps.
        # Each timestamp falls within our 30-day period.
        "txn_ts": START + pd.to_timedelta(
            seconds,
            unit="s"
        ),

        # Assign transaction statuses:
        # 95% APPROVED and 5% DECLINED.
        # Declined transactions will help us test status mismatches.
        "status": rng.choice(
            ["APPROVED", "DECLINED"],
            size=N_TXN,
            p=[0.95, 0.05]
        ),
    })

    # Sort transactions chronologically and reset row numbers.
    return truth.sort_values(
        "txn_ts"
    ).reset_index(drop=True)


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

# This block runs only when we execute this Python file directly.
# It will not automatically run if another Python file imports it.
if __name__ == "__main__":

    # Define the folder where generated CSV files will be stored.
    # The folder is relative to our project root.
    out = Path("data/raw")

    # Create the output folder if it does not already exist.
    # parents=True also creates missing parent folders.
    # exist_ok=True prevents an error if the folder already exists.
    out.mkdir(parents=True, exist_ok=True)

    # Generate the merchant master dataset.
    merchants = make_merchants()

    # Generate the original transactions using merchant information.
    truth = make_truth(merchants)

    # Save merchant information as a CSV file.
    # index=False prevents Pandas from adding an extra row-number column.
    merchants.to_csv(
        out / "merchants.csv",
        index=False
    )

    # Save ground-truth transactions as a CSV file.
    truth.to_csv(
        out / "truth.csv",
        index=False
    )

    # Display the first five transactions as a preview.
    print("GROUND-TRUTH TRANSACTION PREVIEW:")
    print(truth.head())

    # Display the total number of generated transactions.
    print("\nTotal transactions:", len(truth))

    # Display how many transactions were approved and declined.
    print("\nTransaction status counts:")
    print(truth["status"].value_counts())

    # Display minimum, median and maximum transaction amounts.
    print("\nTransaction amount statistics:")
    print("Minimum:", truth["amount"].min())
    print("Median:", truth["amount"].median())
    print("Maximum:", truth["amount"].max())

    # Confirm where the generated files have been saved.
    print("\nFiles generated successfully:")
    print(out / "truth.csv")
    print(out / "merchants.csv")
