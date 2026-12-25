
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

SEED = 202
N_ACCOUNTS = 2000

rng = np.random.default_rng(SEED)

RAW = Path("data/raw")


# ============================================================
# 2. LOAD CUSTOMER DATA
# ============================================================

customers_path = RAW / "customers.csv"

customers = pd.read_csv(customers_path)

if customers.empty:
    raise ValueError("Customer dataset is empty.")

if customers["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs found.")


# ============================================================
# 3. GENERATE ACCOUNT IDENTIFIERS
# ============================================================

account_ids = [
    f"A{i:05d}"
    for i in range(1, N_ACCOUNTS + 1)
]


# ============================================================
# 4. ASSIGN ACCOUNTS TO CUSTOMERS
# ============================================================

customer_weights = np.ones(len(customers))

# Business customers receive a higher chance of owning
# multiple accounts, but individual customers can also
# own multiple accounts.

customer_weights[
    customers["customer_type"].to_numpy() == "BUSINESS"
] = 2.5

customer_weights = customer_weights / customer_weights.sum()

account_owners = rng.choice(
    customers["customer_id"].to_numpy(),
    size=N_ACCOUNTS,
    replace=True,
    p=customer_weights
)


# ============================================================
# 5. GENERATE ACCOUNT TYPES
# ============================================================

account_types = rng.choice(
    ["CHEQUING", "SAVINGS", "BUSINESS"],
    size=N_ACCOUNTS,
    p=[0.55, 0.35, 0.10]
)


# ============================================================
# 6. GENERATE ACCOUNT STATUS
# ============================================================

account_statuses = rng.choice(
    ["ACTIVE", "DORMANT", "CLOSED"],
    size=N_ACCOUNTS,
    p=[0.88, 0.08, 0.04]
)


# ============================================================
# 7. GENERATE ACCOUNT OPENING DATES
# ============================================================

start_date = pd.Timestamp("2018-01-01")
end_date = pd.Timestamp("2026-09-30")

total_days = (end_date - start_date).days

account_opened = (
    start_date
    + pd.to_timedelta(
        rng.integers(0, total_days + 1, size=N_ACCOUNTS),
        unit="D"
    )
)


# ============================================================
# 8. GENERATE SYNTHETIC ACCOUNT BALANCES
# ============================================================

starting_balances = np.round(
    rng.lognormal(
        mean=np.log(2500),
        sigma=1.0,
        size=N_ACCOUNTS
    ),
    2
)


# ============================================================
# 9. BUILD ACCOUNT DATASET
# ============================================================

accounts = pd.DataFrame({
    "account_id": account_ids,
    "customer_id": account_owners,
    "account_type": account_types,
    "account_status": account_statuses,
    "account_opened": account_opened,
    "starting_balance": starting_balances,
    "currency": "CAD"
})


# ============================================================
# 10. VALIDATE CUSTOMER RELATIONSHIPS
# ============================================================

unknown_customers = accounts[
    ~accounts["customer_id"].isin(customers["customer_id"])
]

if not unknown_customers.empty:
    raise ValueError("Some accounts reference unknown customers.")

if accounts["account_id"].duplicated().any():
    raise ValueError("Duplicate account IDs found.")


# ============================================================
# 11. SAVE ACCOUNT DATASET
# ============================================================

output_path = RAW / "accounts.csv"

accounts.to_csv(output_path, index=False)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("Account dataset generated successfully!")

print(f"\nTotal accounts: {len(accounts)}")

print("\nAccount sample:")
print(accounts.head(10))

print("\nAccount type distribution:")
print(accounts["account_type"].value_counts())

print("\nAccount status distribution:")
print(accounts["account_status"].value_counts())

print("\nAccounts per customer:")
print(accounts.groupby("customer_id").size().describe())

print("\nCustomers with multiple accounts:")
print((accounts.groupby("customer_id").size() > 1).sum())

print("\nCustomers without accounts:")
print(
    len(customers)
    - accounts["customer_id"].nunique()
)

print(f"\nSaved to: {output_path}")
