"""
01_data_cleaning.py
--------------------
ROLE: Krish (Data Collection, Cleaning & EDA)

This script takes the raw transaction data and cleans it so it's ready
for analysis. Real-world data always has problems -- missing values,
duplicate rows, returns (negative quantities), etc. We fix all of that here.

INPUT  : data/online_retail.csv        (raw data)
OUTPUT : output/cleaned_data.csv       (clean data, ready for next step)
"""

import pandas as pd

print("Step 1: Loading raw data...")
df = pd.read_csv("data/online_retail.csv")
print(f"  Raw rows loaded: {len(df)}")

# ---- 1. Remove rows with missing CustomerID ----
# We can't assign a transaction to a segment if we don't know who the customer is.
before = len(df)
df = df.dropna(subset=["CustomerID"])
print(f"Step 2: Removed {before - len(df)} rows with missing CustomerID")

# ---- 2. Remove duplicate rows ----
before = len(df)
df = df.drop_duplicates()
print(f"Step 3: Removed {before - len(df)} duplicate rows")

# ---- 3. Remove returns / cancellations (negative quantity or price) ----
# A negative quantity means the customer returned an item -- not a real purchase.
before = len(df)
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
print(f"Step 4: Removed {before - len(df)} rows with negative/zero quantity or price")

# ---- 4. Fix data types ----
df["CustomerID"] = df["CustomerID"].astype(int)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
print("Step 5: Fixed CustomerID (int) and InvoiceDate (datetime) types")

# ---- 5. Create a TotalPrice column (Quantity x UnitPrice) ----
# This is the actual amount spent on that line item -- needed for RFM later.
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
print("Step 6: Added TotalPrice column (Quantity x UnitPrice)")

# ---- Save cleaned data ----
df.to_csv("output/cleaned_data.csv", index=False)

print("\n✅ Cleaning complete!")
print(f"Final row count      : {len(df)}")
print(f"Unique customers      : {df['CustomerID'].nunique()}")
print(f"Date range            : {df['InvoiceDate'].min().date()} to {df['InvoiceDate'].max().date()}")
print("Saved to: output/cleaned_data.csv")
