"""
02_eda.py
---------
ROLE: Krish (Exploratory Data Analysis)

This script explores the cleaned data to understand purchase patterns
BEFORE we do any segmentation. This is a standard step in any data
analytics project -- look at your data first, then model it.

INPUT  : output/cleaned_data.csv
OUTPUT : output/eda_charts.png   (4 charts in one image)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("output/cleaned_data.csv", parse_dates=["InvoiceDate"])

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Monthly revenue trend
monthly_revenue = df.set_index("InvoiceDate").resample("ME")["TotalPrice"].sum()
axes[0, 0].plot(monthly_revenue.index, monthly_revenue.values, marker="o", color="#2b6cb0")
axes[0, 0].set_title("Monthly Revenue Trend")
axes[0, 0].set_ylabel("Revenue")
axes[0, 0].tick_params(axis="x", rotation=45)

# 2. Top 5 countries by number of orders
top_countries = df["Country"].value_counts().head(5)
axes[0, 1].bar(top_countries.index, top_countries.values, color="#38a169")
axes[0, 1].set_title("Top 5 Countries by Order Count")
axes[0, 1].tick_params(axis="x", rotation=30)

# 3. Distribution of order value (per line item)
axes[1, 0].hist(df["TotalPrice"], bins=40, color="#dd6b20")
axes[1, 0].set_title("Distribution of Order Value")
axes[1, 0].set_xlabel("Total Price per line item")
axes[1, 0].set_xlim(0, df["TotalPrice"].quantile(0.98))  # trim extreme outliers for readability

# 4. Number of orders per customer (distribution)
orders_per_customer = df.groupby("CustomerID")["InvoiceNo"].nunique()
axes[1, 1].hist(orders_per_customer, bins=25, color="#805ad5")
axes[1, 1].set_title("Number of Orders per Customer")
axes[1, 1].set_xlabel("Order count")

plt.tight_layout()
plt.savefig("output/eda_charts.png", dpi=150)

print("✅ EDA complete!")
print(f"Total unique customers        : {df['CustomerID'].nunique()}")
print(f"Total revenue                 : {df['TotalPrice'].sum():,.2f}")
print(f"Average order value           : {df['TotalPrice'].mean():.2f}")
print(f"Busiest month (by revenue)    : {monthly_revenue.idxmax().strftime('%B %Y')}")
print("Charts saved to: output/eda_charts.png")
