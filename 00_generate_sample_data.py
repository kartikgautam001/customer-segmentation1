"""
00_generate_sample_data.py
---------------------------
This script creates a SAMPLE retail transactions dataset so you can run
the whole project immediately, without waiting to download anything.

It has the EXACT same columns as the real Kaggle "Online Retail" dataset:
    InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country

Later, if you download the real Kaggle dataset, just replace
'data/online_retail.csv' with the real file — the rest of the project
(cleaning, RFM, clustering) will work exactly the same way, no code changes needed.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

NUM_CUSTOMERS = 400
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 12, 31)

products = [
    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.55),
    ("71053", "WHITE METAL LANTERN", 3.39),
    ("84406B", "CREAM CUPID HEARTS COAT HANGER", 2.75),
    ("21730", "GLASS STAR FROSTED T-LIGHT HOLDER", 4.25),
    ("22752", "SET 7 BABUSHKA NESTING BOXES", 7.65),
    ("22633", "HAND WARMER UNION JACK", 1.85),
    ("84029E", "RED WOOLLY HOTTIE WHITE HEART", 3.75),
    ("22423", "REGENCY CAKESTAND 3 TIER", 12.75),
    ("21212", "PACK OF 72 RETROSPOT CAKE CASES", 0.55),
    ("22960", "JAM MAKING SET WITH JARS", 4.25),
]

countries = ["United Kingdom", "France", "Germany", "India", "Spain"]

# Give each customer a "type" so the data naturally forms real segments
# (this mimics how real customers behave -- some loyal, some one-time, some big spenders)
customer_types = np.random.choice(
    ["high_value", "loyal", "occasional", "one_time", "at_risk"],
    size=NUM_CUSTOMERS,
    p=[0.10, 0.25, 0.30, 0.20, 0.15]
)

rows = []
invoice_counter = 536365

for cust_idx in range(NUM_CUSTOMERS):
    customer_id = 12000 + cust_idx
    c_type = customer_types[cust_idx]

    if c_type == "high_value":
        num_orders = random.randint(15, 25)
        qty_range = (5, 20)
        recent_bias = 0.9  # orders skew recent
    elif c_type == "loyal":
        num_orders = random.randint(8, 14)
        qty_range = (2, 10)
        recent_bias = 0.7
    elif c_type == "occasional":
        num_orders = random.randint(3, 7)
        qty_range = (1, 6)
        recent_bias = 0.5
    elif c_type == "one_time":
        num_orders = 1
        qty_range = (1, 4)
        recent_bias = 0.3
    else:  # at_risk -> bought a lot but a long time ago, nothing recent
        num_orders = random.randint(5, 10)
        qty_range = (2, 8)
        recent_bias = 0.05

    for _ in range(num_orders):
        # bias order dates towards recent or old depending on customer type
        days_range = (END_DATE - START_DATE).days
        if random.random() < recent_bias:
            day_offset = int(np.random.triangular(days_range * 0.6, days_range, days_range))
        else:
            day_offset = int(np.random.triangular(0, days_range * 0.3, days_range))
        order_date = START_DATE + timedelta(days=min(day_offset, days_range))

        invoice_counter += 1
        num_items = random.randint(1, 4)
        for _ in range(num_items):
            code, desc, price = random.choice(products)
            qty = random.randint(*qty_range)

            # sprinkle in a few messy rows on purpose so cleaning step has real work to do
            if random.random() < 0.02:
                qty = -qty  # a "return" (negative quantity) -- common in real retail data
            if random.random() < 0.01:
                customer_id_val = np.nan  # missing customer id
            else:
                customer_id_val = customer_id

            rows.append([
                f"5{invoice_counter}",
                code,
                desc,
                qty,
                order_date.strftime("%m/%d/%Y %H:%M"),
                price,
                customer_id_val,
                random.choice(countries)
            ])

df = pd.DataFrame(rows, columns=[
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country"
])

# add a handful of exact duplicate rows on purpose (real data always has some)
dupes = df.sample(15, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

df.to_csv("data/online_retail.csv", index=False)
print(f"Sample dataset created: data/online_retail.csv")
print(f"Total rows: {len(df)}  |  Unique customers: {df['CustomerID'].nunique()}")
