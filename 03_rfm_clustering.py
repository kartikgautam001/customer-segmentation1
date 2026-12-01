"""
03_rfm_clustering.py
---------------------
RFM Analysis + K-Means Customer Segmentation
Enhanced Version
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ============================================================
# 1. CREATE OUTPUT FOLDER
# ============================================================

os.makedirs("output", exist_ok=True)


# ============================================================
# 2. LOAD CLEANED DATA
# ============================================================

print("Loading cleaned data...")

df = pd.read_csv(
    "output/cleaned_data.csv",
    parse_dates=["InvoiceDate"]
)

print(f"Rows loaded: {len(df)}")
print(f"Customers: {df['CustomerID'].nunique()}")


# ============================================================
# 3. RFM CALCULATION
# ============================================================

print("\nCalculating RFM values...")

snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(

    Recency=(
        "InvoiceDate",
        lambda x: (snapshot_date - x.max()).days
    ),

    Frequency=(
        "InvoiceNo",
        "nunique"
    ),

    Monetary=(
        "TotalPrice",
        "sum"
    )

).reset_index()


# ============================================================
# 4. REMOVE INVALID RFM VALUES
# ============================================================

rfm = rfm[
    (rfm["Frequency"] > 0) &
    (rfm["Monetary"] > 0)
].copy()


print(f"Valid customers after RFM: {len(rfm)}")


# ============================================================
# 5. CREATE RFM SCORES
# ============================================================

print("\nCreating RFM scores...")

# Recency:
# Lower recency is better

rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)


# Frequency:
# Higher frequency is better

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)


# Monetary:
# Higher spending is better

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)


# Combined RFM score

rfm["RFM_Score"] = (
    rfm["R_Score"] +
    rfm["F_Score"] +
    rfm["M_Score"]
)


print("RFM scores created successfully.")


# ============================================================
# 6. PREPARE DATA FOR K-MEANS
# ============================================================

features = rfm[
    ["Recency", "Frequency", "Monetary"]
]

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)


# ============================================================
# 7. ELBOW METHOD
# ============================================================

print("\nCalculating Elbow Method...")

inertia = []

k_values = range(2, 9)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(scaled_features)

    inertia.append(model.inertia_)


plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertia,
    marker="o"
)

plt.title("Elbow Method for Optimal K")

plt.xlabel("Number of Clusters (K)")

plt.ylabel("Inertia")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "output/elbow_chart.png",
    dpi=150
)

plt.close()

print("Elbow chart saved.")


# ============================================================
# 8. SILHOUETTE SCORE FOR DIFFERENT K
# ============================================================

print("\nCalculating Silhouette Scores...")

silhouette_scores = {}

for k in range(2, 8):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = model.fit_predict(
        scaled_features
    )

    score = silhouette_score(
        scaled_features,
        cluster_labels
    )

    silhouette_scores[k] = score

    print(
        f"K = {k}  |  Silhouette Score = {score:.3f}"
    )


# ============================================================
# 9. SELECT K
# ============================================================

# For this project we use 4 segments.
# We also calculate the silhouette score so the clustering
# quality can be evaluated.

K = 4

kmeans = KMeans(
    n_clusters=K,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(
    scaled_features
)


final_score = silhouette_score(
    scaled_features,
    rfm["Cluster"]
)

print(
    f"\nFinal K = {K}"
)

print(
    f"Final Silhouette Score = {final_score:.3f}"
)


# ============================================================
# 10. CLUSTER SUMMARY
# ============================================================

cluster_summary = (

    rfm.groupby("Cluster")[
        ["Recency", "Frequency", "Monetary"]
    ]

    .mean()

    .round(2)

)


print("\nCluster Summary:")

print(cluster_summary)


# ============================================================
# 11. BUSINESS-FRIENDLY SEGMENT LABELS
# ============================================================

# Calculate a business score:
# Lower Recency = better
# Higher Frequency = better
# Higher Monetary = better

cluster_summary["Business_Score"] = (

    -cluster_summary["Recency"].rank() +

    cluster_summary["Frequency"].rank() +

    cluster_summary["Monetary"].rank()

)


ranked_clusters = (

    cluster_summary

    .sort_values(
        "Business_Score",
        ascending=False
    )

    .index

    .tolist()

)


labels = [

    "High-Value",

    "Loyal",

    "Occasional",

    "At-Risk"

]


cluster_to_label = {

    cluster_id: labels[i]

    for i, cluster_id

    in enumerate(ranked_clusters)

}


rfm["Segment"] = rfm["Cluster"].map(
    cluster_to_label
)


# ============================================================
# 12. SEGMENT STATISTICS
# ============================================================

print("\nCustomer Segments:")

print(
    rfm["Segment"].value_counts()
)


# ============================================================
# 13. SAVE CUSTOMER SEGMENTS
# ============================================================

output_columns = [

    "CustomerID",

    "Recency",

    "Frequency",

    "Monetary",

    "R_Score",

    "F_Score",

    "M_Score",

    "RFM_Score",

    "Cluster",

    "Segment"

]


rfm[output_columns].to_csv(
    "output/customer_segments.csv",
    index=False
)


print(
    "\n✅ Saved: output/customer_segments.csv"
)


# ============================================================
# 14. CLUSTER VISUALIZATION
# ============================================================

plt.figure(figsize=(9, 6))

for segment in labels:

    subset = rfm[
        rfm["Segment"] == segment
    ]

    plt.scatter(

        subset["Frequency"],

        subset["Monetary"],

        label=segment,

        alpha=0.7

    )


plt.title(
    "Customer Segments: Frequency vs Monetary"
)

plt.xlabel(
    "Frequency (Number of Orders)"
)

plt.ylabel(
    "Monetary (Total Spending)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "output/cluster_chart.png",
    dpi=150
)

plt.close()


print(
    "✅ Saved: output/cluster_chart.png"
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)

print("CUSTOMER SEGMENTATION COMPLETE")

print("=" * 55)

print(
    f"Total Customers : {len(rfm)}"
)

print(
    f"Total Revenue   : {rfm['Monetary'].sum():,.2f}"
)

print(
    f"Average Recency : {rfm['Recency'].mean():.2f}"
)

print(
    f"Average Frequency: {rfm['Frequency'].mean():.2f}"
)

print(
    f"Silhouette Score: {final_score:.3f}"
)

print("\nSegments:")

for segment, count in (
    rfm["Segment"]
    .value_counts()
    .items()
):

    print(
        f"  {segment}: {count}"
    )

print("\n✅ All files generated successfully!")