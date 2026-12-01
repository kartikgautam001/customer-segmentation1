import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import hashlib
import os
import io

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================

st.title("📊 Customer Segmentation Dashboard")
st.markdown("### Dynamic RFM Analysis + K-Means Clustering")
st.markdown("---")


# =========================================================
# CREATE OUTPUT FOLDER
# =========================================================

os.makedirs("output", exist_ok=True)


# =========================================================
# SIDEBAR - DATA INPUT
# =========================================================

st.sidebar.header("📂 Data Input")

uploaded_file = st.sidebar.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)


# =========================================================
# LOAD DATA
# =========================================================

data = None
source_key = None
source_name = None


# =========================================================
# UPLOADED CSV
# =========================================================

if uploaded_file is not None:

    try:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.md5(
            file_bytes
        ).hexdigest()

        source_key = (
            "uploaded:"
            + uploaded_file.name
            + ":"
            + str(uploaded_file.size)
            + ":"
            + file_hash
        )

        uploaded_file.seek(0)

        data = pd.read_csv(
            uploaded_file
        )

        source_name = uploaded_file.name

        st.sidebar.success(
            "✅ Uploaded CSV is active"
        )

        st.sidebar.caption(
            f"Source: {uploaded_file.name}"
        )

    except Exception as e:

        st.error(
            f"❌ Error reading CSV: {e}"
        )

        st.stop()


# =========================================================
# EXISTING PROJECT DATA
# =========================================================

else:

    project_file = "data/online_retail.csv"

    if not os.path.exists(project_file):

        st.error(
            "❌ data/online_retail.csv not found."
        )

        st.stop()

    try:

        data = pd.read_csv(
            project_file
        )

        file_stat = os.stat(
            project_file
        )

        source_key = (
            "project:"
            + str(file_stat.st_mtime)
            + ":"
            + str(file_stat.st_size)
        )

        source_name = project_file

        st.sidebar.info(
            "📁 Using project dataset"
        )

        st.sidebar.caption(
            f"Source: {project_file}"
        )

    except Exception as e:

        st.error(
            f"❌ Error reading project dataset: {e}"
        )

        st.stop()


# =========================================================
# RESET OLD SESSION DATA WHEN SOURCE CHANGES
# =========================================================

previous_source = st.session_state.get(
    "data_source_key"
)

if previous_source != source_key:

    st.session_state.pop(
        "rfm_data",
        None
    )

    st.session_state.pop(
        "dataset_info",
        None
    )

    st.session_state.pop(
        "model_info",
        None
    )

    st.session_state.pop(
        "cleaned_transaction_data",
        None
    )

    st.session_state[
        "data_source_key"
    ] = source_key

    st.session_state[
        "data_source_name"
    ] = source_name


# =========================================================
# FUNCTION: CREATE RFM
# =========================================================

def create_rfm(data):

    data = data.copy()

    required = [
        "InvoiceNo",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID"
    ]

    missing = [
        col
        for col in required
        if col not in data.columns
    ]

    if missing:

        st.error(
            f"❌ Missing columns: {missing}"
        )

        st.stop()

    # -----------------------------------------------------
    # Original dataset information
    # -----------------------------------------------------

    original_rows = len(data)

    # -----------------------------------------------------
    # Convert data types
    # -----------------------------------------------------

    data["CustomerID"] = pd.to_numeric(
        data["CustomerID"],
        errors="coerce"
    )

    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    )

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce"
    )

    # -----------------------------------------------------
    # Count missing Customer IDs
    # -----------------------------------------------------

    missing_customer_ids = (
        data["CustomerID"]
        .isna()
        .sum()
    )

    # -----------------------------------------------------
    # Remove missing values
    # -----------------------------------------------------

    data = data.dropna(
        subset=[
            "CustomerID",
            "InvoiceDate",
            "Quantity",
            "UnitPrice"
        ]
    )

    # -----------------------------------------------------
    # Remove invalid transactions
    # -----------------------------------------------------

    invalid_transactions = (
        (data["Quantity"] <= 0)
        |
        (data["UnitPrice"] <= 0)
    ).sum()

    data = data[
        (data["Quantity"] > 0)
        &
        (data["UnitPrice"] > 0)
    ].copy()

    final_rows = len(data)

    # -----------------------------------------------------
    # Check if data remains
    # -----------------------------------------------------

    if final_rows == 0:

        st.error(
            "❌ No valid transactions remain after cleaning."
        )

        st.stop()

    # -----------------------------------------------------
    # Total Price
    # -----------------------------------------------------

    data["TotalPrice"] = (
        data["Quantity"]
        *
        data["UnitPrice"]
    )

    # -----------------------------------------------------
    # Dataset dates
    # -----------------------------------------------------

    min_date = data["InvoiceDate"].min()
    max_date = data["InvoiceDate"].max()

    # -----------------------------------------------------
    # Snapshot date
    # -----------------------------------------------------

    snapshot_date = (
        max_date
        +
        pd.Timedelta(days=1)
    )

    # -----------------------------------------------------
    # RFM
    # -----------------------------------------------------

    rfm = data.groupby(
        "CustomerID"
    ).agg({

        "InvoiceDate":
            lambda x: (
                snapshot_date - x.max()
            ).days,

        "InvoiceNo":
            "nunique",

        "TotalPrice":
            "sum"
    })

    rfm.rename(
        columns={
            "InvoiceDate": "Recency",
            "InvoiceNo": "Frequency",
            "TotalPrice": "Monetary"
        },
        inplace=True
    )

    # -----------------------------------------------------
    # Remove invalid RFM customers
    # -----------------------------------------------------

    rfm = rfm[
        (rfm["Frequency"] > 0)
        &
        (rfm["Monetary"] > 0)
    ]

    if len(rfm) < 5:

        st.error(
            "❌ At least 5 valid customers are required."
        )

        st.stop()

    # -----------------------------------------------------
    # Store Dataset Information
    # -----------------------------------------------------

    st.session_state["dataset_info"] = {

        "original_rows":
            original_rows,

        "missing_customer_ids":
            int(missing_customer_ids),

        "invalid_transactions":
            int(invalid_transactions),

        "final_rows":
            final_rows,

        "removed_rows":
            original_rows - final_rows,

        "min_date":
            min_date,

        "max_date":
            max_date,

        "unique_customers":
            rfm.index.nunique()
    }

    # -----------------------------------------------------
    # Save cleaned transaction data
    # -----------------------------------------------------

    st.session_state[
        "cleaned_transaction_data"
    ] = data.copy()

    try:

        data.to_csv(
            "output/cleaned_data.csv",
            index=False
        )

    except Exception:

        pass

    return rfm.reset_index()


# =========================================================
# FUNCTION: RFM SCORES
# =========================================================

def add_rfm_scores(rfm):

    rfm = rfm.copy()

    if len(rfm) < 5:

        st.error(
            "❌ At least 5 customers are required "
            "for RFM quintile scoring."
        )

        st.stop()

    # -----------------------------------------------------
    # Rank
    # -----------------------------------------------------

    r_rank = rfm["Recency"].rank(
        method="first"
    )

    f_rank = rfm["Frequency"].rank(
        method="first"
    )

    m_rank = rfm["Monetary"].rank(
        method="first"
    )

    # -----------------------------------------------------
    # R Score
    # Lower Recency = Better
    # -----------------------------------------------------

    rfm["R_Score"] = pd.qcut(
        r_rank,
        5,
        labels=[
            5,
            4,
            3,
            2,
            1
        ]
    ).astype(int)

    # -----------------------------------------------------
    # F Score
    # Higher Frequency = Better
    # -----------------------------------------------------

    rfm["F_Score"] = pd.qcut(
        f_rank,
        5,
        labels=[
            1,
            2,
            3,
            4,
            5
        ]
    ).astype(int)

    # -----------------------------------------------------
    # M Score
    # Higher Monetary = Better
    # -----------------------------------------------------

    rfm["M_Score"] = pd.qcut(
        m_rank,
        5,
        labels=[
            1,
            2,
            3,
            4,
            5
        ]
    ).astype(int)

    # -----------------------------------------------------
    # RFM Score
    # -----------------------------------------------------

    rfm["RFM_Score"] = (
        rfm["R_Score"]
        +
        rfm["F_Score"]
        +
        rfm["M_Score"]
    )

    return rfm


# =========================================================
# FUNCTION: K-MEANS
# =========================================================

def perform_clustering(rfm):

    rfm = rfm.copy()

    features = [
        "Recency",
        "Frequency",
        "Monetary"
    ]

    # -----------------------------------------------------
    # Standardization
    # -----------------------------------------------------

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        rfm[features]
    )

    # -----------------------------------------------------
    # K-Means
    # -----------------------------------------------------

    n_clusters = 4

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    rfm["Cluster"] = (
        kmeans.fit_predict(
            scaled_data
        )
    )

    # -----------------------------------------------------
    # Silhouette Score
    # -----------------------------------------------------

    if (
        len(rfm) > n_clusters
        and
        rfm["Cluster"].nunique() > 1
    ):

        silhouette = silhouette_score(
            scaled_data,
            rfm["Cluster"]
        )

    else:

        silhouette = 0.0

    # -----------------------------------------------------
    # Store model information
    # -----------------------------------------------------

    st.session_state["model_info"] = {

        "clusters":
            n_clusters,

        "silhouette_score":
            silhouette
    }

    # -----------------------------------------------------
    # Cluster Business Values
    # -----------------------------------------------------

    cluster_summary = (
        rfm
        .groupby("Cluster")
        [
            [
                "Recency",
                "Frequency",
                "Monetary"
            ]
        ]
        .mean()
    )

    # -----------------------------------------------------
    # Business Score
    # -----------------------------------------------------

    mean_monetary = (
        cluster_summary[
            "Monetary"
        ].mean()
    )

    cluster_summary[
        "BusinessScore"
    ] = (

        -cluster_summary[
            "Recency"
        ]

        +

        cluster_summary[
            "Frequency"
        ]

        +

        (
            cluster_summary[
                "Monetary"
            ]
            /
            mean_monetary
        )
    )

    # -----------------------------------------------------
    # Rank Clusters
    # -----------------------------------------------------

    ranked_clusters = (
        cluster_summary[
            "BusinessScore"
        ]
        .sort_values(
            ascending=False
        )
        .index
        .tolist()
    )

    # -----------------------------------------------------
    # Segment Labels
    # -----------------------------------------------------

    labels = [
        "High-Value",
        "Loyal",
        "Occasional",
        "At-Risk"
    ]

    cluster_label_map = {}

    for i, cluster in enumerate(
        ranked_clusters
    ):

        if i < len(labels):

            cluster_label_map[
                cluster
            ] = labels[i]

    rfm["Segment"] = (
        rfm["Cluster"]
        .map(
            cluster_label_map
        )
    )

    return rfm


# =========================================================
# FUNCTION: RUN COMPLETE ANALYSIS
# =========================================================

def run_analysis(current_data):

    with st.spinner(
        "🔄 Processing data..."
    ):

        rfm = create_rfm(
            current_data
        )

        rfm = add_rfm_scores(
            rfm
        )

        rfm = perform_clustering(
            rfm
        )

        # -------------------------------------------------
        # Save customer segments
        # -------------------------------------------------

        rfm.to_csv(
            "output/customer_segments.csv",
            index=False
        )

        # -------------------------------------------------
        # Store in session
        # -------------------------------------------------

        st.session_state[
            "rfm_data"
        ] = rfm

        st.session_state[
            "analysis_source_key"
        ] = st.session_state[
            "data_source_key"
        ]


# =========================================================
# ANALYZE BUTTON
# =========================================================

st.sidebar.markdown("---")

if st.sidebar.button(
    "🔄 Analyze Data",
    use_container_width=True
):

    run_analysis(
        data
    )

    st.success(
        "✅ Data analyzed successfully!"
    )


# =========================================================
# CHECK IF OLD RESULT BELONGS TO CURRENT SOURCE
# =========================================================

analysis_source = st.session_state.get(
    "analysis_source_key"
)

current_source = st.session_state.get(
    "data_source_key"
)


# =========================================================
# AUTOMATIC ANALYSIS
# =========================================================

if (
    "rfm_data" not in st.session_state
    or
    analysis_source != current_source
):

    run_analysis(
        data
    )


# =========================================================
# GET CURRENT RFM DATA
# =========================================================

df = st.session_state[
    "rfm_data"
].copy()


# =========================================================
# DATA TYPES
# =========================================================

df["CustomerID"] = (
    df["CustomerID"]
    .astype(int)
    .astype(str)
)

df["Segment"] = (
    df["Segment"]
    .astype(str)
)


# =========================================================
# ACTIVE SOURCE DISPLAY
# =========================================================

st.info(
    f"📂 **Active Dataset:** {source_name}"
)


# =========================================================
# SIDEBAR FILTER
# =========================================================

st.sidebar.markdown("---")

st.sidebar.header(
    "🔎 Customer Filter"
)

segments = [
    "All"
] + sorted(
    df["Segment"]
    .unique()
    .tolist()
)

selected_segment = st.sidebar.selectbox(
    "Select Segment",
    segments
)

search_customer = st.sidebar.text_input(
    "Search Customer ID"
)


# =========================================================
# FILTER
# =========================================================

filtered_df = df.copy()


if selected_segment != "All":

    filtered_df = filtered_df[
        filtered_df["Segment"]
        ==
        selected_segment
    ]


if search_customer:

    filtered_df = filtered_df[
        filtered_df["CustomerID"]
        .str.contains(
            search_customer,
            na=False
        )
    ]


# =========================================================
# KPI
# =========================================================

total_customers = len(df)

total_revenue = df[
    "Monetary"
].sum()

avg_frequency = df[
    "Frequency"
].mean()

avg_customer_value = df[
    "Monetary"
].mean()

avg_recency = df[
    "Recency"
].mean()

high_value = len(
    df[
        df["Segment"]
        ==
        "High-Value"
    ]
)


# =========================================================
# DATASET INFORMATION
# =========================================================

st.markdown("---")

st.subheader(
    "📁 Dataset Information"
)

if "dataset_info" in st.session_state:

    info = st.session_state[
        "dataset_info"
    ]

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "📄 Original Transactions",
            f"{info['original_rows']:,}"
        )

    with c2:

        st.metric(
            "🧹 Removed Transactions",
            f"{info['removed_rows']:,}"
        )

    with c3:

        st.metric(
            "✅ Final Transactions",
            f"{info['final_rows']:,}"
        )

    with c4:

        st.metric(
            "👥 Unique Customers",
            f"{info['unique_customers']:,}"
        )

    st.write(
        f"📅 **Date Range:** "
        f"{info['min_date'].strftime('%d %b %Y')} "
        f"to "
        f"{info['max_date'].strftime('%d %b %Y')}"
    )

    st.write(
        f"⚠️ **Missing Customer IDs:** "
        f"{info['missing_customer_ids']:,}"
    )

    st.write(
        f"❌ **Invalid Transactions Removed:** "
        f"{info['invalid_transactions']:,}"
    )


# =========================================================
# K-MEANS MODEL INFORMATION
# =========================================================

st.subheader(
    "🤖 K-Means Model Information"
)

if "model_info" in st.session_state:

    model = st.session_state[
        "model_info"
    ]

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "🔢 Number of Clusters",
            model["clusters"]
        )

    with c2:

        st.metric(
            "📊 Silhouette Score",
            f"{model['silhouette_score']:.3f}"
        )

    with c3:

        st.metric(
            "👥 Customers Analyzed",
            f"{len(df):,}"
        )

    st.caption(
        "Silhouette Score closer to 1 "
        "indicates better-defined clusters."
    )


# =========================================================
# BUSINESS OVERVIEW
# =========================================================

st.subheader(
    "📌 Business Overview"
)

c1, c2, c3, c4, c5, c6 = st.columns(6)


with c1:

    st.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )


with c2:

    st.metric(
        "💰 Total Revenue",
        f"${total_revenue:,.2f}"
    )


with c3:

    st.metric(
        "🔄 Avg Frequency",
        f"{avg_frequency:.2f}"
    )


with c4:

    st.metric(
        "💵 Avg Customer Value",
        f"${avg_customer_value:,.2f}"
    )


with c5:

    st.metric(
        "📅 Avg Recency",
        f"{avg_recency:.1f} days"
    )


with c6:

    st.metric(
        "⭐ High-Value Customers",
        f"{high_value:,}"
    )


st.markdown("---")


# =========================================================
# CUSTOMER INTELLIGENCE
# =========================================================

st.subheader(
    "🧠 Customer Intelligence"
)

if len(filtered_df) > 0:

    selected_customer = st.selectbox(
        "Select a Customer",
        filtered_df[
            "CustomerID"
        ].unique()
    )

    customer = filtered_df[
        filtered_df["CustomerID"]
        ==
        selected_customer
    ].iloc[0]

    segment = customer[
        "Segment"
    ]

    # -----------------------------------------------------
    # Recommendation
    # -----------------------------------------------------

    if segment == "High-Value":

        action = (
            "🏆 VIP Treatment: Offer exclusive "
            "rewards, premium products and "
            "loyalty benefits."
        )

    elif segment == "Loyal":

        action = (
            "💎 Loyalty Strategy: Provide loyalty "
            "rewards, personalized offers and "
            "referral benefits."
        )

    elif segment == "At-Risk":

        action = (
            "🚨 Win-Back Campaign: Send discounts, "
            "reminders and personalized offers."
        )

    else:

        action = (
            "📢 Engagement Strategy: Use targeted "
            "promotions and product recommendations "
            "to increase purchase frequency."
        )

    # -----------------------------------------------------
    # Customer Metrics
    # -----------------------------------------------------

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    with c1:

        st.metric(
            "👤 Customer ID",
            selected_customer
        )

    with c2:

        st.metric(
            "📅 Recency",
            f"{customer['Recency']:.0f} days"
        )

    with c3:

        st.metric(
            "🔄 Frequency",
            f"{customer['Frequency']:.0f}"
        )

    with c4:

        st.metric(
            "💰 Monetary",
            f"${customer['Monetary']:,.2f}"
        )

    with c5:

        st.metric(
            "⭐ RFM Score",
            f"{customer['RFM_Score']:.0f}"
        )

    with c6:

        st.metric(
            "🏷️ Segment",
            segment
        )

    st.info(
        f"🎯 **Recommended Action:** {action}"
    )

else:

    st.warning(
        "No customer found."
    )


# =========================================================
# SEGMENT ANALYSIS
# =========================================================

st.markdown("---")

st.subheader(
    "📊 Segment Analysis"
)

col1, col2 = st.columns(2)


# =========================================================
# CUSTOMER DISTRIBUTION
# =========================================================

with col1:

    st.markdown(
        "#### 👥 Customer Distribution"
    )

    counts = (
        df["Segment"]
        .value_counts()
        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.barh(
        counts.index,
        counts.values
    )

    ax.set_xlabel(
        "Number of Customers"
    )

    ax.set_ylabel(
        "Segment"
    )

    ax.set_title(
        "Customer Distribution"
    )

    for i, value in enumerate(
        counts.values
    ):

        ax.text(
            value,
            i,
            f" {value}",
            va="center"
        )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# REVENUE BY SEGMENT
# =========================================================

with col2:

    st.markdown(
        "#### 💰 Revenue by Segment"
    )

    revenue = (
        df.groupby("Segment")[
            "Monetary"
        ]
        .sum()
        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.barh(
        revenue.index,
        revenue.values
    )

    ax.set_xlabel(
        "Revenue"
    )

    ax.set_ylabel(
        "Segment"
    )

    ax.set_title(
        "Revenue by Segment"
    )

    for i, value in enumerate(
        revenue.values
    ):

        ax.text(
            value,
            i,
            f" ${value:,.0f}",
            va="center"
        )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# MONTHLY SALES & CUSTOMER TREND
# =========================================================

st.markdown("---")

st.subheader(
    "📈 Monthly Sales & Customer Trend"
)

if (
    "cleaned_transaction_data"
    in st.session_state
):

    monthly_data = st.session_state[
        "cleaned_transaction_data"
    ].copy()

    # -----------------------------------------------------
    # Create Month Column
    # -----------------------------------------------------

    monthly_data["Month"] = (
        monthly_data[
            "InvoiceDate"
        ]
        .dt.to_period("M")
        .astype(str)
    )

    # -----------------------------------------------------
    # Monthly Revenue
    # -----------------------------------------------------

    monthly_revenue = (
        monthly_data
        .groupby("Month")[
            "TotalPrice"
        ]
        .sum()
    )

    # -----------------------------------------------------
    # Monthly Orders
    # -----------------------------------------------------

    monthly_orders = (
        monthly_data
        .groupby("Month")[
            "InvoiceNo"
        ]
        .nunique()
    )

    # -----------------------------------------------------
    # Monthly Active Customers
    # -----------------------------------------------------

    monthly_customers = (
        monthly_data
        .groupby("Month")[
            "CustomerID"
        ]
        .nunique()
    )

    # -----------------------------------------------------
    # Revenue Trend
    # -----------------------------------------------------

    st.markdown(
        "#### 💰 Monthly Revenue"
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.plot(
        monthly_revenue.index,
        monthly_revenue.values,
        marker="o"
    )

    ax.set_xlabel(
        "Month"
    )

    ax.set_ylabel(
        "Revenue"
    )

    ax.set_title(
        "Monthly Revenue Trend"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # -----------------------------------------------------
    # Monthly Orders
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "#### 🛒 Monthly Orders"
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.bar(
            monthly_orders.index,
            monthly_orders.values
        )

        ax.set_xlabel(
            "Month"
        )

        ax.set_ylabel(
            "Orders"
        )

        ax.set_title(
            "Monthly Orders"
        )

        plt.xticks(
            rotation=45
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    # -----------------------------------------------------
    # Monthly Active Customers
    # -----------------------------------------------------

    with col2:

        st.markdown(
            "#### 👥 Monthly Active Customers"
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.bar(
            monthly_customers.index,
            monthly_customers.values
        )

        ax.set_xlabel(
            "Month"
        )

        ax.set_ylabel(
            "Customers"
        )

        ax.set_title(
            "Monthly Active Customers"
        )

        plt.xticks(
            rotation=45
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

else:

    st.warning(
        "Monthly transaction data is not available."
    )


# =========================================================
# RFM ANALYSIS
# =========================================================

st.markdown("---")

st.subheader(
    "📈 RFM Analysis"
)

rfm_summary = (
    df.groupby("Segment")
    [
        [
            "Recency",
            "Frequency",
            "Monetary",
            "RFM_Score"
        ]
    ]
    .mean()
    .round(2)
)

st.dataframe(
    rfm_summary,
    use_container_width=True
)


# =========================================================
# RECENCY & FREQUENCY
# =========================================================

col1, col2 = st.columns(2)


# =========================================================
# AVERAGE RECENCY
# =========================================================

with col1:

    st.markdown(
        "#### 📅 Average Recency"
    )

    recency = (
        df.groupby("Segment")[
            "Recency"
        ]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.bar(
        recency.index,
        recency.values
    )

    ax.set_ylabel(
        "Days"
    )

    ax.set_title(
        "Average Recency by Segment"
    )

    plt.xticks(
        rotation=25
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# AVERAGE FREQUENCY
# =========================================================

with col2:

    st.markdown(
        "#### 🔄 Average Frequency"
    )

    frequency = (
        df.groupby("Segment")[
            "Frequency"
        ]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.bar(
        frequency.index,
        frequency.values
    )

    ax.set_ylabel(
        "Purchases"
    )

    ax.set_title(
        "Average Frequency by Segment"
    )

    plt.xticks(
        rotation=25
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# BUSINESS INSIGHTS
# =========================================================

st.markdown("---")

st.subheader(
    "💡 Business Insights & Recommendations"
)

for segment in sorted(
    df["Segment"].unique()
):

    segment_data = df[
        df["Segment"]
        ==
        segment
    ]

    customers = len(
        segment_data
    )

    revenue = segment_data[
        "Monetary"
    ].sum()

    avg_freq = segment_data[
        "Frequency"
    ].mean()

    avg_rec = segment_data[
        "Recency"
    ].mean()

    # -----------------------------------------------------
    # Strategy
    # -----------------------------------------------------

    if segment == "High-Value":

        strategy = (
            "Reward with VIP benefits, premium "
            "offers and exclusive products."
        )

    elif segment == "Loyal":

        strategy = (
            "Strengthen loyalty using rewards, "
            "membership benefits and referrals."
        )

    elif segment == "At-Risk":

        strategy = (
            "Run win-back campaigns with discounts "
            "and personalized messages."
        )

    else:

        strategy = (
            "Increase engagement through targeted "
            "promotions and recommendations."
        )

    with st.expander(
        f"🏷️ {segment}"
    ):

        st.write(
            f"**Customers:** {customers:,}"
        )

        st.write(
            f"**Revenue:** ${revenue:,.2f}"
        )

        st.write(
            f"**Average Frequency:** {avg_freq:.2f}"
        )

        st.write(
            f"**Average Recency:** {avg_rec:.1f} days"
        )

        st.write(
            f"**Recommended Strategy:** {strategy}"
        )


# =========================================================
# CUSTOMER TABLE
# =========================================================

st.markdown("---")

st.subheader(
    "👥 Customer Details"
)

display_columns = [
    "CustomerID",
    "Recency",
    "Frequency",
    "Monetary",
    "RFM_Score",
    "Segment"
]

customer_display_df = (
    filtered_df[
        display_columns
    ]
    .sort_values(
        "Monetary",
        ascending=False
    )
    .copy()
)

st.dataframe(
    customer_display_df,
    use_container_width=True,
    height=400
)


# =========================================================
# DOWNLOAD DATA
# =========================================================

st.markdown("---")

st.subheader(
    "📥 Download Data"
)

download_df = (
    filtered_df[
        display_columns
    ]
    .sort_values(
        "Monetary",
        ascending=False
    )
    .copy()
)


# =========================================================
# CSV DOWNLOAD
# =========================================================

csv_data = (
    download_df
    .to_csv(
        index=False
    )
    .encode("utf-8")
)


# =========================================================
# EXCEL DOWNLOAD
# =========================================================

excel_buffer = io.BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl"
) as writer:

    download_df.to_excel(
        writer,
        index=False,
        sheet_name="Customer Segments"
    )

excel_buffer.seek(0)


# =========================================================
# DOWNLOAD BUTTONS
# =========================================================

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        "⬇️ Download CSV",
        data=csv_data,
        file_name="customer_segment_analysis.csv",
        mime="text/csv",
        use_container_width=True
    )


with col2:

    st.download_button(
        "📊 Download Excel",
        data=excel_buffer.getvalue(),
        file_name="customer_segment_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "📊 Customer Segmentation System | "
    "Dynamic RFM Analysis + K-Means Clustering"
)