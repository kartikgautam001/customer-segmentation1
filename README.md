# Customer Segmentation Analysis using Python, Excel and Power BI

A one-month internship capstone project. Customers are grouped into
segments (High-Value, Loyal, Occasional, At-Risk) based on their buying
behaviour, using the RFM model + K-Means clustering, then visualized
in Power BI.

## Team & Role Division
| Member | Roll No | Role | Files they own |
|---|---|---|---|
| Krish   | 241077 | Data Collection, Cleaning & EDA | `01_data_cleaning.py`, `02_eda.py` |
| Kartik  | 241108 | RFM Calculation & Segmentation | `03_rfm_clustering.py` |
| Vaibhav | 241100 | Dashboard & Business Reporting | `output/Power_BI_Input.xlsx` → Power BI dashboard |

## How to run this project (in order)

```
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl

python 00_generate_sample_data.py    # creates a sample dataset (skip this if you have the real Kaggle dataset)
python 01_data_cleaning.py           # Krish's part -> output/cleaned_data.csv
python 02_eda.py                     # Krish's part -> output/eda_charts.png
python 03_rfm_clustering.py          # Kartik's part -> output/customer_segments.csv
```

## Using the REAL dataset instead of the sample one
This project currently runs on a generated sample dataset so it works
immediately without needing to download anything. To use real data:

1. Download the "Online Retail" dataset from Kaggle
   (search: "Online Retail Dataset UCI" on kaggle.com)
2. Replace `data/online_retail.csv` with the downloaded file
   (make sure the column names match: InvoiceNo, StockCode, Description,
   Quantity, InvoiceDate, UnitPrice, CustomerID, Country)
3. Skip `00_generate_sample_data.py` and just run the rest in order

## What each file does

- **00_generate_sample_data.py** — creates a realistic fake retail dataset
  (same structure as the real Kaggle one) so the project runs standalone.
- **01_data_cleaning.py** — removes missing/duplicate/invalid rows from the
  raw data, fixes data types, adds a TotalPrice column.
- **02_eda.py** — explores the cleaned data (monthly revenue trend, top
  countries, order value distribution, orders per customer) and saves
  4 charts as `output/eda_charts.png`.
- **03_rfm_clustering.py** — the core of the project. Calculates Recency,
  Frequency, and Monetary value per customer, scales them, runs K-Means
  clustering (with the Elbow Method to pick the right number of clusters),
  and labels each customer with a segment name.

## Output files (for the dashboard / report)
- `output/cleaned_data.csv` — cleaned transaction-level data
- `output/eda_charts.png` — exploratory charts
- `output/elbow_chart.png` — shows how the number of clusters (K=4) was chosen
- `output/cluster_chart.png` — visual of the 4 customer segments
- `output/customer_segments.csv` — **final output**, one row per customer
  with their RFM values and Segment label
- `output/Power_BI_Input.xlsx` — same data in Excel format, plus a
  Segment_Summary sheet — **import this into Power BI**

## Building the Power BI dashboard (Vaibhav's part)
1. Open Power BI Desktop → Get Data → Excel → select `Power_BI_Input.xlsx`
2. Load both sheets: `Customer_Segments` and `Segment_Summary`
3. Suggested visuals:
   - Card visuals: Total Customers, Total Revenue
   - Bar chart: Number of Customers per Segment
   - Bar chart: Total Revenue per Segment
   - Scatter chart: Frequency vs Monetary, colored by Segment
   - Table: Segment_Summary sheet (Avg Recency/Frequency/Monetary per segment)
   - Add a Segment slicer/filter so the whole dashboard filters by segment

## Key results from this run (sample data)
| Segment | Customers | Avg Spend | Total Revenue |
|---|---|---|---|
| High-Value | 46 | ₹2,826 | ₹1,30,013 |
| Loyal | 114 | ₹703 | ₹80,122 |
| Occasional | 180 | ₹202 | ₹36,364 |
| At-Risk | 58 | ₹98 | ₹5,705 |

**Business takeaway:** Only 46 customers (about 12% of the customer base)
are High-Value, but they generate over half the total revenue. This is
exactly the kind of insight a business would use to prioritize loyalty
programs and retention campaigns.
