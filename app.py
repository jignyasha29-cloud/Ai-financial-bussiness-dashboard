import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(
    page_title="AI Financial & Business Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Based Financial & Business Performance Analytics Dashboard")

st.markdown("""
This dashboard provides financial analysis, business insights,
sales performance tracking, and AI-based forecasting using Python.
""")

# Sidebar
st.sidebar.header("Dashboard Filters")

# CSV Upload Feature
uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# Load Dataset
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, encoding="latin1")
else:
    df = pd.read_csv("superstore.csv", encoding="latin1")

# Create Profit Column
if "Profit" not in df.columns:
    df["Profit"] = df["Sales"] * 0.2

# Show Dataset
show_data = st.sidebar.checkbox("Show Raw Dataset")

if show_data:
    st.subheader("📁 Raw Dataset")
    st.dataframe(df)

# Filters
regions = st.sidebar.multiselect(
    "Select Region",
    options=df["Region"].unique(),
    default=df["Region"].unique()
)

categories = st.sidebar.multiselect(
    "Select Category",
    options=df["Category"].unique(),
    default=df["Category"].unique()
)

filtered_df = df[
    (df["Region"].isin(regions)) &
    (df["Category"].isin(categories))
]

# KPI Section
total_sales = int(filtered_df["Sales"].sum())
total_profit = int(filtered_df["Profit"].sum())
total_orders = int(filtered_df["Sales"].count())

profit_margin = (total_profit / total_sales) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("💰 Total Sales", f"${total_sales}")
col2.metric("📈 Total Profit", f"${total_profit}")
col3.metric("📦 Total Orders", total_orders)
col4.metric("📊 Profit Margin", f"{profit_margin:.2f}%")

st.markdown("---")

# Region-wise Sales Analysis
st.subheader("🌍 Region-wise Sales Analysis")

region_sales = filtered_df.groupby("Region")["Sales"].sum().reset_index()

fig1 = px.bar(
    region_sales,
    x="Region",
    y="Sales",
    color="Region",
    title="Sales by Region"
)

st.plotly_chart(fig1, use_container_width=True)

# Category-wise Sales Distribution
st.subheader("🛒 Category-wise Sales Distribution")

category_sales = filtered_df.groupby("Category")["Sales"].sum().reset_index()

fig2 = px.pie(
    category_sales,
    names="Category",
    values="Sales",
    title="Sales Distribution by Category"
)

st.plotly_chart(fig2, use_container_width=True)

# Customer Segment Analysis
st.subheader("👥 Customer Segment Analysis")

segment_profit = filtered_df.groupby("Segment")["Profit"].sum().reset_index()

fig3 = px.bar(
    segment_profit,
    x="Segment",
    y="Profit",
    color="Segment",
    title="Profit by Customer Segment"
)

st.plotly_chart(fig3, use_container_width=True)

# State-wise Performance
st.subheader("🏙️ Top 10 States by Sales")

state_sales = (
    filtered_df.groupby("State")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig4 = px.bar(
    state_sales,
    x="State",
    y="Sales",
    color="Sales",
    title="Top Performing States"
)

st.plotly_chart(fig4, use_container_width=True)

# Top Products
st.subheader("🏆 Top 10 Products by Sales")

top_products = (
    filtered_df.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

st.dataframe(top_products)

st.markdown("---")

# AI-Based Forecasting
st.subheader("🤖 AI-Based Sales Forecast")

sales_data = filtered_df.groupby("Region")["Sales"].sum().reset_index()

sales_data["Index"] = range(len(sales_data))

X = sales_data[["Index"]]
y = sales_data["Sales"]

model = LinearRegression()
model.fit(X, y)

future_value = np.array([[len(sales_data)]])
prediction = model.predict(future_value)

st.success(f"📈 Predicted Future Sales: ${int(prediction[0])}")

future_x = np.array(range(len(sales_data) + 6)).reshape(-1, 1)
future_predictions = model.predict(future_x)

forecast_df = pd.DataFrame({
    "Index": range(len(sales_data) + 6),
    "Predicted Sales": future_predictions
})

fig5 = px.line(
    forecast_df,
    x="Index",
    y="Predicted Sales",
    title="Future Sales Forecast",
    markers=True
)

st.plotly_chart(fig5, use_container_width=True)

# Business Insights
st.subheader("📌 Business Insights")

if total_profit > 0:
    st.success("Business is generating positive profit growth.")
else:
    st.warning("Business performance needs improvement.")

highest_category = category_sales.sort_values(
    by="Sales",
    ascending=False
).iloc[0]["Category"]

st.info(f"{highest_category} category is contributing the highest revenue.")

st.markdown("---")

st.caption("Developed using Python, Streamlit, Pandas, Plotly & Machine Learning")