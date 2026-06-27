import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
import os

# Target output directory (Artifact directory)
output_dir = r"C:\Users\mayur\.gemini\antigravity\brain\d76976c8-c0b5-42e8-abde-a8514e2e90a8"
os.makedirs(output_dir, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["font.size"] = 12

print("Running analytics code and saving plot images...")

# Load Datasets
products = pd.read_csv("data/products.csv")
sales = pd.read_csv("data/sales.csv")
feedback = pd.read_csv("data/customer_feedback.csv")

# 1. Price Distribution Plot
plt.figure(figsize=(10, 5))
sns.boxplot(data=products[products['brand'] != 'Nebula'], x='brand', y='price', palette='Set2')
plt.title('Price Distribution by Brand (Excluding Nebula Gold Luxury)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "price_distribution.png"), dpi=200)
plt.close()

# 2. Monthly Revenue Trend Plot
sales['transaction_date'] = pd.to_datetime(sales['transaction_date'])
sales['year_month'] = sales['transaction_date'].dt.to_period('M')
monthly_sales = sales.groupby('year_month')['net_revenue'].sum().reset_index()
monthly_sales['year_month_str'] = monthly_sales['year_month'].astype(str)

plt.figure(figsize=(12, 5))
sns.lineplot(data=monthly_sales, x='year_month_str', y='net_revenue', marker='o', color='#C5A880', linewidth=2.5)
plt.title('Monthly Net Revenue Trend (2024 - 2026)')
plt.xticks(rotation=45)
plt.ylabel('Revenue (INR)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "monthly_revenue.png"), dpi=200)
plt.close()

# 3. Revenue Contribution by Brand
merged_sales = sales.merge(products, on='product_id', how='left')
brand_revenue = merged_sales.groupby('brand')['net_revenue'].sum().reset_index().sort_values(by='net_revenue', ascending=False)

plt.figure(figsize=(8, 8))
plt.pie(brand_revenue['net_revenue'], labels=brand_revenue['brand'], autopct='%1.1f%%', colors=sns.color_palette('pastel'), startangle=140)
plt.title('Revenue Contribution by Sub-brand')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "revenue_contribution.png"), dpi=200)
plt.close()

# 4. Customer Segmentation PCA Clusters
cust_data = feedback.merge(products, on='product_id', how='left')
df_encoded = pd.get_dummies(cust_data, columns=['purchase_trigger', 'customer_gender'], drop_first=True)
features = ['customer_age', 'rating', 'sentiment_score', 'price'] + [col for col in df_encoded.columns if 'purchase_trigger_' in col or 'customer_gender_' in col]
X = df_encoded[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
cust_data['Cluster'] = kmeans.fit_predict(X_scaled)

pca = PCA(n_components=2)
pcs = pca.fit_transform(X_scaled)
cust_data['PC1'] = pcs[:, 0]
cust_data['PC2'] = pcs[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(data=cust_data, x='PC1', y='PC2', hue='Cluster', palette='Set1', alpha=0.7)
plt.title('Customer Segmentation Profile Clusters (PCA)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "customer_clusters.png"), dpi=200)
plt.close()

# 5. Demand Forecasting Forecast vs Actuals Plot
daily_sales = sales.groupby('transaction_date').agg({
    'net_revenue': 'sum',
    'units_sold': 'sum',
    'discount_percentage': 'mean',
    'marketing_spend_per_unit': 'sum'
}).reset_index()

daily_sales['month'] = daily_sales['transaction_date'].dt.month
daily_sales['day_of_week'] = daily_sales['transaction_date'].dt.dayofweek
daily_sales['is_festive'] = daily_sales['month'].apply(lambda x: 1 if x in [10, 11, 12] else 0)
daily_sales['rev_lag_1'] = daily_sales['net_revenue'].shift(1)
daily_sales['rev_lag_7'] = daily_sales['net_revenue'].shift(7)
daily_sales = daily_sales.dropna()

fc_features = ['discount_percentage', 'marketing_spend_per_unit', 'month', 'day_of_week', 'is_festive', 'rev_lag_1', 'rev_lag_7']
X_fc = daily_sales[fc_features]
y_fc = daily_sales['net_revenue']

split_idx = int(len(daily_sales) * 0.8)
X_train, X_test = X_fc.iloc[:split_idx], X_fc.iloc[split_idx:]
y_train, y_test = y_fc.iloc[:split_idx], y_fc.iloc[split_idx:]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
test_dates = daily_sales['transaction_date'].iloc[split_idx:]

plt.figure(figsize=(12, 5))
plt.plot(test_dates, y_test.values, label='Actual Revenue', color='blue', alpha=0.6)
plt.plot(test_dates, y_pred, label='Forecasted Revenue', color='orange', linestyle='--')
plt.title('Out-of-Sample Demand & Revenue Forecast Comparison')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "forecast_vs_actual.png"), dpi=200)
plt.close()

print("Successfully saved all 5 chart images to artifact directory!")
