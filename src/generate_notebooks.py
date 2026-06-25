import json
import os

def create_eda_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Titan Watch Analytics: Exploratory Data Analysis (EDA)\n",
                    "\n",
                    "This notebook performs a deep exploratory analysis of Titan's watch catalog, sales trends, regional distribution, and branding performance.\n",
                    "\n",
                    "## Objectives\n",
                    "- Understand the distribution of sub-brands (Fastrack, Sonata, Raga, Octane, Nebula, Titan Smart).\n",
                    "- Analyze revenue generation trends, seasonal peaks (Diwali, Weddings), and channel efficiency.\n",
                    "- Evaluate customer feedback, reviews, and satisfaction metrics across brands."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "# Set plotting style\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "plt.rcParams[\"figure.figsize\"] = (12, 6)\n",
                    "plt.rcParams[\"font.size\"] = 12"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 1. Load the Datasets"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "products = pd.read_csv(\"../data/products.csv\")\n",
                    "sales = pd.read_csv(\"../data/sales.csv\")\n",
                    "feedback = pd.read_csv(\"../data/customer_feedback.csv\")\n",
                    "\n",
                    "print(f\"Products: {products.shape}\")\n",
                    "print(f\"Sales Transactions: {sales.shape}\")\n",
                    "print(f\"Customer Feedback: {feedback.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 2. Product Catalog Insight\n",
                    "Let's see pricing distributions across sub-brands."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(figsize=(12, 6))\n",
                    "sns.boxplot(data=products[products['brand'] != 'Nebula'], x='brand', y='price', ax=ax, palette='Set2')\n",
                    "ax.set_title('Price Distribution by Brand (Excluding Nebula Gold Luxury)')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3. Sales Trend Analysis\n",
                    "Let's look at monthly sales net revenue to find seasonal peaks."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "sales['transaction_date'] = pd.to_datetime(sales['transaction_date'])\n",
                    "sales['year_month'] = sales['transaction_date'].dt.to_period('M')\n",
                    "\n",
                    "monthly_sales = sales.groupby('year_month')['net_revenue'].sum().reset_index()\n",
                    "monthly_sales['year_month_str'] = monthly_sales['year_month'].astype(str)\n",
                    "\n",
                    "plt.figure(figsize=(14, 6))\n",
                    "sns.lineplot(data=monthly_sales, x='year_month_str', y='net_revenue', marker='o', color='#C5A880', linewidth=2.5)\n",
                    "plt.title('Monthly Net Revenue Trend (2024 - 2026)')\n",
                    "plt.xticks(rotation=45)\n",
                    "plt.ylabel('Revenue (INR)')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 4. Sub-brand Contribution to Total Revenue"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Merge sales with product info to get brand\n",
                    "merged_sales = sales.merge(products, on='product_id', how='left')\n",
                    "brand_revenue = merged_sales.groupby('brand')['net_revenue'].sum().reset_index()\n",
                    "brand_revenue = brand_revenue.sort_values(by='net_revenue', ascending=False)\n",
                    "\n",
                    "plt.figure(figsize=(10, 8))\n",
                    "plt.pie(brand_revenue['net_revenue'], labels=brand_revenue['brand'], autopct='%1.1f%%', colors=sns.color_palette('pastel'), startangle=140)\n",
                    "plt.title('Revenue Contribution by Sub-brand')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 5. Sales Channel Distribution"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(10, 5))\n",
                    "sns.countplot(data=sales, x='sales_channel', palette='viridis', order=sales['sales_channel'].value_counts().index)\n",
                    "plt.title('Transaction Count by Sales Channel')\n",
                    "plt.xticks(rotation=15)\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 6. Customer Feedback & Sentiment Analysis"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "brand_feedback = feedback.groupby('brand').agg({\n",
                    "    'rating': 'mean',\n",
                    "    'sentiment_score': 'mean'\n",
                    "}).reset_index()\n",
                    "\n",
                    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))\n",
                    "sns.barplot(data=brand_feedback, x='brand', y='rating', ax=ax1, palette='Blues_r')\n",
                    "ax1.set_title('Average Customer Rating by Brand')\n",
                    "ax1.set_ylim(3, 5)\n",
                    "\n",
                    "sns.barplot(data=brand_feedback, x='brand', y='sentiment_score', ax=ax2, palette='Oranges_r')\n",
                    "ax2.set_title('Average Sentiment Score by Brand')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open("notebooks/01_exploratory_data_analysis.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)

def create_segmentation_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Titan Watch Analytics: Customer Segmentation using K-Means\n",
                    "\n",
                    "This notebook builds a K-Means clustering model to profile and segment customers based on purchasing triggers, ages, and spending characteristics across Titan sub-brands."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.cluster import KMeans\n",
                    "from sklearn.preprocessing import StandardScaler\n",
                    "from sklearn.decomposition import PCA\n",
                    "\n",
                    "sns.set_theme(style=\"whitegrid\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 1. Load Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "feedback = pd.read_csv(\"../data/customer_feedback.csv\")\n",
                    "products = pd.read_csv(\"../data/products.csv\")\n",
                    "\n",
                    "# Merge feedback with product category/price to get demographic spending\n",
                    "cust_data = feedback.merge(products, on='product_id', how='left')\n",
                    "cust_data.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 2. Feature Engineering for Segmentation\n",
                    "We'll segment based on customer age, rating given, sentiment, product price, and numerical representation of triggers."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Encode categorical attributes\n",
                    "df_encoded = pd.get_dummies(cust_data, columns=['purchase_trigger', 'customer_gender'], drop_first=True)\n",
                    "features = ['customer_age', 'rating', 'sentiment_score', 'price'] + [col for col in df_encoded.columns if 'purchase_trigger_' in col or 'customer_gender_' in col]\n",
                    "\n",
                    "X = df_encoded[features]\n",
                    "X.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3. Scaling the Features"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "scaler = StandardScaler()\n",
                    "X_scaled = scaler.fit_transform(X)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 4. Finding Optimal Clusters (Elbow Method)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "wcss = []\n",
                    "for i in range(1, 8):\n",
                    "    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)\n",
                    "    kmeans.fit(X_scaled)\n",
                    "    wcss.append(kmeans.inertia_)\n",
                    "\n",
                    "plt.figure(figsize=(10, 5))\n",
                    "plt.plot(range(1, 8), wcss, marker='o', color='#C5A880')\n",
                    "plt.title('Elbow Method for Optimal Clusters')\n",
                    "plt.xlabel('Number of clusters')\n",
                    "plt.ylabel('WCSS')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 5. Running K-Means with k=4"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)\n",
                    "cust_data['Cluster'] = kmeans.fit_predict(X_scaled)\n",
                    "\n",
                    "# Profiles\n",
                    "profiles = cust_data.groupby('Cluster').agg({\n",
                    "    'customer_age': 'mean',\n",
                    "    'price': 'mean',\n",
                    "    'rating': 'mean',\n",
                    "    'sentiment_score': 'mean'\n",
                    "}).reset_index()\n",
                    "print(profiles)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 6. Visualizing Clusters using PCA"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "pca = PCA(n_components=2)\n",
                    "pcs = pca.fit_transform(X_scaled)\n",
                    "cust_data['PC1'] = pcs[:, 0]\n",
                    "cust_data['PC2'] = pcs[:, 1]\n",
                    "\n",
                    "plt.figure(figsize=(12, 8))\n",
                    "sns.scatterplot(data=cust_data, x='PC1', y='PC2', hue='Cluster', palette='Set1', alpha=0.7)\n",
                    "plt.title('Customer Segmentation Profile Visualization (PCA)')\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open("notebooks/02_customer_segmentation.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)

def create_forecasting_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Titan Watch Analytics: Demand & Revenue Forecasting\n",
                    "\n",
                    "This notebook builds a Machine Learning regression pipeline to predict next-period sales revenue based on marketing inputs, seasonal indices, discounts, and regional distribution factors."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.ensemble import RandomForestRegressor\n",
                    "from sklearn.metrics import mean_absolute_error, r2_score\n",
                    "\n",
                    "sns.set_theme(style=\"whitegrid\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 1. Load Sales & Aggregate Daily Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "sales = pd.read_csv(\"../data/sales.csv\")\n",
                    "sales['transaction_date'] = pd.to_datetime(sales['transaction_date'])\n",
                    "\n",
                    "# Group by day to create time-series style features\n",
                    "daily_sales = sales.groupby('transaction_date').agg({\n",
                    "    'net_revenue': 'sum',\n",
                    "    'units_sold': 'sum',\n",
                    "    'discount_percentage': 'mean',\n",
                    "    'marketing_spend_per_unit': 'sum'\n",
                    "}).reset_index()\n",
                    "\n",
                    "# Extract calendar features\n",
                    "daily_sales['month'] = daily_sales['transaction_date'].dt.month\n",
                    "daily_sales['day_of_week'] = daily_sales['transaction_date'].dt.dayofweek\n",
                    "daily_sales['is_festive'] = daily_sales['month'].apply(lambda x: 1 if x in [10, 11, 12] else 0)\n",
                    "\n",
                    "# Target lag features (e.g. yesterday's revenue, 7 days ago revenue)\n",
                    "daily_sales['rev_lag_1'] = daily_sales['net_revenue'].shift(1)\n",
                    "daily_sales['rev_lag_7'] = daily_sales['net_revenue'].shift(7)\n",
                    "\n",
                    "# Drop nulls caused by lags\n",
                    "daily_sales = daily_sales.dropna()\n",
                    "daily_sales.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 2. Modeling Pipeline (Train / Test Split)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "features = ['discount_percentage', 'marketing_spend_per_unit', 'month', 'day_of_week', 'is_festive', 'rev_lag_1', 'rev_lag_7']\n",
                    "X = daily_sales[features]\n",
                    "y = daily_sales['net_revenue']\n",
                    "\n",
                    "# Split sequentially to mimic time-series forecasting split\n",
                    "split_idx = int(len(daily_sales) * 0.8)\n",
                    "X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]\n",
                    "y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]\n",
                    "\n",
                    "print(f\"Train size: {X_train.shape}\")\n",
                    "print(f\"Test size: {X_test.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3. Model Training (Random Forest Regressor)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "model = RandomForestRegressor(n_estimators=100, random_state=42)\n",
                    "model.fit(X_train, y_train)\n",
                    "\n",
                    "# Make Predictions\n",
                    "y_pred = model.predict(X_test)\n",
                    "\n",
                    "# Evaluate\n",
                    "mae = mean_absolute_error(y_test, y_pred)\n",
                    "r2 = r2_score(y_test, y_pred)\n",
                    "\n",
                    "print(f\"Mean Absolute Error: INR {mae:,.2f}\")\n",
                    "print(f\"R2 Score (Variance explained): {r2:.4f}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 4. Plotting Forecast vs Actuals"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "test_dates = daily_sales['transaction_date'].iloc[split_idx:]\n",
                    "\n",
                    "plt.figure(figsize=(15, 6))\n",
                    "plt.plot(test_dates, y_test.values, label='Actual Revenue', color='blue', alpha=0.6)\n",
                    "plt.plot(test_dates, y_pred, label='Forecasted Revenue', color='orange', linestyle='--')\n",
                    "plt.title('Out-of-Sample Demand & Revenue Forecast Comparison')\n",
                    "plt.legend()\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open("notebooks/03_demand_forecasting.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    os.makedirs("notebooks", exist_ok=True)
    create_eda_notebook()
    create_segmentation_notebook()
    create_forecasting_notebook()
    print("All Jupyter Notebooks successfully created under 'notebooks/' directory.")
