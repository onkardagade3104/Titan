# Titan ChronoAnalytics: Premium Brand & Sales Intelligence Hub

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-Latest-blue.svg)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An advanced, data science and predictive analytics pipeline tailored for **Titan Watch Company**. This project analyzes multi-brand performance, segments customer cohorts, and builds machine learning models to forecast future revenue trends. It is designed to model real-world business challenges in product positioning, demand planning, and customer profiling.

---

## 🌟 Key Business Objectives & Insights

Titan Company Limited operates a diverse product portfolio catering to multiple customer demographics. This project answers critical executive questions:
1. **Brand cannibalization vs. brand alignment**: How do Sonata (economy), Fastrack (youth), Raga (women/fashion), and Nebula (solid-gold luxury) capture distinct target audiences?
2. **Sales Channel Performance**: E-commerce stores vs. Exclusive Brand Outlets (EBOs).
3. **Seasonality & Marketing Efficiency**: Optimizing marketing attribution and discount strategies during peak festive (Diwali) and wedding seasons.

---

## 📂 Project Architecture

```directory
Titan-ChronoAnalytics/
│
├── data/                             # Generated & processed datasets
│   ├── products.csv                  # Product specs, pricing tiers, and brand labels
│   ├── sales.csv                     # Daily sales transactions (2024-2026)
│   └── customer_feedback.csv         # Ratings, sentiment scores, and buying triggers
│
├── notebooks/                        # Core analytics pipelines
│   ├── 01_exploratory_data_analysis.ipynb # Visualizing trends, seasonality, & channels
│   ├── 02_customer_segmentation.ipynb      # K-Means clustering of customer profiles
│   └── 03_demand_forecasting.ipynb        # ML forecasting of future sales revenue
│
├── src/                              # Reusable source scripts
│   ├── data_generator.py             # Generates realistic synthetic datasets
│   └── generate_notebooks.py         # Automates notebook skeleton compilation
│
├── requirements.txt                  # Python dependencies
└── README.md                         # Portfolio documentation
```

---

## 📊 Analytical Methodology

### 1. Exploratory Data Analysis (EDA)
- **Time-Series Revenue Analysis**: Tracks seasonal revenue spikes (over +60% increase during Diwali in October/November and +40% in December).
- **Price Elasticity**: Compares high-volume/low-margin brands (Sonata) against low-volume/ultra-high-margin luxury brands (Nebula).
- **Sentiment Profiling**: Correlates average customer rating with text sentiment scores across product categories.

### 2. Customer Segmentation (K-Means Clustering)
Using **Scikit-Learn's K-Means Algorithm**, customers are grouped into 4 distinct target segments based on age, product purchase price, rating, and purchasing triggers:
* **Cluster 0: The Value Seekers (Sonata)**: High-age utility buyers focused on economy watches.
* **Cluster 1: The Youth & Sports Segment (Fastrack)**: Younger demographic driven by lifestyle, self-reward, and sports styling.
* **Cluster 2: Premium Gifting & Luxury (Nebula / Raga)**: Occasion-driven high-spending cohort (anniversaries, weddings, gifting).
* **Cluster 3: Smart Tech Early-Adopters (Titan Smart)**: Tech-driven consumers looking for smart integrations.

### 3. Demand Forecasting Model
- **Algorithm**: Random Forest Regressor.
- **Features**: Historical sales lag features (1-day, 7-day lags), promotion indicator, festive seasonality flags, and marketing spend metrics.
- **Business Application**: Enables Titan's supply chain team to plan manufacturing runs, avoiding stockouts during seasonal demand peaks.

---

## 🚀 How to Run the Project

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/titan-chronoanalytics.git
   cd titan-chronoanalytics
   ```

2. **Set up Virtual Environment & Install Dependencies**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Generate Datasets & Notebooks**:
   ```bash
   python src/data_generator.py
   python src/generate_notebooks.py
   ```

4. **Run Jupyter Notebooks**:
   ```bash
   jupyter notebook
   ```
   Open `notebooks/01_exploratory_data_analysis.ipynb` to begin exploring!

---

## 🎯 Placement Ready Features
- **Industry Case-Study**: Mimics real business metrics monitored by luxury fashion retailers.
- **Machine Learning Integration**: Highlights regression and clustering pipelines.
- **Clean Code Architecture**: Separates data processing logic from exploratory notebooks.
