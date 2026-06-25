import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_datasets():
    print("Generating Titan Watch Analytics Datasets...")
    
    os.makedirs("data", exist_ok=True)
    
    # 1. Product Catalog Data
    # Titan sub-brands and products
    brands = {
        "Fastrack": {"category": "Sports/Youth", "base_price": 2500, "price_std": 800, "smart_ratio": 0.3},
        "Sonata": {"category": "Economy/Analog", "base_price": 1200, "price_std": 300, "smart_ratio": 0.05},
        "Raga": {"category": "Women/Fashion", "base_price": 6500, "price_std": 2000, "smart_ratio": 0.1},
        "Octane": {"category": "Chronograph/Sports", "base_price": 8000, "price_std": 2500, "smart_ratio": 0.15},
        "Titan Smart": {"category": "Smartwatch", "base_price": 9500, "price_std": 3000, "smart_ratio": 1.0},
        "Nebula": {"category": "Luxury/Solid Gold", "base_price": 95000, "price_std": 30000, "smart_ratio": 0.0}
    }
    
    product_records = []
    prod_id = 1001
    
    for brand, info in brands.items():
        # Generate 8-15 products per brand
        num_products = np.random.randint(8, 15)
        for i in range(num_products):
            price = max(800, int(np.random.normal(info["base_price"], info["price_std"])))
            # Align smart capability
            is_smart = 1 if np.random.random() < info["smart_ratio"] else 0
            
            # Target gender
            if brand == "Raga":
                gender = "Female"
            elif brand == "Octane":
                gender = "Male"
            else:
                gender = np.random.choice(["Unisex", "Male", "Female"], p=[0.5, 0.3, 0.2])
                
            product_records.append({
                "product_id": f"PRD{prod_id}",
                "brand": brand,
                "category": info["category"],
                "price": price,
                "is_smart": is_smart,
                "gender": gender,
                "warranty_months": np.random.choice([12, 24], p=[0.7, 0.3])
            })
            prod_id += 1
            
    products_df = pd.DataFrame(product_records)
    products_df.to_csv("data/products.csv", index=False)
    print(f"Generated {len(products_df)} products saved to 'data/products.csv'")
    
    # 2. Sales Transactions
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2026, 6, 1)
    date_list = [start_date + timedelta(days=x) for x in range((end_date - start_date).days)]
    
    regions = ["North", "South", "East", "West"]
    channels = ["Exclusive Brand Outlet", "Multi-Brand Outlet", "Online E-commerce", "Titan.co.in Store"]
    
    sales_records = []
    
    for current_date in date_list:
        # Determine seasonal factor (e.g., Diwali in Oct/Nov, Year End in Dec)
        month = current_date.month
        day_of_week = current_date.weekday() # 5,6 are weekend
        
        seasonal_multiplier = 1.0
        if month in [10, 11]: # Festive season
            seasonal_multiplier = 1.6
        elif month in [5, 6]: # Summer wedding season/school reopen
            seasonal_multiplier = 1.2
        elif month == 12: # End of year gifting
            seasonal_multiplier = 1.4
            
        # Weekend multiplier
        weekend_multiplier = 1.3 if day_of_week >= 5 else 1.0
        
        # Daily sales transactions count
        num_sales_today = int(np.random.poisson(30) * seasonal_multiplier * weekend_multiplier)
        
        # Pick products, regions, channels
        chosen_indices = np.random.choice(len(products_df), size=num_sales_today)
        
        for idx in chosen_indices:
            product = products_df.iloc[idx]
            region = np.random.choice(regions)
            channel = np.random.choice(channels, p=[0.35, 0.25, 0.25, 0.15])
            
            # Volume sold
            units = np.random.choice([1, 2, 3, 5], p=[0.85, 0.10, 0.04, 0.01])
            
            # Discount (promotions on online e-commerce or during festive/summer months)
            discount = 0.0
            if channel == "Online E-commerce" and np.random.random() < 0.4:
                discount = np.random.choice([0.05, 0.10, 0.15, 0.20])
            elif month in [10, 11, 12] and np.random.random() < 0.3:
                discount = np.random.choice([0.10, 0.15, 0.20, 0.25])
                
            revenue = int(product["price"] * units * (1 - discount))
            
            # Simple marketing spend attribution for the day (e.g. for forecasting)
            marketing_spend = 0
            if month in [10, 11, 12] or channel == "Online E-commerce":
                marketing_spend = np.random.randint(50, 500)
                
            sales_records.append({
                "transaction_date": current_date.strftime("%Y-%m-%d"),
                "product_id": product["product_id"],
                "region": region,
                "sales_channel": channel,
                "units_sold": units,
                "discount_percentage": discount,
                "net_revenue": revenue,
                "marketing_spend_per_unit": marketing_spend
            })
            
    sales_df = pd.DataFrame(sales_records)
    sales_df.to_csv("data/sales.csv", index=False)
    print(f"Generated {len(sales_df)} sales transactions saved to 'data/sales.csv'")
    
    # 3. Customer Reviews & Demographics
    feedback_records = []
    # Generate feedback for a subset of transactions
    feedback_sample = sales_df.sample(n=min(15000, len(sales_df) // 4))
    
    # Age profiles per brand
    brand_ages = {
        "Fastrack": [16, 25],
        "Sonata": [25, 60],
        "Raga": [20, 45],
        "Octane": [18, 35],
        "Titan Smart": [18, 40],
        "Nebula": [35, 75]
    }
    
    triggers = ["Self-reward", "Gifting (Anniversary/Birthday)", "Wedding", "Festive Purchase", "Tech Upgrade"]
    
    for _, row in feedback_sample.iterrows():
        prod_id = row["product_id"]
        prod_info = products_df[products_df["product_id"] == prod_id].iloc[0]
        brand = prod_info["brand"]
        
        # Age distribution
        age_range = brand_ages[brand]
        age = int(np.random.uniform(age_range[0], age_range[1]))
        
        # Ratings (High for luxury, moderate/high generally)
        if brand == "Nebula":
            rating = np.random.choice([4, 5], p=[0.3, 0.7])
            sentiment = np.random.uniform(0.6, 1.0)
            trigger = np.random.choice(["Gifting (Anniversary/Birthday)", "Wedding", "Self-reward"], p=[0.4, 0.4, 0.2])
        elif brand == "Titan Smart":
            rating = np.random.choice([2, 3, 4, 5], p=[0.1, 0.15, 0.4, 0.35])
            sentiment = np.random.uniform(0.1, 0.8)
            trigger = "Tech Upgrade"
        elif brand == "Fastrack":
            rating = np.random.choice([3, 4, 5], p=[0.2, 0.5, 0.3])
            sentiment = np.random.uniform(0.2, 0.7)
            trigger = np.random.choice(["Self-reward", "Gifting (Anniversary/Birthday)"], p=[0.7, 0.3])
        else:
            rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.05, 0.15, 0.45, 0.3])
            sentiment = np.random.uniform(-0.1, 0.8)
            trigger = np.random.choice(triggers)
            
        feedback_records.append({
            "product_id": prod_id,
            "brand": brand,
            "customer_age": age,
            "customer_gender": prod_info["gender"] if prod_info["gender"] != "Unisex" else np.random.choice(["Male", "Female"]),
            "rating": rating,
            "sentiment_score": round(sentiment, 2),
            "purchase_trigger": trigger
        })
        
    feedback_df = pd.DataFrame(feedback_records)
    feedback_df.to_csv("data/customer_feedback.csv", index=False)
    print(f"Generated {len(feedback_df)} customer reviews saved to 'data/customer_feedback.csv'")

if __name__ == "__main__":
    generate_datasets()
