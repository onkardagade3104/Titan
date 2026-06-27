import shutil
import os

src_dir = r"C:\Users\mayur\.gemini\antigravity\brain\d76976c8-c0b5-42e8-abde-a8514e2e90a8"
dst_dir = r"c:\Users\mayur\Documents\DAlast\images"

os.makedirs(dst_dir, exist_ok=True)

images = [
    "monthly_revenue.png",
    "revenue_contribution.png",
    "price_distribution.png",
    "customer_clusters.png",
    "forecast_vs_actual.png"
]

for img in images:
    src_path = os.path.join(src_dir, img)
    dst_path = os.path.join(dst_dir, img)
    shutil.copy(src_path, dst_path)
    print(f"Copied {img} -> {dst_path}")

print("All images successfully saved to workspace images/ directory!")
