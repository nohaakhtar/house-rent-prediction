"""
Generates a synthetic but realistically-structured house rent dataset for Indian cities.
Rent is built from a genuine underlying formula + noise, so models trained on it behave
the way models trained on real rent data behave (city and size matter most, floor/age
matter a little, furnishing gives a moderate premium).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 2000

cities = ["Mumbai", "Delhi", "Bangalore", "Pune", "Dehradun", "Hyderabad"]
city_base_rent = {  # base rent per sqft, roughly reflects real relative cost of living
    "Mumbai": 55,
    "Delhi": 40,
    "Bangalore": 38,
    "Pune": 28,
    "Hyderabad": 26,
    "Dehradun": 15,
}

furnishing_levels = ["Unfurnished", "Semi-Furnished", "Furnished"]
furnishing_premium = {"Unfurnished": 1.0, "Semi-Furnished": 1.15, "Furnished": 1.35}

area_types = ["Super Area", "Carpet Area", "Built Area"]
tenant_preferred = ["Bachelors", "Family", "Bachelors/Family"]

rows = []
for _ in range(N):
    city = np.random.choice(cities)
    size = np.random.randint(300, 2500)          # sq ft
    bhk = np.random.randint(1, 5)                # bedrooms
    bathroom = min(bhk, np.random.randint(1, 4))
    floor = np.random.randint(0, 25)
    total_floors = floor + np.random.randint(0, 15)
    age = np.random.randint(0, 40)                # years since built
    furnishing = np.random.choice(furnishing_levels)
    area_type = np.random.choice(area_types)
    tenant_pref = np.random.choice(tenant_preferred)

    base = city_base_rent[city] * size
    bhk_factor = 1 + (bhk - 1) * 0.12
    age_penalty = max(0.7, 1 - age * 0.006)
    floor_bonus = 1 + min(floor, 15) * 0.004

    rent = base * bhk_factor * furnishing_premium[furnishing] * age_penalty * floor_bonus
    rent *= np.random.normal(1.0, 0.08)  # noise
    rent = max(2000, round(rent, -2))     # floor at 2000, round to nearest 100

    rows.append({
        "City": city,
        "Size_sqft": size,
        "BHK": bhk,
        "Bathroom": bathroom,
        "Floor": floor,
        "Total_Floors": total_floors,
        "Building_Age": age,
        "Furnishing_Status": furnishing,
        "Area_Type": area_type,
        "Tenant_Preferred": tenant_pref,
        "Rent": int(rent),
    })

df = pd.DataFrame(rows)
df.to_csv("/home/claude/house-rent-prediction/data/house_rent_data.csv", index=False)
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"Rent range: {df['Rent'].min()} - {df['Rent'].max()}")
