"""
Data Generation Script
Simulates a realistic house price dataset for the ML pipeline.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

area        = np.random.randint(500, 5000, n)
bedrooms    = np.random.randint(1, 6, n)
bathrooms   = np.random.randint(1, 4, n)
age         = np.random.randint(0, 50, n)
garage      = np.random.randint(0, 3, n)
location    = np.random.choice(['Urban', 'Suburban', 'Rural'], n)

loc_map     = {'Urban': 1.4, 'Suburban': 1.1, 'Rural': 0.85}
loc_factor  = np.array([loc_map[l] for l in location])

noise       = np.random.normal(0, 15000, n)
price       = (
    area * 120
    + bedrooms * 25000
    + bathrooms * 18000
    - age * 1500
    + garage * 20000
) * loc_factor + noise

price = np.clip(price, 50000, None).round(-2)

df = pd.DataFrame({
    'area_sqft'  : area,
    'bedrooms'   : bedrooms,
    'bathrooms'  : bathrooms,
    'age_years'  : age,
    'garage_cars': garage,
    'location'   : location,
    'price'      : price
})

df.to_csv('house_prices.csv', index=False)
print(f"Dataset saved: {len(df)} rows")
print(df.describe())
