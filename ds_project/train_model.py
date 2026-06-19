"""
train_model.py
End-to-End ML Pipeline: preprocessing → training → evaluation → saving
"""

import os, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, 'data', 'house_prices.csv')
MODEL_DIR   = os.path.join(BASE_DIR, 'models')
STATIC_DIR  = os.path.join(BASE_DIR, 'static')
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows | columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# 2. FEATURE / TARGET SPLIT
# ─────────────────────────────────────────────
X = df.drop('price', axis=1)
y = df['price']

num_features = ['area_sqft', 'bedrooms', 'bathrooms', 'age_years', 'garage_cars']
cat_features = ['location']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─────────────────────────────────────────────
# 3. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
preprocessor = ColumnTransformer([
    ('num', StandardScaler(),                          num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'),    cat_features),
])

# ─────────────────────────────────────────────
# 4. MODEL COMPARISON
# ─────────────────────────────────────────────
candidates = {
    'Ridge Regression'       : Ridge(alpha=1.0),
    'Random Forest'          : RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting'      : GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42),
}

results = {}
for name, model in candidates.items():
    pipe = Pipeline([('pre', preprocessor), ('model', model)])
    cv   = cross_val_score(pipe, X_train, y_train, cv=5, scoring='r2')
    results[name] = cv.mean()
    print(f"  {name:25s}  CV R²={cv.mean():.4f}  ±{cv.std():.4f}")

best_name  = max(results, key=results.get)
best_model = candidates[best_name]
print(f"\nBest model: {best_name}")

# ─────────────────────────────────────────────
# 5. FINAL TRAINING & EVALUATION
# ─────────────────────────────────────────────
final_pipe = Pipeline([('pre', preprocessor), ('model', best_model)])
final_pipe.fit(X_train, y_train)

y_pred = final_pipe.predict(X_test)
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

metrics = {
    'model'     : best_name,
    'mae'       : round(mae, 2),
    'rmse'      : round(rmse, 2),
    'r2'        : round(r2, 4),
    'train_size': int(len(X_train)),
    'test_size' : int(len(X_test)),
}
print(f"\nTest  MAE : ${mae:,.0f}")
print(f"Test  RMSE: ${rmse:,.0f}")
print(f"Test  R²  : {r2:.4f}")

# ─────────────────────────────────────────────
# 6. SAVE ARTEFACTS
# ─────────────────────────────────────────────
joblib.dump(final_pipe, os.path.join(MODEL_DIR, 'pipeline.pkl'))
with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)
print("\nModel & metrics saved to /models/")

# ─────────────────────────────────────────────
# 7. PLOTS
# ─────────────────────────────────────────────
# Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor('#1a1a2e')
for ax in axes:
    ax.set_facecolor('#16213e')

axes[0].scatter(y_test, y_pred, alpha=0.5, color='#e94560', s=20)
lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(lim, lim, 'w--', lw=1)
axes[0].set_xlabel('Actual Price', color='white')
axes[0].set_ylabel('Predicted Price', color='white')
axes[0].set_title('Actual vs Predicted', color='white', fontweight='bold')
axes[0].tick_params(colors='white')

residuals = y_test - y_pred
axes[1].hist(residuals, bins=40, color='#0f3460', edgecolor='#e94560', linewidth=0.5)
axes[1].axvline(0, color='white', linestyle='--', lw=1)
axes[1].set_xlabel('Residual ($)', color='white')
axes[1].set_ylabel('Count', color='white')
axes[1].set_title('Residual Distribution', color='white', fontweight='bold')
axes[1].tick_params(colors='white')

plt.tight_layout()
plt.savefig(os.path.join(STATIC_DIR, 'model_eval.png'), dpi=100, bbox_inches='tight')
plt.close()
print("Evaluation plot saved to /static/model_eval.png")
