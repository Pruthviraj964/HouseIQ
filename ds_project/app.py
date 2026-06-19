"""
app.py — Flask Web Application for House Price Prediction
Run:  python app.py
"""

import os, json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'pipeline.pkl')
METRICS_PATH= os.path.join(BASE_DIR, 'models', 'metrics.json')

# ─── Load artefacts ──────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run  python train_model.py  first."
    )

pipeline = joblib.load(MODEL_PATH)
with open(METRICS_PATH) as f:
    metrics = json.load(f)

# ─── App ─────────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder='templates', static_folder='static')

# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', metrics=metrics)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accept JSON or form data, return price prediction.
    Body fields:
        area_sqft   : int
        bedrooms    : int
        bathrooms   : int
        age_years   : int
        garage_cars : int
        location    : str  (Urban | Suburban | Rural)
    """
    try:
        data = request.get_json(force=True) if request.is_json else request.form.to_dict()

        area        = float(data['area_sqft'])
        bedrooms    = int(data['bedrooms'])
        bathrooms   = int(data['bathrooms'])
        age         = int(data['age_years'])
        garage      = int(data['garage_cars'])
        location    = str(data['location'])

        # Basic validation
        if location not in ('Urban', 'Suburban', 'Rural'):
            return jsonify({'error': "location must be Urban, Suburban, or Rural"}), 400
        if area <= 0 or bedrooms < 1 or bathrooms < 1:
            return jsonify({'error': "Invalid input values"}), 400

        X = pd.DataFrame([{
            'area_sqft'  : area,
            'bedrooms'   : bedrooms,
            'bathrooms'  : bathrooms,
            'age_years'  : age,
            'garage_cars': garage,
            'location'   : location,
        }])

        price = float(pipeline.predict(X)[0])

        return jsonify({
            'predicted_price' : round(price, 2),
            'formatted'       : f"${price:,.0f}",
            'inputs'          : X.iloc[0].to_dict(),
        })

    except KeyError as e:
        return jsonify({'error': f"Missing field: {e}"}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/metrics')
def get_metrics():
    """Return model performance metrics as JSON."""
    return jsonify(metrics)


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model': metrics.get('model')})


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  🏠  House Price Predictor — Flask API")
    print(f"  Model : {metrics['model']}")
    print(f"  R²    : {metrics['r2']}")
    print(f"  MAE   : ${metrics['mae']:,.0f}")
    print("  URL   : http://127.0.0.1:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
