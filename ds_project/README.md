# 🏠 HouseIQ — End-to-End Data Science Project
### Internship Task 3 · Data Collection → Preprocessing → Model Training → Flask Deployment

---

## 📁 Project Structure

```
ds_project/
│
├── data/
│   ├── generate_data.py      ← Script to create the dataset
│   └── house_prices.csv      ← Generated dataset (1,000 rows)
│
├── models/
│   ├── pipeline.pkl          ← Trained ML pipeline (auto-generated)
│   └── metrics.json          ← Model performance metrics (auto-generated)
│
├── static/
│   ├── css/style.css         ← Stylesheet
│   ├── js/main.js            ← Frontend JavaScript
│   └── model_eval.png        ← Evaluation chart (auto-generated)
│
├── templates/
│   └── index.html            ← Jinja2 HTML template
│
├── app.py                    ← Flask application & REST API
├── train_model.py            ← ML pipeline: preprocess → train → save
├── requirements.txt          ← Python dependencies
└── README.md
```

---

## 🚀 Quick Start (3 steps)

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Generate data & train the model
```bash
# Generate dataset
python data/generate_data.py

# Train & save the model
python train_model.py
```

### Step 3 — Run the Flask app
```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 🧠 ML Pipeline Overview

| Stage | What happens |
|---|---|
| **Data Collection** | `generate_data.py` simulates 1,000 property records |
| **Preprocessing** | `StandardScaler` for numerics, `OneHotEncoder` for location |
| **Model Selection** | 3 models compared via 5-fold cross-validation |
| **Best Model** | Gradient Boosting (R² ≈ 0.985) |
| **Serialization** | `joblib` saves the full sklearn Pipeline |
| **Deployment** | Flask REST API + interactive web UI |

### Features Used
| Feature | Type |
|---|---|
| `area_sqft` | Numeric |
| `bedrooms` | Numeric |
| `bathrooms` | Numeric |
| `age_years` | Numeric |
| `garage_cars` | Numeric |
| `location` | Categorical (Urban / Suburban / Rural) |

---

## 🌐 API Endpoints

### POST `/predict`
Predicts the house price from JSON input.

**Request:**
```json
{
  "area_sqft"  : 1800,
  "bedrooms"   : 3,
  "bathrooms"  : 2,
  "age_years"  : 10,
  "garage_cars": 1,
  "location"   : "Suburban"
}
```

**Response:**
```json
{
  "predicted_price": 412500.00,
  "formatted"      : "$412,500",
  "inputs"         : { ... }
}
```

### GET `/metrics`
Returns model performance metrics.

### GET `/health`
Health-check endpoint.

---

## 🧪 Test the API with curl

```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"area_sqft":2000,"bedrooms":3,"bathrooms":2,"age_years":5,"garage_cars":1,"location":"Urban"}'
```

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Algorithm | Gradient Boosting Regressor |
| R² Score | ~0.985 |
| MAE | ~$19,900 |
| RMSE | ~$24,500 |
| Cross-validation | 5-fold |

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Flask** — Web framework & REST API
- **scikit-learn** — ML pipeline (preprocessing + model)
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Evaluation plots
- **joblib** — Model serialization

---

## 💡 Extending the Project

- Swap `GradientBoostingRegressor` for XGBoost / LightGBM for better performance
- Add a real dataset (e.g. Kaggle's "House Prices: Advanced Regression Techniques")
- Deploy to Heroku / Render / Railway using the included `requirements.txt`
- Add authentication to the API using Flask-JWT
- Containerize with Docker using a `Dockerfile`
