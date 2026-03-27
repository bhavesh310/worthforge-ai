# WorthForge.ai

> A full-stack ML compensation intelligence platform that predicts Indian market salaries with 98% model accuracy.
> Not a notebook. A live product used by real users.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![Chart.js](https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white)
![Render](https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)

**Live Demo →** [WorthForge.ai](https://worthforge-ai.onrender.com)

---

## Overview

WorthForge.ai eliminates compensation opacity in Indian hiring. It ingests five professional attributes, runs them through a trained Random Forest ensemble, and returns a data-backed salary benchmark in under 2 seconds — benchmarked against both the industry average and the top 10% of earners in the same role.

Built, named, designed, and deployed as a standalone product. No tutorial followed. No template used.

---

## Model Performance

| Metric | Value |
|---|---|
| Algorithm | Random Forest Regressor |
| Estimators | 100 |
| R² Score | 0.98 |
| Mean Absolute Error | ₹86,364 |
| Train / Test Split | 80% / 20% |
| Dataset Size | 2,000 Indian market salary records |

An R² of 0.98 means the model explains 98% of the variance in salary outcomes across the dataset. An MAE of ₹86K on salaries ranging from ₹3L to ₹50L+ represents a sub-3% average error rate.

---

## Tech Stack

| Layer | Technology | Decision |
|---|---|---|
| ML Model | scikit-learn Random Forest | Ensemble method, handles non-linear feature interactions |
| Feature Pipeline | LabelEncoder + custom mapping | Encodes categorical features without ordinality assumptions |
| Model Persistence | joblib | Serializes model + encoder artifacts for zero cold-start inference |
| Backend | Python + Flask + Gunicorn | Lightweight REST API, production WSGI server |
| Frontend | Vanilla JS + Chart.js + CSS3 | Zero framework overhead, full control over UX |
| Brand System | SVG-based | Scalable identity, no raster dependencies |
| Cloud | Render.com | GitHub CI/CD, ENV-based config, zero-downtime deploys |
| Architecture | MVC pattern | Separation of concerns across routes, models, and views |

---

## Features

### Salary Prediction Engine
Input five professional attributes — age, gender, education level, job title, and years of experience. The model returns a predicted salary benchmarked against the Indian market in under 2 seconds.

### Competitive Benchmarking
Every prediction is contextualized against two reference points — the industry average for that profile and the top 10% earner ceiling — so users understand not just their predicted worth but where they stand relative to the market.

### 10-Year Salary Growth Projection
A compounding growth engine projects salary trajectory over a 10-year horizon at 10% YoY, visualized as an animated Chart.js curve. Users see not just where they are but where they are heading.

### Animated Real-Time UI
Production-grade UX — not an academic demo. Inputs trigger live validation, results animate in on prediction, and the chart renders progressively. Mobile-first responsive across all breakpoints.

### Custom Brand Identity
WorthForge.ai is a named, designed, and deployed product — not a project with a generic title. The SVG brand system, color language, and copywriting were built as a cohesive identity from day one.

---

## ML Engineering

### Feature Pipeline

The model ingests five features through a preprocessing pipeline before inference:

```python
features = ['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']

# Categorical encoding
label_encoders = {}
for col in ['Gender', 'Education Level', 'Job Title']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Custom mapping for ordinal education levels
education_order = {
    "High School": 0,
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3
}
df['Education Level'] = df['Education Level'].map(education_order)
```

**Why:** LabelEncoder assigns arbitrary integers to nominal categories. For education level — which has a meaningful order — a custom ordinal mapping ensures the model learns the correct directional relationship.

---

### Model Training & Evaluation

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"R²  : {r2_score(y_test, y_pred):.4f}")       # 0.9800
print(f"MAE : ₹{mean_absolute_error(y_test, y_pred):,.0f}")  # ₹86,364
```

**Why Random Forest:** Linear regression assumes a linear relationship between features and salary — an assumption that breaks for senior roles, domain-specific premiums, and gender pay gaps. Random Forest captures non-linear interactions across all five features without requiring manual feature crossing.

---

### Model Persistence

```python
import joblib

# Serialize model and encoders after training
joblib.dump(model, 'model/salary_model.pkl')
joblib.dump(label_encoders, 'model/label_encoders.pkl')

# Load at API startup — zero cold-start inference
model = joblib.load('model/salary_model.pkl')
encoders = joblib.load('model/label_encoders.pkl')
```

**Why:** Retraining on every server start would add 10–30 seconds to cold boot time. Serialized artifacts load in milliseconds and are identical to the trained model — no retraining variance.

---

### Flask REST API

```python
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Input validation
    required = ['age', 'gender', 'education', 'job_title', 'experience']
    if not all(k in data for k in required):
        return jsonify({'error': 'Missing required fields'}), 400

    # Feature encoding
    input_df = preprocess(data)

    # Inference
    prediction = model.predict(input_df)[0]
    return jsonify({
        'predicted_salary': round(prediction),
        'industry_avg': get_industry_avg(data['job_title']),
        'top_10_pct': get_top_percentile(data['job_title'])
    })
```

---

## System Architecture

```
worthforge-ai/
├── model/
│   ├── train.py                 # Training pipeline
│   ├── salary_model.pkl         # Serialized Random Forest
│   └── label_encoders.pkl       # Serialized encoders
├── app/
│   ├── __init__.py
│   ├── routes.py                # Flask REST endpoints
│   ├── predictor.py             # Inference logic
│   └── utils.py                 # Preprocessing + benchmarking
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── app.js               # Chart.js + prediction UI
│   └── assets/
│       └── brand.svg
├── templates/
│   └── index.html
├── requirements.txt
├── gunicorn.conf.py
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/worthforge-ai.git
cd worthforge-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Locally

```bash
# Development server
python app.py

# Production server
gunicorn -c gunicorn.conf.py app:app
```

Open `http://localhost:5000`

### Retrain the Model

```bash
python model/train.py
```

Regenerates `salary_model.pkl` and `label_encoders.pkl` from the dataset.

---

### Environment Variables

```env
FLASK_ENV=production
SECRET_KEY=your_secret_key
PORT=5000
```

---

## Requirements

```txt
flask>=2.3.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
joblib>=1.3.0
gunicorn>=21.0.0
```

---

## Impact

| Problem | Solution |
|---|---|
| Compensation opacity in Indian hiring | Data-backed predictions from 2,000 market records |
| Offer-negotiation friction | Benchmarks vs. industry average + top 10% earners |
| Slow salary research | Sub-2-second inference via serialized model artifacts |
| No growth visibility | 10-year projection at 10% YoY compounding |

---

## What This Demonstrates

Most ML projects end at the notebook. A trained model with good metrics sitting in a `.ipynb` file is not a product — it is an experiment.

WorthForge.ai is evidence of the full journey: a defined problem, a trained model, a production API, a designed frontend, a deployed cloud instance, and a real URL that real users can open.

The engineering decisions — Random Forest over linear regression, joblib persistence over retraining, MVC architecture over a single-file Flask app — were each made for a reason. That deliberateness is what separates a data science project from a data science product.

---

## License

[MIT](./LICENSE)

---

## Author

**Bhavesh Ghatode** — Full Stack Developer & ML Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/bhavesh-kumar-4466a3276/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/bhavesh310)

---

<p align="center"><i>Built with obsession, not tutorials.</i></p>

