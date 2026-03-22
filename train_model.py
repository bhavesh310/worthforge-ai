import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load dataset
df = pd.read_csv('dataset.csv')
df.columns = df.columns.str.strip()

# Encode Education Level
df['Education Level'] = df['Education Level'].map({
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3
})

# Encode Gender
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Encode Job Title
job_encoder = LabelEncoder()
df['Job Title'] = job_encoder.fit_transform(df['Job Title'])

df.dropna(inplace=True)

# Features and target
X = df[['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']]
y = df['Salary']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train with Random Forest for better accuracy
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print(f"✅ R² Score     : {r2_score(y_test, y_pred):.2f}")
print(f"✅ Avg Error    : ₹{mean_absolute_error(y_test, y_pred):,.0f}")

# Save
os.makedirs('/home/claude/model', exist_ok=True)
joblib.dump(model, '/home/claude/model/salary_model.pkl')
joblib.dump(job_encoder, '/home/claude/model/job_encoder.pkl')
print("✅ Model and encoder saved!")
print(f"\nJob Title classes: {list(job_encoder.classes_)}")