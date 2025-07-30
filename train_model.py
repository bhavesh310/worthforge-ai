import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os

# Load dataset
df = pd.read_csv('dataset.csv')
df.columns = df.columns.str.strip()

# Map 'Education Level'
df['Education Level'] = df['Education Level'].map({'Engineer': 1,'Bachelors': 2, 'Masters': 3, 'PhD': 4})

# Drop rows with NaN (after mapping or missing values)
df.dropna(inplace=True)

# Features and target
X = df[['Years of Experience', 'Education Level']]
y = df['Salary']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# ✅ Create 'model' directory before saving
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/salary_model.pkl')

print("✅ Model trained and saved successfully!")
