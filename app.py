from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load('model/salary_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    experience = float(request.form['experience'])
    education = request.form['education']
    
    # Map education to numeric
    education_map = {'Bachelors': 1, 'Masters': 2, 'PhD': 3}
    education_num = education_map.get(education, 1)

    # Make prediction
    prediction = model.predict([[experience, education_num]])
    salary = round(prediction[0], 2)

    return render_template('index.html', prediction_text=f'Predicted Salary: ${salary}')

if __name__ == "__main__":
    app.run(debug=True)
