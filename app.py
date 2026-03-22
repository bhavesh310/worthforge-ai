from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# ✅ Load model AND job encoder
model = joblib.load('model/salary_model.pkl')
job_encoder = joblib.load('model/job_encoder.pkl')

# ✅ Industry average & top earner benchmarks per job (LPA)
job_benchmarks = {
    "Software Engineer":  {"avg": 8.5,  "top": 22.0},
    "Data Analyst":       {"avg": 6.0,  "top": 16.0},
    "Data Scientist":     {"avg": 10.0, "top": 28.0},
    "Senior Manager":     {"avg": 18.0, "top": 40.0},
    "Sales Associate":    {"avg": 4.5,  "top": 12.0},
    "Product Manager":    {"avg": 14.0, "top": 35.0},
    "Director":           {"avg": 28.0, "top": 60.0},
    "Marketing Analyst":  {"avg": 5.5,  "top": 14.0},
    "Financial Analyst":  {"avg": 6.5,  "top": 18.0},
    "Project Manager":    {"avg": 10.0, "top": 25.0},
    "HR Manager":         {"avg": 7.0,  "top": 18.0},
    "Business Analyst":   {"avg": 7.5,  "top": 20.0},
    "Operations Manager": {"avg": 10.0, "top": 24.0},
    "Senior Engineer":    {"avg": 16.0, "top": 38.0},
    "Consultant":         {"avg": 10.0, "top": 26.0},
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age_str        = request.form.get('age', '').strip()
        gender         = request.form.get('gender', '').strip()
        education      = request.form.get('education', '').strip()
        job_title      = request.form.get('jobtitle', '').strip()
        experience_str = request.form.get('experience', '').strip()

        if not all([age_str, gender, education, job_title, experience_str]):
            return render_template('index.html',
                error="⚠️ Please fill in all fields before predicting.")

        age        = float(age_str)
        experience = float(experience_str)

        education_map = {"Bachelor's": 1, "Master's": 2, "PhD": 3}
        gender_map    = {"Male": 0, "Female": 1}

        education_num = education_map.get(education, 1)
        gender_num    = gender_map.get(gender, 0)

        try:
            job_num = job_encoder.transform([job_title])[0]
        except ValueError:
            job_num = 0

        input_data   = np.array([[age, gender_num, education_num, job_num, experience]])
        prediction   = model.predict(input_data)
        salary_inr   = round(float(prediction[0]), 2)
        salary_lakhs = round(salary_inr / 100000, 2)

        bench   = job_benchmarks.get(job_title, {"avg": 8.0, "top": 20.0})
        avg_lpa = bench["avg"]
        top_lpa = bench["top"]

        return render_template('index.html',
            salary_lakhs        = salary_lakhs,
            avg_lpa             = avg_lpa,
            top_lpa             = top_lpa,
            job_title           = job_title,
            selected_education  = education,
            selected_experience = experience,
            selected_age        = int(age),
            selected_gender     = gender,
            selected_job        = job_title,
        )

    except Exception as e:
        return render_template('index.html',
            error=f"⚠️ Something went wrong: {str(e)}")

# ✅ Render.com uses PORT env variable
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)