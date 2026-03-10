from flask import Flask, render_template, request
import joblib
import pandas as pd
import random

app = Flask(__name__)

# =========================
# Load ML Model
# =========================

model = joblib.load("resume_shortlist_model.pkl")
job_encoder = joblib.load("job_encoder.pkl")
degree_encoder = joblib.load("degree_encoder.pkl")

# =========================
# Job Skill Definitions
# =========================

JOB_SKILLS = {
    "Data Scientist": ["python", "machine learning", "pandas", "numpy", "sql"],
    "Software Engineer": ["java", "python", "data structures", "algorithms", "git"],
    "ML Engineer": ["python", "machine learning", "tensorflow", "pytorch", "deep learning"],
    "Backend Developer": ["nodejs", "python", "sql", "api", "database"]
}

# =========================
# Market Data
# =========================

JOB_MARKET = {
    "Data Scientist": {"total_jobs": 1200, "avg_salary": 12},
    "Software Engineer": {"total_jobs": 1500, "avg_salary": 10},
    "ML Engineer": {"total_jobs": 800, "avg_salary": 15},
    "Backend Developer": {"total_jobs": 900, "avg_salary": 9}
}

BASE_SALARY = {
    "Data Scientist": 8,
    "Software Engineer": 7,
    "ML Engineer": 10,
    "Backend Developer": 6
}

# =========================
# Interview Questions
# =========================

INTERVIEW_QUESTIONS = {
    "Data Scientist": {
        "easy": [
            "What is supervised learning?",
            "Explain mean vs median."
        ],
        "medium": [
            "Explain bias-variance tradeoff.",
            "What is cross-validation?"
        ],
        "hard": [
            "How does XGBoost work?",
            "Explain regularization mathematically."
        ],
        "coding": [
            "Implement Linear Regression from scratch.",
            "Remove duplicates from a list."
        ]
    },
    "Software Engineer": {
        "easy": [
            "What is OOP?",
            "What is REST API?"
        ],
        "medium": [
            "Explain multithreading.",
            "Difference between stack and heap?"
        ],
        "hard": [
            "Design scalable system architecture.",
            "Explain CAP theorem."
        ],
        "coding": [
            "Reverse a linked list.",
            "Longest substring without repeating characters."
        ]
    }
}

# =========================
# Utility Functions
# =========================

def calculate_skill_match(job_title, user_skills):
    required = JOB_SKILLS.get(job_title, [])
    user = [s.strip().lower() for s in user_skills.split(",")]
    matched = sum(1 for s in required if s in user)
    if len(required) == 0:
        return 50
    return int((matched / len(required)) * 100)

def predict_resume(candidate_data):
    df = pd.DataFrame([candidate_data])
    df["job_title"] = job_encoder.transform(df["job_title"])
    df["degree"] = degree_encoder.transform(df["degree"])

    feature_order = [
        "job_title", "degree", "university_tier", "GPA",
        "years_experience", "projects_count",
        "project_quality_score", "skills_match_percentage",
        "certifications_count", "achievements_score",
        "internship_experience", "hackathon_wins",
        "required_experience", "required_skills_level",
        "company_tier"
    ]

    df = df[feature_order]

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "shortlisted": int(prediction),
        "score": float(round(probability * 100, 2))
    }

def analyze_market(job_title, user_skills):
    data = JOB_MARKET.get(job_title)
    required = JOB_SKILLS.get(job_title, [])
    user = [s.strip().lower() for s in user_skills.split(",")]

    matched = [s for s in required if s in user]
    missing = [s for s in required if s not in user]

    skill_gap = int((len(missing) / len(required)) * 100) if required else 0

    return {
        "total_jobs": data["total_jobs"],
        "avg_salary": data["avg_salary"],
        "matched_skills": matched,
        "missing_skills": missing,
        "skill_gap_percent": skill_gap
    }

def predict_salary(job_title, experience, skill_match, degree, internship, certifications):
    salary = BASE_SALARY.get(job_title, 6)
    salary += experience * 1.2
    salary += (skill_match / 100) * 3

    if degree in ["M.Tech", "M.Sc", "MBA"]:
        salary += 1.5
    if internship == 1:
        salary += 0.8
    if certifications >= 1:
        salary += 0.5

    salary = round(salary, 2)

    return {
        "predicted_salary": salary,
        "salary_range_low": round(salary - 1.5, 2),
        "salary_range_high": round(salary + 1.5, 2)
    }

# =========================
# Routes
# =========================

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    skill_match = None

    if request.method == "POST":
        job_title = request.form["job_title"]
        degree = request.form["degree"]
        skills = request.form["skills_input"]

        skill_match = calculate_skill_match(job_title, skills)

        candidate = {
            "job_title": job_title,
            "degree": degree,
            "university_tier": 2,
            "GPA": float(request.form["GPA"]),
            "years_experience": int(request.form["years_experience"]),
            "projects_count": int(request.form["projects_count"]),
            "project_quality_score": int(request.form["project_strength"]),
            "skills_match_percentage": skill_match,
            "certifications_count": int(request.form["certifications_count"]),
            "achievements_score": 6,
            "internship_experience": int(request.form["internship_experience"]),
            "hackathon_wins": 0,
            "required_experience": 2,
            "required_skills_level": 75,
            "company_tier": 2
        }

        result = predict_resume(candidate)

    return render_template("index.html", result=result, skill_match=skill_match)

@app.route("/market", methods=["GET", "POST"])
def market():
    result = None
    if request.method == "POST":
        result = analyze_market(
            request.form["job_title"],
            request.form["skills_input"]
        )
    return render_template("market.html", result=result)

@app.route("/salary", methods=["GET", "POST"])
def salary():
    result = None
    if request.method == "POST":
        skill_match = calculate_skill_match(
            request.form["job_title"],
            request.form["skills_input"]
        )

        result = predict_salary(
            request.form["job_title"],
            int(request.form["years_experience"]),
            skill_match,
            request.form["degree"],
            int(request.form["internship_experience"]),
            int(request.form["certifications_count"])
        )

    return render_template("salary.html", result=result)

@app.route("/interview", methods=["GET", "POST"])
def interview():
    questions = None
    random_question = None

    if request.method == "POST":
        job = request.form["job_title"]
        difficulty = request.form["difficulty"]

        data = INTERVIEW_QUESTIONS.get(job)
        if data and difficulty in data:
            questions = data[difficulty]
            random_question = random.choice(data[difficulty])

    return render_template(
        "interview.html",
        questions=questions,
        random_question=random_question
    )

if __name__ == "__main__":
    app.run(debug=True)