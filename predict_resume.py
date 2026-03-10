import joblib
import pandas as pd


# =========================
# Load Saved Model & Tools
# =========================

model = joblib.load("resume_shortlist_model.pkl")
scaler = joblib.load("scaler.pkl")
job_encoder = joblib.load("job_encoder.pkl")
degree_encoder = joblib.load("degree_encoder.pkl")


# =========================
# Resume Prediction Function
# =========================

def predict_resume(candidate_data):

    # Convert dictionary to DataFrame
    df = pd.DataFrame([candidate_data])

    # Encode categorical features
    df["job_title"] = job_encoder.transform(df["job_title"])
    df["degree"] = degree_encoder.transform(df["degree"])

    # Ensure feature order matches training dataset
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

    # Random Forest does not require scaling,
    # but keeping it consistent with training pipeline
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    # =========================
    # Generate Feedback
    # =========================

    feedback = []

    if candidate_data["skills_match_percentage"] < candidate_data["required_skills_level"]:
        feedback.append("Increase skills match to job requirements.")

    if candidate_data["GPA"] < 7.5:
        feedback.append("Improve academic performance (GPA).")

    if candidate_data["years_experience"] < candidate_data["required_experience"]:
        feedback.append("Gain more relevant work experience.")

    if candidate_data["project_quality_score"] < 7:
        feedback.append("Improve project quality and complexity.")

    if candidate_data["internship_experience"] == 0:
        feedback.append("Add internship experience.")

    if candidate_data["certifications_count"] < 1:
        feedback.append("Obtain relevant certifications.")

    if candidate_data["university_tier"] > 2:
        feedback.append("Add strong academic or external achievements.")

    # Clean Python float conversion
    result = {
        "Shortlisted": int(prediction),
        "Shortlist Probability (%)": float(round(probability * 100, 2)),
        "Resume Score (/100)": float(round(probability * 100, 2)),
        "Feedback": feedback if prediction == 0 else ["Strong profile. Keep improving!"]
    }

    return result


# =========================
# Example Test Case
# =========================

if __name__ == "__main__":

    sample_candidate = {
    "job_title": "Data Scientist",
    "degree": "M.Tech",
    "university_tier": 1,
    "GPA": 9.1,
    "years_experience": 3,
    "projects_count": 5,
    "project_quality_score": 9,
    "skills_match_percentage": 92,
    "certifications_count": 2,
    "achievements_score": 8,
    "internship_experience": 1,
    "hackathon_wins": 2,
    "required_experience": 2,
    "required_skills_level": 80,
    "company_tier": 2
}

    result = predict_resume(sample_candidate)

    print("\n===== Prediction Result =====")
    print(result)