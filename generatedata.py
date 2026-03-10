import pandas as pd
import random
import numpy as np

NUM_ROWS = 10000

job_titles = [
    "Data Scientist", "Software Engineer", "ML Engineer",
    "Backend Developer", "Frontend Developer",
    "AI Engineer", "DevOps Engineer",
    "Data Analyst", "Cloud Engineer",
    "Cybersecurity Analyst", "Full Stack Developer",
    "Mobile Developer", "Data Engineer"
]

degrees = ["B.Tech", "M.Tech", "B.Sc", "M.Sc", "MBA"]

data = []

for i in range(NUM_ROWS):
    
    job_title = random.choice(job_titles)
    degree = random.choice(degrees)
    university_tier = random.randint(1, 3)
    
    GPA = round(random.uniform(6.0, 9.8), 2)
    years_experience = random.randint(0, 5)
    projects_count = random.randint(1, 6)
    project_quality_score = random.randint(4, 10)
    skills_match_percentage = random.randint(40, 100)
    certifications_count = random.randint(0, 4)
    achievements_score = random.randint(1, 10)
    internship_experience = random.randint(0, 1)
    hackathon_wins = random.randint(0, 3)
    
    required_experience = random.randint(0, 4)
    required_skills_level = random.randint(60, 90)
    company_tier = random.randint(1, 3)

    # 🎯 Shortlisting Probability Logic
    score = 0
    
    if skills_match_percentage > required_skills_level:
        score += 3
    if GPA > 7.5:
        score += 2
    if years_experience >= required_experience:
        score += 2
    if project_quality_score > 7:
        score += 2
    if internship_experience == 1:
        score += 1
    if certifications_count > 1:
        score += 1
    if university_tier == 1:
        score += 1
    if hackathon_wins > 0:
        score += 1

    # Normalize probability
    shortlist_probability = score / 13
    
    shortlisted = 1 if shortlist_probability > 0.55 else 0

    data.append([
        i+1, job_title, degree, university_tier, GPA,
        years_experience, projects_count, project_quality_score,
        skills_match_percentage, certifications_count,
        achievements_score, internship_experience,
        hackathon_wins, required_experience,
        required_skills_level, company_tier,
        shortlisted
    ])

columns = [
    "candidate_id", "job_title", "degree", "university_tier", "GPA",
    "years_experience", "projects_count", "project_quality_score",
    "skills_match_percentage", "certifications_count",
    "achievements_score", "internship_experience",
    "hackathon_wins", "required_experience",
    "required_skills_level", "company_tier",
    "shortlisted"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("synthetic_resume_dataset_10000.csv", index=False)

print("Dataset generated successfully!")