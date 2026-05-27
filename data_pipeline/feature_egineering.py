import pandas as pd
import re
import os

RAW_PATH = "/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/processed/cleaned_resumes.csv"


# -----------------------------
# SKILL DICTIONARY (CORE OF PROJECT)
# -----------------------------
# This is your "knowledge base"
# You can expand this later (VERY IMPORTANT for portfolio)
SKILL_SET = [
    "java", "python", "sql", "spring", "spring boot",
    "aws", "docker", "kubernetes", "mongodb",
    "react", "javascript", "machine learning", "nlp",
    "flask", "fastapi", "git", "linux"
]


# -----------------------------
# LOAD DATA
# -----------------------------
def load_data():
    return pd.read_csv(RAW_PATH)


# -----------------------------
# SKILL EXTRACTION FUNCTION
# -----------------------------
def extract_skills(text):
    """
    This function scans resume text and extracts known skills.
    """

    found_skills = []

    # Convert text to lowercase for matching
    text = str(text).lower()

    # Loop through skill dictionary
    for skill in SKILL_SET:

        # REGEX EXPLANATION:
        # r'\b' = word boundary
        #
        # ensures we match full words only
        # Example:
        # "java" matches → YES
        # "javascript" does NOT incorrectly match "java"
        pattern = r"\b" + re.escape(skill) + r"\b"

        if re.search(pattern, text):
            found_skills.append(skill)

    return found_skills


# -----------------------------
# FEATURE ENGINEERING PIPELINE
# -----------------------------
def build_features(df):

    # Extract skills from each resume
    df["skills"] = df["cleaned_resume"].apply(extract_skills)

    # Count number of skills found (important ML feature)
    df["skill_count"] = df["skills"].apply(len)

    return df


# -----------------------------
# SAVE FEATURED DATA
# -----------------------------
def save_data(df):
    OUTPUT_PATH = "/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/processed/cleaned_resumes_features.csv"
    os.makedirs(os.path.dirname(OUTPUT_PATH),exist_ok=True)
    df.to_csv(OUTPUT_PATH,index=False)
    print("\n✅ Feature data saved:", OUTPUT_PATH)


# -----------------------------
# MAIN PIPELINE
# -----------------------------
if __name__ == "__main__":
    df = load_data()

    df = build_features(df)

    save_data(df)

    print(df[["resume_text", "skills", "skill_count"]].head())