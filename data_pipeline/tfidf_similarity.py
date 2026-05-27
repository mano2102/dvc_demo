import pandas as pd
import os

# TF-IDF converts text → numeric vectors
from sklearn.feature_extraction.text import TfidfVectorizer

# Measures similarity between vectors
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# LOAD DATA
# -----------------------------
def load_data():
    return pd.read_csv("/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/processed/cleaned_resumes.csv")


# -----------------------------
# TF-IDF + SIMILARITY ENGINE
# -----------------------------
def compute_similarity(df):

    """
    We simulate job description matching.
    In real system → job description comes from API input.
    """

    # Example job description (you will replace this later via FastAPI input)
    job_description = """
    backend engineer required java spring boot aws docker microservices
    """

    # Combine resume + job description into one corpus
    corpus = list(df["cleaned_resume"]) + [job_description]

    # -----------------------------
    # STEP 1: Convert text → vectors
    # -----------------------------
    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(corpus)

    # -----------------------------
    # STEP 2: Compute similarity
    # -----------------------------
    # Last vector = job description
    job_vector = tfidf_matrix[-1]

    # All resume vectors
    resume_vectors = tfidf_matrix[:-1]

    # cosine similarity between each resume and job description
    similarity_scores = cosine_similarity(resume_vectors, job_vector)

    # Convert to 1D array
    df["match_score"] = similarity_scores.flatten()

    return df


# -----------------------------
# FEATURE PIPELINE
# -----------------------------
def run_pipeline():

    df = load_data()

    df = compute_similarity(df)

    # Convert score to percentage
    df["match_score"] = (df["match_score"] * 100).round(2)

    return df


# -----------------------------
# SAVE OUTPUT
# -----------------------------
def save_data(df):
    OUTPUT_PATH = "/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/processed/resume_scored.csv"
    os.makedirs(os.path.dirname(OUTPUT_PATH),exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print("\n✅ Similarity scores saved to:", OUTPUT_PATH)


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    df = run_pipeline()

    save_data(df)

    print(df[["resume_text", "match_score"]].head())