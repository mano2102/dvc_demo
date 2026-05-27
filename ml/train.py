import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib


# -----------------------------
# LOAD DATA
# -----------------------------
def load_data():
    return pd.read_csv("/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/processed/resume_scored.csv")


# -----------------------------
# CREATE LABELS (SUPERVISED LEARNING)
# -----------------------------
def create_labels(df):

    """
    Convert match_score → category label
    This is a simple rule-based labeling (common in real ML bootstrapping)
    """
   

    def label(score):
        if score >= 75:
            return "strong_fit"
        elif score >= 50:
            return "medium_fit"
        else:
            return "weak_fit"

    df["label"] = df["match_score"].apply(label)
    print("\n📊 LABEL DISTRIBUTION:")
    print(df["label"].value_counts())
    return df


# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
def build_features(df):

    # We use resume text as ML input
    X = df["cleaned_resume"]

    y = df["label"]

    # Convert text → numeric vectors
    vectorizer = TfidfVectorizer(max_features=1000)

    X_vec = vectorizer.fit_transform(X)

    return X_vec, y, vectorizer


# -----------------------------
# TRAIN MODEL
# -----------------------------
def train_model(X, y):

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,stratify=y
    )

    # Logistic Regression (simple + strong baseline model)
    model = LogisticRegression(class_weight="balanced", max_iter=1000)

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    print("\n📊 MODEL PERFORMANCE")
    print(classification_report(y_test, y_pred))

    return model


# -----------------------------
# SAVE MODEL
# -----------------------------
def save_model(model, vectorizer):

    joblib.dump(model, "ml/model.pkl")
    joblib.dump(vectorizer, "ml/vectorizer.pkl")

    print("\n✅ Model saved successfully")


# -----------------------------
# MAIN PIPELINE
# -----------------------------
if __name__ == "__main__":

    df = load_data()

    df = create_labels(df)

    X, y, vectorizer = build_features(df)

    model = train_model(X, y)

    save_model(model, vectorizer)