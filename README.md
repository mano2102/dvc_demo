📌 SmartHire AI — Resume Screening ML + MLOps System
🚀 End-to-End Machine Learning Pipeline (Fully Free Stack)

SmartHire AI is a production-style ML + MLOps system that automatically analyzes resumes and matches them with job descriptions using NLP and machine learning.

It provides:

🎯 Resume–Job Match Score (0–100)
🧠 Skill Extraction
📊 Skill Gap Analysis
🏆 Fit Prediction (Strong / Moderate / Weak)

This project demonstrates a complete end-to-end ML lifecycle:
data ingestion → preprocessing → training → tracking → deployment.

🧠 Problem Statement

Manual resume screening is:

Time-consuming ⏳
Subjective ❌
Hard to scale 📉

👉 This system automates candidate screening using NLP + ML.

⚙️ System Architecture
User
  ↓
FastAPI Backend
  ↓
ML Inference Layer
  ↓
MLflow (Model Tracking - Local)
  ↓
ML Training Pipeline
  ↓
DVC (Data Version Control - Local)
  ↓
Raw Resume Dataset
🏗️ End-to-End ML Pipeline
1. Data Ingestion

We use:

Kaggle resume datasets OR
Synthetic resume generator

Stored in:

data/raw/
2. Data Versioning (DVC - FREE MODE)

We use DVC locally to track dataset versions.

Initialize:
dvc init
Track dataset:
dvc add data/raw/resumes.csv

👉 Only metadata goes to GitHub
👉 Data stays locally (FREE, no cloud required)

3. Data Preprocessing

Steps:

Lowercasing text
Removing special characters
Cleaning resume text
Tokenization

Output:

data/processed/
4. Feature Engineering

We extract features like:

TF-IDF vectors
Skill overlap score
Cosine similarity (Resume vs Job Description)
Keyword match score
5. Model Training

We train ML models:

Logistic Regression (baseline)
Random Forest
XGBoost (best performer)

Target:

Fit category prediction (Strong / Medium / Weak)
6. MLflow Tracking (LOCAL - FREE)

We track:

Model accuracy
Hyperparameters
Experiments

Run UI:

mlflow ui

Open:

http://localhost:5000
7. Model Serving (FastAPI)

We expose a REST API for predictions.

Endpoint:
POST /predict
Input:
{
  "resume_text": "Java developer with Spring Boot experience...",
  "job_description": "Looking for backend engineer with Java, AWS"
}
Output:
{
  "match_score": 85,
  "skills_found": ["Java", "Spring Boot"],
  "missing_skills": ["Docker"],
  "recommendation": "Strong Fit"
}
🧱 Project Structure
smarthire-ai-mlops/
│
├── README.md
├── requirements.txt
├── dvc.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── data_pipeline/
│   ├── ingest.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│
├── ml/
│   ├── train.py
│   ├── model.py
│   ├── evaluate.py
│
├── api/
│   ├── main.py
│   ├── schema.py
│
├── mlruns/              # MLflow local tracking
│
├── dvc_storage/         # Local DVC storage
│
└── notebooks/
    └── exploration.ipynb
🔁 ML + MLOps Workflow
1. Dataset Load (Kaggle / Synthetic)
        ↓
2. DVC tracks dataset version
        ↓
3. Preprocessing Pipeline
        ↓
4. Feature Engineering
        ↓
5. Model Training (scikit-learn / XGBoost)
        ↓
6. MLflow logs experiments locally
        ↓
7. Best model selected
        ↓
8. FastAPI serves predictions
🧰 Tech Stack (100% FREE)
🧠 Machine Learning
scikit-learn
XGBoost
pandas, numpy
🧾 NLP
NLTK
spaCy
🔁 MLOps
DVC (local mode)
MLflow (local tracking)
🌐 Backend
FastAPI
Uvicorn
📊 Data
CSV files (Kaggle / synthetic data)
📊 Features

✔ Resume parsing
✔ Skill extraction
✔ Job matching engine
✔ ML-based scoring
✔ Model version tracking
✔ Local MLOps pipeline

🚀 How to Run
1. Install dependencies
pip install -r requirements.txt
2. Initialize DVC
dvc init
dvc add data/raw/resumes.csv
3. Train model
python ml/train.py
4. Start MLflow UI
mlflow ui
5. Run API
uvicorn api.main:app --reload
📈 Future Improvements

🔥 Add transformer-based resume understanding
🔥 Add vector search (FAISS)
🔥 Add React dashboard for recruiters
🔥 Add batch resume scoring pipeline
🔥 Deploy on cloud (optional later)