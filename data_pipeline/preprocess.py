import pandas as pd
import re
import os

RAW_PATH="/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/raw/resumes.csv"
OUTPUT_PATH="/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/processed/cleaned_resumes.csv"
# Function to clean text data
def clean_text(text):
    #Converting to lowercase
    text=str(text).lower()
    #Removing special characters and numbers
    text=re.sub(r'[^a-z\s]','',text)
    #Removing extra whitespace
    text=re.sub(r'\s+',' ',text).strip()
    return text

# Load the data
def load_data():
    return pd.read_csv(RAW_PATH)

# Preprocess the data
def preprocess_data(df):
    df['cleaned_resume']=df['resume_text'].apply(clean_text)
    return df


def save_data(df):
    os.makedirs(os.path.dirname(OUTPUT_PATH),exist_ok=True)
    df.to_csv(OUTPUT_PATH,index=False)
    print(f"Cleaned data saved to {OUTPUT_PATH}")

if __name__=="__main__":
    df=load_data()
    cleaned_df=preprocess_data(df)
    save_data(cleaned_df)
    print(df.head())
