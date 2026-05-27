import pandas as pd
import os


RAW_DATA_PATH="/Users/mano/Desktop/mlprojects/smarthire-ai-mlops/data/raw/resumes.csv"


def load_data():
    df=pd.read_csv(RAW_DATA_PATH)
    print("Dataset loaded successfully!")
    print(df.head())
    return df

if __name__=="__main__":
    df=load_data()