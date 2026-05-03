import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_logs(df):

    df = df.copy()

    encoder = LabelEncoder()

    df["request_type"] = encoder.fit_transform(df["request_type"])
    df["user_agent"] = encoder.fit_transform(df["user_agent"])

    features = df.drop(["timestamp", "source_ip"], axis=1)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    return scaled, features.columns