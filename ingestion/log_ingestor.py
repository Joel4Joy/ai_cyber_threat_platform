import pandas as pd

def load_logs(path):
    df = pd.read_csv(path)
    return df

if __name__ == "__main__":
    df = load_logs("../data/raw/cloud_logs.csv")
    print(df.head())