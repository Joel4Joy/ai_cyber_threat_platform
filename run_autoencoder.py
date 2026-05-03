import torch
import joblib
import pandas as pd
import numpy as np
import shap
import csv
import os

from models.anomaly_detection.autoencoder import Autoencoder
from transformers import BertTokenizer, BertModel
from models.lnn.liquid_lnn import LiquidNN
import torch.nn.functional as F

# Load the data
df_original = pd.read_csv("data/raw/system_logs.csv")  

#load saved objects
scaler = joblib.load("models/saved/scaler.pkl")
le_log = joblib.load("models/saved/le_log.pkl")
le_host = joblib.load("models/saved/le_host.pkl")
le_service = joblib.load("models/saved/le_service.pkl")

#preprocessing

df = df_original.copy()

#Apply Encoders

df["log_level"] = le_log.transform(df["log_level"])
df["host"] = le_host.transform(df["host"])
df["service"] = le_service.transform(df["service"])

#feature engineering
df["message_length"] = df["message"].apply(len)

df = df.drop(["timestamp", "message", "label"], axis=1)

#scale
X = scaler.transform(df)
X = torch.tensor(X).float()

# Load the model
model = Autoencoder(X.shape[1])
model.load_state_dict(torch.load("models/saved/autoencoder.pth"))
model.eval()

#Load BERT
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained("bert-base-uncased")
bert_model.eval()

#Load LNN
lnn_model = LiquidNN(input_size=768, hidden_size=128, output_size=2)
lnn_model.load_state_dict(torch.load("models/saved/lnn.pth"))
lnn_model.eval()

#inferece
with torch.no_grad():
    recon = model(X)
    loss = torch.mean((recon - X) ** 2, dim=1)

loss = loss.numpy()

# -------- Threshold --------
threshold = np.percentile(loss, 90)

# -------- Predictions --------
preds = (loss > threshold).astype(int)

# -------- SHAP --------
X_np = X.numpy()

def model_predict(data):
    data_tensor = torch.tensor(data).float()
    with torch.no_grad():
        recon = model(data_tensor)
        loss = torch.mean((data_tensor - recon) ** 2, dim=1)
    return loss.numpy()


# Create SHAP explainer
explainer = shap.Explainer(model_predict, X_np)

# Compute SHAP values (only few samples for speed)
shap_values = explainer(X_np[:10])

# Feature names
feature_names = df.columns

feedback_file = "feedback_log.csv"

# Create file with header if not exists
if not os.path.exists(feedback_file):
    with open(feedback_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["log_index", "prediction", "user_feedback", "loss"])

print("\n=== SHAP EXPLANATIONS ===")

for i in range(10):

    # -------- LNN PREDICTION --------
    text = df_original.iloc[i]["message"]

    inputs = tokenizer(
        text,
        return_tensors="pt",   # ✅ fixed
        padding=True,
        truncation=True,
        max_length=64
    )

    with torch.no_grad():
        outputs = bert_model(**inputs)

    embedding = outputs.last_hidden_state[:, 0, :]

    with torch.no_grad():
        logits = lnn_model(embedding)
        probs = F.softmax(logits, dim=1)

    attack_prob = probs[0][1].item()

    # -------- COMBINED DECISION --------
    is_ae_anomaly = preds[i] == 1
    is_lnn_attack = attack_prob > 0.5

    if is_ae_anomaly or is_lnn_attack:

        values = shap_values.values[i]

        # SHAP processing
        abs_vals = np.abs(values)
        total = np.sum(abs_vals) + 1e-8
        percents = (abs_vals / total) * 100

        combined = list(zip(feature_names, values, percents))
        top = sorted(combined, key=lambda x: x[2], reverse=True)[:3]

        print("\n-----------------------------")
        print(f"Log {i}:")

        print(f"Message: {df_original.iloc[i]['message']}")
        print(f"Log Level: {df_original.iloc[i]['log_level']}")
        print(f"Service: {df_original.iloc[i]['service']}")

        print(f"\nPrediction: ⚠️ ANOMALY")
        print(f"Anomaly Score: {loss[i]:.6f}")
        print(f"LNN Attack Probability: {attack_prob:.4f}")
        print(f"Threshold: {threshold:.6f}")

        print(f"\n⚠️ Log {i} → ANOMALY\n")
        print("Top Causes:")

        for idx, (f, v, p) in enumerate(top, 1):
            print(f"{idx}. {f} → {p:.2f}%")

        # -------- USER FEEDBACK --------
        user_input = input("\nIs this prediction correct? (y/n): ").strip().lower()
        user_label = 1 if user_input == 'y' else 0

        # -------- SAVE FEEDBACK --------
        with open(feedback_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([i, preds[i], user_label, loss[i]])

        # -------- ADAPTIVE THRESHOLD --------
        if user_label == 0:
            threshold *= 1.05
        else:
            threshold *= 0.98

        print(f"→ Updated Threshold: {threshold:.6f}")


