import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import joblib
import shap
import csv

from transformers import BertTokenizer, BertModel

from models.anomaly_detection.autoencoder import Autoencoder
from models.lnn.liquid_lnn import LiquidNN

st.set_page_config(layout="wide")
st.title("AI Cyber Threat Detection System")

# ================= LOAD MODELS ================= #

@st.cache_resource
def load_models():
    scaler = joblib.load("models/saved/scaler.pkl")
    le_log = joblib.load("models/saved/le_log.pkl")
    le_host = joblib.load("models/saved/le_host.pkl")
    le_service = joblib.load("models/saved/le_service.pkl")

    ae_model = Autoencoder(4)
    ae_model.load_state_dict(torch.load("models/saved/autoencoder.pth", map_location="cpu"))
    ae_model.eval()

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert_model = BertModel.from_pretrained("bert-base-uncased")
    bert_model.eval()

    lnn_model = LiquidNN(768, 128, 2)
    lnn_model.load_state_dict(torch.load("models/saved/lnn.pth", map_location="cpu"))
    lnn_model.eval()

    return scaler, le_log, le_host, le_service, ae_model, tokenizer, bert_model, lnn_model

@st.cache_data
def load_background(_scaler, _le_log, _le_host, _le_service):
    df_bg = pd.read_csv("data/raw/system_logs.csv")

    df_bg = df_bg.sample(min(500, len(df_bg)), random_state=42)

    def safe_encode(le, values):
        return [
            le.transform([v])[0] if v in le.classes_ else -1
            for v in values
        ]

    df_bg["log_level"] = safe_encode(_le_log, df_bg["log_level"])
    df_bg["service"] = safe_encode(_le_service, df_bg["service"])
    df_bg["host"] = safe_encode(_le_host, df_bg["host"])

    df_bg["message_length"] = df_bg["message"].apply(len)

    df_feat = df_bg[["log_level", "service", "host", "message_length"]]

    X_bg = _scaler.transform(df_feat)

    return X_bg

scaler, le_log, le_host, le_service, ae_model, tokenizer, bert_model, lnn_model = load_models()
X_background = load_background(scaler, le_log, le_host, le_service)
feature_names = ["log_level", "service", "host", "message_length"]
feedback_file = "feedback_log.csv"

# ================= SAFE ENCODER ================= #

def safe_encode(le, values):
    return [
        le.transform([v])[0] if v in le.classes_ else -1
        for v in values
    ]

# ================= AE ================= #

def ae_predict(df):
    df = df.copy()

    df["log_level"] = safe_encode(le_log, df["log_level"])
    df["service"] = safe_encode(le_service, df["service"])
    df["host"] = safe_encode(le_host, df["host"])

    df["message_length"] = df["message"].apply(len)

    df_feat = df[["log_level", "service", "host", "message_length"]]

    X = scaler.transform(df_feat)
    X_t = torch.tensor(X).float()

    with torch.no_grad():
        recon = ae_model(X_t)
        loss = torch.mean((recon - X_t) ** 2, dim=1).numpy()

    # compute threshold using background (correct way)
    X_bg_t = torch.tensor(X_background).float()

    with torch.no_grad():
        recon_bg = ae_model(X_bg_t)
        loss_bg = torch.mean((recon_bg - X_bg_t) ** 2, dim=1).numpy()

    threshold = np.percentile(loss_bg, 90)
    pred = int(loss[0] > threshold)

    return X, loss[0], threshold, pred

# ================= SHAP ================= #

def get_shap(X):

    def model_predict(data):
        data_t = torch.tensor(data).float()
        with torch.no_grad():
            recon = ae_model(data_t)
            l = torch.mean((data_t - recon) ** 2, dim=1)
        return l.numpy()

    explainer = shap.Explainer(model_predict, X_background)
    shap_values = explainer(X)

    vals = shap_values.values[0]
    abs_vals = np.abs(vals)
    total = abs_vals.sum() + 1e-8
    perc = (abs_vals / total) * 100

    combined = list(zip(feature_names, perc))
    return sorted(combined, key=lambda x: x[1], reverse=True)[:3]

# ================= LNN ================= #

def lnn_predict(message):
    inputs = tokenizer(
        message,
        return_tensors="pt",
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

    return probs[0][1].item()

# ================= PIPELINE ================= #

def analyze(df):
    X, ae_score, threshold, ae_flag = ae_predict(df)
    lnn_prob = lnn_predict(df.iloc[0]["message"])

    final_flag = (ae_flag == 1) or (lnn_prob > 0.5)
    shap_top = get_shap(X)

    return {
        "prediction": "⚠️ ANOMALY" if final_flag else "✅ NORMAL",
        "ae_score": ae_score,
        "threshold": threshold,
        "lnn_prob": lnn_prob,
        "shap": shap_top
    }

# ================= UI ================= #

mode = st.sidebar.selectbox("Mode", ["Single Log", "Batch Upload"])

# ---------- SINGLE ---------- #

if mode == "Single Log":

    st.subheader("Input Log")

    message = st.text_area("Message")
    log_level = st.selectbox("Log Level", ["INFO", "WARN", "ERROR", "DEBUG"])
    service = st.text_input("Service", "system")
    host = st.text_input("Host", "localhost")

    if st.button("Analyze"):

        df = pd.DataFrame([{
            "message": message,
            "log_level": log_level,
            "service": service,
            "host": host
        }])

        result = analyze(df)

        st.subheader("Prediction")
        st.write(f"**{result['prediction']}**")
        st.write(f"Anomaly Score: {result['ae_score']:.6f}")
        st.write(f"LNN Probability: {result['lnn_prob']:.4f}")
        st.write(f"Threshold: {result['threshold']:.6f}")

        st.subheader("Top Causes")
        for f, p in result["shap"]:
            st.write(f"{f} → {p:.2f}%")

        st.subheader("Feedback")
        col1, col2 = st.columns(2)

        if col1.button("✔ Correct"):
            with open(feedback_file, "a", newline="") as f:
                csv.writer(f).writerow([message, 1])
            st.success("Saved")

        if col2.button("❌ Wrong"):
            with open(feedback_file, "a", newline="") as f:
                csv.writer(f).writerow([message, 0])
            st.warning("Saved")

# ---------- BATCH ---------- #

else:

    st.subheader("Upload CSV")

    file = st.file_uploader("Upload CSV (must have message, log_level, service, host)", type=["csv"])

    if file:

        df = pd.read_csv(file)
        st.dataframe(df.head())

        if st.button("Run Analysis"):

            results = []

            for _, row in df.iterrows():
                df_row = pd.DataFrame([row])
                res = analyze(df_row)

                results.append({
                    "message": row["message"],
                    "prediction": res["prediction"],
                    "ae_score": res["ae_score"],
                    "lnn_prob": res["lnn_prob"]
                })

            out = pd.DataFrame(results)

            st.dataframe(out)

            st.download_button("Download Results", out.to_csv(index=False), "results.csv")