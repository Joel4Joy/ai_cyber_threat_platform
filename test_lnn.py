import pandas as pd
import torch
from transformers import BertTokenizer, BertModel

# -------- Load Data --------
df = pd.read_csv("data/raw/system_logs.csv")

# Take one sample message
text = df.iloc[0]["message"]

print("Sample Log:")
print(text)

# -------- Load BERT --------
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

model.eval()

# -------- Convert to Embedding --------
inputs = tokenizer(
    text,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=64
)

with torch.no_grad():
    outputs = model(**inputs)

# CLS token embedding (important)
embedding = outputs.last_hidden_state[:, 0, :]

print("\nEmbedding shape:", embedding.shape)