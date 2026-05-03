

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from ingestion.log_ingestor import load_logs
from preprocessing.feature_engineering import preprocess_logs
from models.anomaly_detection.autoencoder import Autoencoder

# Load logs
df = load_logs("data/raw/cloud_logs.csv")

# preprocess
X, cols = preprocess_logs(df)

X = torch.tensor(X).float()

model = Autoencoder(X.shape[1])

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 50

for epoch in range(epochs):

    optimizer.zero_grad()

    output = model(X)

    loss = criterion(output, X)

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss {loss.item()}")

torch.save(model.state_dict(), "autoencoder_model.pth")