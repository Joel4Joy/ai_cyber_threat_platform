import torch
import torch.nn as nn


class LiquidNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LiquidNN, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.tanh = nn.Tanh()

        # liquid layer behavior
        self.liquid = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.tanh(x)

        # liquid dynamics
        x = x + torch.tanh(self.liquid(x))

        x = self.dropout(x)
        x = self.fc2(x)
        return x