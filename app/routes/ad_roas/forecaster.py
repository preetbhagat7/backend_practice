import torch
import torch.nn as nn


class ROASOnlyForecaster(nn.Module):
    def __init__(self, vocab_sizes, embed_dim=16, lstm_hidden_dim=64, forecast_horizon=7):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(vs, embed_dim) for vs in vocab_sizes])
        static_input_dim = (len(vocab_sizes) * embed_dim) + 1

        self.static_mlp = nn.Sequential(
            nn.Linear(static_input_dim, lstm_hidden_dim),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(input_size=2, hidden_size=lstm_hidden_dim, batch_first=True)

        self.regression_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, forecast_horizon)
        )

    def forward(self, static_cat, static_num, dynamic_x):
        embeds = [emb(static_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        static_combined = torch.cat(embeds + [static_num], dim=1)
        static_features = self.static_mlp(static_combined)

        h0 = static_features.unsqueeze(0)
        c0 = torch.zeros_like(h0)

        lstm_out, (hidden, cell) = self.lstm(dynamic_x, (h0, c0))
        return self.regression_head(hidden[-1])
