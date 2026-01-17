import torch
import torch.nn as nn

class EdgePredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )

    def forward(self, h_u, h_v):
        x = torch.cat([h_u, h_v], dim=-1)
        return torch.sigmoid(self.scorer(x))
