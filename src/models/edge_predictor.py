import torch
import torch.nn as nn
import torch.nn.functional as F

class EdgePredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim, dim))

    def forward(self, h_person, h_fruit):
        h_person = h_person.view(-1, h_person.size(-1))
        h_fruit = h_fruit.view(-1, h_fruit.size(-1))
        
        h_person = F.normalize(h_person, dim=-1)
        h_fruit = F.normalize(h_fruit, dim=-1)
        
        score = torch.einsum("bd,de,be->b", h_person, self.W, h_fruit)
        
        return score.unsqueeze(-1)
