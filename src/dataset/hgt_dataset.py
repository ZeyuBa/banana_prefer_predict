import torch
from torch.utils.data import Dataset

class HGTDataset(Dataset):
    def __init__(self, node_features, edge_index, edge_labels):
        self.node_features = node_features
        self.edge_index = edge_index
        self.edge_labels = edge_labels

    def __len__(self):
        return len(self.edge_labels)

    def __getitem__(self, idx):
        return {
            "edge": self.edge_index[idx],
            "label": self.edge_labels[idx],
        }
