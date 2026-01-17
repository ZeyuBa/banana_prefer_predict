import torch
import numpy as np
from sklearn.cluster import KMeans

class RegionBuilder:
    def __init__(self, num_regions: int):
        self.num_regions = num_regions

    def build(self, topo_features: dict):
        """
        topo_features: node_id -> dict
        """
        node_ids = list(topo_features.keys())
        X = np.array([
            [
                topo_features[n]["dist_sp"],
                topo_features[n]["branch_mean"],
                topo_features[n]["cycle_count"]
            ]
            for n in node_ids
        ])

        kmeans = KMeans(self.num_regions).fit(X)
        logits = -kmeans.transform(X)
        probs = torch.softmax(torch.tensor(logits), dim=-1)

        region_membership = {
            node_ids[i]: probs[i]
            for i in range(len(node_ids))
        }

        return region_membership
