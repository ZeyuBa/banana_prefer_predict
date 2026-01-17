import torch
import networkx as nx
import numpy as np
from collections import defaultdict

class TopologyFeatureExtractor:
    def __init__(self, graph: nx.Graph, anchor: str):
        self.G = graph
        self.anchor = anchor

    def shortest_path_distance(self):
        return nx.single_source_shortest_path_length(self.G, self.anchor)

    def random_walk_hitting_time(self, steps: int = 100):
        """
        简化版本：用多次随机游走估计 hitting time
        """
        hit_time = defaultdict(list)

        for _ in range(steps):
            current = self.anchor
            visited = {current: 0}
            step = 0

            while step < len(self.G):
                neighbors = list(self.G.neighbors(current))
                if not neighbors:
                    break
                current = np.random.choice(neighbors)
                step += 1
                if current not in visited:
                    visited[current] = step

            for k, v in visited.items():
                hit_time[k].append(v)

        return {k: np.mean(v) for k, v in hit_time.items()}

    def path_signature(self):
        sig = {}

        all_shortest_paths = nx.single_source_shortest_path(self.G, self.anchor)

        for node, paths in all_shortest_paths.items():
            degrees = []
            for p in paths:
                for u in p:
                    degrees.append(self.G.degree(u))

            sig[node] = {
                "num_paths": len(paths),
                "branch_mean": np.mean(degrees) if degrees else 0.0,
                "branch_var": np.var(degrees) if degrees else 0.0,
            }

        return sig

    def cycle_participation(self):
        cycles = nx.cycle_basis(self.G)
        count = defaultdict(int)

        for c in cycles:
            for n in c:
                count[n] += 1

        return count

    def extract(self):
        sp = self.shortest_path_distance()
        rw = self.random_walk_hitting_time()
        sig = self.path_signature()
        cyc = self.cycle_participation()

        features = {}

        for node in self.G.nodes:
            features[node] = {
                "dist_sp": sp.get(node, 0),
                "dist_rw": rw.get(node, 0.0),
                "num_paths": sig.get(node, {}).get("num_paths", 0),
                "branch_mean": sig.get(node, {}).get("branch_mean", 0.0),
                "branch_var": sig.get(node, {}).get("branch_var", 0.0),
                "cycle_count": cyc.get(node, 0),
            }

        return features
