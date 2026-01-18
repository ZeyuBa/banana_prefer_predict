import networkx as nx
import numpy as np
from collections import defaultdict
import math
import numpy as np
import networkx as nx


def extract_cycle_angular_features(G: nx.Graph, anchor: str):
    """
    Returns:
        angle_feat: dict[node] -> (sin(theta), cos(theta))
        cycle_flag: dict[node] -> 0/1
    """
    angle_feat = {n: (0.0, 0.0) for n in G.nodes}
    cycle_flag = {n: 0.0 for n in G.nodes}

    cycles = nx.cycle_basis(G)

    # 找包含 anchor 的 cycle
    anchor_cycles = [c for c in cycles if anchor in c]
    if not anchor_cycles:
        return angle_feat, cycle_flag

    # 选最短的那个（更稳定）
    cycle = min(anchor_cycles, key=len)

    # 构造 cycle 子图并排序
    sub = G.subgraph(cycle)
    ordered = list(nx.dfs_preorder_nodes(sub, source=anchor))

    L = len(ordered)
    if L < 2:
        return angle_feat, cycle_flag

    for i, node in enumerate(ordered):
        theta = 2 * math.pi * i / L
        angle_feat[node] = (math.sin(theta), math.cos(theta))
        cycle_flag[node] = 1.0

    return angle_feat, cycle_flag

class TopologyFeatureExtractor:
    """
    Anchor-relative topology features for HGT.
    Designed for link prediction under complex composite topologies.
    """

    def __init__(self, graph: nx.Graph, anchor: str, diffusion_dim: int = 3, parent_nodes=None):
        self.G = graph
        self.anchor = anchor
        self.diffusion_dim = diffusion_dim
        self.parent_nodes = list(parent_nodes or [])

    def shortest_path_feature(self):
        sp = nx.single_source_shortest_path_length(self.G, self.anchor)
        max_dist = max(sp.values()) if sp else 1

        return {
            n: sp.get(n, max_dist) / max_dist
            for n in self.G.nodes
        }

    def shortest_path_depth_raw(self):
        return nx.single_source_shortest_path_length(self.G, self.anchor)

    def diffusion_position_encoding(self, alpha: float = 0.15):
        """
        Simplified Personalized PageRank-style diffusion encoding.
        Returns k-dim vector per node.
        """
        nodes = list(self.G.nodes)
        idx = {n: i for i, n in enumerate(nodes)}
        N = len(nodes)

        A = nx.to_numpy_array(self.G, nodelist=nodes)
        deg = A.sum(axis=1, keepdims=True) + 1e-8
        P = A / deg

        anchor_vec = np.zeros((N, 1))
        anchor_vec[idx[self.anchor]] = 1.0

        Z = anchor_vec
        pe = []

        for _ in range(self.diffusion_dim):
            Z = alpha * anchor_vec + (1 - alpha) * P @ Z
            pe.append(Z.squeeze())

        pe = np.stack(pe, axis=1)

        return {
            nodes[i]: pe[i]
            for i in range(N)
        }

    def cycle_feature(self):
        cycles = nx.cycle_basis(self.G)
        count = defaultdict(int)

        for c in cycles:
            for n in c:
                count[n] += 1

        return {
            n: 1.0 if count.get(n, 0) > 0 else 0.0
            for n in self.G.nodes
        }

    def branch_id_feature(self):
        """
        Tree Branch ID feature for tree-like structures.
        Uses the nearest city_hall as anchor for each node.
        Each direct child of a city_hall defines a branch.
        DFS downward to propagate branch_id from the nearest city_hall.
        Returns dict with branch_id, branch_id_norm, branch_sin, branch_cos.
        """
        branch_id = {n: 0 for n in self.G.nodes}
        branch_id_norm = {n: 0.0 for n in self.G.nodes}
        branch_sin = {n: 0.0 for n in self.G.nodes}
        branch_cos = {n: 0.0 for n in self.G.nodes}

        city_halls = []
        for n in self.G.nodes:
            if self.G.nodes[n].get('ntype') == 'Anchor' or self.G.nodes[n].get('is_city_hall', False):
                city_halls.append(n)

        if not city_halls:
            return branch_id, branch_id_norm, branch_sin, branch_cos

        if len(city_halls) == 1:
            city_hall = city_halls[0]
            anchor_neighbors = list(self.G.neighbors(city_hall))
            if not anchor_neighbors:
                return branch_id, branch_id_norm, branch_sin, branch_cos

            num_branches = len(anchor_neighbors)

            def dfs_assign(node, current_branch_id, visited):
                branch_id[node] = current_branch_id
                for neighbor in self.G.neighbors(node):
                    if neighbor != city_hall and neighbor not in visited:
                        visited.add(neighbor)
                        dfs_assign(neighbor, current_branch_id, visited)

            visited = {city_hall}
            for branch_idx, child in enumerate(anchor_neighbors):
                visited.add(child)
                dfs_assign(child, branch_idx, visited)

            for n in self.G.nodes:
                if n != city_hall and branch_id[n] >= 0:
                    norm = branch_id[n] / num_branches if num_branches > 0 else 0.0
                    branch_id_norm[n] = norm
                    theta = 2 * math.pi * norm
                    branch_sin[n] = math.sin(theta)
                    branch_cos[n] = math.cos(theta)

            return branch_id, branch_id_norm, branch_sin, branch_cos

        sp_distances = {}
        for city_hall in city_halls:
            sp = nx.single_source_shortest_path_length(self.G, city_hall)
            for n, dist in sp.items():
                if n not in sp_distances or dist < sp_distances[n][1]:
                    sp_distances[n] = (city_hall, dist)

        node_to_city_hall = {}
        for n in self.G.nodes:
            if n in sp_distances:
                node_to_city_hall[n] = sp_distances[n][0]

        for city_hall in city_halls:
            anchor_neighbors = [n for n in self.G.neighbors(city_hall) 
                              if node_to_city_hall.get(n) == city_hall]
            num_branches = len(anchor_neighbors) if anchor_neighbors else 1

            def dfs_assign(node, current_branch_id, visited):
                branch_id[node] = current_branch_id
                for neighbor in self.G.neighbors(node):
                    if neighbor != city_hall and neighbor not in visited and node_to_city_hall.get(neighbor) == city_hall:
                        visited.add(neighbor)
                        dfs_assign(neighbor, current_branch_id, visited)

            visited = {city_hall}
            for branch_idx, child in enumerate(anchor_neighbors):
                if node_to_city_hall.get(child) == city_hall:
                    visited.add(child)
                    dfs_assign(child, branch_idx, visited)

        for n in self.G.nodes:
            if n in city_halls:
                continue
            city_hall = node_to_city_hall.get(n)
            if city_hall is None:
                continue
            anchor_neighbors = [nn for nn in self.G.neighbors(city_hall) 
                              if node_to_city_hall.get(nn) == city_hall]
            num_branches = len(anchor_neighbors) if anchor_neighbors else 1
            if branch_id[n] >= 0:
                norm = branch_id[n] / num_branches if num_branches > 0 else 0.0
                branch_id_norm[n] = norm
                theta = 2 * math.pi * norm
                branch_sin[n] = math.sin(theta)
                branch_cos[n] = math.cos(theta)

        return branch_id, branch_id_norm, branch_sin, branch_cos

    def parent_branch_alignment_feature(self, branch_sin, branch_cos, branch_id_norm):
        """
        Parent-Branch Alignment feature.
        For each node v, find nearest parent node and compute:
            cos(theta_v - theta_parent)
        using branch sin/cos.
        """
        parent_nodes = [p for p in self.parent_nodes if p in self.G]
        if not parent_nodes:
            return {n: 1.0 for n in self.G.nodes}

        parent = parent_nodes[0]

        norm_vals = list(branch_id_norm.values())
        if len(set(round(v, 6) for v in norm_vals)) <= 1:
            return {n: 1.0 for n in self.G.nodes}

        p_sin = float(branch_sin.get(parent, 0.0))
        p_cos = float(branch_cos.get(parent, 1.0))

        alignment = {}
        for n in self.G.nodes:
            alignment[n] = float(
                branch_cos.get(n, 1.0) * p_cos + branch_sin.get(n, 0.0) * p_sin
            )

        return alignment

    def delta_depth_to_parent_feature(self, depth_raw):
        parent_nodes = [p for p in self.parent_nodes if p in self.G]
        if not parent_nodes:
            return {n: 0.0 for n in self.G.nodes}

        parent = parent_nodes[0]
        max_depth = max(depth_raw.values()) if depth_raw else 1
        parent_depth = depth_raw.get(parent, 0)

        return {
            n: float((depth_raw.get(n, 0) - parent_depth) / max_depth)
            for n in self.G.nodes
        }

    def parent_path_residual_feature(self, parent):
        dist_anchor = nx.single_source_shortest_path_length(self.G, self.anchor)
        dist_parent = nx.single_source_shortest_path_length(self.G, parent)
        da_p = dist_anchor.get(parent, 0)
        feat = {}
        for v in self.G.nodes:
            da_v = dist_anchor.get(v, 0)
            dp_v = dist_parent.get(v, 0)
            residual = (dp_v + da_p - da_v)
            feat[v] = float(-residual)
        return feat

    def extract(self):
        depth_raw = self.shortest_path_depth_raw()
        sp = self.shortest_path_feature()
        pe = self.diffusion_position_encoding()
        angle_feat, cycle_flag = extract_cycle_angular_features(self.G, self.anchor)
        branch_id, branch_id_norm, branch_sin, branch_cos = self.branch_id_feature()
        delta_depth = self.delta_depth_to_parent_feature(depth_raw)
        parent_set = set(self.parent_nodes)
        parent_nodes = [p for p in self.parent_nodes if p in self.G]
        parent_path_residual = (
            self.parent_path_residual_feature(parent_nodes[0])
            if parent_nodes
            else {n: 0.0 for n in self.G.nodes}
        )

        features = {}

        for n in self.G.nodes:
            features[n] = {
                "dist_sp": float(sp[n]),
                "depth_raw": float(depth_raw.get(n, 0)),
                "dist_rw": pe[n].tolist(),
                "cycle_count": float(cycle_flag[n]),
                "angle_sin": float(angle_feat[n][0]),
                "angle_cos": float(angle_feat[n][1]),
                "branch_id_norm": float(branch_id_norm[n]),
                "branch_sin": float(branch_sin[n]),
                "branch_cos": float(branch_cos[n]),
                "delta_depth_to_parent": float(delta_depth.get(n, 0.0)),
                "parent_path_residual": float(parent_path_residual.get(n, 0.0)),
                "is_city_hall": float(self.G.nodes[n].get("is_city_hall", False)),
                "is_parent_node": float(n in parent_set),
            }


        return features

    def to_feature_array(self, node_ids):
        features = self.extract()
        rows = []
        for n in node_ids:
            f = features.get(n, {})
            row = [
                float(f.get("dist_sp", 0.0)),
            ]
            row.extend(list(f.get("dist_rw", [0.0] * self.diffusion_dim)))
            row.extend([
                float(f.get("cycle_count", 0.0)),
                float(f.get("angle_sin", 0.0)),
                float(f.get("angle_cos", 0.0)),
                float(f.get("branch_sin", 0.0)),
                float(f.get("branch_cos", 0.0)),
                float(f.get("delta_depth_to_parent", 0.0)),
                float(f.get("parent_path_residual", 0.0)),
                float(f.get("is_city_hall", 0.0)),
                float(f.get("is_parent_node", 0.0)),
            ])
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)
