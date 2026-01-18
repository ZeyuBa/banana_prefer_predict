import torch
from torch.utils.data import Dataset
import numpy as np
import sys
import os
from collections import defaultdict
sys.path.append(os.path.join(os.path.dirname(__file__), '../pyHGT'))
from pyHGT.data import to_torch

def extract_features_from_graph(nx_graph, person_ids, fruit_id, topo_extractor=None):
    feature = {}
    times = {}
    indxs = {}
    
    node_types = ['Person', 'Fruit']
    
    for node_type in node_types:
        if node_type == 'Person':
            node_list = person_ids
        else:
            node_list = [fruit_id]
        
        num_nodes = len(node_list)
        
        if node_type == 'Person':
            features_list = []
            for node_id in node_list:
                node_data = nx_graph.nodes[node_id]
                feat_vec = [
                    float(node_data.get('is_city_hall', 0)),
                    len(node_data.get('suffix', ''))
                ]
                
                if topo_extractor:
                    topo_feats_dict = topo_extractor.extract()
                    if node_id in topo_feats_dict:
                        topo_feats = topo_feats_dict[node_id]
                        dist_rw_val = topo_feats.get("dist_rw", [0.0, 0.0, 0.0])
                        if isinstance(dist_rw_val, list):
                            dist_rw_first = dist_rw_val[0] if len(dist_rw_val) > 0 else 0.0
                        else:
                            dist_rw_first = dist_rw_val
                        feat_vec.extend([
                            topo_feats.get("dist_sp", 0.0),
                            dist_rw_first,
                            topo_feats.get("cycle_count", 0.0),
                            topo_feats.get("angle_sin", 0.0),
                            topo_feats.get("angle_cos", 0.0),
                            topo_feats.get("branch_id_norm", 0.0),
                            topo_feats.get("branch_sin", 0.0),
                            topo_feats.get("branch_cos", 0.0),
                            topo_feats.get("same_branch_with_parent", 1.0),
                            topo_feats.get("delta_depth_to_parent", 0.0),
                            topo_feats.get("parent_path_residual", 0.0),
                            topo_feats.get("is_city_hall", 0.0),
                            topo_feats.get("is_parent_node", 0.0),
                        ])
                    else:
                        feat_vec.extend([0.0] * 12)
                else:
                    feat_vec.extend([0.0] * 12)
                
                while len(feat_vec) < 64:
                    feat_vec.append(0.0)
                
                features_list.append(np.array(feat_vec[:64], dtype=np.float32))
            
            feature[node_type] = np.array(features_list, dtype=np.float32)
        
        else:
            feature[node_type] = np.zeros((num_nodes, 64), dtype=np.float32)
        
        times[node_type] = np.zeros(num_nodes, dtype=np.int64)
        indxs[node_type] = np.array(node_list, dtype=object)
    
    return feature, times, indxs


class HGTDataset(Dataset):
    def __init__(self, nx_graph, person_ids, fruit_id, parent_nodes, topo_extractor=None):
        self.nx_graph = nx_graph
        self.person_ids = person_ids
        self.fruit_id = fruit_id
        self.parent_nodes = parent_nodes
        self.topo_extractor = topo_extractor
        
        self.positive_set = set((pid, fruit_id) for pid in parent_nodes)
    
    def __len__(self):
        return 1
    
    def __getitem__(self, idx):
        feature, time, indxs = extract_features_from_graph(
            self.nx_graph, self.person_ids, self.fruit_id, self.topo_extractor
        )
        
        person_id_to_serial = {}
        for i, node_id in enumerate(indxs['Person']):
            person_id_to_serial[node_id] = i
        
        fruit_id_to_serial = {}
        for i, node_id in enumerate(indxs['Fruit']):
            fruit_id_to_serial[node_id] = i
        
        edge_list = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(list)
            )
        )
        
        for u, v, edge_data in self.nx_graph.edges(data=True):
            if u not in person_id_to_serial and u not in fruit_id_to_serial:
                continue
            if v not in person_id_to_serial and v not in fruit_id_to_serial:
                continue
            
            if u in person_id_to_serial and v in person_id_to_serial:
                u_serial = person_id_to_serial[u]
                v_serial = person_id_to_serial[v]
                etype = edge_data.get('etype', 'adjacent')
                edge_list['Person']['Person'][etype].append([u_serial, v_serial])
                edge_list['Person']['Person'][etype].append([v_serial, u_serial])
            elif u in person_id_to_serial and v in fruit_id_to_serial:
                u_serial = person_id_to_serial[u]
                v_serial = fruit_id_to_serial[v]
                etype = edge_data.get('etype', 'likes')
                edge_list['Fruit']['Person'][etype].append([v_serial, u_serial])
                edge_list['Person']['Fruit'][etype].append([u_serial, v_serial])
            elif u in fruit_id_to_serial and v in person_id_to_serial:
                u_serial = fruit_id_to_serial[u]
                v_serial = person_id_to_serial[v]
                etype = edge_data.get('etype', 'likes')
                edge_list['Fruit']['Person'][etype].append([u_serial, v_serial])
                edge_list['Person']['Fruit'][etype].append([v_serial, u_serial])
        
        for node_id in person_id_to_serial:
            serial = person_id_to_serial[node_id]
            edge_list['Person']['Person']['self'].append([serial, serial])
        
        for node_id in fruit_id_to_serial:
            serial = fruit_id_to_serial[node_id]
            edge_list['Fruit']['Fruit']['self'].append([serial, serial])
        
        labels = np.array([
            1.0 if self.nx_graph.nodes[pid].get('likes_banana', False) else 0.0
            for pid in self.person_ids
        ], dtype=np.float32)
        
        parent_set = set(self.parent_nodes)
        city_hall_set = {pid for pid in self.person_ids if self.nx_graph.nodes[pid].get('is_city_hall', False)}
        # exclude_set = parent_set | city_hall_set
        # exclude_set = city_hall_set
        exclude_set={}
        trainable_mask = np.array([
            pid not in exclude_set for pid in self.person_ids
        ], dtype=bool)
        
        edge_dict = {}
        edge_idx = 0
        for target_type in edge_list:
            for source_type in edge_list[target_type]:
                for relation_type in edge_list[target_type][source_type]:
                    if relation_type not in edge_dict and not relation_type.startswith('rev_'):
                        edge_dict[relation_type] = edge_idx
                        edge_idx += 1
        edge_dict['self'] = len(edge_dict)
        
        node_dict_for_torch = {
            'Person': [0, 0],
            'Fruit': [len(indxs['Person']), 1]
        }
        
        node_feature, node_type, edge_time, edge_index, edge_type = self._custom_to_torch(
            feature, time, edge_list, node_dict_for_torch, edge_dict
        )
        
        return {
            'node_feature': node_feature,
            'node_type': node_type,
            'edge_time': edge_time,
            'edge_index': edge_index,
            'edge_type': edge_type,
            'node_dict': node_dict_for_torch,
            'edge_dict': edge_dict,
            'person_ids': self.person_ids,
            'num_persons': len(self.person_ids),
            'labels': torch.tensor(labels, dtype=torch.float32),
            'trainable_mask': torch.tensor(trainable_mask, dtype=torch.bool),
            'fruit_idx': 0
        }
    
    def _custom_to_torch(self, feature, time, edge_list, node_dict, edge_dict):
        node_feature_list = []
        node_type_list = []
        node_time_list = []
        edge_index_list = []
        edge_type_list = []
        edge_time_list = []
        
        for t in node_dict:
            node_feature_list.append(feature[t])
            node_time_list.extend(list(time[t]))
            node_type_list.extend([node_dict[t][1]] * len(feature[t]))
        
        for target_type in edge_list:
            for source_type in edge_list[target_type]:
                for relation_type in edge_list[target_type][source_type]:
                    if relation_type not in edge_dict:
                        continue
                    for ti, si in edge_list[target_type][source_type][relation_type]:
                        tid = ti + node_dict[target_type][0]
                        sid = si + node_dict[source_type][0]
                        edge_index_list.append([sid, tid])
                        edge_type_list.append(edge_dict[relation_type])
                        edge_time_list.append(node_time_list[tid] - node_time_list[sid] + 120)
        
        node_feature = torch.tensor(np.vstack(node_feature_list), dtype=torch.float32)
        
        return (
            node_feature,
            torch.LongTensor(node_type_list),
            torch.LongTensor(edge_time_list),
            torch.LongTensor(edge_index_list).t(),
            torch.LongTensor(edge_type_list)
        )
