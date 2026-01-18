import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../pyHGT'))

from pyHGT.model import GNN


class HGT(nn.Module):
    """
    Heterogeneous Graph Transformer wrapper for banana preference prediction.
    Only Person and Fruit node types supported.
    """
    def __init__(self, in_dim, n_hid, n_layers, n_heads, dropout=0.2):
        super(HGT, self).__init__()
        
        self.num_types = 2
        self.num_relations = 2
        self.in_dim = in_dim
        self.n_hid = n_hid
        
        self.hgt = GNN(
            in_dim=in_dim,
            n_hid=n_hid,
            num_types=self.num_types,
            num_relations=self.num_relations,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            conv_name='hgt',
            prev_norm=False,
            last_norm=True,
            use_RTE=False
        )
    
    def forward(self, batch):
        """
        Forward pass through HGT.
        
        Args:
            batch: dictionary containing:
                - node_feature: torch.Tensor of shape (num_nodes, in_dim)
                - node_type: torch.Tensor of shape (num_nodes,)
                - edge_time: torch.Tensor of shape (num_edges,)
                - edge_index: torch.Tensor of shape (2, num_edges)
                - edge_type: torch.Tensor of shape (num_edges,)
                
        Returns:
            node_embeddings: torch.Tensor of shape (num_nodes, n_hid)
        """
        node_feature = batch['node_feature']
        node_type = batch['node_type']
        edge_time = batch['edge_time']
        edge_index = batch['edge_index']
        edge_type = batch['edge_type']
        
        node_embeddings = self.hgt(
            node_feature, node_type, edge_time, edge_index, edge_type
        )
        
        return node_embeddings
    
    def get_node_type_mapping(self):
        """
        Returns the mapping between node types and indices.
        
        Person -> 0
        Fruit -> 1
        """
        return {
            'Person': 0,
            'Fruit': 1
        }
    
    def get_edge_type_mapping(self):
        """
        Returns the mapping between edge types and indices.
        
        adjacent -> 0
        likes -> 1
        """
        return {
            'adjacent':0,
            'likes': 1
        }
