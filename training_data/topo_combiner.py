import json
import random
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class Node:
    id: str
    node_type: str
    likes_banana: bool = False
    is_city_hall: bool = False
    suffix: str = ''


@dataclass
class Edge:
    source: str
    target: str


@dataclass
class Topology:
    type: str
    nodes: List[Node]
    edges: List[Edge]
    city_hall_id: str
    parent_nodes: List[str]
    topo_id: int = -1


def load_topologies(file_path: str) -> List[Topology]:
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    topologies = []
    for idx, item in enumerate(data):
        nodes = [
            Node(
                id=str(n['id']),
                node_type=n['type'],
                likes_banana=n['likes_banana'],
                is_city_hall=n.get('is_city_hall', False),
                suffix=n.get('suffix', '')
            )
            for n in item['nodes']
        ]
        edges = [Edge(source=str(e['source']), target=str(e['target'])) for e in item['edges']]
        topo = Topology(
            type=item['type'],
            nodes=nodes,
            edges=edges,
            city_hall_id=str(item['city_hall_id']),
            parent_nodes=[str(p) for p in item['parent_nodes']],
            topo_id=idx
        )
        topologies.append(topo)
    
    return topologies


def get_merge_candidates(topo: Topology) -> List[Node]:
    return [node for node in topo.nodes if not node.likes_banana]


def merge_once(topo1: Topology, topo2: Topology, max_merge_nodes: int = 1) -> Optional[Topology]:
    combined_nodes = []
    combined_edges = []
    
    topo1_id = topo1.topo_id if topo1.topo_id != -1 else 1
    topo2_id = topo2.topo_id if topo2.topo_id != -1 else 2
    
    for node in topo1.nodes:
        new_id = f"{topo1_id}_{node.id}"
        new_node = Node(
            id=new_id,
            node_type=node.node_type,
            likes_banana=node.likes_banana,
            is_city_hall=node.is_city_hall,
            suffix=f'T{topo1_id}'
        )
        combined_nodes.append(new_node)
    
    for edge in topo1.edges:
        new_edge = Edge(source=f"{topo1_id}_{edge.source}", target=f"{topo1_id}_{edge.target}")
        combined_edges.append(new_edge)
    
    for node in topo2.nodes:
        new_id = f"{topo2_id}_{node.id}"
        new_node = Node(
            id=new_id,
            node_type=node.node_type,
            likes_banana=node.likes_banana,
            is_city_hall=node.is_city_hall,
            suffix=f'T{topo2_id}'
        )
        combined_nodes.append(new_node)
    
    for edge in topo2.edges:
        new_edge = Edge(source=f"{topo2_id}_{edge.source}", target=f"{topo2_id}_{edge.target}")
        combined_edges.append(new_edge)
    
    combined_parent_nodes = [f"{topo1_id}_{p}" for p in topo1.parent_nodes] + [f"{topo2_id}_{p}" for p in topo2.parent_nodes]
    combined_city_hall = f"{topo1_id}_{topo1.city_hall_id}"
    
    combined = Topology(
        type=f"merged_{topo1.type}_{topo2.type}",
        nodes=combined_nodes,
        edges=combined_edges,
        city_hall_id=combined_city_hall,
        parent_nodes=combined_parent_nodes,
        topo_id=topo1.topo_id
    )
    
    candidates = get_merge_candidates(combined)
    
    # 合并时不喜欢的香蕉节点（city_hall永远不喜欢香蕉，可以被合并）
    topo1_candidates = [n for n in combined.nodes if n.id.startswith(f"{topo1_id}_") and not n.likes_banana]
    topo2_candidates = [n for n in combined.nodes if n.id.startswith(f"{topo2_id}_") and not n.likes_banana]
    
    if not topo1_candidates or not topo2_candidates:
        return combined
    
    # 统计候选节点数量，如果其中一个只有一个（city_hall），则只合并一个
    if len(topo1_candidates) == 1 or len(topo2_candidates) == 1:
        actual_merge_nodes = 1
    else:
        actual_merge_nodes = max_merge_nodes
    
    if actual_merge_nodes == 1:
        node1 = random.choice(topo1_candidates)
        node2 = random.choice(topo2_candidates)
        
        node1_orig_id = node1.id
        node2_orig_id = node2.id
        
        merged_node_id = f"merged_{node1_orig_id}_{node2_orig_id}"
        merged_node = Node(
            id=merged_node_id,
            node_type='person',
            likes_banana=node1.likes_banana or node2.likes_banana,
            is_city_hall=node1.is_city_hall or node2.is_city_hall,
            suffix=f'Merged_{node1_orig_id}_{node2_orig_id}'
        )
        combined.nodes.append(merged_node)
        
        new_edges = []
        for edge in combined.edges:
            new_source = edge.source
            new_target = edge.target
            
            if edge.source == node1_orig_id or edge.source == node2_orig_id:
                new_source = merged_node_id
            if edge.target == node1_orig_id or edge.target == node2_orig_id:
                new_target = merged_node_id
            
            if new_source != new_target:
                new_edges.append(Edge(source=new_source, target=new_target))
        
        combined.edges = new_edges
        
        new_nodes = [n for n in combined.nodes if n.id != node1_orig_id and n.id != node2_orig_id]
        combined.nodes = new_nodes
        
        new_parent_nodes = []
        for p in combined.parent_nodes:
            if p == node1_orig_id or p == node2_orig_id:
                new_parent_nodes.append(merged_node_id)
            elif p != merged_node_id:
                new_parent_nodes.append(p)
        combined.parent_nodes = list(set(new_parent_nodes))
        
        if combined.city_hall_id == node1_orig_id or combined.city_hall_id == node2_orig_id:
            combined.city_hall_id = merged_node_id
        
        return combined
    
    elif actual_merge_nodes == 2:
        # 合并两对节点（从每个topo中各选2个候选节点）
        if len(topo1_candidates) < 2 or len(topo2_candidates) < 2:
            return combined
        
        # 第一对
        node1_1 = random.choice(topo1_candidates)
        node2_1 = random.choice(topo2_candidates)
        
        # 移除已选节点，选择第二对
        topo1_remaining = [n for n in topo1_candidates if n.id != node1_1.id]
        topo2_remaining = [n for n in topo2_candidates if n.id != node2_1.id]
        
        node1_2 = random.choice(topo1_remaining)
        node2_2 = random.choice(topo2_remaining)
        
        # 合并第一对
        node1_1_orig_id = node1_1.id
        node2_1_orig_id = node2_1.id
        merged_node1_id = f"merged_{node1_1_orig_id}_{node2_1_orig_id}"
        merged_node1 = Node(
            id=merged_node1_id,
            node_type='person',
            likes_banana=node1_1.likes_banana or node2_1.likes_banana,
            is_city_hall=node1_1.is_city_hall or node2_1.is_city_hall,
            suffix=f'Merged_{node1_1_orig_id}_{node2_1_orig_id}'
        )
        combined.nodes.append(merged_node1)
        
        # 合并第二对
        node1_2_orig_id = node1_2.id
        node2_2_orig_id = node2_2.id
        merged_node2_id = f"merged_{node1_2_orig_id}_{node2_2_orig_id}"
        merged_node2 = Node(
            id=merged_node2_id,
            node_type='person',
            likes_banana=node1_2.likes_banana or node2_2.likes_banana,
            is_city_hall=node1_2.is_city_hall or node2_2.is_city_hall,
            suffix=f'Merged_{node1_2_orig_id}_{node2_2_orig_id}'
        )
        combined.nodes.append(merged_node2)
        
        # 更新边
        new_edges = []
        for edge in combined.edges:
            new_source = edge.source
            new_target = edge.target
            
            # 处理第一对
            if edge.source == node1_1_orig_id or edge.source == node2_1_orig_id:
                new_source = merged_node1_id
            if edge.target == node1_1_orig_id or edge.target == node2_1_orig_id:
                new_target = merged_node1_id
            
            # 处理第二对
            if edge.source == node1_2_orig_id or edge.source == node2_2_orig_id:
                new_source = merged_node2_id
            if edge.target == node1_2_orig_id or edge.target == node2_2_orig_id:
                new_target = merged_node2_id
            
            if new_source != new_target:
                new_edges.append(Edge(source=new_source, target=new_target))
        
        combined.edges = new_edges
        
        # 移除原节点
        nodes_to_remove = [node1_1_orig_id, node2_1_orig_id, node1_2_orig_id, node2_2_orig_id]
        new_nodes = [n for n in combined.nodes if n.id not in nodes_to_remove]
        combined.nodes = new_nodes
        
        # 更新parent_nodes
        new_parent_nodes = []
        for p in combined.parent_nodes:
            if p == node1_1_orig_id or p == node2_1_orig_id:
                new_parent_nodes.append(merged_node1_id)
            elif p == node1_2_orig_id or p == node2_2_orig_id:
                new_parent_nodes.append(merged_node2_id)
            elif p != merged_node1_id and p != merged_node2_id:
                new_parent_nodes.append(p)
        combined.parent_nodes = list(set(new_parent_nodes))
        
        # 更新city_hall_id
        if combined.city_hall_id == node1_1_orig_id or combined.city_hall_id == node2_1_orig_id:
            combined.city_hall_id = merged_node1_id
        elif combined.city_hall_id == node1_2_orig_id or combined.city_hall_id == node2_2_orig_id:
            combined.city_hall_id = merged_node2_id
        
        return combined
    
    return combined


def topology_to_dict(topo: Topology) -> Dict:
    return {
        'type': topo.type,
        'topo_id': topo.topo_id,
        'nodes': [
            {
                'id': n.id,
                'type': n.node_type,
                'likes_banana': n.likes_banana,
                'is_city_hall': n.is_city_hall,
                'suffix': n.suffix
            }
            for n in topo.nodes
        ],
        'edges': [{'source': e.source, 'target': e.target} for e in topo.edges],
        'city_hall_id': topo.city_hall_id,
        'parent_nodes': topo.parent_nodes
    }


def generate_combined_data(num_samples: int = 100, output_file: str = 'training_data/combined_train_data.json'):
    topologies = load_topologies('training_data/train_data.json')
    data = []
    
    topo_types = ['cycle', 'chain', 'tree']
    
    for i in range(num_samples):
        type1 = random.choice(topo_types)
        type2 = random.choice(topo_types)
        
        topo1 = random.choice([t for t in topologies if t.type == type1])
        topo2 = random.choice([t for t in topologies if t.type == type2])
        
        max_merge_nodes = random.choice([1, 1, 1, 2])
        combined = merge_once(topo1, topo2, max_merge_nodes)
        
        if combined:
            combined.topo_id = i
            data.append(topology_to_dict(combined))
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Generated {len(data)} combined training samples in {output_file}")


def generate_combined_test_data(num_samples: int = 20, output_file: str = 'training_data/combined_test_data.json'):
    topologies = load_topologies('training_data/test_data.json')
    data = []
    
    topo_types = ['cycle', 'chain', 'tree']
    
    for i in range(num_samples):
        type1 = random.choice(topo_types)
        type2 = random.choice(topo_types)
        
        topo1 = random.choice([t for t in topologies if t.type == type1])
        topo2 = random.choice([t for t in topologies if t.type == type2])
        
        max_merge_nodes = random.choice([1, 1, 1, 2])
        combined = merge_once(topo1, topo2, max_merge_nodes)
        
        if combined:
            combined.topo_id = i
            data.append(topology_to_dict(combined))
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Generated {len(data)} combined test samples in {output_file}")


if __name__ == '__main__':
    generate_combined_data(num_samples=5000)
    generate_combined_test_data(num_samples=1000)
