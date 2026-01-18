import json
import random
from typing import List, Dict, Tuple
from dataclasses import dataclass, asdict
from collections import Counter


@dataclass
class Node:
    id: int
    node_type: str  # 'person' 
    likes_banana: bool = False
    is_city_hall: bool = False


@dataclass
class Edge:
    source: int
    target: int


@dataclass
class Topology:
    type: str  # 'cycle', 'chain', 'tree'
    nodes: List[Node]
    edges: List[Edge]
    city_hall_id: int
    parent_nodes: List[int]


def generate_cycle(num_nodes: int, scenario: str = 'one_like') -> Topology:
    nodes = []
    edges = []
    
    city_hall_id = 0
    nodes.append(Node(id=0, node_type='person', likes_banana=False, is_city_hall=True))
    
    for i in range(1, num_nodes):
        nodes.append(Node(id=i, node_type='person', likes_banana=False))
    
    for i in range(num_nodes):
        edges.append(Edge(source=i, target=(i + 1) % num_nodes))
    
    parent_nodes = []
    
    if scenario == 'one_like':
        like_node = random.randint(1, num_nodes - 1)
        parent_nodes = [like_node]
        
        for node in nodes:
            if node.node_type == 'person':
                node.likes_banana = (node.id == like_node)
    
    elif scenario == 'segment_like':
        if num_nodes < 4:
            num_nodes = 4
        
        person_nodes = list(range(1, num_nodes))
        num_person = len(person_nodes)
        
        possible_segment_sizes = range(1, num_person)
        segment_size = random.choice(list(possible_segment_sizes))
        
        start_idx = random.randint(0, num_person - segment_size)
        like_nodes = person_nodes[start_idx:start_idx + segment_size]
        
        if len(like_nodes) >= 2:
            parent_nodes = [like_nodes[0], like_nodes[-1]]
        else:
            parent_nodes = like_nodes
        
        for node in nodes:
            if node.node_type == 'person':
                node.likes_banana = (node.id in like_nodes)
    
    return Topology(
        type='cycle',
        nodes=nodes,
        edges=edges,
        city_hall_id=city_hall_id,
        parent_nodes=parent_nodes
    )


def generate_chain(num_nodes: int) -> Topology:
    nodes = []
    edges = []
    
    city_hall_id = 0
    nodes.append(Node(id=0, node_type='person', likes_banana=False, is_city_hall=True))
    
    for i in range(1, num_nodes):
        nodes.append(Node(id=i, node_type='person', likes_banana=False))
    
    for i in range(num_nodes - 1):
        edges.append(Edge(source=i, target=i + 1))
    
    parent_nodes = []
    
    # 10% 节点1为parent node，90% 其他节点为parent node
    is_first_parent = random.random() < 0.1
    
    if is_first_parent:
        # 节点1是parent node（离city hall最近），所有下游节点都喜欢
        parent_nodes = [1]
        for node in nodes:
            if node.node_type == 'person' and not node.is_city_hall:
                node.likes_banana = True
    else:
        # 其他节点为parent node，从该节点开始的下游节点都喜欢，上游节点不喜欢
        parent_node = random.randint(1, num_nodes - 1)
        parent_nodes = [parent_node]
        
        for node in nodes:
            if node.node_type == 'person' and not node.is_city_hall:
                if node.id >= parent_node:
                    node.likes_banana = True
                else:
                    node.likes_banana = False
    
    return Topology(
        type='chain',
        nodes=nodes,
        edges=edges,
        city_hall_id=city_hall_id,
        parent_nodes=parent_nodes
    )


def generate_tree(num_nodes: int) -> Topology:
    max_attempts = 50
    keep_size_one_ratio = 0.2
    last_nodes = []
    last_edges = []
    last_parent_map = {}

    for _ in range(max_attempts):
        nodes = []
        edges = []
        
        city_hall_id = 0
        nodes.append(Node(id=0, node_type='person', likes_banana=False, is_city_hall=True))
        
        for i in range(1, num_nodes):
            nodes.append(Node(id=i, node_type='person', likes_banana=False))
        
        parent_map = {}
        for i in range(1, num_nodes):
            parent = random.randint(0, i - 1)
            parent_map[i] = parent
            edges.append(Edge(source=parent, target=i))
        
        root_children = [i for i in range(1, num_nodes) if parent_map[i] == 0]
        if not root_children:
            last_nodes = nodes
            last_edges = edges
            last_parent_map = parent_map
            continue

        children = {}
        for child, parent in parent_map.items():
            children.setdefault(parent, []).append(child)

        subtree_sizes = {}
        for child in root_children:
            size = 0
            stack = [child]
            seen = set()
            while stack:
                node_id = stack.pop()
                if node_id in seen:
                    continue
                seen.add(node_id)
                size += 1
                stack.extend(children.get(node_id, []))
            subtree_sizes[child] = size

        candidates = [c for c in root_children if subtree_sizes.get(c, 0) > 1]
        if not candidates:
            if random.random() < keep_size_one_ratio:
                parent_node = random.choice(root_children)
            else:
                last_nodes = nodes
                last_edges = edges
                last_parent_map = parent_map
                continue
        else:
            if random.random() < keep_size_one_ratio:
                parent_node = random.choice(root_children)
            else:
                parent_node = random.choice(candidates)

        parent_nodes = [parent_node]
        
        queue = [parent_node]
        while queue:
            current = queue.pop(0)
            for node in nodes:
                if node.id == current and not node.is_city_hall:
                    node.likes_banana = True
            
            for i in range(1, num_nodes):
                if parent_map.get(i) == current:
                    queue.append(i)

        return Topology(
            type='tree',
            nodes=nodes,
            edges=edges,
            city_hall_id=city_hall_id,
            parent_nodes=parent_nodes
        )

    nodes = last_nodes
    edges = last_edges
    parent_map = last_parent_map
    parent_nodes = []
    if nodes:
        root_children = [i for i in range(1, num_nodes) if parent_map.get(i) == 0]
        if root_children:
            parent_node = random.choice(root_children)
            parent_nodes = [parent_node]
            queue = [parent_node]
            while queue:
                current = queue.pop(0)
                for node in nodes:
                    if node.id == current and not node.is_city_hall:
                        node.likes_banana = True
                for i in range(1, num_nodes):
                    if parent_map.get(i) == current:
                        queue.append(i)

    return Topology(
        type='tree',
        nodes=nodes,
        edges=edges,
        city_hall_id=city_hall_id,
        parent_nodes=parent_nodes
    )


def topology_to_dict(topo: Topology) -> Dict:
    return {
        'type': topo.type,
        'nodes': [{'id': n.id, 'type': n.node_type, 'likes_banana': n.likes_banana, 'is_city_hall': n.is_city_hall} for n in topo.nodes],
        'edges': [{'source': e.source, 'target': e.target} for e in topo.edges],
        'city_hall_id': topo.city_hall_id,
        'parent_nodes': topo.parent_nodes
    }


def analyze_tree_training_stats(data: List[Dict]) -> None:
    tree_samples = [d for d in data if d.get('type') == 'tree']
    total = len(tree_samples)
    print("\n" + "=" * 80)
    print("TREE TRAINING STATS")
    print("=" * 80)
    print(f"Tree samples: {total}")
    
    if total == 0:
        print("No tree samples found. Skipping tree stats.")
        return
    
    root_children_empty = 0
    subtree_sizes = []
    remaining_pos_counts = []
    trees_with_parent = 0
    
    for sample in tree_samples:
        edges = sample['edges']
        parent_nodes = sample.get('parent_nodes', [])
        
        children = {}
        for e in edges:
            children.setdefault(e['source'], []).append(e['target'])
        
        root_children = children.get(0, [])
        if len(root_children) == 0:
            root_children_empty += 1
        
        if parent_nodes:
            trees_with_parent += 1
            parent = parent_nodes[0]
            size = 0
            stack = [parent]
            seen = set()
            while stack:
                node_id = stack.pop()
                if node_id in seen:
                    continue
                seen.add(node_id)
                size += 1
                stack.extend(children.get(node_id, []))
            subtree_sizes.append(size)
        
        parent_set = set(parent_nodes)
        count_pos = 0
        for n in sample['nodes']:
            if n.get('is_city_hall', False):
                continue
            if n['id'] in parent_set:
                continue
            if n.get('likes_banana', False):
                count_pos += 1
        remaining_pos_counts.append(count_pos)
    
    root_empty_ratio = root_children_empty / total
    print(f"\nRoot children empty ratio: {root_empty_ratio:.4f} ({root_children_empty}/{total})")
    print(f"Trees with parent nodes: {trees_with_parent}/{total}")
    
    if subtree_sizes:
        size_dist = Counter(subtree_sizes)
        size_one_ratio = size_dist.get(1, 0) / len(subtree_sizes)
        print(f"\nParent subtree size distribution (n={len(subtree_sizes)}):")
        for size in sorted(size_dist.keys()):
            print(f"  size={size:<3d}: {size_dist[size]}")
        print(f"Size=1 ratio: {size_one_ratio:.4f}")
    else:
        print("\nParent subtree size distribution: no parent nodes found.")
    
    remain_dist = Counter(remaining_pos_counts)
    zero_ratio = remain_dist.get(0, 0) / len(remaining_pos_counts) if remaining_pos_counts else 0
    print(f"\nRemaining positives after parent mask (n={len(remaining_pos_counts)}):")
    for count in sorted(remain_dist.keys()):
        print(f"  remaining_like_count={count:<3d}: {remain_dist[count]}")
    print(f"Remaining positives = 0 ratio: {zero_ratio:.4f}")


def generate_training_data(num_samples: int = 100, output_file: str = 'training_data/train_data.json'):
    data = []
    
    for _ in range(num_samples):
        topo_type = random.choice(['cycle', 'chain', 'tree'])
        num_nodes = random.randint(5, 15)
        
        if topo_type == 'cycle':
            # 10% one_like, 90% segment_like
            scenario = 'one_like' if random.random() < 0.1 else 'segment_like'
            topo = generate_cycle(num_nodes, scenario)
        elif topo_type == 'chain':
            topo = generate_chain(num_nodes)
        else:
            topo = generate_tree(num_nodes)
        
        data.append(topology_to_dict(topo))
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Generated {num_samples} training samples in {output_file}")
    analyze_tree_training_stats(data)


def generate_test_data(num_samples: int = 20, output_file: str = 'training_data/test_data.json'):
    data = []
    
    for _ in range(num_samples):
        topo_type = random.choice(['cycle', 'chain', 'tree'])
        num_nodes = random.randint(5, 15)
        
        if topo_type == 'cycle':
            # 10% one_like, 90% segment_like
            scenario = 'one_like' if random.random() < 0.1 else 'segment_like'
            topo = generate_cycle(num_nodes, scenario)
        elif topo_type == 'chain':
            topo = generate_chain(num_nodes)
        else:
            topo = generate_tree(num_nodes)
        
        data.append(topology_to_dict(topo))
    
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Generated {num_samples} test samples in {output_file}")


if __name__ == '__main__':
    generate_training_data(num_samples=5000)
    generate_test_data(num_samples=1000)
