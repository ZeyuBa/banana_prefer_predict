import json
import random
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Dict, List, Optional, Any


def visualize_topology(sample: Dict, ax: Optional[Any] = None, save_path: Optional[str] = None, show: bool = True):
    G = nx.Graph()
    
    for node in sample['nodes']:
        # include is_city_hall flag if present; fall back to legacy type
        G.add_node(node['id'], node_type=node['type'], likes_banana=node['likes_banana'], is_city_hall=node.get('is_city_hall', False))
    
    for edge in sample['edges']:
        G.add_edge(edge['source'], edge['target'])
    
    pos = nx.spring_layout(G, seed=42)
    
    node_colors = []
    node_shapes = []
    node_sizes = []
    
    for node_id in G.nodes():
        node_data = G.nodes[node_id]
        is_city_hall = bool(node_data.get('is_city_hall', False) or node_data.get('node_type') == 'city_hall')
        if is_city_hall:
            node_colors.append('gray')
            node_shapes.append('s')
            node_sizes.append(500)
        else:
            node_colors.append('red' if node_data['likes_banana'] else 'green')
            node_shapes.append('o')
            node_sizes.append(300)
    
    ax_is_none = ax is None
    if ax_is_none:
        plt.figure(figsize=(10, 8))
        ax = plt.gca()
    
    for node_id, shape in zip(G.nodes(), node_shapes):
        if shape == 's':
            nx.draw_networkx_nodes(G, pos, nodelist=[node_id], node_shape=shape, 
                                  node_color=[node_colors[list(G.nodes()).index(node_id)]], 
                                  node_size=node_sizes[list(G.nodes()).index(node_id)], ax=ax)
        else:
            nx.draw_networkx_nodes(G, pos, nodelist=[node_id], node_shape=shape,
                                  node_color=[node_colors[list(G.nodes()).index(node_id)]],
                                  node_size=node_sizes[list(G.nodes()).index(node_id)], ax=ax)
    
    nx.draw_networkx_edges(G, pos, edge_color='black', width=1, ax=ax)
    
    parent_nodes = sample.get('parent_nodes', [])
    if parent_nodes:
        parent_nodes_in_graph = [p for p in parent_nodes if p in G.nodes()]
        if parent_nodes_in_graph:
            for pn in parent_nodes_in_graph:
                pos_x, pos_y = pos[pn]
                ax.scatter([pos_x], [pos_y], c='blue', s=500, marker='o', alpha=0.6, edgecolors='black', linewidths=2, zorder=5)
    
    labels = {}
    for nid in G.nodes():
        suffix = G.nodes[nid].get('suffix', '')
        if suffix:
            labels[nid] = f"{nid} [{suffix}]"
        else:
            labels[nid] = str(nid)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, ax=ax)
    
    city_hall_id = sample['city_hall_id']
    if not G.nodes[city_hall_id].get('is_city_hall', False):
        nx.draw_networkx_nodes(G, pos, nodelist=[city_hall_id], node_shape='s',
                               node_color='gray', node_size=600, ax=ax)
    
    ax.set_title(f"Topology: {sample['type'].upper()} | Parent Nodes: {parent_nodes}")
    
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='City Hall'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Likes Banana'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=8, label="Doesn't Like"),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Parent Node'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    if save_path and ax_is_none:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    if show and ax_is_none:
        plt.show()
    elif ax_is_none:
        plt.close()



def visualize_topology_with_highlight(sample: Dict, highlight_node_id: Optional[int] = None, ax: Optional[Any] = None, save_path: Optional[str] = None, show: bool = True):
    G = nx.Graph()
    
    for node in sample['nodes']:
        G.add_node(node['id'], node_type=node['type'], likes_banana=node['likes_banana'], is_city_hall=node.get('is_city_hall', False), suffix=node.get('suffix', ''))
    
    for edge in sample['edges']:
        G.add_edge(edge['source'], edge['target'])
    
    pos = nx.spring_layout(G, seed=42)
    
    node_colors = []
    node_shapes = []
    node_sizes = []
    
    for node_id in G.nodes():
        node_data = G.nodes[node_id]
        is_city_hall = bool(node_data.get('is_city_hall', False) or node_data.get('node_type') == 'city_hall')
        is_merged = highlight_node_id is not None and node_id == highlight_node_id
        
        if is_merged:
            node_colors.append('gold')
            node_shapes.append('*')
            node_sizes.append(800)
        elif is_city_hall:
            node_colors.append('gray')
            node_shapes.append('s')
            node_sizes.append(500)
        else:
            node_colors.append('red' if node_data['likes_banana'] else 'green')
            node_shapes.append('o')
            node_sizes.append(300)
    
    ax_is_none = ax is None
    if ax_is_none:
        plt.figure(figsize=(10, 8))
        ax = plt.gca()
    
    for node_id, shape in zip(G.nodes(), node_shapes):
        if shape == '*':
            ax.scatter([pos[node_id][0]], [pos[node_id][1]], c='gold', s=node_sizes[list(G.nodes()).index(node_id)], marker='*', edgecolors='black', linewidths=3, zorder=10)
        elif shape == 's':
            nx.draw_networkx_nodes(G, pos, nodelist=[node_id], node_shape=shape, 
                                  node_color=[node_colors[list(G.nodes()).index(node_id)]], 
                                  node_size=node_sizes[list(G.nodes()).index(node_id)], ax=ax)
        else:
            nx.draw_networkx_nodes(G, pos, nodelist=[node_id], node_shape=shape,
                                  node_color=[node_colors[list(G.nodes()).index(node_id)]],
                                  node_size=node_sizes[list(G.nodes()).index(node_id)], ax=ax)
    
    nx.draw_networkx_edges(G, pos, edge_color='black', width=1, ax=ax)
    
    labels = {}
    for nid in G.nodes():
        suffix = G.nodes[nid].get('suffix', '')
        if suffix:
            labels[nid] = f"{nid} [{suffix}]"
        else:
            labels[nid] = str(nid)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, ax=ax)
    
    parent_nodes = sample.get('parent_nodes', [])
    if parent_nodes:
        parent_nodes_in_graph = [p for p in parent_nodes if p in G.nodes()]
        if parent_nodes_in_graph:
            for pn in parent_nodes_in_graph:
                pos_x, pos_y = pos[pn]
                ax.scatter([pos_x], [pos_y], c='blue', s=500, marker='o', alpha=0.6, edgecolors='black', linewidths=2, zorder=5)
    
    city_hall_id = sample['city_hall_id']
    if highlight_node_id != city_hall_id and city_hall_id in G.nodes():
        if not G.nodes[city_hall_id].get('is_city_hall', False):
            nx.draw_networkx_nodes(G, pos, nodelist=[city_hall_id], node_shape='s',
                                   node_color='gray', node_size=600, ax=ax)
    
    ax.set_title(f"Topology: {sample['type'].upper()} | Parent Nodes: {parent_nodes}")
    
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='City Hall'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Likes Banana'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=8, label="Doesn't Like"),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Parent Node'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gold', markersize=12, label='Merged Node'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    if save_path and ax_is_none:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    if show and ax_is_none:
        plt.show()
    elif ax_is_none:
        plt.close()


def visualize_combined(topo1: Dict, topo2: Dict, combined: Dict, save_path: Optional[str] = None, show: bool = True):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30, 10))
    
    visualize_topology_with_highlight(topo1, ax=ax1)
    ax1.set_title(f"Before 1: {topo1['type'].upper()}")
    
    visualize_topology_with_highlight(topo2, ax=ax2)
    ax2.set_title(f"Before 2: {topo2['type'].upper()}")
    
    # Find merged node in combined topology
    merged_node_id = None
    for node in combined['nodes']:
        if node['suffix'].startswith('Merged_'):
            merged_node_id = node['id']
            break
    
    visualize_topology_with_highlight(combined, highlight_node_id=merged_node_id, ax=ax3)
    ax3.set_title(f"After: {combined['type'].upper()}")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved combined visualization to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_sample(data_file: str, sample_index: int = 0, save_path: Optional[str] = None, show: bool = True):
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    if 0 <= sample_index < len(data):
        visualize_topology(data[sample_index], None, save_path, show)
    else:
        print(f"Sample index {sample_index} out of range. Data has {len(data)} samples.")


def visualize_all_cycles(data_file: str, output_dir: str = 'training_data/visualizations'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    cycle_samples = [i for i, sample in enumerate(data) if sample['type'] == 'cycle']
    
    for idx in cycle_samples:
        save_path = f"{output_dir}/cycle_sample_{idx}.png"
        visualize_sample(data_file, idx, save_path, show=False)
    
    print(f"Visualized {len(cycle_samples)} cycle samples in {output_dir}")


def visualize_all_chains(data_file: str, output_dir: str = 'training_data/visualizations'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    chain_samples = [i for i, sample in enumerate(data) if sample['type'] == 'chain']
    
    for idx in chain_samples:
        save_path = f"{output_dir}/chain_sample_{idx}.png"
        visualize_sample(data_file, idx, save_path, show=False)
    
    print(f"Visualized {len(chain_samples)} chain samples in {output_dir}")


def visualize_combined_samples(data_file: str, base_train_file: str = 'training_data/train_data.json', sample_index: int = 0, save_path: Optional[str] = None, show: bool = True):
    with open(data_file, 'r') as f:
        combined_data = json.load(f)
    
    with open(base_train_file, 'r') as f:
        base_data = json.load(f)
    
    if 0 <= sample_index < len(combined_data):
        combined_sample = combined_data[sample_index]
        combined_type = combined_sample['type']
        
        # Handle "merged_TYPE1_TYPE2" format
        type_parts = combined_type.split('_')
        if type_parts[0] == 'merged' and len(type_parts) == 3:
            type1 = type_parts[1]
            type2 = type_parts[2]
        elif len(type_parts) == 2:
            type1 = type_parts[0]
            type2 = type_parts[1]
        else:
            type1 = type_parts[0]
            type2 = type_parts[0]
        
        topo1 = random.choice([s for s in base_data if s['type'] == type1])
        topo2 = random.choice([s for s in base_data if s['type'] == type2])
        
        visualize_combined(topo1, topo2, combined_sample, save_path, show)
    else:
        print(f"Sample index {sample_index} out of range. Data has {len(combined_data)} samples.")


def visualize_all_trees(data_file: str, output_dir: str = 'training_data/visualizations'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    tree_samples = [i for i, sample in enumerate(data) if sample['type'] == 'tree']
    
    for idx in tree_samples:
        save_path = f"{output_dir}/tree_sample_{idx}.png"
        visualize_sample(data_file, idx, save_path, show=False)
    
    print(f"Visualized {len(tree_samples)} tree samples in {output_dir}")


def print_sample_info(data_file: str, sample_index: int = 0):
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    if 0 <= sample_index < len(data):
        sample = data[sample_index]
        print(f"\n=== Sample {sample_index} ===")
        print(f"Type: {sample['type']}")
        if 'topo_id' in sample:
            print(f"Topo ID: {sample['topo_id']}")
        print(f"City Hall ID: {sample['city_hall_id']}")
        print(f"Parent Nodes: {sample['parent_nodes']}")
        print(f"\nNodes:")
        for node in sample['nodes']:
            city_hall_str = " [CITY_HALL]" if node.get('is_city_hall', False) else ""
            suffix_str = f" [{node['suffix']}]" if node.get('suffix', '') else ""
            print(f"  {node['id']}: {node['type']}{city_hall_str}{suffix_str} - likes_banana: {node['likes_banana']}")
        print(f"\nEdges: {len(sample['edges'])}")
    else:
        print(f"Sample index {sample_index} out of range. Data has {len(data)} samples.")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2 or '--help' in sys.argv:
        print("Usage:")
        print("  python visualize.py <data_file> [sample_index]")
        print("  python visualize.py <data_file> --combined [sample_index]")
        print("  python visualize.py <data_file> --all-cycles")
        print("  python visualize.py <data_file> --all-chains")
        print("  python visualize.py <data_file> --all-trees")
        print("  python visualize.py <data_file> --all")
        print("\nExamples:")
        print("  python visualize.py training_data/train_data.json 0")
        print("  python visualize.py training_data/combined_train_data.json --combined 0")
        print("  python visualize.py training_data/train_data.json --all-cycles")
        print("  python visualize.py training_data/train_data.json --all-chains")
        print("  python visualize.py training_data/train_data.json --all-trees")
        print("  python visualize.py training_data/train_data.json --all")
        sys.exit(0)
    
    data_file = sys.argv[1]
    
    if not data_file.endswith('.json'):
        print("Usage:")
        print("  python visualize.py <data_file> [sample_index]")
        print("  python visualize.py <data_file> --combined [sample_index]")
        print("  python visualize.py <data_file> --all-cycles")
        print("  python visualize.py <data_file> --all-chains")
        print("  python visualize.py <data_file> --all-trees")
        print("  python visualize.py <data_file> --all")
        print("\nExamples:")
        print("  python visualize.py training_data/train_data.json 0")
        print("  python visualize.py combined_train_data.json --combined 0")
        print("  python visualize.py training_data/train_data.json --all-cycles")
        print("  python visualize.py training_data/train_data.json --all-chains")
        print("  python visualize.py training_data/train_data.json --all-trees")
        print("  python visualize.py training_data/train_data.json --all")
        sys.exit(1)
    
    if len(sys.argv) >= 3:
        option = sys.argv[2]
        if option == '--all-cycles':
            visualize_all_cycles(data_file)
        elif option == '--all-chains':
            visualize_all_chains(data_file)
        elif option == '--all-trees':
            visualize_all_trees(data_file)
        elif option == '--all':
            print("Visualizing all samples...")
            visualize_all_cycles(data_file)
            visualize_all_chains(data_file)
            visualize_all_trees(data_file)
            print("Done!")
        elif option == '--combined':
            sample_index = int(sys.argv[3]) if len(sys.argv) > 3 else 0
            save_path = sys.argv[4] if len(sys.argv) > 4 else None
            show_arg = sys.argv[5] if len(sys.argv) > 5 else 'True'
            show = False if show_arg.lower() in ['false', '0', 'no'] else True
            visualize_combined_samples(data_file, 'combined_train_data.json', sample_index, save_path, show)
        else:
            try:
                sample_index = int(option)
                save_path = sys.argv[3] if len(sys.argv) > 3 else None
                show_arg = sys.argv[4] if len(sys.argv) > 4 else 'True'
                show = False if show_arg.lower() in ['false', '0', 'no'] else True
                print_sample_info(data_file, sample_index)
                visualize_sample(data_file, sample_index, save_path, show)
            except ValueError:
                print(f"Unknown option: {option}")
                sys.exit(1)
    elif len(sys.argv) == 2:
        visualize_sample(data_file, 0)
    else:
        print("Usage:")
        print("  python visualize.py <data_file> [sample_index]")
        print("  python visualize.py <data_file> --combined [sample_index]")
        print("  python visualize.py <data_file> --all-cycles")
        print("  python visualize.py <data_file> --all-chains")
        print("  python visualize.py <data_file> --all-trees")
        print("  python visualize.py <data_file> --all")
        sys.exit(1)
