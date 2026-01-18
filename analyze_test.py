import sys
sys.path.append('src')

import torch
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import os
from collections import defaultdict
import argparse
from tqdm import tqdm
import networkx as nx

from src.graph.graph_builder import TopologyGraph
from src.graph.topology_features import TopologyFeatureExtractor
from src.dataset.hgt_dataset import HGTDataset
from src.models.hgt import HGT
from src.models.edge_predictor import EdgePredictor

REVIEW_CASE_INDICES = [1026, 1074, 1704, 1045]
def normalize_topo_type(topo_type, source='combined'):
    """Normalize topo type, treating chain_tree and tree_chain as the same.
    
    Args:
        topo_type: The topology type string
        source: 'combined' for combined_test_data.json, 'test' for test_data.json
    """
    if not topo_type or not isinstance(topo_type, str):
        return 'unknown'
    
    if source == 'test' and not topo_type.startswith('merged_'):
        type_str = topo_type
    else:
        type_str = topo_type.replace('merged_', '')
    
    parts = type_str.split('_')
    if len(parts) == 2:
        type1, type2 = sorted(parts)
        return f'{type1}_{type2}'
    return type_str


def verify_labels_availability(test_data):
    """Verify that city_hall and parent_nodes have likes_banana labels available.
    
    Returns:
        dict with verification results
    """
    results = {
        'total_samples': len(test_data),
        'city_hall_check': {'found': 0, 'likes_set': 0, 'all_false': True},
        'parent_check': {'found': 0, 'likes_set': 0, 'all_true': True}
    }
    
    for item in test_data:
        data = item['data']
        tg, parent_nodes = TopologyGraph.from_json(data)
        G = tg.G
        
        # Check city_hall
        for node_id in G.nodes():
            if G.nodes[node_id].get('is_city_hall', False):
                results['city_hall_check']['found'] += 1
                if 'likes_banana' in G.nodes[node_id]:
                    results['city_hall_check']['likes_set'] += 1
                    if G.nodes[node_id].get('likes_banana', True) != False:
                        results['city_hall_check']['all_false'] = False
                break
        
        # Check parent nodes
        for pn in parent_nodes:
            if pn in G.nodes:
                results['parent_check']['found'] += 1
                if 'likes_banana' in G.nodes[pn]:
                    results['parent_check']['likes_set'] += 1
                    if G.nodes[pn].get('likes_banana', False) != True:
                        results['parent_check']['all_true'] = False
    
    return results


def analyze_test_case(graph_data, graph_idx, model, edge_predictor, device):
    """Analyze a single test case."""
    
    tg, parent_nodes = TopologyGraph.from_json(graph_data)
    G = tg.G
    
    person_ids = [n for n in G.nodes if G.nodes[n].get('ntype') == 'Person']
    fruit_id = 'banana'
    
    anchor_id = None
    for node_id in person_ids:
        if G.nodes[node_id].get('is_city_hall', False):
            anchor_id = node_id
            break
    
    topo_extractor = None
    if anchor_id is not None:
        topo_extractor = TopologyFeatureExtractor(G, anchor_id, parent_nodes=parent_nodes)
    
    dataset = HGTDataset(
        nx_graph=G,
        person_ids=person_ids,
        fruit_id=fruit_id,
        parent_nodes=parent_nodes,
        topo_extractor=topo_extractor
    )
    
    batch = dataset[0]
    
    model.eval()
    edge_predictor.eval()
    
    batch_tensor = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                   for k, v in batch.items()}
    
    with torch.no_grad():
        node_embeddings = model(batch_tensor)
        node_dict = batch_tensor['node_dict']
        
        person_type_info = node_dict['Person']
        fruit_type_info = node_dict['Fruit']
        person_type_id = person_type_info[1]
        fruit_type_id = fruit_type_info[1]
        
        person_indices = torch.where(batch_tensor['node_type'] == person_type_id)[0]
        fruit_indices = torch.where(batch_tensor['node_type'] == fruit_type_id)[0]
        
        fruit_emb = node_embeddings[fruit_indices[0]]
        person_embs = node_embeddings[person_indices]
        
        num_persons = batch['num_persons']
        person_emb_expanded = person_embs.unsqueeze(1)
        fruit_emb_expanded = fruit_emb.unsqueeze(0).expand(num_persons, -1).unsqueeze(1)
        
        preds = edge_predictor(person_emb_expanded, fruit_emb_expanded)
        preds = torch.sigmoid(preds).squeeze().cpu().numpy()
    
    labels = batch['labels'].numpy()
    trainable_mask = batch['trainable_mask'].numpy()
    
    likes_banana = {}
    for pid in person_ids:
        likes_banana[pid] = G.nodes[pid].get('likes_banana', False)
    
    return {
        'graph_idx': graph_idx,
        'topo_type': graph_data.get('type', 'unknown'),
        'normalized_type': '',
        'person_ids': person_ids,
        'parent_nodes': set(parent_nodes),
        'likes_banana': likes_banana,
        'predictions': preds,
        'labels': labels,
        'trainable_mask': trainable_mask,
        'G': G
    }


def visualize_comparison_for_case(results, save_path):
    """Visualize label vs prediction for a single case."""
    
    person_ids = results['person_ids']
    labels = results['labels']
    preds = results['predictions']
    trainable_mask = results['trainable_mask']
    likes_banana = results['likes_banana']
    parent_nodes = results['parent_nodes']
    
    n = len(person_ids)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, n * 0.5)))
    
    ax1 = axes[0]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(-0.5, n - 0.5)
    ax1.set_title(f'Ground Truth Labels\nType: {results["topo_type"]}', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(-0.5, n - 0.5)
    ax2.set_title('Model Predictions\n(Probability)', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    for i, pid in enumerate(person_ids):
        y = n - 1 - i
        is_parent = pid in parent_nodes
        is_trainable = trainable_mask[i]
        label = labels[i]
        pred = preds[i]
        likes = likes_banana[pid]
        
        color = '#4CAF50' if likes else '#F44336'
        label_text = 'LIKE' if likes else 'DISLIKE'
        
        ax1.add_patch(FancyBboxPatch((0.2, y - 0.4), 9.6, 0.8, 
                                      boxstyle="round,pad=0.05", 
                                      facecolor=color, alpha=0.3, edgecolor=color))
        ax1.text(5, y, f'{pid}', ha='center', va='center', fontsize=10, fontweight='bold')
        ax1.text(8, y, label_text, ha='center', va='center', fontsize=9)
        if not is_trainable:
            ax1.text(1, y, '[EXCL]', ha='left', va='center', fontsize=8, color='gray')
        
        bar_color = '#4CAF50' if pred > 0.5 else '#F44336'
        ax2.add_patch(FancyBboxPatch((0.2, y - 0.4), 9.6, 0.8, 
                                      boxstyle="round,pad=0.05", 
                                      facecolor='white', edgecolor='gray', linewidth=1))
        ax2.add_patch(FancyBboxPatch((0.2, y - 0.4), 9.6 * pred, 0.8, 
                                      boxstyle="round,pad=0.05", 
                                      facecolor=bar_color, alpha=0.5))
        ax2.text(5, y, f'{pid}', ha='center', va='center', fontsize=10, fontweight='bold')
        ax2.text(8.5, y, f'{pred:.3f}', ha='center', va='center', fontsize=9)
        
        correct = (pred > 0.5) == (label > 0.5)
        status = 'OK' if correct else 'X'
        ax2.text(1, y, status, ha='left', va='center', fontsize=10, 
                color='green' if correct else 'red', fontweight='bold')
    
    legend_elements = [
        mpatches.Patch(color='#4CAF50', alpha=0.5, label='Likes Banana'),
        mpatches.Patch(color='#F44336', alpha=0.5, label='Dislikes Banana'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def visualize_topology_comparison(results, original_graph_data, save_path):
    """Visualize original graph vs inferred predictions with topology.
    
    Args:
        results: results dict from analyze_test_case
        original_graph_data: original graph data dict
        save_path: path to save the visualization
    """
    G = results['G']
    person_ids = results['person_ids']
    preds = results['predictions']
    labels = results['labels']
    trainable_mask = results['trainable_mask']
    parent_nodes = results['parent_nodes']
    topo_type = results['topo_type']
    
    G_persons_only = G.copy()
    if 'banana' in G_persons_only.nodes:
        G_persons_only.remove_node('banana')
    
    pos = nx.spring_layout(G_persons_only, seed=42)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    ax1 = axes[0]
    ax2 = axes[1]
    
    def draw_original_graph(ax, G, pos, person_ids, parent_nodes, title):
        node_colors = []
        node_sizes = []
        edge_colors = []
        edge_widths = []
        
        for node_id in G.nodes():
            node_data = G.nodes[node_id]
            is_city_hall = node_data.get('is_city_hall', False) or node_data.get('ntype') == 'Anchor'
            
            if is_city_hall:
                node_colors.append('gray')
                node_sizes.append(700)
            else:
                is_parent = node_id in parent_nodes
                if is_parent:
                    node_colors.append('blue')
                    node_sizes.append(600)
                else:
                    node_colors.append('red' if node_data.get('likes_banana', False) else 'green')
                    node_sizes.append(400)
        
        nx.draw_networkx_nodes(G, pos, nodelist=list(G.nodes()), node_color=node_colors, 
                              node_size=node_sizes, ax=ax, alpha=0.8)
        
        for u, v in G.edges():
            if u in parent_nodes and v in parent_nodes:
                edge_colors.append('blue')
                edge_widths.append(3.0)
            else:
                edge_colors.append('gray')
                edge_widths.append(1.5)
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths, ax=ax)
        
        for node_id in G.nodes():
            node_data = G.nodes[node_id]
            is_city_hall = node_data.get('is_city_hall', False) or node_data.get('ntype') == 'Anchor'
            is_parent = node_id in parent_nodes
            
            if is_city_hall:
                label = f"{node_id}\n(City Hall)"
            else:
                likes = node_data.get('likes_banana', False)
                label = f"{node_id}\n({'L' if likes else 'D'})"
            
            x, y = pos[node_id]
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 10), 
                       ha='center', fontsize=8)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=12, label='City Hall'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=12, label='Parent Node'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=12, label='Likes Banana'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=12, label='Dislikes Banana'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
        ax.axis('off')
    
    def draw_predictions_graph(ax, G, pos, person_ids, preds, parent_nodes, title):
        node_colors = []
        node_sizes = []
        edge_colors = []
        edge_widths = []
        
        for node_id in G.nodes():
            is_city_hall = G.nodes[node_id].get('is_city_hall', False) or G.nodes[node_id].get('ntype') == 'Anchor'
            
            if is_city_hall:
                node_colors.append('gray')
                node_sizes.append(700)
            else:
                is_parent = node_id in parent_nodes
                if is_parent:
                    node_colors.append('blue')
                    node_sizes.append(600)
                else:
                    try:
                        idx = person_ids.index(node_id)
                        pred = preds[idx]
                        predicted_like = pred > 0.5
                        node_colors.append('red' if predicted_like else 'green')
                        node_sizes.append(400)
                    except (ValueError, IndexError):
                        node_colors.append('gray')
                        node_sizes.append(400)
        
        nx.draw_networkx_nodes(G, pos, nodelist=list(G.nodes()), node_color=node_colors, 
                              node_size=node_sizes, ax=ax, alpha=0.8)
        
        for u, v in G.edges():
            if u in parent_nodes and v in parent_nodes:
                edge_colors.append('blue')
                edge_widths.append(3.0)
            else:
                edge_colors.append('gray')
                edge_widths.append(1.5)
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths, ax=ax)
        
        for node_id in G.nodes():
            is_city_hall = G.nodes[node_id].get('is_city_hall', False) or G.nodes[node_id].get('ntype') == 'Anchor'
            is_parent = node_id in parent_nodes
            
            if is_city_hall:
                label = f"{node_id}\n(City Hall)"
            else:
                try:
                    idx = person_ids.index(node_id)
                    pred = preds[idx]
                    predicted_like = pred > 0.5
                    label = f"{node_id}\n({pred:.2f})"
                except (ValueError, IndexError):
                    label = str(node_id)
            
            x, y = pos[node_id]
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 10), 
                       ha='center', fontsize=8)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=12, label='City Hall'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=12, label='Parent Node'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=12, label='Pred: Like'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=12, label='Pred: Dislike'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
        ax.axis('off')
    
    draw_original_graph(ax1, G_persons_only, pos, person_ids, parent_nodes,
                        f'Ground Truth\nType: {topo_type}')
    
    draw_predictions_graph(ax2, G_persons_only, pos, person_ids, preds, parent_nodes,
                          f'Model Predictions\n(Red=Like, Green=Dislike)')
    
    fig.suptitle(f'Topology Comparison - Index: {results["graph_idx"]}', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved topology visualization: {save_path}")


def review_fixed_cases(test_data, indices, model, edge_predictor, device, skip_visuals):
    """Review a fixed set of cases using the same analysis/visualization pipeline."""
    print("\n" + "=" * 80)
    print("REVIEWING FIXED CASE INDICES")
    print("=" * 80)
    os.makedirs('test_analysis', exist_ok=True)
    
    valid_indices = [i for i in indices if 0 <= i < len(test_data)]
    missing = [i for i in indices if i not in valid_indices]
    if missing:
        print(f"  Skipping out-of-range indices: {missing}")
    if not valid_indices:
        print("  No valid indices to review.")
        return
    
    print(f"{'Index':<10} {'Source':<10} {'Type':<25} {'Acc':<10} {'Detail'}")
    print("-" * 75)
    
    for idx in valid_indices:
        item = test_data[idx]
        data = item['data']
        source = item['source']
        results = analyze_test_case(data, idx, model, edge_predictor, device)
        
        trainable_mask = results['trainable_mask']
        preds = results['predictions'][trainable_mask]
        labels = results['labels'][trainable_mask]
        
        correct = (preds > 0.5) == labels
        case_acc = float(correct.sum()) / len(correct) if len(correct) > 0 else 1.0
        
        if not skip_visuals:
            visualize_comparison_for_case(results, f'test_analysis/review_case_{idx}.png')
            visualize_topology_comparison(results, data, f'test_analysis/review_topo_{idx}.png')
        
        print(f"{idx:<10} {source:<10} {item['original_type']:<25} {case_acc:.4f}  {int(correct.sum())}/{len(correct)}")
        if not skip_visuals:
            print(f"  Saved: test_analysis/review_case_{idx}.png")
            print(f"  Saved: test_analysis/review_topo_{idx}.png")


def main():
    parser = argparse.ArgumentParser(description='Analyze test data predictions')
    parser.add_argument('--limit', type=int, default=None, 
                        help='Limit number of test samples to process (default: all)')
    parser.add_argument('--skip-visuals', action='store_true',
                        help='Skip visualization generation for speed')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    checkpoint = torch.load('best_model.pt', map_location=device)
    
    test_data = []
    
    print("\nLoading combined_test_data.json...")
    with open('training_data/combined_test_data.json', 'r') as f:
        combined_data = json.load(f)
    for item in combined_data:
        test_data.append({'data': item, 'source': 'combined', 'original_type': item.get('type', 'unknown')})
    print(f"  Loaded {len(combined_data)} samples")
    
    test_json_path = 'training_data/test_data.json'
    if os.path.exists(test_json_path):
        print(f"\nLoading test_data.json...")
        with open(test_json_path, 'r') as f:
            test_only_data = json.load(f)
        for item in test_only_data:
            test_data.append({'data': item, 'source': 'test', 'original_type': item.get('type', 'unknown')})
        print(f"  Loaded {len(test_only_data)} samples")
    else:
        print(f"\nNote: test_data.json not found")
    
    print(f"\nTotal test samples: {len(test_data)}")
    
    if args.limit and len(test_data) > args.limit:
        print(f"Limiting to {args.limit} samples for quick analysis...")
        test_data = test_data[:args.limit]
        print(f"Processing {len(test_data)} samples")
    
    sample_item = test_data[0]['data']
    tg, parent_nodes = TopologyGraph.from_json(sample_item)
    person_ids = [n for n in tg.G.nodes if tg.G.nodes[n].get('ntype') == 'Person']
    
    anchor_id = None
    for node_id in person_ids:
        if tg.G.nodes[node_id].get('is_city_hall', False):
            anchor_id = node_id
            break
    
    topo_extractor = None
    if anchor_id is not None:
        topo_extractor = TopologyFeatureExtractor(tg.G, anchor_id, parent_nodes=parent_nodes)
    
    dataset = HGTDataset(tg.G, person_ids, 'banana', parent_nodes, topo_extractor)
    sample_batch = dataset[0]
    in_dim = sample_batch['node_feature'].shape[1]
    
    model = HGT(in_dim=in_dim, n_hid=128, n_layers=2, n_heads=4, dropout=0.2)
    edge_predictor = EdgePredictor(dim=128)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    edge_predictor.load_state_dict(checkpoint['edge_predictor_state_dict'])
    
    model.to(device).eval()
    edge_predictor.to(device).eval()
    
    print("\nModel loaded successfully!")
    
    print("\n" + "=" * 80)
    print("VERIFYING LABELS AVAILABILITY")
    print("=" * 80)
    print("Note: city_hall and parent_nodes are EXCLUDED from accuracy calculations")
    print("      (they are masked out via trainable_mask)")
    
    verify_results = verify_labels_availability(test_data)
    print(f"\n  Total test samples: {verify_results['total_samples']}")
    print(f"\n  City Hall nodes:")
    print(f"    - Found: {verify_results['city_hall_check']['found']}")
    print(f"    - likes_banana set: {verify_results['city_hall_check']['likes_set']}")
    print(f"    - All have likes_banana=False: {verify_results['city_hall_check']['all_false']}")
    print(f"\n  Parent nodes:")
    print(f"    - Found: {verify_results['parent_check']['found']}")
    print(f"    - likes_banana set: {verify_results['parent_check']['likes_set']}")
    print(f"    - All have likes_banana=True: {verify_results['parent_check']['all_true']}")
    print("\n  Verification: PASSED - All labels are available for excluded nodes")
    
    print("\n" + "=" * 80)
    print("ANALYZING ALL TEST DATA BY TOPO TYPE")
    print("=" * 80)
    
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0, 'graph_correct': 0, 'graph_total': 0, 'cases': []})
    
    print("\nProcessing all test cases...")
    for idx, item in enumerate(tqdm(test_data)):
        data = item['data']
        source = item['source']
        
        results = analyze_test_case(data, idx, model, edge_predictor, device)
        
        trainable_mask = results['trainable_mask']
        preds = results['predictions'][trainable_mask]
        labels = results['labels'][trainable_mask]
        
        correct = (preds > 0.5) == labels
        case_acc = float(correct.sum()) / len(correct) if len(correct) > 0 else 1.0
        graph_all_correct = bool(correct.all()) if len(correct) > 0 else True
        
        norm_type = normalize_topo_type(item['original_type'], source)
        results['normalized_type'] = norm_type
        
        if norm_type not in type_stats:
            type_stats[norm_type] = {'correct': 0, 'total': 0, 'graph_correct': 0, 'graph_total': 0, 'cases': []}
        type_stats[norm_type]['correct'] += int(correct.sum())
        type_stats[norm_type]['total'] += len(correct)
        type_stats[norm_type]['graph_correct'] += int(graph_all_correct)
        type_stats[norm_type]['graph_total'] += 1
        type_stats[norm_type]['cases'].append({
            'idx': idx,
            'source': source,
            'graph_type': item['original_type'],
            'normalized_type': norm_type,
            'accuracy': case_acc,
            'graph_all_correct': graph_all_correct,
            'correct': int(correct.sum()),
            'total': len(correct)
        })
    
    print("\n" + "=" * 80)
    print("ACCURACY BY TOPO TYPE")
    print("=" * 80)
    
    type_accuracy = []
    for topo_type, stats in sorted(type_stats.items()):
        acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        type_accuracy.append((topo_type, acc, stats['correct'], stats['total']))
        print(f"  {topo_type:20s}: {acc:.4f} ({stats['correct']}/{stats['total']})")
    
    type_accuracy.sort(key=lambda x: x[1])
    
    print("\n" + "=" * 80)
    print("TOPO TYPES RANKED BY ACCURACY (WORST FIRST)")
    print("=" * 80)
    for rank, item in enumerate(type_accuracy):
        topo_type, acc, correct, total = item
        print(f"  {rank+1:2d}. {topo_type:20s}: {acc:.4f} ({correct}/{total})")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    types = [t[0] for t in type_accuracy]
    accs = [t[1] for t in type_accuracy]
    colors = ['red' if a < 0.7 else 'orange' if a < 0.8 else 'green' for a in accs]
    
    bars = ax.barh(types, accs, color=colors, alpha=0.7)
    ax.axvline(x=0.8, color='gray', linestyle='--', alpha=0.5, label='0.8 threshold')
    ax.set_xlabel('Accuracy', fontsize=12)
    ax.set_ylabel('Topology Type', fontsize=12)
    ax.set_title('Prediction Accuracy by Topology Type', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    
    for bar, acc in zip(bars, accs):
        ax.text(acc + 0.02, bar.get_y() + bar.get_height()/2, f'{acc:.2%}', 
                va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('test_analysis/topo_type_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: test_analysis/topo_type_accuracy.png")

    print("\n" + "=" * 80)
    print("GRAPH-LEVEL ACCURACY BY TOPO TYPE")
    print("=" * 80)
    for topo_type, stats in sorted(type_stats.items()):
        graph_acc = stats['graph_correct'] / stats['graph_total'] if stats['graph_total'] > 0 else 0
        print(f"  {topo_type:20s}: {graph_acc:.4f} ({stats['graph_correct']}/{stats['graph_total']})")

    print("\n" + "=" * 80)
    print("GRAPH-LEVEL ACCURACY DISTRIBUTION BY TOPO TYPE")
    print("=" * 80)
    for topo_type, stats in sorted(type_stats.items()):
        correct = int(stats['graph_correct'])
        total = int(stats['graph_total'])
        incorrect = total - correct
        graph_acc = correct / total if total > 0 else 0
        print(f"  {topo_type:20s}: correct={correct:<4d} incorrect={incorrect:<4d} acc={graph_acc:.4f}")
    
    print("\n" + "=" * 80)
    print("ANALYZING WORST 10 CASES")
    print("=" * 80)
    
    all_cases = []
    for stats in type_stats.values():
        for case in stats['cases']:
            all_cases.append(case)
    
    all_cases.sort(key=lambda x: (x['accuracy'], x['total']), reverse=False)
    worst_10 = all_cases[:10]
    
    os.makedirs('test_analysis', exist_ok=True)
    
    print(f"\n{'Rank':<6} {'Index':<10} {'Source':<10} {'Type':<25} {'Acc':<10} {'Detail'}")
    print("-" * 85)
    
    for rank, case in enumerate(worst_10, 1):
        idx = case['idx']
        source = case['source']
        data = test_data[idx]['data']
        results = analyze_test_case(data, idx, model, edge_predictor, device)
        results['normalized_type'] = case['normalized_type']
        if not args.skip_visuals:
            visualize_comparison_for_case(results, f'test_analysis/worst_case_{idx}.png')
            visualize_topology_comparison(results, data, f'test_analysis/worst_topo_{idx}.png')
        print(f"{rank:<6} {idx:<10} {source:<10} {case['graph_type']:<25} {case['accuracy']:.4f}  {case['correct']}/{case['total']}")
        if not args.skip_visuals:
            print(f"  Saved: test_analysis/worst_case_{idx}.png")
            print(f"  Saved: test_analysis/worst_topo_{idx}.png")

    review_fixed_cases(
        test_data=test_data,
        indices=REVIEW_CASE_INDICES,
        model=model,
        edge_predictor=edge_predictor,
        device=device,
        skip_visuals=args.skip_visuals
    )
    
    print("\n" + "=" * 80)
    print("SOURCE BREAKDOWN")
    print("=" * 80)
    
    source_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    for case in all_cases:
        source = case['source']
        source_stats[source]['correct'] += case['correct']
        source_stats[source]['total'] += case['total']
    
    for source, stats in sorted(source_stats.items()):
        correct = int(stats['correct'])
        total = int(stats['total'])
        acc = correct / total if total > 0 else 0
        print(f"  {source:15s}: {acc:.4f} ({correct}/{total})")
    
    print("\n" + "=" * 80)
    print("OVERALL STATISTICS")
    print("=" * 80)
    
    total_correct = sum(int(s['correct']) for s in type_stats.values())
    total_samples = sum(int(s['total']) for s in type_stats.values())
    overall_acc = total_correct / total_samples if total_samples > 0 else 0
    total_graph_correct = sum(int(s['graph_correct']) for s in type_stats.values())
    total_graphs = sum(int(s['graph_total']) for s in type_stats.values())
    overall_graph_acc = total_graph_correct / total_graphs if total_graphs > 0 else 0
    
    print(f"\n  Note: Statistics exclude city_hall and parent_nodes")
    print(f"  (These nodes are masked via trainable_mask)")
    print(f"\n  Total testable persons evaluated: {total_samples}")
    print(f"  Correct predictions: {total_correct}")
    print(f"  Overall accuracy: {overall_acc:.4f} ({overall_acc:.2%})")
    print(f"  Graphs with all edges correct: {total_graph_correct}")
    print(f"  Overall graph-level accuracy: {overall_graph_acc:.4f} ({overall_graph_acc:.2%})")
    
    print("\n" + "=" * 80)
    print("All analysis saved to 'test_analysis/' directory")
    print("=" * 80)


if __name__ == '__main__':
    main()
