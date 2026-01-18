import torch
from torch.utils.data import DataLoader
import sys
import os
import yaml
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.graph.graph_builder import TopologyGraph
from src.graph.topology_features import TopologyFeatureExtractor
from src.dataset.hgt_dataset import HGTDataset
from src.models.hgt import HGT
from src.models.edge_predictor import EdgePredictor
from src.training.trainer import Trainer


def prepare_graphs_and_datasets(config, json_path=None, graph_type_filter=None, for_val=False):
    from tqdm import tqdm
    from torch.utils.data import ConcatDataset

    json_path = json_path or config['data']['combined_train_json_path']
    batch_size = config['data']['batch_size']
    max_val_graphs = config['data'].get('max_val_graphs', 100)

    graphs_with_parents = TopologyGraph.load_graphs_from_json(json_path)

    if graph_type_filter:
        graphs_with_parents = [(g, p) for g, p in graphs_with_parents if g.G.graph.get('type') == graph_type_filter]

    datasets = []
    for graph, parent_nodes in tqdm(graphs_with_parents, desc="Processing graphs", unit="graph"):
        person_ids = [n for n in graph.G.nodes if graph.G.nodes[n].get('ntype') == 'Person']
        fruit_id = 'banana'

        anchor_id = None
        for node_id in person_ids:
            if graph.G.nodes[node_id].get('is_city_hall', False):
                anchor_id = node_id
                break

        topo_extractor = None
        if anchor_id is not None:
            topo_extractor = TopologyFeatureExtractor(graph.G, anchor_id, parent_nodes=parent_nodes)

        dataset = HGTDataset(
            nx_graph=graph.G,
            person_ids=person_ids,
            fruit_id=fruit_id,
            parent_nodes=parent_nodes,
            topo_extractor=topo_extractor
        )
        datasets.append(dataset)

    print(f"✅ Created {len(datasets)} datasets")

    if for_val:
        val_datasets = datasets[:max_val_graphs] if max_val_graphs else datasets
        print(f"📊 Val: {len(val_datasets)} graphs")
        val_dataset = ConcatDataset(val_datasets)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate)
        print(f"✅ Val DataLoader created with {len(val_dataset)} samples")
        return None, val_loader

    train_datasets = datasets[max_val_graphs:]
    print(f"📊 Train: {len(train_datasets)} graphs, Val: {len(datasets) - len(train_datasets)} graphs")

    train_loader = None
    val_loader = None

    if train_datasets:
        train_dataset = ConcatDataset(train_datasets)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)
        print(f"✅ Train DataLoader created with {len(train_dataset)} samples")

    val_datasets = datasets[:max_val_graphs]
    if val_datasets:
        val_dataset = ConcatDataset(val_datasets)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate)
        print(f"✅ Val DataLoader created with {len(val_dataset)} samples")

    return train_loader, val_loader


def prepare_tree_stage0(config, max_graphs=None):
    """Prepare Stage 0: tree + merged_tree_tree graphs from both data files.
    Uses the same fixed val set (max_val_graphs) from combined_train_data.json."""
    from tqdm import tqdm
    from torch.utils.data import ConcatDataset

    batch_size = config['data']['batch_size']
    max_val_graphs = config['data'].get('max_val_graphs', 100)

    all_graphs = []
    combined_data_path = config['data']['combined_train_json_path']

    train_data_path = 'training_data/train_data.json'

    print(f"📁 Loading tree graphs from {train_data_path}...")
    train_graphs = TopologyGraph.load_graphs_from_json(train_data_path)
    tree_graphs = [(g, p) for g, p in train_graphs if g.G.graph.get('type') == 'tree']
    chain_graphs = [(g, p) for g, p in train_graphs if g.G.graph.get('type') == 'chain']
    print(f"  Found {len(tree_graphs)} tree graphs")
    all_graphs.extend(tree_graphs)
    all_graphs.extend(chain_graphs)

    print(f"📁 Loading merged_tree_tree graphs from {combined_data_path}...")
    combined_graphs = TopologyGraph.load_graphs_from_json(combined_data_path)
    merged_tree_tree_graphs = [(g, p) for g, p in combined_graphs if g.G.graph.get('type') == 'merged_tree_tree']
    print(f"  Found {len(merged_tree_tree_graphs)} merged_tree_tree graphs")
    all_graphs.extend(merged_tree_tree_graphs)

    if max_graphs and len(all_graphs) > max_graphs:
        all_graphs = all_graphs[:max_graphs]

    print(f"📊 Total tree graphs for Stage 0: {len(all_graphs)}")

    datasets = []
    for graph, parent_nodes in tqdm(all_graphs, desc="Processing tree graphs", unit="graph"):
        person_ids = [n for n in graph.G.nodes if graph.G.nodes[n].get('ntype') == 'Person']
        fruit_id = 'banana'

        anchor_id = None
        for node_id in person_ids:
            if graph.G.nodes[node_id].get('is_city_hall', False):
                anchor_id = node_id
                break

        topo_extractor = None
        if anchor_id is not None:
            topo_extractor = TopologyFeatureExtractor(graph.G, anchor_id, parent_nodes=parent_nodes)

        dataset = HGTDataset(
            nx_graph=graph.G,
            person_ids=person_ids,
            fruit_id=fruit_id,
            parent_nodes=parent_nodes,
            topo_extractor=topo_extractor
        )
        datasets.append(dataset)

    print(f"✅ Created {len(datasets)} datasets")

    train_datasets = datasets[:]

    print(f"📊 Train: {len(train_datasets)} graphs")

    train_loader = None
    
    if train_datasets:
        train_dataset = ConcatDataset(train_datasets)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)
        print(f"✅ Train DataLoader created with {len(train_dataset)} samples")


    return train_loader,None


def load_test_data(config):
    from tqdm import tqdm
    from torch.utils.data import ConcatDataset

    json_path = config['data']['test_json_path']
    batch_size = config['data']['batch_size']
    max_test_graphs = config['data'].get('max_test_graphs')

    if not os.path.exists(json_path):
        print(f"⚠️  Test data file not found: {json_path}")
        return None

    graphs_with_parents = TopologyGraph.load_graphs_from_json(json_path)

    if max_test_graphs and len(graphs_with_parents) > max_test_graphs:
        graphs_with_parents = graphs_with_parents[:max_test_graphs]

    datasets = []
    for graph, parent_nodes in tqdm(graphs_with_parents, desc="Processing test graphs", unit="graph"):
        person_ids = [n for n in graph.G.nodes if graph.G.nodes[n].get('ntype') == 'Person']
        fruit_id = 'banana'

        anchor_id = None
        for node_id in person_ids:
            if graph.G.nodes[node_id].get('is_city_hall', False):
                anchor_id = node_id
                break

        topo_extractor = None
        if anchor_id is not None:
            topo_extractor = TopologyFeatureExtractor(graph.G, anchor_id, parent_nodes=parent_nodes)

        dataset = HGTDataset(
            nx_graph=graph.G,
            person_ids=person_ids,
            fruit_id=fruit_id,
            parent_nodes=parent_nodes,
            topo_extractor=topo_extractor
        )
        datasets.append(dataset)

    print(f"✅ Created {len(datasets)} test datasets")

    if datasets:
        test_dataset = ConcatDataset(datasets)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate)
        print(f"✅ Test DataLoader created with {len(test_dataset)} samples")
        return test_loader
    return None


def plot_loss_curves(train_losses, val_losses, train_step_losses=None, save_path='loss_curve.png'):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1 = axes[0]
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2, marker='o', markersize=4)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2, marker='s', markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Epoch-level Loss', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    if train_step_losses and len(train_step_losses) > 0:
        steps = range(1, len(train_step_losses) + 1)
        ax2.plot(steps, train_step_losses, 'g-', label='Train Step Loss', linewidth=1, alpha=0.7)
        ax2.set_xlabel('Step', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_title(f'Step-level Loss ({len(train_step_losses)} steps)', fontsize=14)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        ax2_twin = ax2.twinx()
        ax2_twin_ylabel = ax2.twinx().set_ylabel('Smoothed Loss', color='orange')
        window_size = min(50, len(train_step_losses) // 10 or 1)
        smoothed = np.convolve(train_step_losses, np.ones(window_size)/window_size, mode='valid')
        smoothed_steps = range(window_size, len(train_step_losses) + 1)
        ax2.plot(smoothed_steps, smoothed, 'orange', label=f'Smoothed (window={window_size})', linewidth=2)
        ax2.legend(fontsize=10, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Loss curve saved to {save_path}")


def custom_collate(batch):
    if len(batch) == 1:
        return batch[0]
    
    keys = batch[0].keys()
    result = {}
    for key in keys:
        if isinstance(batch[0][key], torch.Tensor):
            result[key] = torch.stack([item[key] for item in batch])
        elif isinstance(batch[0][key], dict):
            result[key] = batch[0][key]
        elif isinstance(batch[0][key], str):
            result[key] = [item[key] for item in batch]
        else:
            result[key] = batch[0][key]
    
    return result


def train_staged(config, model, edge_predictor, in_dim, device):
    """Three-stage training with config-driven parameters."""
    from torch.utils.data import ConcatDataset
    
    staged_cfg = config.get('staged_training', {})
    if not staged_cfg.get('enabled', False):
        return None
    
    stage0_cfg = staged_cfg.get('stage0', {})
    stage1_cfg = staged_cfg.get('stage1', {})
    stage2_cfg = staged_cfg.get('stage2', {})
    
    combined_data_path = config['data']['combined_train_json_path']
    
    stage0_epochs = stage0_cfg.get('epochs', 1)
    stage1_epochs = stage1_cfg.get('epochs', 2)
    stage2_epochs = stage2_cfg.get('epochs', 3)
    
    total_epochs = stage0_epochs + stage1_epochs + stage2_epochs
    
    learning_rate = config['training']['learning_rate']
    
    print("\n" + "=" * 70)
    print("  THREE-STAGE TRAINING")
    print("=" * 70)
    print(f"  Stage 0: Epochs 1-{stage0_epochs} - tree + merged_tree_tree (inductive bias)")
    print(f"  Stage 1: Epochs {stage0_epochs+1}-{stage0_epochs+stage1_epochs} - basic topo (chain/tree/cycle)")
    print(f"  Stage 2: Epochs {stage0_epochs+stage1_epochs+1}-{total_epochs} - combined topo")
    print(f"  Validation: fixed {config['data'].get('max_val_graphs', 100)} graphs from combined_train_data.json")
    print("=" * 70)
    
    _, val_loader = prepare_graphs_and_datasets(config, for_val=True)
    
    if val_loader is None:
        print("Error: No validation data available")
        return
    
    trainer = Trainer(
        model=model,
        edge_predictor=edge_predictor,
        train_loader=None,
        val_loader=val_loader,
        learning_rate=learning_rate,
        weight_decay=config['training']['weight_decay'],
        device=device
    )
    
    current_epoch = 0
    
    # Stage 0: Tree only (inductive bias for downward propagation)
    if stage0_epochs > 0:
        print(f"\n📁 Stage 0: Loading tree + merged_tree_tree graphs...")
        stage0_max_graphs = stage0_cfg.get('max_graphs')
        train_loader, _ = prepare_tree_stage0(config, max_graphs=stage0_max_graphs)
        
        if train_loader is None:
            print("Error: No Stage 0 training data available")
        else:
            trainer.train_loader = train_loader
            
            print(f"\n🏋️  Stage 0: tree + merged_tree_tree (inductive bias)")
            print(f"   Epochs: 1-{stage0_epochs}")
            print(f"   Train batches: {len(train_loader)}")
            
            for epoch in range(1, stage0_epochs + 1):
                print(f"\n{'=' * 70}")
                print(f"Epoch {epoch}/{total_epochs} (Stage 0 - Tree Inductive)")
                print("-" * 70)
                
                train_loss, train_preds, train_labels, step_losses = trainer.train_epoch(epoch)
                train_metrics = trainer.compute_metrics(train_preds, train_labels)
                
                val_loss, val_preds, val_labels = trainer.validate()
                val_metrics = trainer.compute_metrics(val_preds, val_labels)
                
                trainer.train_losses.append(train_loss)
                trainer.val_losses.append(val_loss)
                
                print(f"\nTrain Loss: {train_loss:.4f} (last step: {step_losses[-1]:.4f})")
                print(f"Train Metrics: AUC={train_metrics['auc']:.4f}, "
                      f"Acc={train_metrics['accuracy']:.4f}, F1={train_metrics['f1']:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                print(f"Val Metrics: F1={val_metrics['f1']:.4f}, "
                      f"Acc={val_metrics['accuracy']:.4f}, F1={val_metrics['f1']:.4f}")
                
                if val_metrics['f1'] > trainer.best_val_f1:
                    trainer.best_val_f1 = val_metrics['f1']
                    trainer.save_checkpoint(epoch, val_metrics)
                    print(f"  ✓ New best model saved (F1={trainer.best_val_f1:.4f})")
            
            current_epoch = stage0_epochs
    
    # Stage 1: Basic topo (chain + tree + cycle)
    if stage1_epochs > 0:
        print(f"\n📁 Loading {combined_data_path} for Stage 1...")
        stage1_max_graphs = stage1_cfg.get('max_graphs')
        
        graphs_with_parents = TopologyGraph.load_graphs_from_json(combined_data_path)
        if stage1_max_graphs:
            graphs_with_parents = graphs_with_parents[:stage1_max_graphs]
        
        max_val_graphs = config['data'].get('max_val_graphs', 100)
        train_graphs = graphs_with_parents[:]
        
        train_loader, _ = prepare_datasets_from_graphs(config, train_graphs)
        
        if train_loader is None:
            print("Error: No Stage 1 training data available")
        else:
            trainer.train_loader = train_loader
            
            print(f"\n🏋️  Stage 1: basic topo (chain/tree/cycle)")
            print(f"   Epochs: {current_epoch + 1}-{current_epoch + stage1_epochs}")
            print(f"   Train batches: {len(train_loader)}")
            
            for epoch in range(current_epoch + 1, current_epoch + stage1_epochs + 1):
                print(f"\n{'=' * 70}")
                print(f"Epoch {epoch}/{total_epochs} (Stage 1 - Basic Topo)")
                print("-" * 70)
                
                train_loss, train_preds, train_labels, step_losses = trainer.train_epoch(epoch)
                train_metrics = trainer.compute_metrics(train_preds, train_labels)
                
                val_loss, val_preds, val_labels = trainer.validate()
                val_metrics = trainer.compute_metrics(val_preds, val_labels)
                
                trainer.train_losses.append(train_loss)
                trainer.val_losses.append(val_loss)
                
                print(f"\nTrain Loss: {train_loss:.4f} (last step: {step_losses[-1]:.4f})")
                print(f"Train Metrics: AUC={train_metrics['auc']:.4f}, "
                      f"Acc={train_metrics['accuracy']:.4f}, F1={train_metrics['f1']:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                print(f"Val Metrics: F1={val_metrics['f1']:.4f}, "
                      f"Acc={val_metrics['accuracy']:.4f}, F1={val_metrics['f1']:.4f}")
                
                if val_metrics['f1'] > trainer.best_val_f1:
                    trainer.best_val_f1 = val_metrics['f1']
                    trainer.save_checkpoint(epoch, val_metrics)
                    print(f"  ✓ New best model saved (F1={trainer.best_val_f1:.4f})")
            
            current_epoch += stage1_epochs
    
    # Stage 2: Combined topo
    if stage2_epochs > 0:
        print(f"\n📁 Loading {combined_data_path} for Stage 2...")
        stage2_max_graphs = stage2_cfg.get('max_graphs')
        
        graphs_with_parents = TopologyGraph.load_graphs_from_json(combined_data_path)
        if stage2_max_graphs:
            graphs_with_parents = graphs_with_parents[:stage2_max_graphs]
        
        max_val_graphs = config['data'].get('max_val_graphs', 100)
        train_graphs = graphs_with_parents[max_val_graphs:]
        
        train_loader, _ = prepare_datasets_from_graphs(config, train_graphs)
        
        if train_loader is None:
            print("Error: No Stage 2 training data available")
        else:
            trainer.train_loader = train_loader
            
            print(f"\n🏋️  Stage 2: combined topo")
            print(f"   Epochs: {current_epoch + 1}-{current_epoch + stage2_epochs}")
            print(f"   Train batches: {len(train_loader)}")
            
            for epoch in range(current_epoch + 1, current_epoch + stage2_epochs + 1):
                print(f"\n{'=' * 70}")
                print(f"Epoch {epoch}/{total_epochs} (Stage 2 - Combined Topo)")
                print("-" * 70)
                
                train_loss, train_preds, train_labels, step_losses = trainer.train_epoch(epoch)
                train_metrics = trainer.compute_metrics(train_preds, train_labels)
                
                val_loss, val_preds, val_labels = trainer.validate()
                val_metrics = trainer.compute_metrics(val_preds, val_labels)
                
                trainer.train_losses.append(train_loss)
                trainer.val_losses.append(val_loss)
                
                print(f"\nTrain Loss: {train_loss:.4f} (last step: {step_losses[-1]:.4f})")
                print(f"Train Metrics: AUC={train_metrics['auc']:.4f}, "
                      f"Acc={train_metrics['accuracy']:.4f}, F1={train_metrics['f1']:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                print(f"Val Metrics: F1={val_metrics['f1']:.4f}, "
                      f"Acc={val_metrics['accuracy']:.4f}, F1={val_metrics['f1']:.4f}")
                
                if val_metrics['f1'] > trainer.best_val_f1:
                    trainer.best_val_f1 = val_metrics['f1']
                    trainer.save_checkpoint(epoch, val_metrics)
                    print(f"  ✓ New best model saved (F1={trainer.best_val_f1:.4f})")
            
            current_epoch += stage2_epochs
    
    return trainer


def prepare_datasets_from_graphs(config, graphs_with_parents):
    """Create datasets from a list of (TopologyGraph, parent_nodes) tuples."""
    from tqdm import tqdm
    from torch.utils.data import ConcatDataset

    batch_size = config['data']['batch_size']

    datasets = []
    for graph, parent_nodes in tqdm(graphs_with_parents, desc="Processing graphs", unit="graph"):
        person_ids = [n for n in graph.G.nodes if graph.G.nodes[n].get('ntype') == 'Person']
        fruit_id = 'banana'

        anchor_id = None
        for node_id in person_ids:
            if graph.G.nodes[node_id].get('is_city_hall', False):
                anchor_id = node_id
                break

        topo_extractor = None
        if anchor_id is not None:
            topo_extractor = TopologyFeatureExtractor(graph.G, anchor_id, parent_nodes=parent_nodes)

        dataset = HGTDataset(
            nx_graph=graph.G,
            person_ids=person_ids,
            fruit_id=fruit_id,
            parent_nodes=parent_nodes,
            topo_extractor=topo_extractor
        )
        datasets.append(dataset)

    print(f"✅ Created {len(datasets)} datasets")

    if not datasets:
        return None, None

    train_dataset = ConcatDataset(datasets)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)
    print(f"✅ Train DataLoader created with {len(train_dataset)} samples")

    return train_loader, None


def main():
    print("=" * 70)
    print("  BANANA PREFERENCE PREDICTION TRAINING (3-STAGE)")
    print("=" * 70)

    config_path = 'configs/model.yaml'
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print(f"📁 Loaded config from {config_path}")

    combined_data_path = config['data']['combined_train_json_path']
    test_data_path = config['data']['test_json_path']
    max_val_graphs = config['data'].get('max_val_graphs', 100)

    if not os.path.exists(combined_data_path):
        print(f"Error: Combined data file not found at {combined_data_path}")
        return

    print(f"📁 Stage 0 data: tree + merged_tree_tree")
    print(f"📁 Stage 1 data: basic topo (chain/tree/cycle)")
    print(f"📁 Stage 2 data: {combined_data_path}")
    print(f"📁 Validation data: {max_val_graphs} graphs from {combined_data_path}")
    print(f"📁 Test data: {test_data_path}")

    stage0_epochs = config.get('staged_training', {}).get('stage0', {}).get('epochs', 1)
    stage1_epochs = config.get('staged_training', {}).get('stage1', {}).get('epochs', 2)
    stage2_epochs = config.get('staged_training', {}).get('stage2', {}).get('epochs', 3)
    num_epochs = stage0_epochs + stage1_epochs + stage2_epochs

    learning_rate = config['training']['learning_rate']
    device = config['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    print(f"\n📊 Total epochs: {num_epochs}")
    print(f"   Stage 0 ({stage0_epochs} epoch): tree + merged_tree_tree (inductive bias)")
    print(f"   Stage 1 ({stage1_epochs} epochs): basic topo (chain/tree/cycle)")
    print(f"   Stage 2 ({stage2_epochs} epochs): combined topo")
    print(f"   Validation: fixed {max_val_graphs} graphs")
    print(f"   Device: {device}")

    sample_loader, _ = prepare_graphs_and_datasets(config)
    
    if sample_loader is None:
        print("Error: No sample data available")
        return

    sample_batch = next(iter(sample_loader))
    num_persons = sample_batch['num_persons']
    in_dim = sample_batch['node_feature'].shape[1]
    n_hid = config['hgt']['n_hid']
    n_layers = config['hgt']['num_layers']
    n_heads = config['hgt']['n_heads']
    dropout = config['hgt']['dropout']

    print(f"\n🤖 Model configuration:")
    print(f"  Input dim: {in_dim}")
    print(f"  Hidden dim: {n_hid}")
    print(f"  Layers: {n_layers}")
    print(f"  Heads: {n_heads}")
    print(f"  Dropout: {dropout}")
    print(f"  Learning rate: {learning_rate}")

    print("🏗️  Initializing models...")
    model = HGT(in_dim=in_dim, n_hid=n_hid, n_layers=n_layers, n_heads=n_heads, dropout=dropout)
    edge_predictor = EdgePredictor(dim=n_hid)
    print("✅ Models initialized")

    trainer = train_staged(config, model, edge_predictor, in_dim, device)

    if trainer is None:
        print("Error: Training failed")
        return

    print("\n📊 Plotting loss curves...")
    plot_loss_curves(trainer.train_losses, trainer.val_losses, trainer.train_step_losses, 'loss_curve.png')

    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best Validation F1: {trainer.best_val_f1:.4f}")
    print("\nOutputs:")
    print("  - Model: best_model.pt")
    print("  - Loss curve: loss_curve.png")


if __name__ == '__main__':
    main()
