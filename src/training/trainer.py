import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm


class Trainer:
    def __init__(self, model, edge_predictor, train_loader, val_loader, 
                 learning_rate=0.001, weight_decay=0.0001, device='cpu'):
        self.model = model.to(device)
        self.edge_predictor = edge_predictor.to(device)
        self._train_loader = train_loader
        self.val_loader = val_loader
        
        pos_weight = 1.2587  # neg/pos ratio (excluding parent & city_hall: 39916/31711)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        self.optimizer = optim.Adam(
            list(model.parameters()) + list(edge_predictor.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.device = device
        self.best_val_f1 = 0.0
        self.train_losses = []
        self.val_losses = []
        self.train_step_losses = []
    
    @property
    def train_loader(self):
        return self._train_loader
    
    @train_loader.setter
    def train_loader(self, value):
        self._train_loader = value
    
    def train_epoch(self, epoch):
        self.model.train()
        self.edge_predictor.train()
        
        total_loss = 0.0
        num_edges = 0
        all_preds = []
        all_labels = []
        step_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Training", unit="batch")
        for batch_idx, batch in enumerate(pbar):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            node_embeddings = self.model(batch)
            
            node_dict = batch['node_dict']
            
            if 'Person' not in node_dict or 'Fruit' not in node_dict:
                continue
            
            person_type_info = node_dict['Person']
            fruit_type_info = node_dict['Fruit']
            person_type_id = person_type_info[1]
            fruit_type_id = fruit_type_info[1]
            
            person_indices = torch.where(batch['node_type'] == person_type_id)[0]
            fruit_indices = torch.where(batch['node_type'] == fruit_type_id)[0]
            
            if len(person_indices) > 0 and len(fruit_indices) > 0:
                fruit_emb = node_embeddings[fruit_indices[0]]
                person_embs = node_embeddings[person_indices]
                
                num_persons = batch['num_persons']
                labels = batch['labels']
                trainable_mask = batch['trainable_mask']
                
                person_emb_expanded = person_embs.unsqueeze(1)
                fruit_emb_expanded = fruit_emb.unsqueeze(0).expand(num_persons, -1).unsqueeze(1)
                
                preds = self.edge_predictor(person_emb_expanded, fruit_emb_expanded)
                
                preds_trainable = preds.squeeze()[trainable_mask]
                labels_trainable = labels[trainable_mask]
                
                loss = self.criterion(preds_trainable, labels_trainable)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                step_loss = loss.item()
                step_losses.append(step_loss)
                self.train_step_losses.append(step_loss)
                
                total_loss += step_loss * len(preds_trainable)
                num_edges += len(preds_trainable)
                preds_prob = torch.sigmoid(preds_trainable)
                all_preds.append(preds_prob.detach().cpu().numpy().flatten())
                all_labels.append(labels_trainable.detach().cpu().numpy().flatten())
            
            pbar.set_postfix({'loss': total_loss / (num_edges if num_edges > 0 else 1)})
        
        avg_loss = total_loss / num_edges if num_edges > 0 else 0.0
        if all_preds and all_labels:
            preds = np.concatenate(all_preds)
            labels = np.concatenate(all_labels)
        else:
            preds = np.array([0.5])
            labels = np.array([1.0])
        
        return avg_loss, preds, labels, step_losses
        
        return avg_loss, preds, labels
    
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        self.edge_predictor.eval()
        
        total_loss = 0.0
        num_edges = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.val_loader, desc="Evaluating", unit="batch")
        for batch in pbar:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            node_embeddings = self.model(batch)
            
            node_dict = batch['node_dict']
            
            if 'Person' not in node_dict or 'Fruit' not in node_dict:
                continue
            
            person_type_info = node_dict['Person']
            fruit_type_info = node_dict['Fruit']
            person_type_id = person_type_info[1]
            fruit_type_id = fruit_type_info[1]
            
            person_indices = torch.where(batch['node_type'] == person_type_id)[0]
            fruit_indices = torch.where(batch['node_type'] == fruit_type_id)[0]
            
            if len(person_indices) > 0 and len(fruit_indices) > 0:
                fruit_emb = node_embeddings[fruit_indices[0]]
                person_embs = node_embeddings[person_indices]
                
                num_persons = batch['num_persons']
                labels = batch['labels']
                trainable_mask = batch['trainable_mask']
                
                person_emb_expanded = person_embs.unsqueeze(1)
                fruit_emb_expanded = fruit_emb.unsqueeze(0).expand(num_persons, -1).unsqueeze(1)
                
                preds = self.edge_predictor(person_emb_expanded, fruit_emb_expanded)
                
                preds_trainable = preds.squeeze()[trainable_mask]
                labels_trainable = labels[trainable_mask]
                
                loss = self.criterion(preds_trainable, labels_trainable)
                
                total_loss += loss.item() * len(preds_trainable)
                num_edges += len(preds_trainable)
                preds_prob = torch.sigmoid(preds_trainable)
                all_preds.append(preds_prob.detach().cpu().numpy().flatten())
                all_labels.append(labels_trainable.detach().cpu().numpy().flatten())
        
        avg_loss = total_loss / num_edges if num_edges > 0 else 0.0
        if all_preds and all_labels:
            preds = np.concatenate(all_preds)
            labels = np.concatenate(all_labels)
        else:
            preds = np.array([0.5])
            labels = np.array([1.0])
        
        return avg_loss, preds, labels
    
    @torch.no_grad()
    def evaluate(self, data_loader):
        self.model.eval()
        self.edge_predictor.eval()
        
        total_loss = 0.0
        num_edges = 0
        all_preds = []
        all_labels = []
        
        for batch in tqdm(data_loader, desc="Evaluating", unit="batch"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            node_embeddings = self.model(batch)
            
            node_dict = batch['node_dict']
            
            if 'Person' not in node_dict or 'Fruit' not in node_dict:
                continue
            
            person_type_info = node_dict['Person']
            fruit_type_info = node_dict['Fruit']
            person_type_id = person_type_info[1]
            fruit_type_id = fruit_type_info[1]
            
            person_indices = torch.where(batch['node_type'] == person_type_id)[0]
            fruit_indices = torch.where(batch['node_type'] == fruit_type_id)[0]
            
            if len(person_indices) > 0 and len(fruit_indices) > 0:
                fruit_emb = node_embeddings[fruit_indices[0]]
                person_embs = node_embeddings[person_indices]
                
                num_persons = batch['num_persons']
                labels = batch['labels']
                trainable_mask = batch['trainable_mask']
                
                person_emb_expanded = person_embs.unsqueeze(1)
                fruit_emb_expanded = fruit_emb.unsqueeze(0).expand(num_persons, -1).unsqueeze(1)
                
                preds = self.edge_predictor(person_emb_expanded, fruit_emb_expanded)
                
                preds_trainable = preds.squeeze()[trainable_mask]
                labels_trainable = labels[trainable_mask]
                
                loss = self.criterion(preds_trainable, labels_trainable)
                
                total_loss += loss.item() * len(preds_trainable)
                num_edges += len(preds_trainable)
                preds_prob = torch.sigmoid(preds_trainable)
                all_preds.append(preds_prob.detach().cpu().numpy().flatten())
                all_labels.append(labels_trainable.detach().cpu().numpy().flatten())
        
        avg_loss = total_loss / num_edges if num_edges > 0 else 0.0
        if all_preds and all_labels:
            preds = np.concatenate(all_preds)
            labels = np.concatenate(all_labels)
        else:
            preds = np.array([0.5])
            labels = np.array([1.0])
        
        return avg_loss, preds, labels
    
    def compute_metrics(self, preds, labels):
        from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
        
        if len(np.unique(labels)) < 2:
            return {'auc': 0.5, 'accuracy': 1.0, 'f1': 1.0}
        
        preds_binary = (preds > 0.5).astype(float)
        
        try:
            auc = roc_auc_score(labels, preds)
        except:
            auc = 0.5
        
        accuracy = accuracy_score(labels, preds_binary)
        f1 = f1_score(labels, preds_binary, zero_division=0.0)
        
        return {'auc': auc, 'accuracy': accuracy, 'f1': f1}
    
    def train(self, num_epochs):
        print("=" * 70)
        print("  TRAINING START")
        print("=" * 70)
        print("  Note: city_hall and parent_nodes are EXCLUDED from metrics")
        print("        (masked via trainable_mask)")
        
        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 70)
            
            train_loss, train_preds, train_labels, step_losses = self.train_epoch(epoch)
            train_metrics = self.compute_metrics(train_preds, train_labels)
            
            val_loss, val_preds, val_labels = self.validate()
            val_metrics = self.compute_metrics(val_preds, val_labels)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"\nTrain Loss: {train_loss:.4f} (last step: {step_losses[-1]:.4f})")
            print(f"Train Metrics: AUC={train_metrics['auc']:.4f}, "
                  f"Acc={train_metrics['accuracy']:.4f}, F1={train_metrics['f1']:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Metrics: AUC={val_metrics['auc']:.4f}, "
                  f"Acc={val_metrics['accuracy']:.4f}, F1={val_metrics['f1']:.4f}")
            
            if val_metrics['f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1']
                self.save_checkpoint(epoch, val_metrics)
                print(f"  ✓ New best model saved (F1={self.best_val_f1:.4f})")
        
        print("\n" + "=" * 70)
        print("  TRAINING COMPLETE")
        print("=" * 70)
        print(f"Best Validation F1: {self.best_val_f1:.4f}")
        print(f"Total training steps: {len(self.train_step_losses)}")
    
    def save_checkpoint(self, epoch, metrics):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'edge_predictor_state_dict': self.edge_predictor.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics
        }
        torch.save(checkpoint, 'best_model.pt')
