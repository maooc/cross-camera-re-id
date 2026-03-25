import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DummyBackbone(nn.Module):
    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.output_dim = output_dim
        self.conv = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = torch.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TripletLoss(nn.Module):
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin
    
    def forward(
        self, 
        features: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        if features.size(0) == 0:
            return torch.tensor(0.0, requires_grad=True, device=features.device)
        
        features_norm = F.normalize(features, p=2, dim=1)
        
        dist_matrix = 1 - torch.mm(features_norm, features_norm.t())
        
        losses = []
        
        for i in range(len(labels)):
            anchor_label = labels[i]
            
            positive_mask = (labels == anchor_label) & (torch.arange(len(labels), device=labels.device) != i)
            negative_mask = labels != anchor_label
            
            if positive_mask.sum() == 0 or negative_mask.sum() == 0:
                continue
            
            positive_dists = dist_matrix[i][positive_mask]
            negative_dists = dist_matrix[i][negative_mask]
            
            hardest_positive = positive_dists.max()
            hardest_negative = negative_dists.min()
            
            loss = F.relu(hardest_positive - hardest_negative + self.margin)
            losses.append(loss)
        
        if len(losses) == 0:
            return torch.tensor(0.0, requires_grad=True, device=features.device)
        
        return torch.stack(losses).mean()


class CenterLoss(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
    
    def forward(
        self, 
        features: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        if features.size(0) == 0:
            return torch.tensor(0.0, requires_grad=True, device=features.device)
        
        batch_centers = self.centers[labels]
        loss = ((features - batch_centers) ** 2).sum(dim=1).mean()
        return loss


class DummyReIDTrainer:
    def __init__(
        self, 
        model: nn.Module, 
        num_classes: int,
        lr: float = 0.001,
        margin: float = 0.3,
        device: str = "cpu"
    ):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        
        self.triplet_loss = TripletLoss(margin=margin)
        self.center_loss = CenterLoss(num_classes, model.output_dim)
        
        self.optimizer = torch.optim.Adam([
            {'params': self.model.parameters(), 'lr': lr},
            {'params': self.center_loss.parameters(), 'lr': lr * 0.5}
        ])
        
        self.training_history = {
            'losses': [],
            'epochs': []
        }
    
    def train_step(
        self, 
        images: torch.Tensor, 
        labels: torch.Tensor
    ) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        features = self.model(images)
        
        loss_triplet = self.triplet_loss(features, labels)
        loss_center = self.center_loss(features, labels)
        
        total_loss = loss_triplet + 0.0001 * loss_center
        
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item()
    
    def train_epochs(
        self, 
        images: torch.Tensor, 
        labels: torch.Tensor, 
        num_epochs: int,
        batch_size: int = 8
    ) -> dict:
        self.model.train()
        
        dataset_size = len(images)
        
        for epoch in range(num_epochs):
            indices = torch.randperm(dataset_size)
            epoch_loss = 0.0
            num_batches = 0
            
            for i in range(0, dataset_size, batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_images = images[batch_indices]
                batch_labels = labels[batch_indices]
                
                loss = self.train_step(batch_images, batch_labels)
                epoch_loss += loss
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
            self.training_history['losses'].append(avg_loss)
            self.training_history['epochs'].append(epoch)
        
        return self.training_history
    
    def extract_features(self, images: torch.Tensor) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            images = images.to(self.device)
            features = self.model(images)
            return features.cpu().numpy()
    
    def save_checkpoint(self, path: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'center_loss_centers': self.center_loss.centers.data,
            'training_history': self.training_history,
        }, path)
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.center_loss.centers.data = checkpoint['center_loss_centers']
        self.training_history = checkpoint['training_history']


class DummyReIDModel:
    def __init__(self, output_dim: int = 512, device: str = "cpu"):
        self.output_dim = output_dim
        self.device = torch.device(device)
        self.backbone = DummyBackbone(output_dim).to(self.device)
        self.backbone.eval()
    
    def extract_features_batch(
        self, 
        images: np.ndarray, 
        batch_size: int = 8
    ) -> np.ndarray:
        if images.ndim == 3:
            images = images[np.newaxis, ...]
        
        if images.shape[-1] == 3:
            images = np.transpose(images, (0, 3, 1, 2))
        
        all_features = []
        
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size]
                batch_tensor = torch.from_numpy(batch).float().to(self.device)
                batch_tensor = batch_tensor / 255.0
                
                features = self.backbone(batch_tensor)
                all_features.append(features.cpu().numpy())
        
        return np.vstack(all_features)
    
    def compute_similarity(
        self, 
        features1: np.ndarray, 
        features2: np.ndarray
    ) -> np.ndarray:
        if features1.ndim == 1:
            features1 = features1.reshape(1, -1)
        if features2.ndim == 1:
            features2 = features2.reshape(1, -1)
        
        features1_norm = features1 / (np.linalg.norm(features1, axis=1, keepdims=True) + 1e-8)
        features2_norm = features2 / (np.linalg.norm(features2, axis=1, keepdims=True) + 1e-8)
        
        similarity = np.dot(features1_norm, features2_norm.T)
        return similarity


class DummyLoss(nn.Module):
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin
    
    def forward(
        self, 
        features: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        if features.size(0) == 0:
            return torch.tensor(0.0, requires_grad=True)
        
        batch_size = features.size(0)
        
        features_norm = features / (features.norm(dim=1, keepdim=True) + 1e-8)
        
        similarity_matrix = torch.mm(features_norm, features_norm.t())
        
        loss = torch.tensor(0.0, requires_grad=True)
        num_pairs = 0
        
        for i in range(batch_size):
            for j in range(i + 1, batch_size):
                if labels[i] == labels[j]:
                    loss = loss + (1 - similarity_matrix[i, j]).clamp(min=0)
                else:
                    loss = loss + (similarity_matrix[i, j] - self.margin).clamp(min=0)
                num_pairs += 1
        
        if num_pairs > 0:
            loss = loss / num_pairs
        
        return loss


def generate_synthetic_person_images(
    num_persons: int = 5,
    images_per_person: int = 3,
    image_size: tuple = (256, 128, 3),
    seed: int = 42
) -> tuple:
    np.random.seed(seed)
    
    images = []
    labels = []
    
    for person_id in range(1, num_persons + 1):
        base_color = np.random.randint(50, 200, 3)
        
        for img_idx in range(images_per_person):
            img = np.random.randint(0, 30, image_size, dtype=np.uint8)
            
            variation = np.random.randint(-20, 20, 3)
            person_color = np.clip(base_color + variation, 0, 255).astype(np.uint8)
            
            img[50:200, 20:108] = person_color
            
            noise = np.random.randint(0, 15, image_size, dtype=np.uint8)
            img = np.clip(img.astype(np.int32) + noise, 0, 255).astype(np.uint8)
            
            images.append(img)
            labels.append(person_id)
    
    return np.array(images), np.array(labels)
