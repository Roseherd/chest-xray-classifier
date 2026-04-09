"""
CheXNet Model Definition
Multi-label Chest X-Ray Disease Classification using DenseNet-121

Based on the Stanford CheXNet paper (Rajpurkar et al., 2017)
Architecture: DenseNet-121 pretrained on ImageNet
Output: Logits (no Sigmoid) - use BCEWithLogitsLoss for training
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)


class CheXNet(nn.Module):
    """
    DenseNet-121 based model for multi-label chest X-ray disease classification.
    
    This model loads a pretrained DenseNet-121 from ImageNet and replaces the final
    classifier layer with a linear layer outputting 14 logits (one per disease).
    Output is logits (NOT sigmoid-activated) for use with BCEWithLogitsLoss.
    
    Args:
        num_classes (int): Number of disease classes to predict. Default: 14
        pretrained (bool): Load pretrained ImageNet weights. Default: True
        freeze_early_layers (bool): Freeze early layers initially. Default: True
        dropout_rate (float): Dropout rate in classifier head. Default: 0.5
    """
    
    def __init__(
        self,
        num_classes: int = 14,
        pretrained: bool = True,
        freeze_early_layers: bool = True,
        dropout_rate: float = 0.5
    ):
        super(CheXNet, self).__init__()
        
        self.num_classes = num_classes
        self.freeze_early_layers = freeze_early_layers
        
        # Load pretrained DenseNet-121
        logger.info(f"Loading DenseNet-121 (pretrained={pretrained})...")
        self.densenet = models.densenet121(pretrained=pretrained, progress=True)
        
        # Get the number of input features for the classifier
        # DenseNet-121 has 1024 features in the final layer
        num_features = self.densenet.classifier.in_features
        logger.info(f"DenseNet-121 output features: {num_features}")
        
        # Replace the classifier layer
        # Original: Linear(1024 -> 1000) for ImageNet
        # New: Linear(1024 -> 14) for multi-label chest X-ray
        # NOTE: NO Sigmoid here - use BCEWithLogitsLoss which applies Sigmoid internally
        self.densenet.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, num_classes)
        )
        
        # Freeze early layers if requested (transfer learning strategy)
        if freeze_early_layers:
            self._freeze_early_layers()
            logger.info("Early DenseNet layers frozen for transfer learning")
    
    def _freeze_early_layers(self):
        """
        Freeze early layers of DenseNet for transfer learning.
        Strategy: Freeze features up to denseblock3, unfreeze denseblock4 + classifier
        """
        # Freeze the features up to denseblock3
        for name, param in self.densenet.features.named_parameters():
            if 'denseblock4' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
        
        # Ensure classifier is trainable
        for param in self.densenet.classifier.parameters():
            param.requires_grad = True
    
    def freeze_backbone(self):
        """Freeze all backbone layers except classifier."""
        for param in self.densenet.features.parameters():
            param.requires_grad = False
        logger.info("DenseNet backbone frozen")
    
    def unfreeze_backbone(self):
        """Unfreeze all backbone layers for full fine-tuning."""
        for param in self.densenet.features.parameters():
            param.requires_grad = True
        logger.info("DenseNet backbone unfrozen")
    
    def unfreeze_denseblock4(self):
        """Unfreeze only the final dense block (progressive unfreezing)."""
        for param in self.densenet.features.denseblock4.parameters():
            param.requires_grad = True
        logger.info("DenseBlock4 unfrozen")
    
    def get_layer_groups(self):
        """
        Return layer groups for differential learning rates (advanced training).
        
        Returns:
            dict: Mapping of layer group names to parameter lists
        """
        groups = {
            'early_features': [],
            'denseblock3': [],
            'denseblock4': [],
            'classifier': list(self.densenet.classifier.parameters())
        }
        
        for name, param in self.densenet.features.named_parameters():
            if 'denseblock3' in name:
                groups['denseblock3'].append(param)
            elif 'denseblock4' in name:
                groups['denseblock4'].append(param)
            else:
                groups['early_features'].append(param)
        
        return groups
    
    def forward(self, x):
        """
        Forward pass through the model.
        
        Args:
            x (torch.Tensor): Input images of shape (batch_size, 3, 224, 224)
        
        Returns:
            torch.Tensor: Logits of shape (batch_size, 14)
                         NOTE: Sigmoid NOT applied here.
                         Use BCEWithLogitsLoss which applies Sigmoid + BCE internally
        """
        return self.densenet(x)
    
    def get_predictions(self, logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Convert logits to binary predictions using Sigmoid + threshold.
        
        Args:
            logits (torch.Tensor): Raw model output (batch_size, 14)
            threshold (float): Decision threshold for binary classification. Default: 0.5
        
        Returns:
            torch.Tensor: Binary predictions (0 or 1) of shape (batch_size, 14)
        """
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()
        return predictions
    
    def save_checkpoint(self, filepath: str, optimizer=None, epoch: int = None, metrics: dict = None):
        """
        Save model checkpoint.
        
        Args:
            filepath (str): Path to save checkpoint
            optimizer: PyTorch optimizer (optional)
            epoch (int): Current epoch number (optional)
            metrics (dict): Dictionary of metrics to save (optional)
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'num_classes': self.num_classes,
                'freeze_early_layers': self.freeze_early_layers
            }
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    @staticmethod
    def load_checkpoint(filepath: str, device: str = 'cpu') -> tuple:
        """
        Load model from checkpoint.
        
        Args:
            filepath (str): Path to checkpoint file
            device (str): Device to load model to. Default: 'cpu'
        
        Returns:
            tuple: (model, checkpoint_dict)
        """
        checkpoint = torch.load(filepath, map_location=device)
        
        # Reconstruct model with saved config
        config = checkpoint['model_config']
        model = CheXNet(
            num_classes=config['num_classes'],
            freeze_early_layers=config['freeze_early_layers']
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Checkpoint loaded from {filepath}")
        
        return model, checkpoint


def create_model(
    num_classes: int = 14,
    pretrained: bool = True,
    freeze_early_layers: bool = True,
    device: str = 'cpu'
) -> CheXNet:
    """
    Factory function to create and configure a CheXNet model.
    
    Args:
        num_classes (int): Number of disease classes. Default: 14
        pretrained (bool): Use ImageNet pretrained weights. Default: True
        freeze_early_layers (bool): Freeze early layers for transfer learning. Default: True
        device (str): Device to move model to. Default: 'cpu'
    
    Returns:
        CheXNet: Instantiated and configured model
    """
    model = CheXNet(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_early_layers=freeze_early_layers,
        dropout_rate=0.5
    )
    
    model = model.to(device)
    
    # Log model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model created on device: {device}")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    return model
