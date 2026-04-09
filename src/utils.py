"""
Utility functions for logging, checkpointing, and loss functions.

Includes:
    - Focal Loss for handling class imbalance
    - Weighted BCE Loss
    - Logging setup
    - Checkpoint utilities
    - Config loading from YAML
"""

import logging
import yaml
import torch
import torch.nn as nn
from pathlib import Path


def setup_logging(log_dir="./outputs/", log_name="train.log"):
    """
    Configure logging for training runs.
    
    Args:
        log_dir (str): Directory to save log files
        log_name (str): Name of log file
        
    Returns:
        logging.Logger: Configured logger instance
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    
    # File handler
    fh = logging.FileHandler(Path(log_dir) / log_name)
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def load_config(config_path="./configs/config.yaml"):
    """
    Load configuration from YAML file.
    
    Args:
        config_path (str): Path to config.yaml
        
    Returns:
        dict: Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-label classification.
    
    Addresses class imbalance by down-weighting easy negative examples
    and focusing training on hard positives.
    
    Reference: Lin et al. (2017) "Focal Loss for Dense Object Detection"
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None):
        """
        Initialize Focal Loss.
        
        Args:
            alpha (float): Weighting factor in [0, 1]. Defaults to 0.25.
            gamma (float): Focusing parameter (gamma >= 0). Defaults to 2.0.
            pos_weight (torch.Tensor): Per-class positive weights. Defaults to None.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
    
    def forward(self, predictions, targets):
        """
        Compute focal loss.
        
        Args:
            predictions (torch.Tensor): Model outputs of shape (batch_size, 14)
            targets (torch.Tensor): Binary target labels of shape (batch_size, 14)
            
        Returns:
            torch.Tensor: Scalar loss value
        """
        # TODO: Implement focal loss formula
        pass


def compute_class_weights(label_counts, num_samples):
    """
    Compute pos_weight for BCEWithLogitsLoss to handle class imbalance.
    
    pos_weight[i] = (num_negatives[i] / num_positives[i])
    
    Args:
        label_counts (np.ndarray): Count of positive samples per class (shape: 14,)
        num_samples (int): Total number of samples
        
    Returns:
        torch.Tensor: pos_weight vector of shape (14,)
    """
    # TODO: Compute per-class positive weights
    pass


def save_checkpoint(model, optimizer, epoch, loss, checkpoint_dir="./outputs/checkpoints/"):
    """
    Save model checkpoint.
    
    Args:
        model (nn.Module): Model to save
        optimizer (torch.optim.Optimizer): Optimizer state
        epoch (int): Current epoch
        loss (float): Current loss
        checkpoint_dir (str): Directory to save checkpoint
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    save_path = Path(checkpoint_dir) / f"checkpoint_epoch_{epoch}.pth"
    torch.save(checkpoint, save_path)


def load_checkpoint(checkpoint_path, model, optimizer=None, device="cuda"):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path (str): Path to .pth checkpoint
        model (nn.Module): Model to load weights into
        optimizer (torch.optim.Optimizer, optional): Optimizer to restore state. Defaults to None.
        device (str): Device to load on. Defaults to 'cuda'.
        
    Returns:
        int: Epoch number from checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch']
