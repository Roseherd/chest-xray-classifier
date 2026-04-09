"""
ChestXrayDataset — Custom PyTorch Dataset for NIH ChestX-ray14 multi-label classification.

This module provides a PyTorch Dataset class for loading chest X-ray images with multi-label
disease annotations. It handles:
- Image loading and resizing (1024×1024 → 224×224)
- Multi-label encoding (14-dimensional binary vectors)
- Train/val/test splitting (using official split files)
- Data augmentation (RandomHorizontalFlip, Rotation, ColorJitter)
- Cross-platform path compatibility (Windows + Colab)
"""

import os
import logging
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


logger = logging.getLogger(__name__)


class ChestXrayDataset(Dataset):
    """
    PyTorch Dataset for NIH ChestX-ray14 multi-label chest X-ray classification.
    
    Attributes:
        image_dir (Path): Root directory containing image subdirectories (images_001, images_002, etc.)
        metadata_file (Path): Path to Data_Entry_2017.csv
        split_file (Path): Path to train_val_list.txt or test_list.txt (optional)
        split_type (str): One of 'train', 'val', or 'test' (determines augmentation pipeline)
        label_list (List[str]): Ordered list of 14 pathology labels
        transform (transforms.Compose): Augmentation pipeline (train vs. val/test)
    """
    
    def __init__(
        self,
        image_dir: Path,
        metadata_file: Path,
        label_list: List[str],
        split_file: Optional[Path] = None,
        split_type: str = 'train',
        image_size: int = 224,
        augment: bool = True,
    ):
        """
        Initialize ChestXrayDataset.
        
        Args:
            image_dir (Path): Root directory of images (e.g., data/raw/)
            metadata_file (Path): Path to Data_Entry_2017.csv
            label_list (List[str]): Ordered list of 14 pathology labels (from EDA)
            split_file (Optional[Path]): Path to train_val_list.txt or test_list.txt for official split
            split_type (str): 'train', 'val', or 'test' (determines augmentation)
            image_size (int): Target image size (e.g., 224 for DenseNet-121)
            augment (bool): Whether to apply augmentation (only train uses this)
        """
        self.image_dir = Path(image_dir)
        self.metadata_file = Path(metadata_file)
        self.label_list = label_list
        self.split_type = split_type
        self.image_size = image_size
        self.augment = augment and (split_type == 'train')
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_file)
        self.label_col = self.df.columns[1]  # Usually "Finding Labels"
        
        # Filter by split file if provided (for official train/test split)
        if split_file is not None:
            self.df = self._filter_by_split(split_file)
        
        # Cache image paths at initialization (faster epoch iteration)
        self.image_paths = self._build_image_path_cache()
        
        # Define augmentation pipelines
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = self._get_val_transforms()
        
        logger.info(f"ChestXrayDataset initialized: {len(self)} samples ({split_type})")
    
    def _filter_by_split(self, split_file: Path) -> pd.DataFrame:
        """
        Filter dataframe by official NIH split file.
        
        Args:
            split_file (Path): Path to train_val_list.txt or test_list.txt
        
        Returns:
            pd.DataFrame: Filtered dataframe with only samples in split
        """
        split_file = Path(split_file)
        
        # Read image names from split file (one per line)
        with open(split_file, 'r') as f:
            split_images = set(line.strip() for line in f)
        
        # Filter dataframe
        df_filtered = self.df[self.df['Image Index'].isin(split_images)].copy()
        logger.info(f"Filtered {len(df_filtered)} samples from {len(self.df)} using {split_file.name}")
        
        return df_filtered
    
    def _build_image_path_cache(self) -> Dict[str, str]:
        """
        Pre-build a cache of image filename → full path for fast lookup.
        
        This avoids repeated filesystem searches during epoch iteration.
        
        Returns:
            Dict[str, str]: Mapping of image filename (e.g., '00000001_000.png') → full path
        """
        image_paths = {}
        
        # Walk through images_001/, images_002/, etc.
        for root, dirs, files in os.walk(self.image_dir):
            for filename in files:
                if filename.endswith('.png'):
                    image_paths[filename] = os.path.join(root, filename)
        
        logger.info(f"Built cache with {len(image_paths)} image paths")
        
        return image_paths
    
    def _get_train_transforms(self) -> transforms.Compose:
        """
        Define training augmentation pipeline.
        
        Returns:
            transforms.Compose: Augmentation pipeline for training
        """
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _get_val_transforms(self) -> transforms.Compose:
        """
        Define validation/test augmentation pipeline (no augmentation).
        
        Returns:
            transforms.Compose: Simple resize and normalize
        """
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __len__(self) -> int:
        """Return total number of samples in dataset."""
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Load and return a single sample.
        
        Args:
            idx (int): Sample index
        
        Returns:
            Tuple of:
                - image (torch.Tensor): Image tensor (3, H, W)
                - labels (torch.Tensor): Multi-label binary vector (14,)
                - image_fname (str): Image filename (for debugging)
        """
        # Get row
        row = self.df.iloc[idx]
        image_fname = row['Image Index']
        
        # Load image
        image_path = self.image_paths.get(image_fname)
        if image_path is None or not os.path.exists(image_path):
            logger.warning(f"Image not found: {image_fname}")
            # Return blank image instead of crashing
            image = Image.new('RGB', (self.image_size, self.image_size), color=(128, 128, 128))
        else:
            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                logger.warning(f"Error loading {image_fname}: {e}")
                image = Image.new('RGB', (self.image_size, self.image_size), color=(128, 128, 128))
        
        # Apply transforms
        if self.augment:
            image = self.train_transforms(image)
        else:
            image = self.val_transforms(image)
        
        # Parse and encode labels
        labels = self._encode_labels(row[self.label_col])
        
        return image, labels, image_fname
    
    def _encode_labels(self, label_string: str) -> torch.Tensor:
        """
        Convert multi-label string to binary vector.
        
        Input format: "Atelectasis|Effusion|No Finding" → [1, 1, 0, 0, ..., 0]
        
        Args:
            label_string (str): Raw label string from CSV
        
        Returns:
            torch.Tensor: Binary label vector of shape (14,)
        """
        labels = np.zeros(len(self.label_list), dtype=np.float32)
        
        # Parse label string
        for label_name in str(label_string).split('|'):
            label_name = label_name.strip()
            if label_name in self.label_list:
                idx = self.label_list.index(label_name)
                labels[idx] = 1.0
        
        return torch.tensor(labels, dtype=torch.float32)
    
    @staticmethod
    def compute_class_weights(dataset: 'ChestXrayDataset') -> torch.Tensor:
        """
        Compute per-class weights for imbalanced dataset.
        
        Weight formula: pos_weight = num_negatives / num_positives
        Higher weight for rare classes.
        
        Args:
            dataset (ChestXrayDataset): Dataset instance
        
        Returns:
            torch.Tensor: Per-class weights for use in BCEWithLogitsLoss(pos_weight=...)
        """
        # Accumulate label counts
        label_counts = np.zeros(len(dataset.label_list))
        
        for i in range(len(dataset)):
            _, labels, _ = dataset[i]
            label_counts += labels.numpy()
        
        # Compute weights: (total - count) / count
        total_samples = len(dataset)
        pos_weights = np.zeros_like(label_counts)
        
        for idx, count in enumerate(label_counts):
            if count > 0:
                pos_weights[idx] = (total_samples - count) / count
            else:
                pos_weights[idx] = 1.0  # Default weight if no positive samples
        
        logger.info("Class weights computed:")
        for label, weight in zip(dataset.label_list, pos_weights):
            logger.info(f"  {label}: {weight:.2f}")
        
        return torch.tensor(pos_weights, dtype=torch.float32)


if __name__ == "__main__":
    # Example usage / testing
    logging.basicConfig(level=logging.INFO)
    
    # Paths
    data_dir = Path("data/raw")
    metadata = Path("data/raw/Data_Entry_2017.csv")
    
    # Label list (from EDA)
    label_list = [
        'No Finding', 'Infiltration', 'Effusion', 'Atelectasis', 'Nodule',
        'Mass', 'Pneumothorax', 'Consolidation', 'Pleural Thickening',
        'Cardiomegaly', 'Emphysema', 'Edema', 'Fibrosis', 'Pneumonia'
    ]
    
    # Create dataset
    dataset = ChestXrayDataset(
        image_dir=data_dir,
        metadata_file=metadata,
        label_list=label_list,
        split_type='train',
        augment=True
    )
    
    # Test single sample
    image, labels, fname = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Filename: {fname}")
    print(f"Labels: {labels}")
