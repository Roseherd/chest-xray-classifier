"""
chest-xray-classifier source package.

Core modules for multi-label chest X-ray disease classification using DenseNet-121.
"""

__version__ = "0.1.0"
__author__ = "Richard Addo-Owusu (Kobby)"

# Import main components for convenience
from .dataset import ChestXrayDataset
from .model import CheXNet
from .train import Trainer
from .evaluate import Evaluator

__all__ = [
    "ChestXrayDataset",
    "CheXNet",
    "Trainer",
    "Evaluator",
]
