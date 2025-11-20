"""Utility functions for device detection and management."""

import logging
import torch
from typing import Literal

logger = logging.getLogger(__name__)

DeviceType = Literal["cuda", "mps", "cpu"]


def get_best_device() -> DeviceType:
    """
    Detect and return the best available device for PyTorch.
    
    Priority: CUDA > MPS (Metal) > CPU
    
    Returns:
        DeviceType: The best available device ("cuda", "mps", or "cpu")
    """
    if torch.cuda.is_available():
        device = "cuda"
        logger.info("CUDA available, using GPU")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        logger.info("Metal (MPS) available, using Apple Silicon GPU")
    else:
        device = "cpu"
        logger.info("No GPU available, using CPU")
    
    return device


def is_gpu_available() -> bool:
    """Check if any GPU (CUDA or MPS) is available."""
    return (
        torch.cuda.is_available() or 
        (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    )

