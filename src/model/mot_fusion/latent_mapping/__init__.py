"""Latent mapping modules for MoT Fusion."""

from .shape_mapping import ShapeLatentMapping
from .layout_mapping import LayoutLatentMapping, ConfidenceWeightedLayoutFusion

__all__ = [
    "ShapeLatentMapping",
    "LayoutLatentMapping",
    "ConfidenceWeightedLayoutFusion",
]
