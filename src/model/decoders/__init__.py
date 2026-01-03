"""Decoder modules for MoT Fusion."""

from .shape_decoder import ShapeDecoder, ShapeDecoderWithResidual
from .layout_decoder import (
    LayoutDecoder,
    LayoutDecoderWithConfidence,
    orthogonalize_rotation_6d,
    rotation_6d_to_matrix,
    matrix_to_rotation_6d,
)

__all__ = [
    # Shape decoder
    "ShapeDecoder",
    "ShapeDecoderWithResidual",
    # Layout decoder
    "LayoutDecoder",
    "LayoutDecoderWithConfidence",
    # Rotation utilities
    "orthogonalize_rotation_6d",
    "rotation_6d_to_matrix",
    "matrix_to_rotation_6d",
]
