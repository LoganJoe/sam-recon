"""Multi-View Late Fusion Training Code.

This package provides training infrastructure for multi-view 3D reconstruction
using the Mixture of Transformers (MoT) architecture.

All registries are imported from coach_pl - no custom registries are defined here.
"""

# Import submodules to trigger @REGISTRY.register() decorators
import src.datamodule
import src.model
import src.module
import src.criterion
