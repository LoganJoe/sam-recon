"""MoT Fusion modules."""

from typing import *

BACKEND = "sdpa"
DEBUG = False


def __from_env():
    import os

    global BACKEND
    global DEBUG

    env_attn_backend = os.environ.get("ATTN_BACKEND")
    env_sttn_debug = os.environ.get("ATTN_DEBUG")

    if env_attn_backend is not None and env_attn_backend in [
        "xformers",
        "flash_attn",
        "torch_flash_attn",
        "sdpa",
        "naive",
    ]:
        BACKEND = env_attn_backend
    # BACKEND = "sdpa"
    if env_sttn_debug is not None:
        DEBUG = env_sttn_debug == "1"

    print(f"[ATTENTION] Using backend: {BACKEND}")


__from_env()


def set_backend(backend: Literal["xformers", "flash_attn", "torch_flash_attn"]):
    global BACKEND
    BACKEND = backend


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug

from .attention import (
    FusionMOTMultiHeadSelfAttention,
    CrossViewAttention,
    AgentTokenAttention,
)
from .embedders import (
    CameraEncoder,
    FourierEmbedding,
    ViewPositionalEmbedding,
)
from .transformer_blocks import (
    MOTFusionTransformerBlock,
    MOTFusionTransformerBlockNoMod,
)
from .cross_view_fusion import (
    CrossViewFusion,
    CrossViewShapeFusion,
    CrossViewLayoutFusion,
)
from .attention_pooling_fusion import AttentionPoolingFusion

__all__ = [
    # Attention
    "FusionMOTMultiHeadSelfAttention",
    "CrossViewAttention",
    "AgentTokenAttention",
    # Embedders
    "CameraEncoder",
    "FourierEmbedding",
    "ViewPositionalEmbedding",
    # Transformer blocks
    "MOTFusionTransformerBlock",
    "MOTFusionTransformerBlockNoMod",
    # Cross-view fusion
    "CrossViewFusion",
    "CrossViewShapeFusion",
    "CrossViewLayoutFusion",
    "AttentionPoolingFusion",
]
