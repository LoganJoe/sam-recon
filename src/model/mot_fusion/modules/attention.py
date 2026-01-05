"""
Attention modules for multi-view fusion.

Extends MOTMultiHeadSelfAttention from sam3d_objects with additional
features for multi-view processing.
"""

from functools import partial
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import  torch.nn.functional as F
from torch.utils import _pytree

from .full_attn import scaled_dot_product_attention


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float = 1e-6):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use explicit eps to prevent NaN with near-zero inputs in bf16
        return (F.normalize(x, dim=-1, eps=self.eps) * self.gamma * self.scale).to(x.dtype)


class RotaryPositionEmbedder(nn.Module):
    def __init__(self, hidden_size: int, in_channels: int = 3):
        super().__init__()
        assert hidden_size % 2 == 0, "Hidden size must be divisible by 2"
        self.hidden_size = hidden_size
        self.in_channels = in_channels
        self.freq_dim = hidden_size // in_channels // 2
        self.freqs = torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim
        self.freqs = 1.0 / (10000**self.freqs)

    def _get_phases(self, indices: torch.Tensor) -> torch.Tensor:
        self.freqs = self.freqs.to(indices.device)
        phases = torch.outer(indices, self.freqs)
        phases = torch.polar(torch.ones_like(phases), phases)
        return phases

    def _rotary_embedding(self, x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_rotated = x_complex * phases
        x_embed = (
            torch.view_as_real(x_rotated).reshape(*x_rotated.shape[:-1], -1).to(x.dtype)
        )
        return x_embed

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, indices: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (sp.SparseTensor): [..., N, D] tensor of queries
            k (sp.SparseTensor): [..., N, D] tensor of keys
            indices (torch.Tensor): [..., N, C] tensor of spatial positions
        """
        if indices is None:
            indices = torch.arange(q.shape[-2], device=q.device)
            if len(q.shape) > 2:
                indices = indices.unsqueeze(0).expand(q.shape[:-2] + (-1,))

        phases = self._get_phases(indices.reshape(-1)).reshape(*indices.shape[:-1], -1)
        if phases.shape[1] < self.hidden_size // 2:
            phases = torch.cat(
                [
                    phases,
                    torch.polar(
                        torch.ones(
                            *phases.shape[:-1],
                            self.hidden_size // 2 - phases.shape[1],
                            device=phases.device,
                        ),
                        torch.zeros(
                            *phases.shape[:-1],
                            self.hidden_size // 2 - phases.shape[1],
                            device=phases.device,
                        ),
                    ),
                ],
                dim=-1,
            )
        q_embed = self._rotary_embedding(q, phases)
        k_embed = self._rotary_embedding(k, phases)
        return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: Optional[int] = None,
        type: Literal["self", "cross"] = "self",
        attn_mode: Literal["full", "windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        qkv_bias: bool = True,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"], f"Invalid attention type: {type}"
        assert attn_mode in ["full", "windowed"], f"Invalid attention mode: {attn_mode}"
        assert (
            type == "self" or attn_mode == "full"
        ), "Cross-attention only supports full attention"

        if attn_mode == "windowed":
            raise NotImplementedError("Windowed attention is not yet implemented")

        self.channels = channels
        self.head_dim = channels // num_heads
        self.ctx_channels = ctx_channels if ctx_channels is not None else channels
        self.num_heads = num_heads
        self._type = type
        self.attn_mode = attn_mode
        self.window_size = window_size
        self.shift_window = shift_window
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm

        if self._type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        else:
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(self.ctx_channels, channels * 2, bias=qkv_bias)

        if self.qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)

        self.to_out = nn.Linear(channels, channels)

        if use_rope:
            self.rope = RotaryPositionEmbedder(channels)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, C = x.shape
        if self._type == "self":
            qkv = self.to_qkv(x)
            qkv = qkv.reshape(B, L, 3, self.num_heads, -1)
            if self.use_rope:
                q, k, v = qkv.unbind(dim=2)
                q, k = self.rope(q, k, indices)
                qkv = torch.stack([q, k, v], dim=2)
            if self.attn_mode == "full":
                if self.qk_rms_norm:
                    q, k, v = qkv.unbind(dim=2)
                    q = self.q_rms_norm(q)
                    k = self.k_rms_norm(k)
                    h = scaled_dot_product_attention(q, k, v)
                else:
                    h = scaled_dot_product_attention(qkv)
            elif self.attn_mode == "windowed":
                raise NotImplementedError("Windowed attention is not yet implemented")
        else:
            Lkv = context.shape[1]
            q = self.to_q(x)
            kv = self.to_kv(context)
            q = q.reshape(B, L, self.num_heads, -1)
            kv = kv.reshape(B, Lkv, 2, self.num_heads, -1)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k, v = kv.unbind(dim=2)
                k = self.k_rms_norm(k)
                h = scaled_dot_product_attention(q, k, v)
            else:
                h = scaled_dot_product_attention(q, kv)
        h = h.reshape(B, L, -1)
        h = self.to_out(h)
        return h


class MOTMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: Optional[int] = None,
        type: Literal["self", "cross"] = "self",
        attn_mode: Literal["full", "windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        qkv_bias: bool = True,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        latent_names: List = None,
        protect_modality_list: List = ["shape"],
    ):
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"], f"Invalid attention type: {type}"
        assert attn_mode in ["full", "windowed"], f"Invalid attention mode: {attn_mode}"
        assert (
            type == "self" or attn_mode == "full"
        ), "Cross-attention only supports full attention"

        if attn_mode == "windowed":
            raise NotImplementedError("Windowed attention is not yet implemented")

        self.channels = channels
        self.head_dim = channels // num_heads
        self.ctx_channels = ctx_channels if ctx_channels is not None else channels
        self.num_heads = num_heads
        self._type = type
        self.attn_mode = attn_mode
        self.window_size = window_size
        self.shift_window = shift_window
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm
        self.protect_modality_list = protect_modality_list

        if self._type == "self":
            self.to_qkv = torch.nn.ModuleDict(
                {
                    latent_name: nn.Linear(channels, channels * 3, bias=qkv_bias)
                    for latent_name in latent_names
                }
            )
        else:
            self.to_q = torch.nn.ModuleDict(
                {
                    latent_name: nn.Linear(channels, channels, bias=qkv_bias)
                    for latent_name in latent_names
                }
            )
            self.to_kv = torch.nn.ModuleDict(
                {
                    latent_name: nn.Linear(
                        self.ctx_channels, channels * 2, bias=qkv_bias
                    )
                    for latent_name in latent_names
                }
            )

        if self.qk_rms_norm:
            self.q_rms_norm = torch.nn.ModuleDict(
                {
                    latent_name: MultiHeadRMSNorm(self.head_dim, num_heads)
                    for latent_name in latent_names
                }
            )
            self.k_rms_norm = torch.nn.ModuleDict(
                {
                    latent_name: MultiHeadRMSNorm(self.head_dim, num_heads)
                    for latent_name in latent_names
                }
            )

        self.to_out = torch.nn.ModuleDict(
            {latent_name: nn.Linear(channels, channels) for latent_name in latent_names}
        )

        if use_rope:
            self.rope = RotaryPositionEmbedder(channels)

    def _reshape(self, qkv, tensor_shape, num_heads):
        B, L, _ = tensor_shape
        return qkv.reshape(B, L, 3, num_heads, -1)

    def _reshape_back(self, qkv, tensor_shape):
        B, L, _ = tensor_shape
        return qkv.reshape(B, L, -1)

    def _apply_module(self, x, module):
        return module(x)

    # This is stupid, _pytree does not support ModuleDict
    def _moduledict_to_dict(self, module):
        return {key: module for key, module in module.items()}

    def unbind_qkv(self, qkv):
        q, k, v = {}, {}, {}
        for latent_name, _qkv in qkv.items():
            _q, _k, _v = _qkv.unbind(dim=2)
            q[latent_name] = _q
            k[latent_name] = _k
            v[latent_name] = _v

        return q, k, v

    def _get_shape(self, x):
        return x.shape

    def concatenate_tensor(self, tensor_dict, latent_names):
        merged = []
        indicies_mapping = {}
        total_tokens = 0
        for latent_name in latent_names:
            merged.append(tensor_dict[latent_name])
            cur_token_len = tensor_dict[latent_name].shape[1]
            indicies_mapping[latent_name] = [total_tokens, cur_token_len]
            total_tokens += cur_token_len
        # merge along token dimension
        return torch.cat(merged, dim=1), indicies_mapping

    def unpack_tensors(self, h_others, indicies_mapping):
        h = {}
        for latent_name, (start, cur_token_len) in indicies_mapping.items():
            h[latent_name] = h_others[:, start : start + cur_token_len]

        return h

    def mm_scale_dot_product_attention(self, q, k, v):
        h = {}
        latent_names = list(q.keys())
        # for protected modality, it only attends itself
        for protect_modality in self.protect_modality_list:
            _q = q[protect_modality]
            _k = k[protect_modality]
            _v = v[protect_modality]
            h[protect_modality] = scaled_dot_product_attention(_q, _k, _v)

        # for the rest it is ok to attend each other and allow gradient
        other_modalities = [
            n for n in latent_names if n not in self.protect_modality_list
        ]
        _q, indicies_mapping = self.concatenate_tensor(q, other_modalities)
        o_k, _ = self.concatenate_tensor(k, other_modalities)
        o_v, _ = self.concatenate_tensor(v, other_modalities)
        # no gradiant flow back to protected modality (e.g. shape)
        _k, _ = self.concatenate_tensor(k, self.protect_modality_list)
        _v, _ = self.concatenate_tensor(v, self.protect_modality_list)
        _k = _k.detach()
        _v = _v.detach()
        _k = torch.cat([o_k, _k], dim=1)
        _v = torch.cat([o_v, _v], dim=1)
        h_others = scaled_dot_product_attention(_q, _k, _v)
        h.update(self.unpack_tensors(h_others, indicies_mapping))

        return h

    def forward(
        self,
        x: Dict,
    ) -> torch.Tensor:
        shapes = _pytree.tree_map(self._get_shape, x)
        if self._type == "self":
            qkv = _pytree.tree_map(
                self._apply_module, x, self._moduledict_to_dict(self.to_qkv)
            )
            qkv = _pytree.tree_map(
                partial(self._reshape, num_heads=self.num_heads), qkv, shapes
            )
            if self.use_rope:
                raise NotImplementedError
            if self.attn_mode == "full":
                if self.qk_rms_norm:
                    q, k, v = self.unbind_qkv(qkv)
                    q = _pytree.tree_map(
                        self._apply_module, q, self._moduledict_to_dict(self.q_rms_norm)
                    )
                    k = _pytree.tree_map(
                        self._apply_module, k, self._moduledict_to_dict(self.k_rms_norm)
                    )
                    h = self.mm_scale_dot_product_attention(q, k, v)
                else:
                    raise NotImplementedError
            elif self.attn_mode == "windowed":
                raise NotImplementedError("Windowed attention is not yet implemented")
        else:
            raise NotImplementedError

        h = _pytree.tree_map(self._reshape_back, h, shapes)
        h = _pytree.tree_map(
            self._apply_module, h, self._moduledict_to_dict(self.to_out)
        )
        return h



class FusionMOTMultiHeadSelfAttention(MOTMultiHeadSelfAttention):
    """
    Extended MoT attention for multi-view fusion.

    Inherits stop-gradient behavior from sam3d_objects MOTMultiHeadSelfAttention.

    Key features:
    - Shape tokens: full attention to all (protected modality)
    - Layout tokens: attend to all, but detach(shape_k, shape_v)
    - Support for per-view processing and cross-view attention
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        latent_names: List[str],
        protect_modality_list: List[str] = None,
        qk_rms_norm: bool = True,
        qkv_bias: bool = True,
        use_rope: bool = False,
        attn_mode: Literal["full", "windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        cross_view: bool = False,
    ):
        """
        Initialize FusionMOTMultiHeadSelfAttention.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads
            latent_names: Names of modalities (e.g., ["shape", "layout"])
            protect_modality_list: Modalities protected from cross-gradients
            qk_rms_norm: Whether to apply RMS norm to Q and K
            qkv_bias: Whether to use bias in QKV projections
            use_rope: Whether to use rotary position embedding
            attn_mode: Attention mode ("full" or "windowed")
            window_size: Window size for windowed attention
            shift_window: Shift for windowed attention
            cross_view: Whether to enable cross-view attention
        """
        if protect_modality_list is None:
            protect_modality_list = ["shape"]

        super().__init__(
            channels=channels,
            num_heads=num_heads,
            latent_names=latent_names,
            protect_modality_list=protect_modality_list,
            qk_rms_norm=qk_rms_norm,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
            attn_mode=attn_mode,
            window_size=window_size,
            shift_window=shift_window,
        )

        self.cross_view = cross_view

    def forward_single_view(
        self,
        x: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for single view (same as parent).

        Args:
            x: Dictionary of {modality_name: (B, N, D) tensor}

        Returns:
            Dictionary of {modality_name: (B, N, D) tensor}
        """
        return super().forward(x)

    def forward_multi_view(
        self,
        x: Dict[str, torch.Tensor],
        num_views: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for multi-view inputs.

        Each view is processed independently first (no cross-view attention).

        Args:
            x: Dictionary of {modality_name: (B*V, N, D) tensor}
               where B*V is batch * views flattened
            num_views: Number of views

        Returns:
            Dictionary of {modality_name: (B*V, N, D) tensor}
        """
        # Process all views together (they're already flattened into batch)
        return super().forward(x)

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        num_views: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Dictionary of {modality_name: tensor}
            num_views: If provided, treats input as multi-view

        Returns:
            Dictionary of {modality_name: tensor}
        """
        if num_views is not None:
            return self.forward_multi_view(x, num_views)
        return self.forward_single_view(x)


class CrossViewAttention(nn.Module):
    """
    Cross-view attention for aggregating information across views.

    This module allows tokens from one view to attend to tokens from
    all other views, enabling information sharing for fusion.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_rms_norm: bool = True,
        qkv_bias: bool = True,
    ):
        """
        Initialize CrossViewAttention.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads
            qk_rms_norm: Whether to apply RMS norm to Q and K
            qkv_bias: Whether to use bias in QKV projections
        """
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
        self.to_kv = nn.Linear(channels, channels * 2, bias=qkv_bias)
        self.to_out = nn.Linear(channels, channels)

        if qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        else:
            self.q_rms_norm = None
            self.k_rms_norm = None

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Cross-view attention.

        Args:
            x: (B, V, N, D) query tokens (each view's tokens)
            context: (B, V, N, D) key/value tokens (if None, use x for self-attention)
            view_mask: (B, V) mask indicating valid views

        Returns:
            (B, V, N, D) attended tokens
        """
        if context is None:
            context = x

        B, V, N, D = x.shape
        _, V_ctx, N_ctx, _ = context.shape

        # Reshape for attention: treat each view's tokens as a query set
        # attending to all views' tokens
        q = self.to_q(x)  # (B, V, N, D)
        kv = self.to_kv(context)  # (B, V_ctx, N_ctx, 2*D)

        # Reshape Q: (B, V, N, D) -> (B*V, N, num_heads, head_dim)
        q = q.reshape(B * V, N, self.num_heads, self.head_dim)

        # Reshape KV: (B, V_ctx, N_ctx, 2*D) -> (B, V_ctx*N_ctx, 2, num_heads, head_dim)
        # Then broadcast to all query views
        kv = kv.reshape(B, V_ctx * N_ctx, 2, self.num_heads, self.head_dim)

        # Expand KV to match batch*views
        kv = kv.unsqueeze(1).expand(-1, V, -1, -1, -1, -1)  # (B, V, V_ctx*N_ctx, 2, H, D)
        kv = kv.reshape(B * V, V_ctx * N_ctx, 2, self.num_heads, self.head_dim)

        # Apply RMS norm if enabled
        if self.q_rms_norm is not None:
            q = self.q_rms_norm(q)
            k, v = kv.unbind(dim=2)
            k = self.k_rms_norm(k)
            h = scaled_dot_product_attention(q, k, v)
        else:
            h = scaled_dot_product_attention(q, kv)

        # Reshape back: (B*V, N, D)
        h = h.reshape(B * V, N, D)

        # Output projection
        h = self.to_out(h)

        # Reshape to (B, V, N, D)
        h = h.reshape(B, V, N, D)

        return h


class AgentTokenAttention(nn.Module):
    """
    Agent token attention for efficient cross-view fusion.

    Uses a small set of learnable "agent" tokens that aggregate information
    from all views, then distribute back to individual views. This is more
    efficient than full O(V*N)^2 cross-view attention.

    Architecture:
    1. Agent tokens attend to all view tokens (gather)
    2. Agent tokens process information
    3. View tokens attend to agent tokens (distribute)
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_agent_tokens: int = 64,
        qk_rms_norm: bool = True,
        qkv_bias: bool = True,
    ):
        """
        Initialize AgentTokenAttention.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads
            num_agent_tokens: Number of agent tokens
            qk_rms_norm: Whether to apply RMS norm to Q and K
            qkv_bias: Whether to use bias in QKV projections
        """
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads
        self.num_agent_tokens = num_agent_tokens
        self.head_dim = channels // num_heads

        # Learnable agent tokens
        self.agent_tokens = nn.Parameter(
            torch.randn(1, num_agent_tokens, channels) * 0.02
        )

        # Gather attention: agents attend to view tokens
        self.gather_attn = MultiHeadAttention(
            channels=channels,
            num_heads=num_heads,
            ctx_channels=channels,
            type="cross",
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm,
        )

        # Distribute attention: view tokens attend to agents
        self.distribute_attn = MultiHeadAttention(
            channels=channels,
            num_heads=num_heads,
            ctx_channels=channels,
            type="cross",
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm,
        )

    def forward(
        self,
        x: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Agent token attention for cross-view fusion.

        Args:
            x: (B, V, N, D) view tokens
            view_mask: (B, V) mask indicating valid views

        Returns:
            (B, V, N, D) fused tokens
        """
        B, V, N, D = x.shape

        # Flatten view dimension for gathering
        x_flat = x.reshape(B, V * N, D)  # (B, V*N, D)

        # Expand agent tokens for batch
        agents = self.agent_tokens.expand(B, -1, -1)  # (B, num_agents, D)

        # Gather: agents attend to all view tokens
        agents = self.gather_attn(agents, context=x_flat)  # (B, num_agents, D)

        # Distribute: view tokens attend to agents
        x_flat = self.distribute_attn(x_flat, context=agents)  # (B, V*N, D)

        # Reshape back
        x = x_flat.reshape(B, V, N, D)

        return x

    def get_global_tokens(
        self,
        x: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get global representation from agent tokens.

        Args:
            x: (B, V, N, D) view tokens
            view_mask: (B, V) mask indicating valid views

        Returns:
            (B, num_agents, D) global agent tokens
        """
        B, V, N, D = x.shape

        # Flatten view dimension
        x_flat = x.reshape(B, V * N, D)

        # Expand agent tokens
        agents = self.agent_tokens.expand(B, -1, -1)

        # Gather global information
        agents = self.gather_attn(agents, context=x_flat)

        return agents
