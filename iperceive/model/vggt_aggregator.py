# Portions adapted from VGGT, Copyright (c) Meta Platforms, Inc. and affiliates.
# See licenses/VGGT.txt.
import logging
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.functional import scaled_dot_product_attention
from vggt.models.aggregator import Aggregator, slice_expand_and_flatten

from iperceive.layers.rope import (
    RotaryPositionEmbedding1D,
    RotaryPositionEmbedding2D,
    build_normalized_positions,
)


class KVCacheCrossAttn(nn.Module):
    """Cross Attention using pre-computed KV cache from VLM.

    This module is designed for fusing VGGT features with VLM KV cache.
    Q is projected from VGGT features, while K/V come directly from VLM cache.

    Args:
        q_dim: Input dimension for query (VGGT embed_dim)
        kv_dim: Total dimension for KV cache (vlm_dim = num_heads * head_dim)
        num_heads: Number of attention heads (should match VLM heads)
        rope_2d: 2D rotary position embedding for image features
        rope_1d: 1D rotary position embedding for text features
        apply_rope_on_q: Whether to apply RoPE on query
        apply_rope_on_k: Whether to apply RoPE on key
        gate_init: Initial value for layerscale gate
    """

    def __init__(
        self,
        q_dim: int,
        kv_dim: int,
        num_heads: int,
        rope_2d: Optional[RotaryPositionEmbedding2D] = None,
        rope_1d: Optional[RotaryPositionEmbedding1D] = None,
        apply_rope_on_q: bool = True,
        apply_rope_on_k: bool = True,
        gate_init: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = kv_dim // num_heads
        self.kv_dim = kv_dim
        self.q_dim = q_dim

        assert kv_dim % num_heads == 0, (
            f"kv_dim ({kv_dim}) must be divisible by num_heads ({num_heads})"
        )

        # Q projection: from VGGT dim to VLM dim
        self.q_proj = nn.Linear(q_dim, kv_dim)
        # Output projection: from VLM dim back to VGGT dim
        self.out_proj = nn.Linear(kv_dim, q_dim)

        self.rope_2d = rope_2d
        self.rope_1d = rope_1d
        self.apply_rope_on_q = apply_rope_on_q
        self.apply_rope_on_k = apply_rope_on_k

        # LayerScale gate for stable training
        self.gate = nn.Parameter(torch.full((q_dim,), gate_init))

    def forward(
        self,
        q_feat: torch.Tensor,  # (B, Lq, q_dim)
        k_cache: torch.Tensor,  # (B, H, Lk, Dh)
        v_cache: torch.Tensor,  # (B, H, Lk, Dh)
        q_pos_2d: Optional[torch.Tensor] = None,  # (B, Lq, 2) for 2D RoPE
        kv_pos_2d: Optional[torch.Tensor] = None,  # (B, Lk, 2) for 2D RoPE
        kv_pos_1d: Optional[torch.Tensor] = None,  # (B, Lk) for 1D RoPE
        attn_mask: Optional[torch.Tensor] = None,  # (B, Lk) bool, True=valid
        return_raw_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, Lq, _ = q_feat.shape
        _, H, Lk, Dh = k_cache.shape

        # Project Q and reshape to (B, H, Lq, Dh)
        q = self.q_proj(q_feat)
        q = q.view(B, Lq, H, Dh).transpose(1, 2)  # (B, H, Lq, Dh)

        # Apply 2D RoPE on Q if provided
        if self.apply_rope_on_q and q_pos_2d is not None and self.rope_2d is not None:
            q = self.rope_2d(q, q_pos_2d)

        # Apply RoPE on K
        k = k_cache
        if self.apply_rope_on_k:
            if kv_pos_2d is not None and self.rope_2d is not None:
                k = self.rope_2d(k, kv_pos_2d)
            elif kv_pos_1d is not None and self.rope_1d is not None:
                k = self.rope_1d(k, kv_pos_1d)

        # Prepare attention mask: (B, Lk) -> (B, 1, 1, Lk)
        if attn_mask is not None:
            # Convert bool mask (True=valid) to attention mask format
            # scaled_dot_product_attention expects: True=attend, False=mask (for bool)
            attn_mask = attn_mask.view(B, 1, 1, Lk)

        # Scaled dot-product attention
        attn_out = scaled_dot_product_attention(
            q,
            k,
            v_cache,
            attn_mask=attn_mask,
            is_causal=False,
        )  # (B, H, Lq, Dh)

        # Merge heads: (B, H, Lq, Dh) -> (B, Lq, kv_dim)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, Lq, self.kv_dim)

        # Apply gating at G1 position as shown in
        # Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free
        out = attn_out * self.gate.view(1, 1, -1)
        # Output projection and gate
        out = self.out_proj(out)
        if return_raw_attn:
            return out, attn_out
        return out


class SemanticFuseAggregator(Aggregator):
    """
    Extended Aggregator with VLM semantic feature fusion.

    This aggregator adds semantic tokens that are fused with VLM features
    via cross-attention at selected layers. The design is minimal and
    does not change the core alternating attention mechanism.

    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
        # Semantic fusion params
        vlm_dim=1024,
        text_rope_freq=1000,
        fuse_layers=[0, 5, 12, 18],
        fuse_rope_freq=6,
        fuse_num_heads=8,
        logger: logging.Logger = logging.getLogger(__name__),
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_register_tokens=num_register_tokens,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            ffn_bias=ffn_bias,
            patch_embed=patch_embed,
            aa_order=aa_order,
            aa_block_size=aa_block_size,
            qk_norm=qk_norm,
            rope_freq=rope_freq,
            init_values=init_values,
        )

        # Semantic tokens for image frames (2 sets: first frame vs others)
        self.img_sem_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        # Instruct token for dummy frame
        self.instruct_token = nn.Parameter(torch.randn(1, embed_dim))

        # ============================================================
        # ============================================================
        self.fuse_layers = fuse_layers
        self.num_fuse_layers = len(fuse_layers)
        self.vlm_dim = vlm_dim
        self.fuse_num_heads = fuse_num_heads

        # 2D RoPE for image semantic fusion (only used by cross_attn)
        self.fuse_rope_2d = RotaryPositionEmbedding2D(
            frequency=fuse_rope_freq, normalized=True
        )

        # 1D RoPE for instruct semantic fusion (only used by cross_attn)
        self.fuse_rope_1d = RotaryPositionEmbedding1D(
            frequency=text_rope_freq, normalized=False
        )

        # Create fusion modules using factory function
        # Image semantic fusion modules
        self.image_sem_cross_attn = nn.ModuleList(
            [
                KVCacheCrossAttn(
                    q_dim=embed_dim,
                    kv_dim=vlm_dim,
                    num_heads=fuse_num_heads,
                    rope_2d=self.fuse_rope_2d,
                    rope_1d=None,
                    gate_init=0.0,
                )
                for _ in range(self.num_fuse_layers)
            ]
        )

        # Instruct semantic fusion modules
        # For cross_attn: Q has no position embedding, only K uses 1D RoPE
        self.instruct_sem_cross_attn = nn.ModuleList(
            [
                KVCacheCrossAttn(
                    q_dim=embed_dim,
                    kv_dim=vlm_dim,
                    num_heads=fuse_num_heads,
                    rope_2d=None,
                    rope_1d=self.fuse_rope_1d,
                    gate_init=0.0,
                )
                for _ in range(self.num_fuse_layers)
            ]
        )

        self.logger = logger
        self.logger.info(f"  fuse_layers: {fuse_layers}")
        self.logger.info(f"  num_fuse_layers: {self.num_fuse_layers}")

    def formulate_tokens(self, images: torch.Tensor):
        """
        Formulate tokens from input images.

        Adds:
        - Instruct dummy frame (appended as last frame)
        - Semantic tokens for each frame (placed before patch tokens)

        Token structure per frame: [Camera(1), Register(N), Semantic(P), Patch(P)]

        Args:
            images: Input images, shape (B, S, 3, H, W)

        Returns:
            tokens: All tokens, shape (B*S_new, P_total, C)
            pos: Position embeddings, shape (B*S_new, P_total, 2)
            B: Batch size
            S_new: Number of frames including instruct dummy
            P: Number of patch tokens per frame
        """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        _, P, C = patch_tokens.shape

        # Add instruct token as dummy frame
        # Append it along sequence dimension
        # The dummy frame is built by repeating the same instruct token
        instruct_grid = self.instruct_token.expand(B, -1).unsqueeze(1).expand(-1, P, -1)
        patch_tokens = patch_tokens.view(B, S, P, C)
        combined_patches = torch.cat([patch_tokens, instruct_grid.unsqueeze(1)], dim=1)

        S_new = S + 1
        combined_patches = combined_patches.view(B * S_new, P, C)

        # Add semantic tokens
        # Every frame (real or dummy) has its own semantic tokens
        real_sem = slice_expand_and_flatten(self.img_sem_token, B, S)  # [B*S, 1, C]
        real_sem = real_sem.expand(-1, P, -1).view(B, S, P, C)  # [B, S, P, C]
        # Dummy Frame: no image semantics, use zeros
        # The model should learn to ignore these even without explicit mask
        dummy_sem = torch.zeros_like(instruct_grid.unsqueeze(1))  # [B, 1, P, C]

        # Concat semantic tokens
        combined_sem = torch.cat([real_sem, dummy_sem], dim=1)
        combined_sem = combined_sem.view(B * S_new, P, C)

        # Camera and register tokens (same as base Aggregator)
        camera_token = slice_expand_and_flatten(self.camera_token, B, S_new)
        register_token = slice_expand_and_flatten(self.register_token, B, S_new)

        # Concat all tokens
        # Structure: [Camera, Register, Semantic, Patch]
        # Semantic tokens are placed before patch tokens because output heads
        # use all tokens after a certain index for prediction
        tokens = torch.cat(
            [camera_token, register_token, combined_sem, combined_patches], dim=1
        )

        # Build position embeddings
        pos = None
        if self.rope is not None:
            # Generate positions for B * S_new
            pos = self.position_getter(
                B * S_new,
                H // self.patch_size,
                W // self.patch_size,
                device=images.device,
            )

            # Special Tokens (Camera + Register) -> Position 0
            pos_special = (
                torch.zeros(B * S_new, self.patch_start_idx, 2)
                .to(images.device)
                .to(pos.dtype)
            )

            # Grid Tokens (Patches + Semantics) -> Position Grid + 1
            pos_grid = pos + 1

            # Concat: [Special(0), Semantic(Grid), Patch(Grid)]
            # Note: Patch and Semantic share the same grid position
            pos = torch.cat([pos_special, pos_grid, pos_grid], dim=1)

        return tokens, pos, B, S_new, P

    def _fuse_semantic_features(
        self,
        tokens: torch.Tensor,  # (B*S_new, P_total, C)
        fuse_idx: int,  # Index into fusion cross attention modules
        sem_start_idx: int,  # Start index of semantic tokens
        patch_h: int,  # Patch grid height
        patch_w: int,  # Patch grid width
        image_k_feat: Optional[torch.Tensor] = None,  # (B, H, S, h, w, Dh)
        image_v_feat: Optional[torch.Tensor] = None,  # (B, H, S, h, w, Dh)
        instruct_k_feat: Optional[torch.Tensor] = None,  # (B, H, L, Dh)
        instruct_v_feat: Optional[torch.Tensor] = None,  # (B, H, L, Dh)
        instruct_mask: Optional[torch.Tensor] = None,  # (B, L) bool, True=valid
    ) -> torch.Tensor:
        """
        Fuse semantic tokens with VLM features via cross attention.

        Token structure per frame: [Camera(1), Register(N), Semantic(P), Patch(P)]
        - Real image frames (0 to S-1): fuse semantic tokens with image VLM features
        - Instruct dummy frame (S): fuse semantic tokens with text VLM features

        Args:
            tokens: All tokens, shape (B*S_new, P_total, C) where S_new = S + 1
            fuse_idx: Which fusion layer to use
            sem_start_idx: Starting index of semantic tokens
            patch_h, patch_w: Patch grid dimensions for building position embeddings
            image_k_feat, image_v_feat: Image KV cache from VLM
            instruct_k_feat, instruct_v_feat: Instruct KV cache from VLM
            instruct_mask: Valid mask for instruct tokens

        Returns:
            Updated tokens with fused semantic information
        """
        _, P_total, C = tokens.shape
        P = patch_h * patch_w  # Number of patch/semantic tokens per frame

        # Infer B and S from image_k_feat if available
        if image_k_feat is not None:
            B, _, S, _, _, _ = image_k_feat.shape
        elif instruct_k_feat is not None:
            B = instruct_k_feat.shape[0]
            S_new_inferred = tokens.shape[0] // B
            S = S_new_inferred - 1
        else:
            self.logger.error("No VLM features provided for semantic fusion.")
            return tokens

        S_new = S + 1

        # Reshape tokens to (B, S_new, P_total, C) for easier manipulation
        self.logger.debug(
            f"Reshaping tokens for fusion: B={B}, S_new={S_new}, P_total={P_total}, C={C}"
        )
        tokens = tokens.view(B, S_new, P_total, C)

        # ============================================================
        # 1. Fuse Image Semantic Tokens (frames 0 to S-1)
        # ============================================================
        if image_k_feat is not None and image_v_feat is not None:
            # Extract semantic tokens for real image frames: (B, S, P, C)
            image_sem_tokens = tokens[:, :S, sem_start_idx : sem_start_idx + P, :]

            _, H, _, h, w, Dh = image_k_feat.shape

            # Reshape for cross attention
            image_sem_tokens = image_sem_tokens.reshape(B * S, P, C)
            image_k = image_k_feat.permute(0, 2, 1, 3, 4, 5).reshape(
                B * S, H, h * w, Dh
            )
            image_v = image_v_feat.permute(0, 2, 1, 3, 4, 5).reshape(
                B * S, H, h * w, Dh
            )

            # Build normalized 2D positions
            q_pos_2d = build_normalized_positions(patch_h, patch_w, tokens.device)
            q_pos_2d = q_pos_2d.unsqueeze(0).expand(B * S, -1, -1)
            kv_pos_2d = build_normalized_positions(h, w, tokens.device)
            kv_pos_2d = kv_pos_2d.unsqueeze(0).expand(B * S, -1, -1)

            # Cross attention
            image_sem_fused = self.image_sem_cross_attn[fuse_idx](
                q_feat=image_sem_tokens,
                k_cache=image_k,
                v_cache=image_v,
                q_pos_2d=q_pos_2d,
                kv_pos_2d=kv_pos_2d,
            )

            # Residual connection and update
            image_sem_fused = image_sem_tokens + image_sem_fused
            image_sem_fused = image_sem_fused.view(B, S, P, C)
            tokens[:, :S, sem_start_idx : sem_start_idx + P, :] = image_sem_fused

        # ============================================================
        # 2. Fuse Instruct Semantic Tokens (frame S, the dummy frame)
        # ============================================================
        if instruct_k_feat is not None and instruct_v_feat is not None:
            # Extract semantic tokens for instruct dummy frame: (B, P, C)
            instruct_sem_tokens = tokens[:, S, sem_start_idx : sem_start_idx + P, :]

            _, H, L, Dh = instruct_k_feat.shape

            # Build 1D positions for KV
            kv_pos_1d = torch.arange(L, device=tokens.device).unsqueeze(0).expand(B, -1)

            # Cross attention (Q has no position embedding)
            instruct_sem_fused = self.instruct_sem_cross_attn[fuse_idx](
                q_feat=instruct_sem_tokens,
                k_cache=instruct_k_feat,
                v_cache=instruct_v_feat,
                q_pos_2d=None,
                kv_pos_2d=None,
                kv_pos_1d=kv_pos_1d,
                attn_mask=instruct_mask,
            )

            # Residual connection and update
            instruct_sem_fused = instruct_sem_tokens + instruct_sem_fused
            tokens[:, S, sem_start_idx : sem_start_idx + P, :] = instruct_sem_fused

        # Reshape back to (B*S_new, P_total, C)
        tokens = tokens.view(B * S_new, P_total, C)

        return tokens

    def forward(
        self,
        images: torch.Tensor,
        image_k_feats: Optional[List[torch.Tensor]] = None,
        image_v_feats: Optional[List[torch.Tensor]] = None,
        instruct_k_feats: Optional[List[torch.Tensor]] = None,
        instruct_v_feats: Optional[List[torch.Tensor]] = None,
        instruct_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], int]:
        """
        Forward pass with optional VLM feature fusion.

        Args:
            images: Input images, shape (B, S, 3, H, W)
            image_k_feats: List of image K cache from VLM layers, each (B, H, S, h, w, Dh)
            image_v_feats: List of image V cache from VLM layers, each (B, H, S, h, w, Dh)
            instruct_k_feats: List of instruct K cache from VLM layers, each (B, H, L, Dh)
            instruct_v_feats: List of instruct V cache from VLM layers, each (B, H, L, Dh)
            instruct_mask: Valid mask for instruct tokens, (B, L), True=valid

        Returns:
            output_list: List of aggregated token outputs for each block
            patch_start_idx: Starting index of patch tokens (after semantic tokens)
        """
        B_orig, S_orig, _, H, W = images.shape
        tokens, pos, B, S_new, P = self.formulate_tokens(images)

        # Semantic token start index
        sem_start_idx = self.patch_start_idx
        # Patch token start index (after semantic tokens)
        patch_start_idx = self.patch_start_idx + P
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size

        # Validate fusion inputs
        enable_fusion = (
            image_k_feats is not None
            and image_v_feats is not None
            and len(image_k_feats) == self.num_fuse_layers
        )

        if enable_fusion:
            assert len(image_k_feats) == len(image_v_feats) == self.num_fuse_layers, (
                f"Number of KV features ({len(image_k_feats)}) must match fuse_layers ({self.num_fuse_layers})"
            )
            if instruct_k_feats is not None and instruct_v_feats is not None:
                assert (
                    len(instruct_k_feats)
                    == len(instruct_v_feats)
                    == self.num_fuse_layers
                ), "Number of instruct KV features must match fuse_layers"

        # Update P_total
        _, P_total, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        fuse_idx = 0
        output_list = []

        for block_num in range(self.aa_block_num):
            # Check if we should fuse at the beginning of this block
            if (
                enable_fusion
                and fuse_idx < self.num_fuse_layers
                and frame_idx == self.fuse_layers[fuse_idx]
            ):
                # IMPORTANT: Ensure tokens are in (B*S_new, P_total, C) format before fusion
                # After global attention, tokens may be in (B, S_new*P_total, C) format
                if tokens.shape != (B * S_new, P_total, C):
                    tokens = tokens.view(B, S_new, P_total, C).view(
                        B * S_new, P_total, C
                    )

                tokens = self._fuse_semantic_features(
                    tokens=tokens,
                    fuse_idx=fuse_idx,
                    sem_start_idx=sem_start_idx,
                    patch_h=patch_h,
                    patch_w=patch_w,
                    image_k_feat=image_k_feats[fuse_idx],
                    image_v_feat=image_v_feats[fuse_idx],
                    instruct_k_feat=instruct_k_feats[fuse_idx]
                    if instruct_k_feats is not None
                    else None,
                    instruct_v_feat=instruct_v_feats[fuse_idx]
                    if instruct_v_feats is not None
                    else None,
                    instruct_mask=instruct_mask,
                )
                fuse_idx += 1

            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = (
                        self._process_frame_attention(
                            tokens, B, S_new, P_total, C, frame_idx, pos=pos
                        )
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = (
                        self._process_global_attention(
                            tokens, B, S_new, P_total, C, global_idx, pos=pos
                        )
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                concat_inter = torch.cat(
                    [frame_intermediates[i], global_intermediates[i]], dim=-1
                )
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates

        return output_list, patch_start_idx
