# Portions adapted from VGGT, Copyright (c) Meta Platforms, Inc. and affiliates.
# See licenses/VGGT.txt.
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from vggt.heads.dpt_head import custom_interpolate
from vggt.models.vggt import CameraHead, DPTHead

from iperceive.model.vggt_aggregator import SemanticFuseAggregator


def soft_argmax_2d(
    heatmap: torch.Tensor,  # (B, S, 1, H, W)
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Extract 2D coordinates from heatmap using soft-argmax.

    Args:
        heatmap: Input heatmap, shape (B, S, 1, H, W)
        temperature: Softmax temperature (lower = sharper)

    Returns:
        coords: Extracted coordinates normalized to [0, 1], shape (B, S, 2)
    """
    B, S, _, H, W = heatmap.shape
    device = heatmap.device
    dtype = heatmap.dtype

    # Flatten spatial dimensions
    heatmap_flat = heatmap.view(B, S, H * W)  # (B, S, H*W)

    # Apply softmax
    weights = F.softmax(heatmap_flat / temperature, dim=-1)  # (B, S, H*W)

    # Create coordinate grids
    y_grid = torch.arange(H, device=device, dtype=dtype) / H
    x_grid = torch.arange(W, device=device, dtype=dtype) / W
    yy, xx = torch.meshgrid(y_grid, x_grid, indexing="ij")

    xx_flat = xx.reshape(-1)  # (H*W,)
    yy_flat = yy.reshape(-1)  # (H*W,)

    # Weighted sum
    coord_x = (weights * xx_flat.view(1, 1, -1)).sum(dim=-1)  # (B, S)
    coord_y = (weights * yy_flat.view(1, 1, -1)).sum(dim=-1)  # (B, S)

    coords = torch.stack([coord_x, coord_y], dim=-1)  # (B, S, 2)

    return coords


# ============================================================
# DPTGroundingHead: DPT Head with Integrated Visibility Prediction
# ============================================================


class DPTGroundingHead(DPTHead):
    """
    DPT Head extended with visibility prediction.

    This head predicts both a dense heatmap (for grounding) and a per-frame
    visibility scalar. The visibility is predicted from the fused features
    after scratch_forward, using global average pooling.

    This design ensures visibility prediction uses the same rich multi-scale
    features as the heatmap, rather than relying on separate token representations.

    Architecture:
        aggregated_tokens → DPT fusion → fused_features (256, H, W)
                                             ↓
                           ┌─────────────────┴─────────────────┐
                           ↓                                   ↓
                 output_conv → heatmap (H×W)      global_pool → visibility (scalar)

    Args:
        visibility_features (int): Hidden dimension for visibility MLP. Default: 128.
        Other args are inherited from DPTHead.
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 2,  # [heatmap, confidence]
        activation: str = "sigmoid",
        conf_activation: str = "expp1",
        features: int = 256,
        out_channels: list = [256, 512, 1024, 1024],
        intermediate_layer_idx: list = [4, 11, 17, 23],
        pos_embed: bool = True,
        down_ratio: int = 1,
        visibility_features: int = 128,
    ) -> None:
        # Initialize parent DPTHead (feature_only=False to get normal output path)
        super().__init__(
            dim_in=dim_in,
            patch_size=patch_size,
            output_dim=output_dim,
            activation=activation,
            conf_activation=conf_activation,
            features=features,
            out_channels=out_channels,
            intermediate_layer_idx=intermediate_layer_idx,
            pos_embed=pos_embed,
            feature_only=False,  # We need the full output path
            down_ratio=down_ratio,
        )

        # Visibility head: operates on fused features after scratch_forward
        # When feature_only=False, scratch.output_conv1 outputs features//2 channels
        # Features shape: (B*S, features//2, H', W') where features=256 by default
        fused_channels = features // 2  # 128 by default
        self.visibility_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B*S, fused_channels, 1, 1)
            nn.Flatten(),  # (B*S, fused_channels)
            nn.Linear(fused_channels, visibility_features),
            nn.GELU(),
            nn.Linear(visibility_features, 1),  # (B*S, 1) visibility logit
        )

    def _forward_impl(
        self,
        aggregated_tokens_list,
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: Optional[int] = None,
        frames_end_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning heatmap, confidence, and visibility.

        Returns:
            Tuple of (heatmap, confidence, visibility):
            - heatmap: (B, S, 1, H, W) in [0, 1]
            - confidence: (B, S, 1, H, W)
            - visibility: (B, S) logits
        """
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = []
        dpt_idx = 0

        for layer_idx in self.intermediate_layer_idx:
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]

            x = x.reshape(B * S, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[dpt_idx](x)

            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)

            out.append(x)
            dpt_idx += 1

        # Fuse features from multiple layers
        fused_features = self.scratch_forward(out)  # (B*S, features, H', W')

        # ============================================================
        # Visibility prediction from fused features (global pooling)
        # ============================================================
        visibility = self.visibility_head(fused_features)  # (B*S, 1)
        visibility = visibility.view(B, S)  # (B, S)

        # ============================================================
        # Heatmap prediction (continue standard DPT path)
        # ============================================================
        # Interpolate to target resolution
        out_features = custom_interpolate(
            fused_features,
            (
                int(patch_h * self.patch_size / self.down_ratio),
                int(patch_w * self.patch_size / self.down_ratio),
            ),
            mode="bilinear",
            align_corners=True,
        )

        if self.pos_embed:
            out_features = self._apply_pos_embed(out_features, W, H)

        out_features = self.scratch.output_conv2(out_features)

        # Use activate_head from parent (imported via DPTHead)
        from vggt.heads.head_act import activate_head

        preds, conf = activate_head(
            out_features,
            activation=self.activation,
            conf_activation=self.conf_activation,
        )

        preds = preds.view(B, S, *preds.shape[1:])
        conf = conf.view(B, S, *conf.shape[1:])

        return preds, conf, visibility

    def forward(
        self,
        aggregated_tokens_list,
        images: torch.Tensor,
        patch_start_idx: int,
        frames_chunk_size: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with optional frame chunking.

        Returns:
            Tuple of (heatmap, confidence, visibility):
            - heatmap: (B, S, 1, H, W)
            - confidence: (B, S, 1, H, W)
            - visibility: (B, S) logits
        """
        B, S, _, H, W = images.shape

        if frames_chunk_size is None or frames_chunk_size >= S:
            return self._forward_impl(aggregated_tokens_list, images, patch_start_idx)

        assert frames_chunk_size > 0

        all_preds = []
        all_conf = []
        all_vis = []

        for frames_start_idx in range(0, S, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, S)

            chunk_preds, chunk_conf, chunk_vis = self._forward_impl(
                aggregated_tokens_list,
                images,
                patch_start_idx,
                frames_start_idx,
                frames_end_idx,
            )
            all_preds.append(chunk_preds)
            all_conf.append(chunk_conf)
            all_vis.append(chunk_vis)

        return (
            torch.cat(all_preds, dim=1),
            torch.cat(all_conf, dim=1),
            torch.cat(all_vis, dim=1),
        )


class SemanticVGGT(nn.Module):
    """Multi-view geometry network with semantic fusion and a grounding head."""

    def __init__(
        self,
        # Original VGGT params
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 1024,
        enable_camera: bool = True,
        enable_point: bool = True,
        enable_depth: bool = True,
        # Semantic task params
        enable_semantic_grounding: bool = True,  # Point grounding head
        # Semantic fusion layer configuration
        fuse_layers: List[int] = [
            0,
            5,
            12,
            18,
        ],  # VGGT layers to fuse VLM features into
        logger: logging.Logger = logging.getLogger(__name__),
    ) -> None:
        """
        Args:
            img_size: Input image size
            patch_size: Patch size for vision transformer
            embed_dim: Embedding dimension
            enable_camera: Whether to enable camera pose head
            enable_point: Whether to enable 3D point head
            enable_depth: Whether to enable depth head
            enable_semantic_grounding: Whether to enable semantic grounding head (point localization)
            fuse_layers: VGGT layer indices where VLM features are fused
            logger: Logger instance
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.logger = logger
        self.enable_semantic_grounding = enable_semantic_grounding

        # Aggregator with semantic fusion
        self.aggregator = SemanticFuseAggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            fuse_layers=fuse_layers,
            logger=logger,
        )

        # Original VGGT heads
        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.point_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                output_dim=4,
                activation="inv_log",
                conf_activation="expp1",
            )
            if enable_point
            else None
        )
        self.depth_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                output_dim=2,
                activation="exp",
                conf_activation="expp1",
            )
            if enable_depth
            else None
        )
        # Semantic Grounding Head (Auxiliary Task - Point Localization)
        # Uses DPTGroundingHead for combined heatmap + visibility prediction
        if enable_semantic_grounding:
            self.grounding_head = DPTGroundingHead(
                dim_in=2 * embed_dim,
                patch_size=patch_size,
                output_dim=2,  # [heatmap, confidence]
                activation="sigmoid",  # Heatmap in [0, 1]
                conf_activation="expp1",
                visibility_features=128,
            )
        else:
            self.grounding_head = None

    def forward(
        self,
        images: torch.Tensor,
        image_k_feats: Optional[List[torch.Tensor]] = None,
        image_v_feats: Optional[List[torch.Tensor]] = None,
        instruct_k_feats: Optional[List[torch.Tensor]] = None,
        instruct_v_feats: Optional[List[torch.Tensor]] = None,
        instruct_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of SemanticVGGT.

        Args:
            images: Input images, shape (B, S, 3, H, W) or (S, 3, H, W)
            image_k_feats: List of image K cache from VLM layers
            image_v_feats: List of image V cache from VLM layers
            instruct_k_feats: List of instruct K cache from VLM layers
            instruct_v_feats: List of instruct V cache from VLM layers
            instruct_mask: Valid mask for instruct tokens

        Returns:
            Dictionary containing predictions from various heads:
            - pose_enc: Camera pose encoding
            - depth, depth_conf: Depth prediction and confidence
            - world_points, world_points_conf: 3D points and confidence
            - grounding_heatmap: Semantic grounding heatmap (B, S, 1, H, W)
            - grounding_heatmap_conf: Heatmap confidence (B, S, 1, H, W)
            - grounding_visibility: Per-frame visibility logits (B, S)
        """
        # Add batch dimension if needed
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        # Run aggregator
        aggregated_tokens_list, patch_start_idx = self.aggregator(
            images=images,
            image_k_feats=image_k_feats,
            image_v_feats=image_v_feats,
            instruct_k_feats=instruct_k_feats,
            instruct_v_feats=instruct_v_feats,
            instruct_mask=instruct_mask,
        )

        # ============================================================
        # Append dummy image to match aggregated tokens sequence length
        # ============================================================
        # The aggregator adds a dummy instruction frame, making S_new = S + 1
        # But DPT heads use images.shape to determine B, S, H, W
        # We append a zero dummy image so heads can process all S_new frames
        # Note: The heads only use images for shape info, not pixel values
        B, S, C_img, H, W = images.shape
        dummy_image = torch.zeros(
            B, 1, C_img, H, W, device=images.device, dtype=images.dtype
        )
        images_with_dummy = torch.cat([images, dummy_image], dim=1)  # (B, S+1, 3, H, W)

        predictions = {}

        if self.camera_head is not None:
            pose_enc_list = self.camera_head(aggregated_tokens_list)
            predictions["pose_enc"] = pose_enc_list[-1]
            predictions["pose_enc_list"] = pose_enc_list

        if self.depth_head is not None:
            depth, depth_conf = self.depth_head(
                aggregated_tokens_list,
                images=images_with_dummy,
                patch_start_idx=patch_start_idx,
            )
            predictions["depth"] = depth
            predictions["depth_conf"] = depth_conf

        if self.point_head is not None:
            pts3d, pts3d_conf = self.point_head(
                aggregated_tokens_list,
                images=images_with_dummy,
                patch_start_idx=patch_start_idx,
            )
            predictions["world_points"] = pts3d
            predictions["world_points_conf"] = pts3d_conf

        # Semantic Grounding Head (Auxiliary Task)
        if self.grounding_head is not None:
            # DPTGroundingHead returns (heatmap, confidence, visibility) in one forward pass
            grounding_heatmap, grounding_heatmap_conf, grounding_visibility = (
                self.grounding_head(
                    aggregated_tokens_list,
                    images=images_with_dummy,
                    patch_start_idx=patch_start_idx,
                )
            )
            predictions["grounding_heatmap"] = grounding_heatmap
            predictions["grounding_heatmap_conf"] = grounding_heatmap_conf
            predictions["grounding_visibility"] = grounding_visibility

            # Also extract predicted coordinates via soft-argmax for convenience
            if not self.training:
                # grounding_heatmap is (B, S, H, W, 1) from DPTHead
                # soft_argmax_2d expects (B, S, 1, H, W)
                heatmap_permuted = grounding_heatmap.permute(
                    0, 1, 4, 2, 3
                )  # (B, S, 1, H, W)
                pred_coords = soft_argmax_2d(heatmap_permuted)  # (B, S, 2)
                predictions["grounding_coords"] = pred_coords

        if not self.training:
            predictions["images"] = images

        return predictions
