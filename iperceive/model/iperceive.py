import contextlib
import logging
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import torch
import torch.nn as nn
from einops import rearrange
from transformers import PretrainedConfig, PreTrainedModel
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
)

from iperceive.layers.qwen_input_parser import subtract_range
from iperceive.model.semantic_vggt import SemanticVGGT


class IPerceiveConfig(PretrainedConfig):
    """Configuration class for IPerceive.

    This config stores:
    1) Qwen3-VL sub-configuration (`qwen3_config`)
    2) IPerceive architecture parameters (fuse/heads/flags)
    """

    model_type = "iperceive"

    def __init__(
        self,
        qwen3_config: Optional[Union[Dict[str, Any], PretrainedConfig]] = None,
        kv_collect_layers: Optional[List[int]] = None,
        fuse_layers: Optional[List[int]] = None,
        fuse_type: str = "cross_attn",
        image_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 1024,
        enable_camera: bool = True,
        enable_point: bool = True,
        enable_depth: bool = True,
        enable_semantic_grounding: bool = True,
        **kwargs: Any,
    ) -> None:
        if kv_collect_layers is None:
            kv_collect_layers = [8, 15, 23, 35]
        if fuse_layers is None:
            fuse_layers = [0, 5, 12, 18]

        if len(kv_collect_layers) != len(fuse_layers):
            raise ValueError(
                "kv_collect_layers and fuse_layers must have the same length. "
                f"Got {len(kv_collect_layers)} vs {len(fuse_layers)}"
            )

        if qwen3_config is None:
            qwen3_config = kwargs.pop("qwen_config", None)

        if qwen3_config is None:
            qwen3_config = {}
        elif isinstance(qwen3_config, PretrainedConfig):
            qwen3_config = qwen3_config.to_dict()
        else:
            qwen3_config = dict(qwen3_config)

        self.qwen3_config = qwen3_config
        self.kv_collect_layers = list(kv_collect_layers)
        self.fuse_layers = list(fuse_layers)
        if fuse_type != "cross_attn":
            raise ValueError("IPerceive requires cross-attention fusion.")

        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.enable_camera = enable_camera
        self.enable_point = enable_point
        self.enable_depth = enable_depth
        self.enable_semantic_grounding = enable_semantic_grounding

        if kwargs.get("enable_track") or kwargs.get("enable_semantic_mask"):
            raise ValueError(
                "The main I-Perceive model uses camera, depth, point and grounding heads."
            )
        super().__init__(**kwargs)


class KVCollector:
    """
    Collect kv cache from Qwen3VL model during forward pass.
    Note that when do multiple forward passes, the collected k,v will be appended.

    To get the k of layer i for the n-th forward pass, use:
    ```
    collector.k[i][n]
    ```

    Output dims:
    If transpose_heads=False (default):
    - k: (batch_size, seq_len, num_heads=8, head_dim=128)
    - v: (batch_size, seq_len, model_dim=1024) if split_v_heads=False
            (batch_size, seq_len, num_heads=8, head_dim=128) if split_v_heads=True

    If transpose_heads=True:
    - k: (batch_size, num_heads=8, seq_len, head_dim=128)
    - v: (batch_size, seq_len, model_dim=1024) if split_v_heads=False
            (batch_size, num_heads=8, seq_len, head_dim=128) if split_v_heads=True

    Note:
    - K is taken from k_norm output, before rope. No pos embedding (RoPE) added.
    - V is taken from v_proj output. There is no norm or RoPE on V.
    - Repeated layer indices are supported. Each requested position receives
      the same layer output, so one VLM layer can feed multiple fusion blocks.

    """

    def __init__(
        self,
        model: Qwen3VLForConditionalGeneration,
        collect_layer_indices: list = [8, 15, 23, 35],
        split_v_heads: bool = True,
        transpose_heads: bool = True,
    ) -> None:
        self.model = model
        self.split_v_heads = split_v_heads
        self.transpose_heads = transpose_heads

        base_model = model

        layers = base_model.model.language_model.layers
        if collect_layer_indices is None:
            collect_layer_indices = list(range(len(layers)))
        else:
            collect_layer_indices = list(collect_layer_indices)

        invalid_indices = sorted(
            {
                index
                for index in collect_layer_indices
                if index < 0 or index >= len(layers)
            }
        )
        if invalid_indices:
            raise ValueError(
                "collect_layer_indices contains indices outside the Qwen3-VL "
                f"layer range [0, {len(layers) - 1}]: {invalid_indices}"
            )

        layer_to_slots: Dict[int, List[int]] = {}
        for slot, layer_index in enumerate(collect_layer_indices):
            layer_to_slots.setdefault(layer_index, []).append(slot)

        self.q = [[] for _ in collect_layer_indices]
        self.k = [[] for _ in collect_layer_indices]
        self.v = [[] for _ in collect_layer_indices]
        self._hooks = []

        # Get head config for reshaping V
        config = base_model.config.text_config
        self.num_heads = config.num_key_value_heads
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )

        for i, layer in enumerate(layers):
            slots = layer_to_slots.get(i)
            if slots is None:
                continue
            slots = tuple(slots)

            def q_hook(m, inp, out, slots=slots):
                if self.transpose_heads:
                    out = out.transpose(1, 2).contiguous()
                for slot in slots:
                    self.q[slot].append(out)

            self._hooks.append(layer.self_attn.q_norm.register_forward_hook(q_hook))

            def k_hook(m, inp, out, slots=slots):
                if self.transpose_heads:
                    out = out.transpose(1, 2).contiguous()
                for slot in slots:
                    self.k[slot].append(out)

            self._hooks.append(layer.self_attn.k_norm.register_forward_hook(k_hook))

            if self.split_v_heads:
                # Reshape V to (batch, seq, num_heads, head_dim)
                def v_hook(m, inp, out, slots=slots):
                    # out shape: (batch, seq, hidden_size)
                    batch, seq, _ = out.shape
                    v_reshaped = out.view(batch, seq, self.num_heads, self.head_dim)
                    if self.transpose_heads:
                        v_reshaped = v_reshaped.transpose(1, 2).contiguous()
                    for slot in slots:
                        self.v[slot].append(v_reshaped)

                self._hooks.append(layer.self_attn.v_proj.register_forward_hook(v_hook))
            else:

                def v_hook(m, inp, out, slots=slots):
                    for slot in slots:
                        self.v[slot].append(out)

                self._hooks.append(layer.self_attn.v_proj.register_forward_hook(v_hook))

    def clear(self):
        for i in range(len(self.q)):
            self.q[i].clear()
            self.k[i].clear()
            self.v[i].clear()

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class IPerceive(PreTrainedModel):
    """Fuse Qwen3-VL features with multi-view geometry to predict a target camera."""

    config_class = IPerceiveConfig

    # Prevent PreTrainedModel from splitting these modules across devices
    _no_split_modules = ["SemanticVGGT", "Qwen3VLForConditionalGeneration"]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """Load model parameters and align the geometry buffers to their dtype."""
        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["dtype"] = "auto"
        loaded = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        # ``from_pretrained`` casts *parameters* to the requested dtype but
        # leaves non-persistent buffers (e.g. the ImageNet normalization
        # statistics in the VGGT aggregator) at their initialization dtype
        # (fp32). Re-applying ``.to(dtype)`` here aligns those buffers with
        # the parameter dtype so that user-facing inference does not hit
        # spurious "Input type (float) and bias type (BFloat16) should be the
        # same" errors at the first conv inside VGGT.
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        param_dtype = next(model.parameters()).dtype
        model.to(param_dtype)
        return loaded

    def __init__(
        self,
        config: IPerceiveConfig,
    ) -> None:
        """
        Initialize IPerceive model.

        Args:
            config: IPerceiveConfig that defines backbone architecture and fusion setup
        """
        super().__init__(config)
        self.logger = logging.getLogger(__name__)

        qwen_cfg = Qwen3VLConfig.from_dict(self.config.qwen3_config)
        self.qwen = Qwen3VLForConditionalGeneration(qwen_cfg)
        self.vggt = SemanticVGGT(
            img_size=self.config.image_size,
            patch_size=self.config.patch_size,
            embed_dim=self.config.embed_dim,
            enable_camera=self.config.enable_camera,
            enable_point=self.config.enable_point,
            enable_depth=self.config.enable_depth,
            enable_semantic_grounding=self.config.enable_semantic_grounding,
            fuse_layers=self.config.fuse_layers,
            logger=self.logger,
        )

        self.kv_collect_layers = list(self.config.kv_collect_layers)

        # Create KV collector with hooks
        self._init_kv_collector()

        self.logger.info(
            f"IPerceive initialized with KV collection at layers: {self.kv_collect_layers}"
        )

    def _init_kv_collector(self) -> None:
        """(Re-)create KV collector hooks on the Qwen3-VL model."""
        if hasattr(self, "kv_collector"):
            self.kv_collector.remove()
        self.kv_collector = KVCollector(
            model=self.qwen,
            collect_layer_indices=self.kv_collect_layers,
            split_v_heads=True,
            transpose_heads=True,
        )

    def _init_weights(self, module: nn.Module) -> None:
        """No-op: sub-models (Qwen3-VL, SemanticVGGT) handle their own init."""
        pass

    def __del__(self):
        """Clean up hooks when model is deleted."""
        if hasattr(self, "kv_collector"):
            self.kv_collector.remove()

    def _extract_kv_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        vision_ranges: List[List[Tuple[int, int]]],
        instruction_ranges: List[List[Tuple[int, int]]],
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> Tuple[
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        List[torch.Tensor],
        List[torch.Tensor],
        torch.Tensor,
    ]:
        """
        Run Qwen3-VL forward pass and extract KV features using QwenInputParser.

        Args:
            input_ids: Input token IDs (B, L)
            attention_mask: Attention mask (B, L)
            pixel_values: Processed image pixels from Qwen3VL processor
            image_grid_thw: Image grid info (temporal, height, width) for each image

        Returns:
            image_k_feats: List of image K features, each (B, H, S, h, w, Dh)
            image_v_feats: List of image V features, each (B, H, S, h, w, Dh)
            instruct_k_feats: List of instruction K features, each (B, H, L_text, Dh)
            instruct_v_feats: List of instruction V features, each (B, H, L_text, Dh)
            instruct_mask: Valid mask for instruction tokens (B, L_text)

        Note:
            - Image features are extracted from vision token ranges
            - Instruction features are the second-to-last text segment (before final response)
            - Qwen3-VL divides image grid by 2 in its language model
        """
        # Clear previous KV cache
        self.kv_collector.clear()

        input_ids.shape[0]

        # Forward pass through Qwen3-VL (hooks will collect KV)
        _ = self.qwen(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

        # vision_ranges and instruction_ranges should be prepared by IPerceiveProcessor.

        # Validate batch consistency: all items must have same number of images
        num_images_per_batch = [len(vr) for vr in vision_ranges]
        if len(set(num_images_per_batch)) > 1:
            raise ValueError(
                f"All batch items must have the same number of images. "
                f"Got: {num_images_per_batch}"
            )
        num_images = num_images_per_batch[0] if num_images_per_batch else 0

        # Get image grid dimensions
        # Qwen3-VL divides the image grid by 2 in its language model
        if image_grid_thw is not None and num_images > 0:
            # image_grid_thw: (num_images_total, 3) with (t, h, w) for each image
            h = (image_grid_thw[0][-2] / 2).int().item()
            w = (image_grid_thw[0][-1] / 2).int().item()
        else:
            h, w = 1, 1

        # Extract features using subtract_range
        image_k_feats = []
        image_v_feats = []
        instruct_k_feats = []
        instruct_v_feats = []

        for layer_idx in range(len(self.kv_collect_layers)):
            # Get KV from collector (should have exactly 1 forward pass)
            k = self.kv_collector.k[layer_idx][0]  # (B, H, L_total, Dh)
            v = self.kv_collector.v[layer_idx][0]  # (B, H, L_total, Dh)

            # Extract image features
            if num_images > 0:
                # subtract_range expects (B, ..., seq, dim) format
                # k, v are (B, H, L, Dh), treat H as middle dimension
                img_k_list, _ = subtract_range(
                    k, vision_ranges, repeat_mask=False, padding_feat=False
                )
                img_v_list, _ = subtract_range(
                    v, vision_ranges, repeat_mask=False, padding_feat=False
                )

                if isinstance(img_k_list, torch.Tensor) or isinstance(
                    img_v_list, torch.Tensor
                ):
                    raise RuntimeError(
                        "Expected list outputs from subtract_range with padding_feat=False"
                    )

                # Each item in img_k_list is (H, total_img_tokens, Dh)
                # Reshape to (H, S, h, w, Dh) then stack to (B, H, S, h, w, Dh)
                img_k_grid = rearrange(
                    torch.stack(img_k_list), "b h (s H W) d -> b h s H W d", H=h, W=w
                )
                img_v_grid = rearrange(
                    torch.stack(img_v_list), "b h (s H W) d -> b h s H W d", H=h, W=w
                )

                image_k_feats.append(img_k_grid)
                image_v_feats.append(img_v_grid)

            # Extract instruction features (with padding for batch)
            ins_k, ins_k_mask = subtract_range(
                k, instruction_ranges, repeat_mask=False, padding_feat=True
            )
            ins_v, ins_v_mask = subtract_range(
                v, instruction_ranges, repeat_mask=False, padding_feat=True
            )

            instruct_k_feats.append(ins_k)  # (B, H, L_text, Dh)
            instruct_v_feats.append(ins_v)  # (B, H, L_text, Dh)

        # Get instruction mask from the last layer (all layers have same mask)
        _, instruct_mask = subtract_range(
            self.kv_collector.k[0][0],
            instruction_ranges,
            repeat_mask=False,
            padding_feat=True,
        )
        if not isinstance(instruct_mask, torch.Tensor):
            raise RuntimeError(
                "Expected tensor instruct_mask from subtract_range with padding_feat=True"
            )
        # instruct_mask is (B, L_text)

        # Clear collector for next forward
        self.kv_collector.clear()

        # Note: KV features are returned in the dtype produced by Qwen3-VL
        # (bf16 under autocast or when the model is stored in bf16). The VGGT
        # fusion path will operate in the same dtype; any per-head precision
        # control should be done by wrapping the desired sub-block in an
        # explicit autocast context, not by silently upcasting here.
        if num_images == 0:
            image_k_feats = None
            image_v_feats = None
        instruct_k_feats = cast(List[torch.Tensor], instruct_k_feats)
        instruct_v_feats = cast(List[torch.Tensor], instruct_v_feats)

        return (
            image_k_feats,
            image_v_feats,
            instruct_k_feats,
            instruct_v_feats,
            instruct_mask,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        vision_ranges: Optional[List[List[Tuple[int, int]]]] = None,
        instruction_ranges: Optional[List[List[Tuple[int, int]]]] = None,
        vggt_images: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Predict camera, depth, point and grounding outputs from processor inputs."""
        # --- Validate required fields ---
        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask are required.")

        if vision_ranges is None or instruction_ranges is None:
            raise ValueError(
                "vision_ranges and instruction_ranges are required. "
                "Please use IPerceiveProcessor to prepare model inputs."
            )

        if vggt_images is None:
            raise ValueError("vggt_images is required.")

        vision_ranges = cast(List[List[Tuple[int, int]]], vision_ranges)
        instruction_ranges = cast(List[List[Tuple[int, int]]], instruction_ranges)

        # Determine the model's storage dtype from the VGGT trunk so we can
        # (1) cast floating-point image inputs to match it and (2) optionally
        # enable an autocast context. This makes ``model(**inputs)`` "just
        # work" for inference users without any manual ``torch.autocast``
        # wrapping or manual input casting.
        model_dtype = next(self.vggt.parameters()).dtype
        if vggt_images.dtype != model_dtype and vggt_images.is_floating_point():
            vggt_images = vggt_images.to(model_dtype)
        if (
            pixel_values is not None
            and pixel_values.is_floating_point()
            and pixel_values.dtype != model_dtype
        ):
            pixel_values = pixel_values.to(model_dtype)

        # When the model itself is stored in a low-precision dtype (typical
        # inference setup: bf16 weights from a HF release), we enable an
        # autocast context that matches the parameter dtype. This keeps
        # internal ops (RoPE cos/sin tables, normalization buffers, etc.) from
        # silently upcasting intermediate tensors to fp32 and triggering dtype
        # mismatches like "Input type (float) and bias type (BFloat16) should
        # be the same".
        if model_dtype in (torch.float16, torch.bfloat16) and vggt_images.is_cuda:
            autocast_ctx = torch.autocast(device_type="cuda", dtype=model_dtype)
        else:
            autocast_ctx = contextlib.nullcontext()

        with autocast_ctx:
            return self._forward_impl(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                vision_ranges=vision_ranges,
                instruction_ranges=instruction_ranges,
                vggt_images=vggt_images,
            )

    def _forward_impl(
        self,
        *,
        input_ids,
        attention_mask,
        pixel_values,
        image_grid_thw,
        vision_ranges,
        instruction_ranges,
        vggt_images,
    ):
        try:
            # Step 1: Extract KV features from Qwen3-VL
            (
                image_k_feats,
                image_v_feats,
                instruct_k_feats,
                instruct_v_feats,
                instruct_mask,
            ) = self._extract_kv_features(
                input_ids=input_ids,
                attention_mask=attention_mask,
                vision_ranges=vision_ranges,
                instruction_ranges=instruction_ranges,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

            # Step 2: Run SemanticVGGT with fused features
            predictions = self.vggt(
                images=vggt_images,
                image_k_feats=image_k_feats,
                image_v_feats=image_v_feats,
                instruct_k_feats=instruct_k_feats,
                instruct_v_feats=instruct_v_feats,
                instruct_mask=instruct_mask,
            )

            return predictions

        finally:
            # Ensure KV collector is cleared even if forward fails
            self.kv_collector.clear()
