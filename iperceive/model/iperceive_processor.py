from __future__ import annotations

import json
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_transforms import resize, to_channel_dimension_format
from transformers.image_utils import ImageInput, make_list_of_images
from transformers.models.qwen3_vl import Qwen3VLProcessor
from transformers.processing_utils import ProcessorMixin

from iperceive.layers.qwen_input_parser import QwenInputParser

# A single point instruction: (x, y) where 0 <= x, y <= 1000, or ``None``
# meaning "no point instruction for this sample".
PointInstruction = Optional[Tuple[int, int]]


class IPerceiveProcessor(ProcessorMixin):
    """Processor for IPerceive model inputs.

    Responsibilities:
    1) Build Qwen3-VL tokenized inputs (with optional point instruction)
    2) Parse token ranges (vision + instruction) needed by IPerceive forward
    3) Build VGGT image tensor inputs with aspect-ratio-consistent resizing

    Two resolution modes are supported:

    * **Variable resolution** (``vlm_image_width=None``): Qwen3-VL receives
      images at their native resolution and the VGGT branch follows the
      Qwen3-VL grid aspect ratio. This mirrors the Qwen3-VL default behavior.
    * **Fixed resolution** (``vlm_image_width`` set, default 1024 with
      ``vlm_patch_size=16`` and ``force_square=True``): every input image is
      pre-resized to a deterministic shape so that the VLM token grid is the
      same for every sample and batch. When ``force_square`` is also true,
      images are first center-cropped to a square. The VGGT branch then also
      uses a square target size (``vggt_image_width`` x ``vggt_image_width``).

    Instruction format
    ------------------
    Users always pass a plain language string as ``text``. The processor
    always wraps that text into a JSON dictionary so that the prompt schema
    seen by the model is identical regardless of whether a coord is given::

        {                                       {
          "instruction": "<user text>",           "instruction": "<user text>",
          "point": [x, y]             }
        }

    The ``point`` key is only present when a non-``None`` point
    instruction is supplied for that sample.
    """

    attributes = ["qwen3_processor"]
    qwen3_processor_class = "Qwen3VLProcessor"

    def __init__(
        self,
        qwen3_processor: Qwen3VLProcessor,
        vggt_image_width: int = 518,  # default 518
        vggt_patch_size: int = 14,  # default 14
        vlm_image_width: Optional[int] = 1024,
        vlm_patch_size: int = 16,
        force_square: bool = True,
        **kwargs,
    ):
        super().__init__(qwen3_processor=qwen3_processor, **kwargs)

        if vggt_image_width % vggt_patch_size != 0:
            raise ValueError(
                f"vggt_image_width ({vggt_image_width}) must be a multiple of "
                f"vggt_patch_size ({vggt_patch_size}). "
                f"Nearest valid values: "
                f"{(vggt_image_width // vggt_patch_size) * vggt_patch_size} or "
                f"{((vggt_image_width // vggt_patch_size) + 1) * vggt_patch_size}."
            )

        self.vggt_image_width = vggt_image_width
        self.vggt_patch_size = vggt_patch_size
        self.vlm_image_width = vlm_image_width
        self.vlm_patch_size = vlm_patch_size
        self.force_square = force_square
        self.sys_prompt = None

        # Read Qwen3-VL image processor config for grid/patch alignment
        qwen3_ip = getattr(self.qwen3_processor, "image_processor", None)
        self._qwen3_patch_size = getattr(qwen3_ip, "patch_size", 16) if qwen3_ip else 16
        self._qwen3_merge_size = getattr(qwen3_ip, "merge_size", 2) if qwen3_ip else 2

        # Validate vlm_image_width is aligned with the Qwen3-VL token grid unit
        # (patch_size * merge_size). Only enforced in fixed-resolution mode.
        if vlm_image_width is not None:
            unit = vlm_patch_size * self._qwen3_merge_size
            if vlm_image_width % unit != 0:
                raise ValueError(
                    f"vlm_image_width ({vlm_image_width}) must be a multiple of "
                    f"vlm_patch_size * merge_size ({vlm_patch_size} * "
                    f"{self._qwen3_merge_size} = {unit}). "
                    f"Nearest valid values: {(vlm_image_width // unit) * unit} or "
                    f"{((vlm_image_width // unit) + 1) * unit}."
                )

        tokenizer = getattr(self.qwen3_processor, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("qwen3_processor must expose a tokenizer")
        self.input_parser = QwenInputParser(tokenizer)

    def set_sys_prompt(self, prompt_str: str):
        self.sys_prompt = prompt_str

    def remove_sys_prompt(self):
        self.sys_prompt = None

    # -- prompt construction -------------------------------------------------

    @staticmethod
    def _coerce_point(item: Any) -> PointInstruction:
        """Coerce a single entry to ``(x, y)`` ints, or ``None`` on bad input.

        Out-of-range coords or malformed entries emit a warning and are
        treated as ``None`` rather than raising.
        """
        if item is None:
            return None
        try:
            arr = np.asarray(item).reshape(-1)
        except Exception:
            warnings.warn(
                f"target_2d_coord entry {item!r} is not array-like; treating as None.",
                stacklevel=4,
            )
            return None
        if arr.size != 2:
            warnings.warn(
                f"target_2d_coord entry {item!r} does not have exactly 2 "
                f"values; treating as None.",
                stacklevel=4,
            )
            return None
        try:
            x, y = int(arr[0]), int(arr[1])
        except (TypeError, ValueError):
            warnings.warn(
                f"target_2d_coord entry {item!r} is not coercible to ints; "
                f"treating as None.",
                stacklevel=4,
            )
            return None
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            warnings.warn(
                f"target_2d_coord=({x}, {y}) lies outside [0, 1000]; treating as None.",
                stacklevel=4,
            )
            return None
        return (x, y)

    @classmethod
    def _normalize_target_coords(
        cls,
        target_2d_coord: Any,
        bsz: int,
    ) -> List[PointInstruction]:
        """Normalize ``target_2d_coord`` to a per-sample list of (x, y)/None.

        Accepts:
          * ``None``                                       -> all-None list
          * a single 2-element coord (tuple/list/np.ndarray of shape (2,))
            -> broadcast to all samples
          * a length-``bsz`` sequence / 2D array of shape ``(bsz, 2)`` whose
            entries may individually be ``None`` or a 2-element coord

        Out-of-range or malformed entries emit a warning and become ``None``.
        Disambiguation when ``bsz == 2``: the per-sample interpretation is
        preferred whenever any entry is ``None`` or itself array-like.
        """
        if target_2d_coord is None:
            return [None] * bsz

        # numpy / torch array shortcuts.
        if isinstance(target_2d_coord, torch.Tensor):
            return cls._normalize_target_coords(
                target_2d_coord.detach().cpu().numpy(), bsz
            )
        if isinstance(target_2d_coord, np.ndarray):
            if target_2d_coord.ndim == 1 and target_2d_coord.size == 2:
                return [cls._coerce_point(target_2d_coord)] * bsz
            if target_2d_coord.ndim == 2 and target_2d_coord.shape == (bsz, 2):
                return [cls._coerce_point(target_2d_coord[i]) for i in range(bsz)]
            raise ValueError(
                f"target_2d_coord array shape {target_2d_coord.shape} is "
                f"incompatible with batch size {bsz}; expected (2,) or "
                f"({bsz}, 2)."
            )

        if isinstance(target_2d_coord, (list, tuple)):
            looks_like_single_coord = len(target_2d_coord) == 2 and all(
                isinstance(v, (int, float, np.integer, np.floating))
                for v in target_2d_coord
            )
            # bsz == 2 + scalar pair is ambiguous; treat as broadcast unless
            # the pair has any non-scalar / None entry handled by per-sample.
            if looks_like_single_coord:
                return [cls._coerce_point(target_2d_coord)] * bsz

            if len(target_2d_coord) != bsz:
                raise ValueError(
                    f"target_2d_coord length ({len(target_2d_coord)}) must "
                    f"match batch size ({bsz})."
                )
            return [cls._coerce_point(item) for item in target_2d_coord]

        raise TypeError(
            "target_2d_coord must be None, a 2-element coord, a length-B "
            "sequence of coords/None, or a numpy/torch array of shape (2,) "
            f"or (B, 2); got {type(target_2d_coord)!r}."
        )

    @staticmethod
    def _format_instruction(text: str, point: PointInstruction) -> str:
        """Wrap ``text`` in a JSON dict; include ``target_2d_coord`` iff given.

        The model always sees a JSON object, so the prompt schema is identical
        regardless of whether a point was supplied.
        """
        payload: Dict[str, Any] = {"instruction": text}
        if point is not None:
            payload["point"] = [point[0], point[1]]
        return json.dumps(payload, indent=2)

    # -- image preprocessing -------------------------------------------------

    def _compute_vggt_size(self, image_grid_thw: torch.Tensor) -> Tuple[int, int]:
        """Compute VGGT target (H, W) from Qwen3-VL grid, aligned to vggt_patch_size.

        When ``force_square`` is enabled, returns
        ``(vggt_image_width, vggt_image_width)`` regardless of the grid.

        Otherwise the aspect ratio is derived from the first image's grid
        entry in ``image_grid_thw``. The target width is fixed at
        ``vggt_image_width``, and the height is rounded to the nearest
        multiple of ``vggt_patch_size``. This introduces at most
        +-0.5 * vggt_patch_size pixels of height error, which is handled by a
        center crop (no stretching).
        """
        if self.force_square:
            return (self.vggt_image_width, self.vggt_image_width)

        _, gh, gw = image_grid_thw[0].tolist()
        aspect_ratio = float(gw) / float(gh)  # width / height

        W = self.vggt_image_width
        H_raw = W / aspect_ratio
        H = round(H_raw / self.vggt_patch_size) * self.vggt_patch_size
        H = max(H, self.vggt_patch_size)  # at least one patch row

        if H > W:
            warnings.warn(
                f"VGGT image height ({H}) > width ({W}). "
                f"DINOv2-based models may perform suboptimally with "
                f"portrait-oriented inputs.",
                stacklevel=3,
            )

        return (int(H), int(W))

    def _preprocess_vlm_images(self, images: List[Image.Image]) -> List[Image.Image]:
        """Pre-resize/crop images for the VLM (Qwen3-VL) branch.

        When ``vlm_image_width`` is set, every input image is resized so that
        Qwen3-VL receives a deterministic, batch-uniform resolution. When
        ``force_square`` is also set, each image is first center-cropped to a
        square before resizing to ``(vlm_image_width, vlm_image_width)``.
        """
        if self.vlm_image_width is None:
            return images

        unit = self.vlm_patch_size * self._qwen3_merge_size
        out: List[Image.Image] = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            if img.mode != "RGB":
                img = img.convert("RGB")

            if self.force_square:
                w, h = img.size
                s = min(w, h)
                left = (w - s) // 2
                top = (h - s) // 2
                img = img.crop((left, top, left + s, top + s))
                target_w = target_h = self.vlm_image_width
            else:
                # Preserve aspect ratio; snap shape to ``unit`` grid such that
                # total pixel count approximately matches the square reference.
                w, h = img.size
                ref_pixels = self.vlm_image_width * self.vlm_image_width
                scale = (ref_pixels / float(w * h)) ** 0.5
                new_w = max(unit, int(round(w * scale / unit)) * unit)
                new_h = max(unit, int(round(h * scale / unit)) * unit)
                target_w, target_h = new_w, new_h

            img = img.resize((target_w, target_h), Image.BICUBIC)
            out.append(img)
        return out

    def _process_vggt_images(
        self, images: List[Image.Image], target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Process images for VGGT: center-crop to target aspect ratio, then resize.

        To avoid image distortion from aspect ratio changes caused by
        ``vggt_patch_size`` alignment, this method first center-crops each image
        to match the target aspect ratio, then resizes to the exact target size.
        """
        if not images:
            return torch.empty((0, 3, target_size[0], target_size[1]))

        target_h, target_w = target_size
        target_ar = target_w / target_h  # width / height

        processed_images = []
        for img in images:
            arr = np.array(img)
            h, w = arr.shape[:2]
            img_ar = w / h

            # Center crop to match target aspect ratio (avoids stretching)
            if img_ar > target_ar + 1e-6:
                # Image is wider than target -> crop width
                new_w = min(int(round(h * target_ar)), w)
                offset = (w - new_w) // 2
                arr = arr[:, offset : offset + new_w]
            elif img_ar < target_ar - 1e-6:
                # Image is taller than target -> crop height
                new_h = min(int(round(w / target_ar)), h)
                offset = (h - new_h) // 2
                arr = arr[offset : offset + new_h]

            # Resize to exact target size (aspect ratios now match, no distortion)
            arr_resized = resize(arr, size=target_size)
            arr_chw = to_channel_dimension_format(arr_resized, "channels_first")
            processed_images.append(arr_chw)

        # Stack and normalize to [0, 1]
        pixel_values = np.stack(processed_images, axis=0)
        return torch.FloatTensor(pixel_values) / 255.0

    # -- main entry point ----------------------------------------------------

    def __call__(
        self,
        images: Optional[Union[ImageInput, Sequence[Sequence[Any]]]] = None,
        text: Union[str, List[str]] = "",
        point: Optional[Union[PointInstruction, Sequence[PointInstruction]]] = None,
        **kwargs,
    ) -> BatchFeature:
        """Process images and text into model inputs.

        Args:
            images: Input images. Can be:
                - A flat list of PIL Images (all belong to one batch)
                - A nested list ``[[img1, img2], [img3, img4]]`` for multi-batch
            text: Plain language instruction(s). A single string or a list of
                strings (one per batch).
            point: Optional point instruction(s), where each point
                is an ``(x, y)`` tuple of integers in ``[0, 1000]``. Accepts
                a single tuple (broadcast to all samples), a list of length
                ``B`` whose entries may individually be ``None`` (no point for
                that sample), or ``None`` (no point for any sample). When a
                point is provided for a sample, the prompt for that sample is
                rendered as a JSON dict (see class docstring).
            **kwargs: Additional arguments passed to ``Qwen3VLProcessor``.

        Returns:
            :class:`~transformers.BatchFeature` containing all model inputs.
        """

        # Normalize text input to list
        if isinstance(text, str):
            text = [text]

        bsz = len(text)
        if bsz == 0:
            raise ValueError("Provide at least one instruction.")

        # Wrap raw user text into final prompt strings (JSON dict iff a point
        # instruction is supplied for that sample).
        coords = self._normalize_target_coords(point, bsz)
        instruction_strings = [
            self._format_instruction(text[i], coords[i]) for i in range(bsz)
        ]

        # Normalize images input to a flat list of PIL Images
        if images is None:
            img_list = []
        elif (
            isinstance(images, list) and len(images) > 0 and isinstance(images[0], list)
        ):
            # Handle nested list: Batch of Image Sequences
            if len(images) != bsz or len({len(seq) for seq in images}) != 1:
                raise ValueError("Each instruction needs the same number of images.")
            flat_images = [img for seq in images for img in seq]
            img_list = make_list_of_images(flat_images)
        else:
            # Handle flat list or single array as ImageInput
            img_list = make_list_of_images(images)

        total_images = len(img_list)
        if total_images % bsz != 0:
            raise ValueError(
                f"Total number of images ({total_images}) must be divisible "
                f"by batch size ({bsz})."
            )

        seq_len = total_images // bsz

        # 1. Build chat-template formatted prompts
        text_prompts = []
        for b_idx in range(bsz):
            content = [{"type": "image"}] * seq_len
            content.append({"type": "text", "text": instruction_strings[b_idx]})

            messages = []
            if self.sys_prompt is not None:
                messages.append(
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": self.sys_prompt}],
                    }
                )
            messages.append({"role": "user", "content": content})

            prompt = self.qwen3_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            text_prompts.append(prompt)

        # 2. Pre-resize images for VLM (fixed-resolution mode)
        vlm_img_list = (
            self._preprocess_vlm_images(img_list) if total_images > 0 else img_list
        )

        # 3. Tokenize and build Qwen3-VL inputs
        qwen3_inputs = self.qwen3_processor(
            images=vlm_img_list if total_images > 0 else None,
            text=text_prompts,
            padding=True,
            return_tensors="pt",
            **kwargs,
        )

        vision_ranges, _ = self.input_parser.vision_masks(qwen3_inputs["input_ids"])
        text_ranges, _ = self.input_parser.text_masks(qwen3_inputs["input_ids"])
        instruction_ranges = [
            [ranges[-2]] if len(ranges) >= 2 else [] for ranges in text_ranges
        ]

        # 4. Process VGGT Images
        if seq_len > 0:
            image_grid_thw = qwen3_inputs.get("image_grid_thw", None)
            if image_grid_thw is None:
                raise ValueError(
                    "Qwen3VL processor did not return image_grid_thw. "
                    "Cannot compute VGGT target size."
                )
            vggt_size = self._compute_vggt_size(image_grid_thw)
            pixel_values_vggt = self._process_vggt_images(
                img_list, target_size=vggt_size
            )
            vggt_image_tensor = pixel_values_vggt.view(
                bsz, seq_len, *pixel_values_vggt.shape[1:]
            )
        else:
            # No images
            vggt_image_tensor = torch.empty(
                (bsz, 0, 3, self.vggt_image_width, self.vggt_image_width)
            )

        # 5. Build flat BatchFeature for .to(device) support.
        #    Non-tensor values (vision_ranges, instruction_ranges) are
        #    passed through unchanged by BatchFeature.to().
        result = dict(qwen3_inputs)  # unpack BatchEncoding to plain dict
        result["vision_ranges"] = vision_ranges
        result["instruction_ranges"] = instruction_ranges
        result["vggt_images"] = vggt_image_tensor

        return BatchFeature(result)
