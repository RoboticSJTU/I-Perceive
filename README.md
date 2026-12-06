# I-Perceive

**I-Perceive: A Foundation Model for Vision-Language Active Perception**

Yongxi Huang, Zhuohang Wang, Wenjing Tang, Xinyu He, Cewu Lu, Panpan Cai · NeurIPS 2026

[Paper](https://arxiv.org/abs/2603.00600) · [Project page and online demo](https://roboticsjtu.github.io/I-Perceive-Page/)

I-Perceive predicts a target camera viewpoint from a language instruction, a query image showing the current view, and optional context images of the same scene. It combines Qwen3-VL features with multi-view geometry through cross-attention.

## Install

Use Python 3.10 or later. Install PyTorch and torchvision for your hardware, then install I-Perceive from this directory. The package pins the VGGT source revision and Transformers version used by the model.

```sh
python -m pip install .
```

## Predict a viewpoint

Supply a local Hugging Face-format I-Perceive model directory containing the model configuration, weights, tokenizer, chat template and processor files. This repository contains the model implementation and inference code only. The project page also provides a hosted inference interface.

```sh
iperceive --model /path/to/iperceive-model \
  --images query.jpg context.jpg \
  --instruction "Move closer to the chair and face its seat." \
  --output prediction.npz
```

Put the query image first. To refer to a specific location, add `--point X Y` with coordinates scaled to 0–1000 across the processed query image (top left is the origin). The default processor center-crops to a square. The CLI selects CUDA when available and uses bfloat16 on supported GPUs.

The CLI prints the target camera-to-world matrix and saves arrays with one entry per input image followed by the predicted target. Camera axes follow OpenCV conventions (right, down, forward). Translation, depth and point coordinates use the reconstruction's scale. Intrinsics are in pixels at the geometry branch's processed resolution.

```python
import numpy as np

with np.load("prediction.npz") as prediction:
    target_pose = prediction["camera_to_world"][-1]  # 4 x 4
    target_intrinsics = prediction["intrinsics"][-1]  # 3 x 3
    target_depth = prediction["depth"][-1, ..., 0]  # H x W
```

For direct access to all model heads, use the processor and model in Python.

```python
from PIL import Image
import torch
from iperceive.model import IPerceive, IPerceiveProcessor

model_dir = "/path/to/iperceive-model"
processor = IPerceiveProcessor.from_pretrained(model_dir)
model = IPerceive.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
with Image.open("query.jpg") as image:
    inputs = processor(images=[image.convert("RGB")], text="Look at the chair.")
with torch.inference_mode():
    outputs = model(**inputs.to(model.device))
```

## Licenses

The original I-Perceive code uses the [MIT License](LICENSE). The geometry aggregator and grounding head adapt [VGGT](https://github.com/facebookresearch/vggt) by Meta Platforms, Inc. and affiliates. VGGT and its derivatives are covered by the [VGGT License](licenses/VGGT.txt).
