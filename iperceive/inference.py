"""Predict a camera viewpoint from an instruction and one or more RGB views."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from iperceive.model import IPerceive, IPerceiveProcessor


@torch.inference_mode()
def predict(model, processor, images, instruction, point=None):
    """Return per-view NumPy arrays for one scene, with the target view last."""
    if not images or not instruction.strip():
        raise ValueError("Provide at least one image and a nonempty instruction.")
    inputs = processor(images=images, text=instruction, point=point)
    inputs = inputs.to(model.device)
    outputs = model(**inputs)
    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        outputs["pose_enc"].float(), image_size_hw=inputs["vggt_images"].shape[-2:]
    )
    world_to_camera = torch.eye(4, device=extrinsics.device).repeat(
        extrinsics.shape[1], 1, 1
    )
    world_to_camera[:, :3] = extrinsics[0]
    arrays = {
        "world_to_camera": world_to_camera,
        "camera_to_world": torch.linalg.inv(world_to_camera),
        "intrinsics": intrinsics[0],
    }
    for key in (
        "depth",
        "depth_conf",
        "world_points",
        "world_points_conf",
        "grounding_heatmap",
        "grounding_visibility",
        "grounding_coords",
    ):
        if key in outputs:
            arrays[key] = outputs[key][0]
    return {key: value.float().cpu().numpy() for key, value in arrays.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local I-Perceive model and processor directory",
    )
    parser.add_argument(
        "--images",
        required=True,
        nargs="+",
        type=Path,
        help="Query image first, then context views",
    )
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--point",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        help="Query-image point scaled to [0, 1000]",
    )
    parser.add_argument("--output", type=Path, default=Path("prediction.npz"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must name a local I-Perceive model directory")
    if args.point and any(v < 0 or v > 1000 for v in args.point):
        parser.error("--point coordinates must be in [0, 1000]")
    if not args.instruction.strip():
        parser.error("--instruction must contain text")

    images = []
    for path in args.images:
        with Image.open(path) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGB"))

    device = torch.device(args.device)
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    processor = IPerceiveProcessor.from_pretrained(args.model, local_files_only=True)
    model = (
        IPerceive.from_pretrained(args.model, dtype=dtype, local_files_only=True)
        .to(device)
        .eval()
    )
    result = predict(model, processor, images, args.instruction, args.point)
    with args.output.open("wb") as out:
        np.savez_compressed(out, **result)
    print("Target camera-to-world transform:")
    print(result["camera_to_world"][-1])
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
