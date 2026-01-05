#!/usr/bin/env python3
"""Convert a PyTorch Lightning checkpoint to safetensors format."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


def convert_lightning_ckpt_to_safetensors(ckpt_path: str, output_path: str | None = None):
    """
    Convert a PyTorch Lightning checkpoint to safetensors format.

    Args:
        ckpt_path: Path to the .ckpt file
        output_path: Optional output path. If None, uses same path with .safetensors extension
    """
    ckpt_path = Path(ckpt_path)

    if output_path is None:
        output_path = ckpt_path.with_suffix(".safetensors")
    else:
        output_path = Path(output_path)

    print(f"Loading checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # PyTorch Lightning stores model weights under 'state_dict' key
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        
        # only 'model.encoder' prefix
        state_dict = {k.replace("model.encoder.", ""): v for k, v in state_dict.items() if k.startswith("model.encoder.")}
        
        print(f"Found 'state_dict' key with {len(state_dict)} parameters")
    else:
        # Fallback: assume the checkpoint is already a state dict
        state_dict = checkpoint
        print(f"No 'state_dict' key found, using checkpoint directly ({len(state_dict)} keys)")

    # Safetensors requires all tensors to be contiguous
    clean_state_dict = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            # Convert to fp16 and ensure contiguous
            if value.dtype in (torch.float32, torch.float64):
                value = value.half()
            clean_state_dict[key] = value.contiguous()
        else:
            print(f"Skipping non-tensor key: {key} (type: {type(value).__name__})")

    print(f"Saving {len(clean_state_dict)} tensors to {output_path}...")
    save_file(clean_state_dict, output_path)
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PyTorch Lightning checkpoint to safetensors")
    parser.add_argument("ckpt_path", type=str, help="Path to the .ckpt file")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output path (optional)")

    args = parser.parse_args()
    convert_lightning_ckpt_to_safetensors(args.ckpt_path, args.output)
