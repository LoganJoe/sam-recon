# Copyright (c) Meta Platforms, Inc. and affiliates.
import os, sys

os.environ['XFORMERS_DISABLED'] = '1'

from inference import Inference, load_image, load_single_mask

# load model
tag = "hf"
config_path = f"../sam-3d-objects/checkpoints/{tag}/pipeline.yaml"
inference = Inference(config_path, compile=False)

# load image (RGBA only, mask is embedded in the alpha channel)
image = load_image("notebook/images/shutterstock_stylish_kidsroom_1640806567/image.png")
mask = load_single_mask("notebook/images/shutterstock_stylish_kidsroom_1640806567", index=14)

# run model
output = inference(image, mask, seed=42)

print(output.keys())