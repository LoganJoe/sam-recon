import os
import sys
import json
import argparse
import glob
import torch

os.environ['XFORMERS_DISABLED'] = '1'

from inference import Inference, load_image, load_mask


def process_image(inference, image_path, seed=42):
    """Process a single folder: find image, run inference, save output."""

    print(f"Processing image: {image_path}")
    
    image_basename = os.path.basename(image_path)
    image_name = os.path.splitext(image_basename)[0]
    output_path = os.path.join(os.path.dirname(image_path), f"{image_name}.pth")
    if os.path.exists(output_path):
        print(f"  Output already exists at: {output_path}, skipping.")
        return True

    # Load image
    image = load_image(image_path)
    mask = load_mask(image_path)

    # Run inference
    print(f"  Running inference...")
    output = inference(image, mask, seed=seed)
    del output["coords"]
    del output["coords_original"]

    # Save output with same name as image but .pth extension
    print(f"  Saving output to: {output_path}")
    torch.save(output, output_path)

    return True


def main():
    parser = argparse.ArgumentParser(description="Run SAM3D inference on a dataset of folders")
    parser.add_argument(
        "--folders",
        type=str,
        required=True,
        help="JSON list of folder paths to process, e.g., '[\"path/to/folder1\", \"path/to/folder2\"]'"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="checkpoints/pipeline.yaml",
        help="Path to the pipeline config file"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for inference"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable model compilation for faster inference"
    )

    args = parser.parse_args()

    # Parse folder list from JSON
    try:
        folders = json.loads(args.folders)
    except json.JSONDecodeError as e:
        print(f"Error parsing folders JSON: {e}")
        sys.exit(1)

    if not isinstance(folders, list):
        print("Error: --folders must be a JSON list")
        sys.exit(1)

    print(f"Processing {len(folders)} folders...")

    # Initialize inference pipeline
    print(f"Loading model from {args.config}...")
    inference = Inference(args.config, compile=args.compile)

    # Process each folder
    success_count = 0
    images = []
    for folder in folders:
        image_list = glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.jpeg"))
        pth_list = glob.glob(os.path.join(folder, "*.pth"))
        if len(pth_list) != len(image_list):
            # delete all existing .pth files to reprocess
            for pth_file in pth_list:
                os.remove(pth_file)
        if not os.path.exists(os.path.join(folder, "transforms.json")):
            print(f"  transforms.json not found in {folder}, skipping.")
            continue
        images.append(image_list)
    
    
    
    images = [item for sublist in images for item in sublist]  # flatten list
    
    print(f"Found {len(images)} images to process.")
    
    for image_path in images:
        try:
            if process_image(inference, image_path, seed=args.seed):
                success_count += 1
        except Exception as e:
            print(f"  Error processing {image_path}: {e}")
            continue

    print(f"\nDone! Successfully processed {success_count}/{len(folders)} folders.")


if __name__ == "__main__":
    main()
