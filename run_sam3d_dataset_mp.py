import argparse
import subprocess
import multiprocessing as mp
import json
from pathlib import Path
import time
import sys
import os


_worker_id = 0


def init_worker(counter, lock):
    global _worker_id
    with lock:
        _worker_id = counter.value
        counter.value += 1


def get_subfolders(data_folder):
    """Get all subfolders in the data folder."""
    data_path = Path(data_folder)
    subfolders = [str(f) for f in data_path.iterdir() if f.is_dir()]
    return sorted(subfolders)


def split_workload(items, num_workers):
    """Split items into num_workers chunks using round-robin."""
    chunks = [[] for _ in range(num_workers)]
    for i, item in enumerate(items):
        chunks[i % num_workers].append(item)
    return chunks


def run_sam3d_process(
    gpu_id: int,
    folders: list,
    config: str,
    seed: int,
    compile_model: bool,
):
    """
    Run run_sam3d_dataset.py on a specific GPU with assigned folders.

    Args:
        gpu_id: GPU ID to use
        folders: List of folder paths to process
        config: Path to pipeline config file
        seed: Random seed for inference
        compile_model: Enable model compilation

    Returns:
        Tuple of (gpu_id, return_code, elapsed_time)
    """
    if len(folders) == 0:
        print(f"[GPU {gpu_id}] No folders assigned. Skipping.")
        return (gpu_id, 0, 0.0)

    # Set CUDA_VISIBLE_DEVICES for this worker
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    folders_json = json.dumps(folders)

    cmd = [
        sys.executable,
        "run_sam3d_dataset.py",
        "--folders", folders_json,
        "--config", config,
        "--seed", str(seed),
    ]

    if compile_model:
        cmd.append("--compile")

    print(f"[GPU {gpu_id}] Starting with {len(folders)} folders")

    start_time = time.time()

    try:
        result = subprocess.run(
            cmd,
            env=env,
            cwd=os.path.dirname(os.path.abspath(__file__)) or '.',
            check=True,
            capture_output=True,
        )

        elapsed = time.time() - start_time
        print(f"[GPU {gpu_id}] Completed successfully in {elapsed:.2f}s")

        return (gpu_id, 0, elapsed)

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"[GPU {gpu_id}] Failed after {elapsed:.2f}s with return code {e.returncode}")
        return (gpu_id, e.returncode, elapsed)


def main(args):
 
    # Get all subfolders
    subfolders = get_subfolders(args.data_folder)
    

    print(f"\n{'='*60}")
    print("SAM3D Multi-GPU Batch Processing")
    print(f"{'='*60}")
    print(f"Data folder: {args.data_folder}")
    print(f"Found {len(subfolders)} subfolders")

    if len(subfolders) == 0:
        print("No subfolders found. Exiting.")
        sys.exit(1)

    # Determine number of workers
    num_workers = min(args.num_gpus, len(subfolders))
    print(f"Using {num_workers} GPU workers")
    print(f"Config: {args.config}")
    print(f"Seed: {args.seed}")
    print(f"Compile: {args.compile}")

    # Split workload across workers
    workload_chunks = split_workload(subfolders, num_workers)

    print(f"\nWorkload distribution:")
    for i, chunk in enumerate(workload_chunks):
        print(f"  GPU {i}: {len(chunk)} subfolders")
    print(f"{'='*60}\n")

    # Prepare process arguments
    process_args = []
    for gpu_id in range(num_workers):
        process_args.append((
            gpu_id,
            workload_chunks[gpu_id],
            args.config,
            args.seed,
            args.compile,
        ))

    # Run processes in parallel
    start_time = time.time()

    counter = mp.Value("i", 0)
    lock = mp.Lock()

    with mp.Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(counter, lock),
    ) as pool:
        results = pool.starmap(run_sam3d_process, process_args)

    total_elapsed = time.time() - start_time

    # Print summary
    print(f"\n{'='*60}")
    print("Processing Summary")
    print(f"{'='*60}")

    successful = sum(1 for _, code, _ in results if code == 0)
    failed = len(results) - successful

    print(f"Total GPU workers: {num_workers}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"\nTotal time: {total_elapsed:.2f}s")

    for gpu_id, return_code, elapsed in results:
        status = "OK" if return_code == 0 else "FAIL"
        print(f"  GPU {gpu_id}: {status} ({elapsed:.2f}s)")

    print(f"{'='*60}\n")

    return 0 if failed == 0 else 1

def daemon_main(args):
    main(args)
    # while True:
    #     main(args)
    #     time.sleep(1200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run SAM3D inference on a dataset using multiple GPUs (batch launcher)'
    )

    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to the data folder containing subfolders to process"
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=8,
        help="Number of GPUs to use (default: 8)"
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
    
    sys.exit(daemon_main(args))
