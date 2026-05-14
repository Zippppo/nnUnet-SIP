"""
Batch inference: load a trained nnUNet checkpoint, run inference on all
test cases, crop to original grid size, and save predictions as .npz
files directly (compatible with eval_all.py).

The axis reordering (Z,Y,X) -> (X,Y,Z) is applied to match the raw
voxel_labels convention in the GT .npz files.

Usage:
    # Default: use the origin-epoch400 checkpoint
    python batch_inference.py

    # Custom checkpoint (filename only, not full path)
    python batch_inference.py \
        --checkpoint nnUnet_origin-epoch400-04261checkpoint_latest.pth \
        --output_dir eval/pred/nnUNet-origin-epoch400

    # CPU inference
    python batch_inference.py --device cpu
"""
import argparse
import os
import time

import numpy as np
import torch

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "train_output/Dataset501_HyperBody/"
    "nnUNetTrainerNoDA__nnUNetPlans__3d_fullres",
)
DEFAULT_CHECKPOINT = "nnUnet_origin-epoch400-04261checkpoint_latest.pth"
DEFAULT_IMAGES_DIR = os.path.join(
    PROJECT_ROOT,
    "nnUNet_data/nnUNet_raw/Dataset501_HyperBody/imagesTs",
)
DEFAULT_GT_DIR = os.path.join(PROJECT_ROOT, "Dataset/voxel_data")
DEFAULT_OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "eval/pred/nnUNet-origin-epoch400"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch nnUNet inference -> NPZ predictions"
    )
    parser.add_argument(
        "--model_dir", type=str, default=DEFAULT_MODEL_DIR,
        help="Model training output directory (contains dataset.json, plans.json)",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
        help="Checkpoint filename (e.g. checkpoint_best.pth). "
             "If a full path is given, only the basename is used.",
    )
    parser.add_argument(
        "--fold", type=int, default=0,
        help="Fold to use for inference",
    )
    parser.add_argument(
        "--images_dir", type=str, default=DEFAULT_IMAGES_DIR,
        help="Directory containing test .nii.gz images",
    )
    parser.add_argument(
        "--gt_dir", type=str, default=DEFAULT_GT_DIR,
        help="Directory containing original .npz GT files (for grid_occ_size)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
        help="Output directory for .npz prediction files",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for inference (cuda or cpu)",
    )
    parser.add_argument(
        "--tile_step_size", type=float, default=0.5,
        help="Sliding window step size (0-1)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Extract basename to prevent path duplication
    # (nnUNet joins model_dir/fold_X/checkpoint_name internally)
    checkpoint_name = os.path.basename(args.checkpoint)

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 1. Load predictor ----
    print(f"Loading checkpoint: {checkpoint_name}")
    print(f"Model dir: {args.model_dir}")
    predictor = nnUNetPredictor(
        tile_step_size=args.tile_step_size,
        use_gaussian=True,
        use_mirroring=False,
        device=torch.device(args.device),
        verbose=False,
    )
    predictor.initialize_from_trained_model_folder(
        args.model_dir,
        use_folds=(args.fold,),
        checkpoint_name=checkpoint_name,
    )
    print("Predictor loaded.\n")

    # ---- 2. Collect test cases ----
    case_files = sorted(
        f for f in os.listdir(args.images_dir) if f.endswith("_0000.nii.gz")
    )
    total = len(case_files)
    print(f"Found {total} test cases in {args.images_dir}")

    # ---- 3. Inference loop ----
    reader = SimpleITKIO()
    failed = []
    n_processed = 0
    t_start = time.time()

    for i, fname in enumerate(case_files):
        case_id = fname.replace("_0000.nii.gz", "")
        output_path = os.path.join(args.output_dir, f"{case_id}.npz")

        # Skip if already exists
        if os.path.exists(output_path):
            print(f"[{i+1}/{total}] {case_id} -- already exists, skipping")
            continue

        # Pre-check: GT file must exist for cropping
        gt_path = os.path.join(args.gt_dir, f"{case_id}.npz")
        if not os.path.exists(gt_path):
            failed.append((case_id, f"GT file not found: {gt_path}"))
            print(f"[{i+1}/{total}] {case_id} -- SKIPPED: GT file not found")
            continue

        try:
            # Read image
            img_path = os.path.join(args.images_dir, fname)
            img, props = reader.read_images([img_path])

            # Inference: predict_single_npy_array returns (Z, Y, X) order
            # (sitk.GetArrayFromImage reverses axes from ITK's (X,Y,Z))
            seg = predictor.predict_single_npy_array(img, props)
            # Transpose to (X, Y, Z) to match raw voxel_labels convention in GT .npz
            seg = seg.transpose(2, 1, 0).astype(np.uint8)

            # Crop to original grid size
            with np.load(gt_path) as gt_data:
                orig_shape = tuple(gt_data["grid_occ_size"].astype(int))
                grid_world_min = gt_data["grid_world_min"].copy()
                grid_voxel_size = gt_data["grid_voxel_size"].copy()

            # Guard: prediction must be >= grid_occ_size in all dimensions
            for d in range(3):
                if orig_shape[d] > seg.shape[d]:
                    raise ValueError(
                        f"grid_occ_size[{d}]={orig_shape[d]} > "
                        f"prediction dim={seg.shape[d]}"
                    )
            D, H, W = orig_shape
            pred_labels = seg[:D, :H, :W]

            # Save NPZ (compatible with eval_all.py)
            np.savez_compressed(
                output_path,
                pred_labels=pred_labels,
                original_filename=f"{case_id}.npz",
                grid_world_min=grid_world_min,
                grid_voxel_size=grid_voxel_size,
            )

            n_processed += 1
            elapsed = time.time() - t_start
            avg = elapsed / n_processed
            n_remaining = total - i - 1
            print(
                f"[{i+1}/{total}] {case_id}  "
                f"shape={pred_labels.shape}  "
                f"classes={len(np.unique(pred_labels))}  "
                f"ETA {avg * n_remaining / 60:.0f}min"
            )

        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            failed.append((case_id, str(e)))
            print(f"[{i+1}/{total}] {case_id} -- FAILED: {e}")

    # ---- 4. Summary ----
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Done! {n_processed}/{total} saved to {args.output_dir}")
    print(f"Total time: {elapsed/60:.1f} min")
    if failed:
        print(f"\nFailed ({len(failed)}):")
        for cid, err in failed:
            print(f"  {cid}: {err}")


if __name__ == "__main__":
    main()
