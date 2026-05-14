"""
Convert nnUNet predictions (.nii.gz) to eval_all.py format (.npz).

nnUNet outputs padded NIfTI files (144, 128, 268). This script crops them
back to each sample's original voxel grid size and saves as .npz with
the 'pred_labels' key expected by eval_all.py.

Usage:
    python convert_nnunet_pred_to_eval.py
    python convert_nnunet_pred_to_eval.py --pred_dir path/to/predictions --output_dir eval/pred/my_model
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert nnUNet NIfTI predictions to eval_all.py npz format"
    )
    parser.add_argument(
        "--pred_dir", type=str,
        default="nnUNet_data/nnUNet_results/Dataset501_HyperBody/"
                "nnUNetTrainerNoDA__nnUNetPlans__3d_fullres/test_predictions_best",
        help="Directory containing nnUNet .nii.gz prediction files",
    )
    parser.add_argument(
        "--gt_dir", type=str,
        default="Dataset/voxel_data",
        help="Directory containing original .npz GT files (for original shape)",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="eval/pred/nnUNet-NoDA-best",
        help="Output directory for converted .npz prediction files",
    )
    parser.add_argument(
        "--num_workers", type=int, default=8,
        help="Number of parallel workers",
    )
    return parser.parse_args()


def convert_single(pred_path, gt_path, output_path):
    """Convert one nnUNet .nii.gz prediction to .npz format.

    Loads the padded NIfTI prediction, crops to original grid size
    from the GT .npz file, and saves with eval_all.py compatible keys.
    """
    # Load nnUNet prediction (padded shape, e.g. 144x128x268)
    pred_nii = nib.load(pred_path)
    pred_padded = np.asarray(pred_nii.dataobj).astype(np.uint8)

    # Load original GT to get the true grid size
    gt_data = np.load(gt_path)
    orig_shape = tuple(gt_data["grid_occ_size"].astype(int))

    # Crop prediction back to original shape
    x, y, z = orig_shape
    pred_labels = pred_padded[:x, :y, :z]

    # Save as .npz with keys expected by eval_all.py and vis_pred.py
    gt_filename = os.path.basename(gt_path)
    np.savez_compressed(
        output_path,
        pred_labels=pred_labels,
        original_filename=gt_filename,
        grid_world_min=gt_data["grid_world_min"],
        grid_voxel_size=gt_data["grid_voxel_size"],
    )


def _worker(args):
    """Multiprocessing worker wrapper."""
    pred_path, gt_path, output_path = args
    try:
        convert_single(pred_path, gt_path, output_path)
        return pred_path, True, ""
    except Exception as e:
        return pred_path, False, str(e)


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect all .nii.gz prediction files
    pred_files = sorted(
        f for f in os.listdir(args.pred_dir) if f.endswith(".nii.gz")
    )
    print(f"Found {len(pred_files)} prediction files in {args.pred_dir}")

    # Build task list: (pred_path, gt_path, output_path)
    tasks = []
    skipped = 0
    for pred_file in pred_files:
        # BDMAP_XXXXXXXX.nii.gz -> BDMAP_XXXXXXXX.npz
        case_id = pred_file.replace(".nii.gz", "")
        gt_file = f"{case_id}.npz"
        gt_path = os.path.join(args.gt_dir, gt_file)

        if not os.path.exists(gt_path):
            skipped += 1
            continue

        pred_path = os.path.join(args.pred_dir, pred_file)
        output_path = os.path.join(args.output_dir, gt_file)
        tasks.append((pred_path, gt_path, output_path))

    if skipped > 0:
        print(f"Skipped {skipped} files (GT not found)")

    print(f"Converting {len(tasks)} predictions -> {args.output_dir}")

    # Parallel conversion
    failed = []
    done = 0
    with Pool(args.num_workers) as pool:
        for path, success, err in pool.imap_unordered(_worker, tasks):
            done += 1
            if not success:
                failed.append((path, err))
            if done % 100 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)}")

    if failed:
        print(f"\nWARNING: {len(failed)} conversions failed:")
        for path, err in failed[:10]:
            print(f"  {path}: {err}")

    print(f"\nDone! {len(tasks) - len(failed)} files saved to {args.output_dir}")


if __name__ == "__main__":
    main()
