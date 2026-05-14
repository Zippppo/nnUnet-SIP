"""
Visualize nnUNet inference results on HyperBody test cases.

Loads the best checkpoint from nnUNetTrainerNoDA (fold_0), runs inference
on random test cases, and produces interactive 3D Plotly HTML visualizations
comparing input surface point cloud, predicted segmentation, and ground truth.

Key visualization features:
- Surface-only voxel extraction (removes interior clutter, reveals organ shapes)
- Per-organ-group traces with distinct colors (toggle groups via legend)
- Per-class unique colors within each group (hover for class name)
- Dropdown buttons for quick group filtering

Usage:
    python visualize_inference.py                          # 3 random cases
    python visualize_inference.py --num_cases 1 --seed 0   # 1 case, seed=0
    python visualize_inference.py --no_gt                  # skip ground truth
    python visualize_inference.py --device cpu              # CPU inference
"""
import os
import argparse
import colorsys

import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

from evaluate_nnunet_predictions import (
    compute_dice_per_class, compute_mean_dice, compute_group_dice,
    LABEL_NAMES, ORGAN_GROUPS,
)
from visualize_conversion import voxel_to_world, subsample_points

# ---- Paths ----
PROJECT_ROOT = "/home/comp/csrkzhu/code/Compare/nnUNet"
NNUNET_DIR = os.path.join(
    PROJECT_ROOT, "nnUNet_data/nnUNet_raw/Dataset501_HyperBody")
MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "nnUNet_data/nnUNet_results/Dataset501_HyperBody/"
    "nnUNetTrainerNoDA__nnUNetPlans__3d_fullres")
NPZ_DIR = os.path.join(PROJECT_ROOT, "Dataset/voxel_data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "docs/inference_visualization")

IMAGES_TS = os.path.join(NNUNET_DIR, "imagesTs")
LABELS_TS = os.path.join(NNUNET_DIR, "labelsTs")

# Hue ranges per group (H in [0,1]) for distinct but grouped coloring
GROUP_HUE_RANGES = {
    "organs":      (0.25, 0.48),   # green-teal
    "soft_tissue": (0.55, 0.75),   # blue-purple
    "bones":       (0.06, 0.18),   # orange-yellow
    "muscles":     (0.88, 1.00),   # red-pink
}

# Display names for legend
GROUP_DISPLAY = {
    "organs":      "Organs (1-12)",
    "soft_tissue": "Soft Tissue (13-21)",
    "bones":       "Bones (22-59)",
    "muscles":     "Muscles (60-69)",
}


def generate_class_colors():
    """Generate a unique hex color per class, with hues grouped by organ group."""
    colors = {}
    for group_name, class_ids in ORGAN_GROUPS.items():
        h_start, h_end = GROUP_HUE_RANGES[group_name]
        n = len(class_ids)
        for i, c in enumerate(class_ids):
            h = h_start + (h_end - h_start) * i / max(n - 1, 1)
            s = 0.75 + 0.20 * ((i % 3) / 2)
            l = 0.42 + 0.16 * (i % 2)
            r, g, b = colorsys.hls_to_rgb(h, l, s)
            colors[c] = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
    return colors


CLASS_COLORS = generate_class_colors()


def extract_surface_voxels(vol):
    """Extract surface voxel indices -- voxels where at least one
    6-connected neighbor has a different class value.

    This removes all interior voxels, revealing organ boundaries and
    making bones / small structures visible.

    Args:
        vol: (D,H,W) uint8 label volume

    Returns:
        (N,3) int array of surface voxel indices (non-background only)
    """
    is_surface = np.zeros(vol.shape, dtype=bool)

    # Check all 6 face-adjacent directions via shifted comparison
    is_surface[:-1]       |= (vol[:-1]       != vol[1:])
    is_surface[1:]        |= (vol[1:]        != vol[:-1])
    is_surface[:, :-1]    |= (vol[:, :-1]    != vol[:, 1:])
    is_surface[:, 1:]     |= (vol[:, 1:]     != vol[:, :-1])
    is_surface[:, :, :-1] |= (vol[:, :, :-1] != vol[:, :, 1:])
    is_surface[:, :, 1:]  |= (vol[:, :, 1:]  != vol[:, :, :-1])

    # Volume boundaries are always surface
    is_surface[0, :, :]  = True
    is_surface[-1, :, :] = True
    is_surface[:, 0, :]  = True
    is_surface[:, -1, :] = True
    is_surface[:, :, 0]  = True
    is_surface[:, :, -1] = True

    return np.argwhere(is_surface & (vol > 0))


def build_group_traces(vol, affine, col, max_pts_per_group=3000,
                       show_legend=True):
    """Build one Scatter3d trace per organ group for a label volume.

    Only surface voxels are shown. Each class gets a unique color; classes
    are grouped into separate traces so they can be toggled via the legend.

    Args:
        vol: (D,H,W) uint8 label volume
        affine: (4,4) NIfTI affine
        col: subplot column index (1-based), used for legendgroup naming
        max_pts_per_group: max surface points per organ group
        show_legend: whether to show legend entries for these traces

    Returns:
        list of (trace, col) tuples
    """
    surface_idx = extract_surface_voxels(vol)
    if len(surface_idx) == 0:
        return []

    surface_labels = vol[surface_idx[:, 0], surface_idx[:, 1],
                         surface_idx[:, 2]]

    traces = []
    for group_name, class_ids in ORGAN_GROUPS.items():
        class_set = set(class_ids)
        mask = np.array([lb in class_set for lb in surface_labels])
        g_idx = surface_idx[mask]
        g_labels = surface_labels[mask]

        if len(g_idx) == 0:
            continue

        # Subsample if needed
        if len(g_idx) > max_pts_per_group:
            sel = subsample_points(np.arange(len(g_idx)),
                                   max_points=max_pts_per_group)
            g_idx = g_idx[sel]
            g_labels = g_labels[sel]

        world = voxel_to_world(g_idx.astype(np.float64), affine)
        pt_colors = [CLASS_COLORS.get(int(c), "#888888") for c in g_labels]
        hover = [LABEL_NAMES.get(int(c), f"class_{c}") for c in g_labels]

        traces.append((
            go.Scatter3d(
                x=world[:, 0], y=world[:, 1], z=world[:, 2],
                mode="markers",
                marker=dict(size=2, color=pt_colors, opacity=0.8),
                name=GROUP_DISPLAY[group_name],
                text=hover,
                hoverinfo="text",
                legendgroup=group_name,
                showlegend=show_legend,
            ),
            col,
        ))

    return traces


def list_test_cases():
    """Return sorted list of test case IDs (e.g. 'BDMAP_00000053')."""
    fnames = sorted(f for f in os.listdir(IMAGES_TS) if f.endswith(".nii.gz"))
    return [f.replace("_0000.nii.gz", "") for f in fnames]


def load_predictor(device="cuda"):
    """Initialize nnUNetPredictor with best checkpoint from fold_0."""
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        device=torch.device(device),
        verbose=True,
    )
    predictor.initialize_from_trained_model_folder(
        MODEL_DIR,
        use_folds=(0,),
        checkpoint_name="checkpoint_best.pth",
    )
    return predictor


def run_inference(predictor, case_id):
    """Run inference on a single test case, return segmentation in nibabel
    axis order (X,Y,Z) matching the NIfTI convention used by ground truth.

    SimpleITK loads as (C,Z,Y,X) so prediction is (Z,Y,X).
    We transpose to (X,Y,Z) to match nibabel / ground truth ordering.
    """
    img_path = os.path.join(IMAGES_TS, f"{case_id}_0000.nii.gz")
    reader = SimpleITKIO()
    img, props = reader.read_images([img_path])
    seg = predictor.predict_single_npy_array(img, props)
    # Transpose from SimpleITK order (Z,Y,X) to nibabel order (X,Y,Z)
    seg = seg.transpose(2, 1, 0)
    return seg


def load_original_npz(case_id):
    """Load original .npz data for a test case."""
    data = np.load(os.path.join(NPZ_DIR, f"{case_id}.npz"))
    return {
        "sensor_pc": data["sensor_pc"],
        "voxel_labels": data["voxel_labels"],
        "grid_world_min": data["grid_world_min"],
        "grid_voxel_size": data["grid_voxel_size"],
    }


def load_gt_nifti(case_id):
    """Load ground truth NIfTI label for a test case."""
    import nibabel as nib
    lbl_path = os.path.join(LABELS_TS, f"{case_id}.nii.gz")
    nii = nib.load(lbl_path)
    return nii.get_fdata().astype(np.uint8), nii.affine


def visualize_case(case_id, pred_seg, orig, gt_labels, gt_affine,
                   dice_dict, output_dir):
    """
    Create a multi-panel interactive HTML for one test case.

    Panels: input PC | prediction | ground truth
    Each voxel panel has per-group traces (toggleable via legend).
    """
    mean_dice = compute_mean_dice(dice_dict, exclude_background=True)
    group_dice = compute_group_dice(dice_dict)
    pred_affine = gt_affine

    has_gt = gt_labels is not None
    ncols = 3 if has_gt else 2
    col_titles = ["Input Point Cloud", "Prediction"]
    if has_gt:
        col_titles.append("Ground Truth")

    fig = make_subplots(
        rows=1, cols=ncols,
        specs=[[{"type": "scatter3d"}] * ncols],
        subplot_titles=col_titles,
    )

    # Panel 1: Input point cloud
    pc_sub = subsample_points(orig["sensor_pc"], max_points=5000)
    fig.add_trace(
        go.Scatter3d(
            x=pc_sub[:, 0], y=pc_sub[:, 1], z=pc_sub[:, 2],
            mode="markers",
            marker=dict(size=1.5, color="dodgerblue", opacity=0.6),
            name="Input PC",
            legendgroup="input",
        ),
        row=1, col=1,
    )

    # Panel 2: Prediction (per-group traces, show legend)
    pred_traces = build_group_traces(pred_seg, pred_affine, col=2,
                                     show_legend=True)
    for trace, col in pred_traces:
        fig.add_trace(trace, row=1, col=col)

    # Panel 3: Ground truth (per-group traces, hide duplicate legend)
    if has_gt:
        gt_traces = build_group_traces(gt_labels, gt_affine, col=3,
                                       show_legend=False)
        for trace, col in gt_traces:
            fig.add_trace(trace, row=1, col=col)

    # Title with Dice info
    group_str = "  |  ".join(
        f"{g}: {d:.3f}" for g, d in group_dice.items() if not np.isnan(d))
    title = (
        f"[{case_id}] Mean Dice: {mean_dice:.4f}<br>"
        f"<span style='font-size:12px'>{group_str}</span>"
    )

    # Dropdown buttons to filter organ groups
    all_groups = ["input"] + list(ORGAN_GROUPS.keys())
    buttons = [dict(label="Show All", method="update",
                    args=[{"visible": True}])]
    for gname in ORGAN_GROUPS:
        vis = []
        for trace in fig.data:
            vis.append(trace.legendgroup == gname)
        buttons.append(dict(
            label=GROUP_DISPLAY[gname], method="update",
            args=[{"visible": vis}],
        ))

    fig.update_layout(
        title=title,
        height=700,
        width=450 * ncols,
        updatemenus=[dict(
            type="buttons",
            direction="right",
            x=0.0, xanchor="left",
            y=1.12, yanchor="top",
            buttons=buttons,
            showactive=True,
        )],
        legend=dict(
            orientation="h",
            yanchor="bottom", y=-0.05,
            xanchor="center", x=0.5,
        ),
    )

    html_path = os.path.join(output_dir, f"{case_id}_inference.html")
    fig.write_html(html_path)
    print(f"  Saved: {html_path}")
    return html_path


def main():
    parser = argparse.ArgumentParser(
        description="Visualize nnUNet inference results on HyperBody test set")
    parser.add_argument("--num_cases", type=int, default=3,
                        help="Number of random test cases to visualize")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for case selection")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for inference (cuda or cpu)")
    parser.add_argument("--no_gt", action="store_true",
                        help="Skip ground truth comparison")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Select random test cases
    all_cases = list_test_cases()
    rng = np.random.RandomState(args.seed)
    n = min(args.num_cases, len(all_cases))
    selected = rng.choice(all_cases, size=n, replace=False).tolist()
    print(f"Selected {n} test cases: {selected}")

    # Load predictor
    print("\nLoading nnUNet predictor...")
    predictor = load_predictor(args.device)

    # Process each case
    all_dice = {}
    html_paths = []

    for i, case_id in enumerate(selected):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{n}] Processing {case_id}")
        print(f"{'='*60}")

        # Run inference
        print("  Running inference...")
        pred_seg = run_inference(predictor, case_id)
        pred_seg = pred_seg.astype(np.uint8)
        print(f"  Prediction shape: {pred_seg.shape}, "
              f"unique classes: {len(np.unique(pred_seg))}")

        # Load original data
        orig = load_original_npz(case_id)

        # Load ground truth and compute Dice
        gt_labels = None
        gt_affine = None
        dice_dict = {}

        if not args.no_gt:
            gt_labels, gt_affine = load_gt_nifti(case_id)
            dice_dict = compute_dice_per_class(pred_seg, gt_labels)
            mean_dice = compute_mean_dice(dice_dict, exclude_background=True)
            group_dice = compute_group_dice(dice_dict)
            all_dice[case_id] = dice_dict

            print(f"  Mean Dice (excl. bg): {mean_dice:.4f}")
            for g, d in group_dice.items():
                print(f"    {g:15s}: {d:.4f}" if not np.isnan(d)
                      else f"    {g:15s}: N/A")
        else:
            # Still need an affine for visualization -- read from the image
            import nibabel as nib
            img_path = os.path.join(IMAGES_TS, f"{case_id}_0000.nii.gz")
            gt_affine = nib.load(img_path).affine

        # Visualize
        html_path = visualize_case(
            case_id, pred_seg, orig, gt_labels, gt_affine,
            dice_dict, OUTPUT_DIR)
        html_paths.append(html_path)

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for case_id in selected:
        if case_id in all_dice:
            md = compute_mean_dice(all_dice[case_id], exclude_background=True)
            print(f"  {case_id}: Mean Dice = {md:.4f}")
        else:
            print(f"  {case_id}: (no GT)")

    print(f"\nHTML files saved to: {OUTPUT_DIR}")
    for p in html_paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
