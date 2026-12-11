"""
Load an HR-pQCT image together with a reference and a predicted cortical / trabecular mask pair,
put them all in one voxel frame, and compare them.

Used by `segment_and_compare.py` (batch) and `notebooks/CompareSegmentations.ipynb` (viewing),
so both see exactly the same alignment.

Alignment rules
---------------
- Reference masks (e.g. Scanco's `<name>_CORT_MASK.AIM`) are usually cropped, so they are placed into
  the image frame using their AIM position relative to the image's AIM position, the same way
  `dataset/SamplePadder.py` aligns masks during training.
- Predicted masks written by `utils/image_export.save_mask_as_AIM` are cropped back to the exact image
  shape, so when a predicted mask has the image's shape it is taken to be in the image frame as-is.
- After loading, everything is cropped (in x and y only) to the bounding box of all four masks plus a
  margin, to keep memory use down. All slices are kept.

Unlike `notebooks/visualization_utils.read_image_to_numpy`, masks are NOT padded by one slice at each
end, so slice z of a mask lines up with slice z of the image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

COMPARTMENTS = ("cort", "trab", "total")


# ---------------------------------------------------------------------------------------------------------------------
# Reading and aligning AIMs
# ---------------------------------------------------------------------------------------------------------------------

def read_aim(filename: str) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], str]:
    """Read an AIM file. Returns (data in x,y,z order, position [voxels], spacing [mm], processing log)."""
    import vtkbone
    from vtk.util.numpy_support import vtk_to_numpy

    reader = vtkbone.vtkboneAIMReader()
    reader.DataOnCellsOff()
    reader.SetFileName(filename)
    reader.Update()
    image = reader.GetOutput()
    data = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(image.GetDimensions(), order="F")
    position = np.asarray(reader.GetPosition(), dtype=int)
    spacing = tuple(float(s) for s in image.GetSpacing())
    return data, position, spacing, reader.GetProcessingLog()


def place_in_frame(arr: np.ndarray, offset: Sequence[int], shape: Sequence[int]) -> np.ndarray:
    """Put `arr` into a zero array of `shape`, with arr[0,0,0] landing at `offset`. Parts outside are dropped."""
    out = np.zeros(shape, dtype=arr.dtype)
    src, dst = [], []
    for o, n_src, n_dst in zip(offset, arr.shape, shape):
        lo, hi = max(o, 0), min(o + n_src, n_dst)
        if hi <= lo:
            return out
        dst.append(slice(lo, hi))
        src.append(slice(lo - o, hi - o))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def mask_paths(image_file: str, mask_dir: str) -> Dict[str, str]:
    stem = os.path.splitext(os.path.basename(image_file))[0]
    return {
        "cort": os.path.join(mask_dir, f"{stem}_CORT_MASK.AIM"),
        "trab": os.path.join(mask_dir, f"{stem}_TRAB_MASK.AIM"),
    }


@dataclass
class CaseVolumes:
    name: str
    density: np.ndarray          # float32, mg HA/cm^3, (x, y, z)
    ref_cort: np.ndarray         # bool, (x, y, z)
    ref_trab: np.ndarray
    pred_cort: np.ndarray
    pred_trab: np.ndarray
    spacing: Tuple[float, float, float]  # mm
    crop_offset: Tuple[int, int, int]    # where this crop starts inside the original image, in voxels

    def masks(self, compartment: str) -> Tuple[np.ndarray, np.ndarray]:
        if compartment == "cort":
            return self.ref_cort, self.pred_cort
        if compartment == "trab":
            return self.ref_trab, self.pred_trab
        if compartment == "total":
            return self.ref_cort | self.ref_trab, self.pred_cort | self.pred_trab
        raise ValueError(compartment)


def load_case(
        image_file: str,
        pred_dir: str,
        ref_dir: Optional[str] = None,
        margin: int = 10,
) -> CaseVolumes:
    """Load image (as density), reference masks (from `ref_dir`, default: next to the image) and predicted masks."""
    from bonelab.util.aim_calibration_header import get_aim_density_equation

    ref_dir = ref_dir or os.path.dirname(image_file)
    image, image_pos, spacing, log = read_aim(image_file)
    shape = image.shape

    def load_mask(path: str, predicted: bool) -> np.ndarray:
        data, pos, _, _ = read_aim(path)
        mask = data > 0
        if predicted and mask.shape == shape:
            return mask
        return place_in_frame(mask, pos - image_pos, shape)

    ref_paths, pred_paths = mask_paths(image_file, ref_dir), mask_paths(image_file, pred_dir)
    masks = {
        "ref_cort": load_mask(ref_paths["cort"], False),
        "ref_trab": load_mask(ref_paths["trab"], False),
        "pred_cort": load_mask(pred_paths["cort"], True),
        "pred_trab": load_mask(pred_paths["trab"], True),
    }

    # crop x, y to the union of all masks (+ margin) to save memory; keep every slice
    union = np.zeros(shape[:2], dtype=bool)
    for m in masks.values():
        union |= m.any(axis=2)
    if union.any():
        xs, ys = np.nonzero(union)
        x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, shape[0])
        y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, shape[1])
    else:
        x0, x1, y0, y1 = 0, shape[0], 0, shape[1]
    crop = (slice(x0, x1), slice(y0, y1), slice(None))

    m, b = get_aim_density_equation(log)
    density = image[crop].astype(np.float32) * np.float32(m) + np.float32(b)
    del image

    return CaseVolumes(
        name=os.path.splitext(os.path.basename(image_file))[0],
        density=density,
        spacing=spacing,
        crop_offset=(int(x0), int(y0), 0),
        **{k: v[crop] for k, v in masks.items()},
    )


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def dice_jaccard(ref: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    inter = np.count_nonzero(ref & pred)
    n_ref, n_pred = np.count_nonzero(ref), np.count_nonzero(pred)
    union = n_ref + n_pred - inter
    if n_ref + n_pred == 0:
        return float("nan"), float("nan")
    return 2.0 * inter / (n_ref + n_pred), inter / union


def _surface_2d(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask)


def slice_surface_distances(ref: np.ndarray, pred: np.ndarray, sampling: Tuple[float, float]) -> np.ndarray:
    """Symmetric contour-to-contour distances (mm) in one 2D slice. Empty array if either mask is empty."""
    if not ref.any() or not pred.any():
        return np.empty(0)
    s_ref, s_pred = _surface_2d(ref), _surface_2d(pred)
    d_pred_to_ref = ndi.distance_transform_edt(~s_ref, sampling=sampling)[s_pred]
    d_ref_to_pred = ndi.distance_transform_edt(~s_pred, sampling=sampling)[s_ref]
    return np.concatenate([d_pred_to_ref, d_ref_to_pred])


def compare_case(case: CaseVolumes) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """
    Returns
    - summary: one flat dict of metrics for the whole volume, keys like `cort_dice`, `trab_hd95_mm`
    - per_slice: list of dicts (slice, compartment, dice, ref/pred area)

    Surface distances are measured per axial slice in 2D (contour to contour) and pooled over slices,
    which avoids counting the top and bottom faces of the volume as surface.
    Areas and densities are simple voxel-based values meant for comparing reference and prediction with
    each other; they are not identical to the numbers in Scanco's evaluation reports.
    """
    sx, sy, sz = case.spacing
    pixel_area = sx * sy
    voxel_volume = sx * sy * sz
    n_slices = case.density.shape[2]
    summary: Dict[str, float] = {"n_slices": n_slices, "voxel_size_mm": sx}
    per_slice: List[Dict[str, float]] = []

    for comp in COMPARTMENTS:
        ref, pred = case.masks(comp)
        dice, jac = dice_jaccard(ref, pred)
        n_ref, n_pred = np.count_nonzero(ref), np.count_nonzero(pred)

        distances, n_slices_one_empty = [], 0
        for z in range(n_slices):
            r, p = ref[:, :, z], pred[:, :, z]
            d_z, _ = dice_jaccard(r, p)
            per_slice.append({
                "slice": z,
                "compartment": comp,
                "dice": d_z,
                "ref_area_mm2": np.count_nonzero(r) * pixel_area,
                "pred_area_mm2": np.count_nonzero(p) * pixel_area,
            })
            if r.any() != p.any():
                n_slices_one_empty += 1
            distances.append(slice_surface_distances(r, p, (sx, sy)))
        distances = np.concatenate(distances) if distances else np.empty(0)

        summary.update({
            f"{comp}_dice": dice,
            f"{comp}_jaccard": jac,
            f"{comp}_hd_mm": float(distances.max()) if distances.size else float("nan"),
            f"{comp}_hd95_mm": float(np.percentile(distances, 95)) if distances.size else float("nan"),
            f"{comp}_msd_mm": float(distances.mean()) if distances.size else float("nan"),
            f"{comp}_ref_volume_mm3": n_ref * voxel_volume,
            f"{comp}_pred_volume_mm3": n_pred * voxel_volume,
            f"{comp}_volume_diff_pct": 100.0 * (n_pred - n_ref) / n_ref if n_ref else float("nan"),
            f"{comp}_ref_mean_area_mm2": n_ref * pixel_area / n_slices,
            f"{comp}_pred_mean_area_mm2": n_pred * pixel_area / n_slices,
            f"{comp}_ref_mean_density": float(case.density[ref].mean()) if n_ref else float("nan"),
            f"{comp}_pred_mean_density": float(case.density[pred].mean()) if n_pred else float("nan"),
            f"{comp}_slices_only_one_mask": n_slices_one_empty,
        })

    return summary, per_slice


def pick_slices(per_slice_rows: List[Dict[str, float]], n_slices: int) -> Dict[str, int]:
    """Slices worth looking at: the middle one, and the worst cortical and trabecular Dice."""
    picks = {"middle": n_slices // 2}
    for comp in ("cort", "trab"):
        rows = [r for r in per_slice_rows if r["compartment"] == comp and not np.isnan(r["dice"])]
        if rows:
            picks[f"worst_{comp}"] = int(min(rows, key=lambda r: r["dice"])["slice"])
    return picks


# ---------------------------------------------------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------------------------------------------------

_REF_ONLY = (0.15, 0.45, 1.0)   # blue: in reference, missed by prediction
_PRED_ONLY = (1.0, 0.2, 0.2)    # red: in prediction, not in reference
_BOTH = (0.2, 0.85, 0.3)        # green: agreement


def _overlay(ax, mask_colors, alpha=0.45):
    rgba = None
    for mask, color in mask_colors:
        if rgba is None:
            rgba = np.zeros(mask.shape + (4,), dtype=np.float32)
        rgba[mask, :3] = color
        rgba[mask, 3] = alpha
    if rgba is not None:
        ax.imshow(rgba, interpolation="nearest")


def plot_slice_comparison(case: CaseVolumes, z: int, vmin: float = -400, vmax: float = 1400, fig=None):
    """2x2 figure for slice z: reference, prediction, cortical agreement, trabecular agreement."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if fig is None:
        fig = plt.figure(figsize=(12, 12))
    axs = fig.subplots(2, 2)

    # transpose so x runs left-right and y runs top-bottom
    img = case.density[:, :, z].T
    rc, rt = case.ref_cort[:, :, z].T, case.ref_trab[:, :, z].T
    pc, pt = case.pred_cort[:, :, z].T, case.pred_trab[:, :, z].T

    def show(ax, title):
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()

    show(axs[0, 0], "Reference")
    _overlay(axs[0, 0], [(rc, (1.0, 0.6, 0.0)), (rt, (0.2, 0.6, 1.0))])
    show(axs[0, 1], "Predicted (U-Net)")
    _overlay(axs[0, 1], [(pc, (1.0, 0.6, 0.0)), (pt, (0.2, 0.6, 1.0))])
    axs[0, 1].legend(
        handles=[Patch(color=(1.0, 0.6, 0.0), label="cortical"), Patch(color=(0.2, 0.6, 1.0), label="trabecular")],
        loc="lower right", fontsize=9,
    )

    for ax, (r, p, label) in zip(axs[1], [(rc, pc, "Cortical"), (rt, pt, "Trabecular")]):
        d, _ = dice_jaccard(r, p)
        show(ax, f"{label} agreement (Dice {d:.3f})")
        _overlay(ax, [(r & p, _BOTH), (r & ~p, _REF_ONLY), (~r & p, _PRED_ONLY)], alpha=0.55)
    axs[1, 1].legend(
        handles=[
            Patch(color=_BOTH, label="both"),
            Patch(color=_REF_ONLY, label="reference only"),
            Patch(color=_PRED_ONLY, label="predicted only"),
        ],
        loc="lower right", fontsize=9,
    )

    fig.suptitle(f"{case.name}, slice {z} of {case.density.shape[2] - 1}", fontsize=14)
    fig.tight_layout()
    return fig
