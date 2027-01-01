"""Lesion-overlap QC for SVReg ROIs.

After inpainting, thickness inside or next to the filled region is an estimate
of normal tissue, not a measurement. This module reports, for every SVReg
label, how much of the label lies within the filled region, so those ROIs can
be excluded or down-weighted in group analyses.
"""

from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def roi_overlap(label_img: np.ndarray, filled_mask: np.ndarray) -> list[dict]:
    """Per-label voxel counts and fraction inside ``filled_mask``."""
    if label_img.shape != filled_mask.shape:
        raise ValueError(
            f"label volume {label_img.shape} and filled mask {filled_mask.shape} "
            "are on different grids"
        )
    labels = np.rint(label_img).astype(np.int64)
    inside = filled_mask > 0
    rows = []
    for lab in np.unique(labels[labels > 0]):
        sel = labels == lab
        n = int(sel.sum())
        n_in = int((sel & inside).sum())
        rows.append(
            {"label": int(lab), "n_voxels": n, "n_in_fill": n_in, "fraction_in_fill": n_in / n}
        )
    return rows


def write_overlap_csv(label_path: Path, mask_path: Path, out_csv: Path) -> list[dict]:
    label = nib.load(str(label_path))
    mask = nib.load(str(mask_path))
    if label.shape[:3] == mask.shape[:3] and np.allclose(label.affine, mask.affine, atol=1e-3):
        mask_data = np.asarray(mask.dataobj)
    else:
        # Same physical space but a different voxel grid or orientation (e.g. a
        # conformed LIA mask against BrainSuite's RAS labels): resample the mask
        # onto the label grid with nearest-neighbour interpolation.
        mask_data = np.asarray(
            resample_from_to(mask, (label.shape[:3], label.affine), order=0).dataobj
        )
    rows = roi_overlap(np.asarray(label.dataobj), mask_data)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "n_voxels", "n_in_fill", "fraction_in_fill"])
        w.writeheader()
        w.writerows(rows)
    return rows
