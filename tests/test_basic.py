import numpy as np
import pytest

from brainsuite_lesion.pipeline import brainsuite_command, find_brainsuite, inpaint_command
from brainsuite_lesion.qc import roi_overlap
from pathlib import Path


def test_roi_overlap():
    lab = np.zeros((4, 4, 4)); lab[:2] = 1; lab[2:] = 2
    m = np.zeros_like(lab); m[0] = 1; m[2:] = 1
    rows = {r["label"]: r for r in roi_overlap(lab, m)}
    assert rows[1]["fraction_in_fill"] == 0.5
    assert rows[2]["fraction_in_fill"] == 1.0


def test_grid_mismatch():
    with pytest.raises(ValueError):
        roi_overlap(np.zeros((2, 2, 2)), np.zeros((3, 3, 3)))


def test_commands():
    c = inpaint_command(Path("a.nii.gz"), Path("m.nii.gz"), Path("o.nii.gz"), ["--dilation", "3"])
    assert c[0] == "strokefill-inpaint" and c[-2:] == ["--dilation", "3"]
    assert brainsuite_command(Path("/bs"), Path("t.nii.gz"), ["-U"])[-2:] == ["t.nii.gz", "-U"]


def test_find_brainsuite_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("BrainSuiteDir", raising=False)
    monkeypatch.setattr("brainsuite_lesion.pipeline.DEFAULT_BRAINSUITE_DIRS", ())
    with pytest.raises(FileNotFoundError):
        find_brainsuite(str(tmp_path))


def test_overlap_csv_resamples_reoriented_mask(tmp_path):
    import nibabel as nib

    from brainsuite_lesion.qc import write_overlap_csv

    label = np.zeros((6, 6, 6), dtype=np.int16)
    label[1:4, 1:4, 1:4] = 5
    mask = np.zeros_like(label)
    mask[1:3, 1:4, 1:4] = 1  # half of the label, in RAS
    ras = np.eye(4)
    nib.save(nib.Nifti1Image(label, ras), tmp_path / "label.nii.gz")
    # same mask stored with axis 0 flipped (an "L" instead of "R" orientation)
    flip = np.diag([-1.0, 1, 1, 1])
    flip[0, 3] = 5
    nib.save(nib.Nifti1Image(mask[::-1], flip), tmp_path / "mask.nii.gz")
    rows = write_overlap_csv(tmp_path / "label.nii.gz", tmp_path / "mask.nii.gz", tmp_path / "o.csv")
    assert rows[0]["n_voxels"] == 27 and rows[0]["n_in_fill"] == 18
