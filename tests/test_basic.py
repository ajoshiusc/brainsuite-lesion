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
