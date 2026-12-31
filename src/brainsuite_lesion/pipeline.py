"""Pipeline: StrokeFill3D inpainting -> BrainSuite anatomical pipeline (CSE + SVReg)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .qc import write_overlap_csv

DEFAULT_BRAINSUITE_DIRS = ("~/Software/BrainSuite23a", "/opt/BrainSuite23a")


def find_brainsuite(explicit: str | None = None) -> Path:
    candidates = [explicit, os.environ.get("BrainSuiteDir"), *DEFAULT_BRAINSUITE_DIRS]
    for c in candidates:
        if c:
            p = Path(c).expanduser()
            if (p / "bin" / "brainsuite_anatomical_pipeline.sh").is_file():
                return p
    raise FileNotFoundError(
        "BrainSuite not found. Pass --brainsuite-dir or set BrainSuiteDir "
        "(it must contain bin/brainsuite_anatomical_pipeline.sh)."
    )


def inpaint_command(image: Path, mask: Path, output: Path, extra: list[str]) -> list[str]:
    return ["strokefill-inpaint", "--image", str(image), "--lesion-mask", str(mask),
            "--output", str(output), *extra]


def brainsuite_command(brainsuite_dir: Path, t1: Path, extra: list[str]) -> list[str]:
    return [str(brainsuite_dir / "bin" / "brainsuite_anatomical_pipeline.sh"), str(t1), *extra]


def run(cmd: list[str], env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def process_subject(
    image: Path,
    lesion_mask: Path,
    outdir: Path,
    subject: str,
    brainsuite_dir: str | None = None,
    strokefill_args: list[str] | None = None,
    svreg_args: list[str] | None = None,
    skip_inpaint: bool = False,
) -> Path:
    """Run the full pipeline; returns the BrainSuite output directory."""
    bs_dir = find_brainsuite(brainsuite_dir)
    inp_dir = outdir / "inpaint"
    bs_out = outdir / "brainsuite"
    inp_dir.mkdir(parents=True, exist_ok=True)
    bs_out.mkdir(parents=True, exist_ok=True)

    filled = inp_dir / f"{subject}_inpainted_T1.nii.gz"
    fill_mask = Path(str(filled) + ".mask.nii.gz")  # written by strokefill-inpaint
    if not skip_inpaint:
        run(inpaint_command(image, lesion_mask, filled, strokefill_args or []))
    elif not filled.is_file():
        raise FileNotFoundError(f"--skip-inpaint given but {filled} does not exist")

    # BrainSuite writes its outputs next to the input, with the file name as prefix.
    t1 = bs_out / f"{subject}.nii.gz"
    shutil.copyfile(filled, t1)
    env = dict(os.environ, BrainSuiteDir=str(bs_dir))
    run(brainsuite_command(bs_dir, t1, svreg_args or []), env=env)

    label = bs_out / f"{subject}.svreg.label.nii.gz"
    if label.is_file() and fill_mask.is_file():
        write_overlap_csv(label, fill_mask, outdir / "qc" / f"{subject}_roi_fill_overlap.csv")
    else:
        print(f"warning: skipped ROI overlap QC (need {label} and {fill_mask})")
    return bs_out
