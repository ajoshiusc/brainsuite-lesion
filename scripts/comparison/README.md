# Reproducing the three-arm comparison

Everything in [`docs/comparison_inpainting.md`](../../docs/comparison_inpainting.md) (figures, tables, numbers) is produced by the
scripts in this folder from the outputs of three pipeline arms per subject:

| Arm | Pipeline |
|---|---|
| A | BrainSuite anatomical pipeline + SVReg on the original T1 |
| B | StrokeFill3D inpainting, then the same pipeline (`brainsuite-lesion`) |
| C | 2.5D diffusion-model inpainting, then the same pipeline |

Set the work directory once; all scripts read it (nothing else is hard-coded except dataset locations in `build_cases.py`):

```bash
export LESION_COMPARE_ROOT=$PWD/lesion_compare      # cases/ and out/ live here
export BrainSuiteDir=~/Software/BrainSuite23a
export VENV=$PWD/.venv                              # pip install -e . -e ../StrokeFill3D SimpleITK matplotlib vtk pytest
```

Requirements for the figure scripts: `nibabel`, `SimpleITK`, `scipy`, `matplotlib`, `vtk` (offscreen rendering, no display needed).

## 1. Figures and tables only (from finished runs)

If `$LESION_COMPARE_ROOT/out/<case>/{A,B,C}` already exist:

```bash
cd scripts/comparison
python make_figures.py --out ../../docs/images/comparison --data ../../docs/comparison/data   # aligned slice + surface panels; alignment_qc.json
python roi_compare.py  --out ../../docs/images/comparison --data ../../docs/comparison/data   # ROI scatter plots; roi_summary.json, roi_thickness_*.csv
python build_tables.py --data ../../docs/comparison/data --report ../../docs/comparison_inpainting.md   # refresh the report's tables
```

`lc_common.py` holds the shared logic: the `.dfs` reader, BrainSuite label colors (read from the `brainsuite_labeldescription.xml`
SVReg writes), and the mapping of every arm into the subject's native T1 space.

### Common space

All volumes and surfaces are shown in the subject's **native T1 space** (arm A's grid):

* **A**: native already.
* **C**: the diffusion model only conforms the grid (256³, LIA) and keeps scanner space, so a world-space resample is enough.
* **B**: StrokeFill3D registers the scan to MNI (an affine, about 0.8× scale) and works there. Its saved
  `*.prepared/native_to_training.tfm` is used to resample B's volumes back to native, and `training_to_native.tfm` to move its
  surfaces (DFS vertices are voxel indices of the BrainSuite volume; they are converted to world coordinates and then mapped).

`make_figures.py` also writes `alignment_qc.json` (brain-mask Dice against a reference, fill-centroid offset, fraction of pial
vertices inside the reference brain) so alignment is checked by numbers and not only by eye.

## 2. Full run from the source datasets

Needs access to the datasets and a GPU host for the 2.5D diffusion model (implemented by the neuroLIT package; see `run_diffusion25d.sh`).

```bash
python build_cases.py                      # checks the subjects are in StrokeFill3D v1's final holdout; writes cases/ + caselist.txt
( for a in A B C; do for c in $(cat $LESION_COMPARE_ROOT/caselist.txt); do echo "$c $a"; done; done ) > $LESION_COMPARE_ROOT/joblist.txt

# 2.5D diffusion model on a GPU host (see run_diffusion25d.sh for its environment); copy cases/ and caselist.txt there first
scp -r $LESION_COMPARE_ROOT/cases $LESION_COMPARE_ROOT/caselist.txt run_diffusion25d.sh big_gpu:lit_compare/
ssh big_gpu 'cd lit_compare && nohup ./run_diffusion25d.sh > lit_driver.log 2>&1 &'

# BrainSuite + SVReg, 2 jobs at a time (SVReg uses ~12 GB RAM and several cores each)
cd $LESION_COMPARE_ROOT && cat joblist.txt | xargs -P 2 -L 1 /path/to/scripts/comparison/run_job.sh
```

Then step 1. Concurrency notes: keep one inpainting job per GPU at a time (`run_job.sh` takes a lock for StrokeFill3D;
`run_diffusion25d.sh` is sequential).

## Settings used for the published report

* StrokeFill3D: defaults (lesion mask dilated by 2 voxels).
* 2.5D diffusion model (neuroLIT package): `--dilate 2`, source checkout at commit `9b625f7`, torch 2.6.0 (CUDA 12.4) on an RTX 4090.
* BrainSuite 23a defaults; SVReg atlas `BrainSuiteAtlas1`.
