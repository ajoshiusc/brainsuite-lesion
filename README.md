# brainsuite-lesion

Run the full [BrainSuite](https://brainsuite.org) anatomical pipeline, including cortical surface extraction, cortical thickness and SVReg surface/volume registration, on brains with lesions that would otherwise fail to process.

Lesions (stroke, resection cavities) often break skull stripping, tissue classification, cortical extraction or registration. This tool first fills the lesion with [StrokeFill3D](https://github.com/ajoshiusc/StrokeFill3D), which replaces it with an estimate of normal-appearing tissue. It then runs BrainSuite's `brainsuite_anatomical_pipeline.sh` (cortical extraction, then SVReg, thickness and ROI statistics) on the filled T1.

> Research software, not validated for clinical use. Filled tissue is an estimate, so **thickness in and next to the filled region is not a measurement.** The pipeline reports how much of each SVReg ROI lies in the fill so those ROIs can be excluded or down-weighted in thickness studies.

## Pipeline

1. `strokefill-inpaint`: skull-strip, bias-correct, align to MNI (1 mm), fill the lesion.
2. `brainsuite_anatomical_pipeline.sh` on the filled T1: BSE, BFC, PVC, Cerebro, cortex, pial/inner surfaces, SVReg, thickness (PVC), thickness-to-atlas, stats.
3. QC: `qc/<subject>_roi_fill_overlap.csv`, giving for each SVReg label the fraction of its voxels inside the filled region.

All outputs are in StrokeFill3D's MNI space (it does not export native space).

## Install

Requires Python 3.10+, [StrokeFill3D](https://github.com/ajoshiusc/StrokeFill3D) (provides `strokefill-inpaint`) and a BrainSuite install (developed against 23a).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ../StrokeFill3D          # or: pip install git+https://github.com/ajoshiusc/StrokeFill3D
pip install -e .
```

## Usage

```bash
brainsuite-lesion \
  --image T1.nii.gz --lesion-mask lesion.nii.gz \
  --outdir out/sub-01 --brainsuite-dir ~/Software/BrainSuite23a
```

- `--subject ID` sets the output prefix (default: T1 file stem).
- `--strokefill-arg=--dilation=3` passes options to `strokefill-inpaint` (repeatable).
- `--skip-inpaint` reuses an existing `out/.../inpaint/<subject>_inpainted_T1.nii.gz`.
- Arguments after `--` go to SVReg, e.g. `-- -U` for single-threaded.

The BrainSuite install is found from `--brainsuite-dir`, `$BrainSuiteDir`, or `~/Software/BrainSuite23a`.

Review the inpainted T1, the surfaces and the SVReg labels in the BrainSuite GUI before using results.

## Status

Version 0.1.0: the orchestration and QC code are unit-tested, but the pipeline has not yet been validated end to end on lesioned data. A validation against intact scans with simulated lesions (thickness error versus lesion distance) is planned.

## Acknowledgements

Parts of the code and documentation were developed with assistance from Claude (Anthropic), under the author's direction and review. The author is responsible for the content.

## License

GPL-3.0 (see [LICENSE](LICENSE)). BrainSuite and StrokeFill3D (Apache-2.0) are separate software with their own licenses.
