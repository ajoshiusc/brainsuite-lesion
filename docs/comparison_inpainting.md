# Does lesion inpainting help BrainSuite? A three-arm comparison on held-out lesion cases

*Generated 2026-12-31. Research software, not clinical. Read the [limitations](#limitations) before drawing conclusions.*

## Summary

We ran five held-out lesion scans (one per lesion cohort of StrokeFill3D's training data) through the BrainSuite anatomical pipeline (cortical extraction, SVReg, PVC thickness) three ways:

| Arm | What is given to BrainSuite |
|---|---|
| **A** | the original T1, default pipeline, no inpainting |
| **B** | the T1 after [StrokeFill3D](https://github.com/ajoshiusc/StrokeFill3D) inpainting (processed in MNI 1 mm space) |
| **C** | the T1 after inpainting with a 2.5D diffusion model (native scanner space, conformed to a 256³ grid) |

All figures show the three arms **in the same space**, the subject's native T1 (see [Alignment](#alignment)), so the columns can be compared directly.

What we saw (one subject per cohort, so treat these as observations, not statistics):

1. **Completion.** Arm B completed on all 5 subjects. Arms A and C each completed on 4 of 5. On the ATLAS subject both produced an **empty BSE brain mask** (0 voxels; this scan is distributed pre-skull-stripped) and later crashed with a segmentation fault in `pialmesh`. Arm B's input went through StrokeFill3D's own skull-stripping and did not fail. An empty mask is the most likely cause of the crash, but we have not confirmed it by rerunning with a hand-made mask.
2. **Brain extraction and cortex near the lesion.** Without inpainting, or with the 2.5D diffusion model, the skull-strip mask and cortex mask show holes, fragments or a leftover chunk next to the lesion in the EPIBIOS and EPISURG slices shown. With StrokeFill3D the brain mask is intact in the EPIBIOS slice.
3. **Surfaces.** Inpainting makes the pial surface cover the lesion region: for the EPISURG resection only 377 surface vertices fall in the lesion without inpainting, against 5,559 (B) and 5,247 (C) with it.
4. **Thickness away from the fill.** The arms disagree by roughly 0.1–1.2 mm in ROI mean thickness **even in ROIs that are far from the fill**, and that disagreement is often as large as it is near the fill. So most of the thickness differences between arms are **not** a local fill effect. They are global (lesion-dependent tissue classification, resampling, space). Thickness differences between arms should not be read as "the fill changed the thickness".
5. **Thickness inside the fill** is an estimate of normal tissue, not a measurement, in both B and C. The fraction of SVReg ROIs with more than 10 % of their voxels in the fill is in the table below.

## Design

### Subjects (all held out)

All subjects come from the final holdout of StrokeFill3D's published `hierarchical_rf_v1` model, and we checked that none appears in that model's train or validation banks. Lesion masks were put on each T1's grid by physical-space nearest-neighbour resampling where they differed.

| Cohort | Subject | Lesion | Lesion voxels (native mask) |
|---|---|---|---|
| ARC | `sub-M2208` | stroke | 9,244 |
| ATLAS | `sub-r038s001` | stroke | 1,508 |
| BraTS 2023 | `BraTS-GLI-00296-000` | glioma (whole tumor incl. edema) | 33,412 |
| EPIBIOS | `3_17_0172` | traumatic brain injury | 28,361 |
| EPISURG | `sub-0135` | epilepsy surgery (resection) | 19,920 |

ATLAS and BraTS scans are distributed skull-stripped, so they do not test skull-stripping of a scalp and skull (but see ATLAS below: BSE can fail on pre-stripped input). For BraTS, the mask is `seg > 0`, which includes edema.

### Settings

- **A:** `brainsuite_anatomical_pipeline.sh` (BrainSuite 23a) on the original T1.
- **B:** `brainsuite-lesion` (this repo): `strokefill-inpaint` with default settings (lesion mask dilated by 2 voxels), then the same pipeline.
- **C:** the 2.5D diffusion model, with the lesion mask dilated by 2 voxels. It is implemented here by the [neuroLIT](https://github.com/Deep-MI/neurolit) package (`lit-inpainting --dilate 2`, source checkout at commit `9b625f7`, torch 2.6 with CUDA 12.4), then the same pipeline on the inpainted result, using the wrapper with `--skip-inpaint`.
- B's thickness, labels and surfaces are computed by BrainSuite in MNI 1 mm space (the space StrokeFill3D outputs); A and C are computed in native space. For display and for sampling the fill mask, B is mapped back to native space (below).
- ROI analyses sample each arm's own lesion or fill mask at each vertex. SVReg ROI identities are atlas-based, so the same ROI can be compared across arms.

### Alignment

Every volume and surface is placed in the subject's **native T1 space**, using the same slices and the same camera for all arms:

- **A** is native already. **C**: the diffusion model conforms the grid but keeps scanner space, so it needs only a world-space resample. **B**: StrokeFill3D registers the scan to MNI with an affine (about 0.8× scale for ARC) and works there; B's volumes are resampled back with its saved `native_to_training.tfm`, and its surfaces are moved with `training_to_native.tfm`. So A↔C is a pure world-space match, and B is the exact inverse of StrokeFill3D's own normalization, followed by interpolation.
- Slices are taken at the centroid of the **original** lesion for every arm (white outline = original lesion).
- The surface panels use a single camera framing for all arms (shared bounding box, parallel projection).

Alignment check, against a reference brain mask (arm A's BSE mask; the non-zero native T1 when A's BSE mask is empty):

<!-- BEGIN:align -->
| Cohort | Arm | BSE mask voxels | Brain-mask Dice vs reference | Fill-centroid offset (mm) | Pial vertices inside reference brain (+3 vox) |
|---|---|---|---|---|---|
| ARC | A | 1,140,232 | – | 0.0 | 100.0% |
| ARC | B | 1,133,373 | 0.979 | 1.0 | 100.0% |
| ARC | C | 1,107,588 | 0.985 | 1.4 | 100.0% |
| ATLAS | A | 0 | 0.000 | 0.0 | – |
| ATLAS | B | 1,669,324 | 0.975 | 0.8 | 100.0% |
| ATLAS | C | 0 | 0.000 | 1.5 | – |
| BraTS 2023 | A | 1,512,859 | – | 0.0 | 100.0% |
| BraTS 2023 | B | 1,503,511 | 0.993 | 1.9 | 100.0% |
| BraTS 2023 | C | 1,531,878 | 0.994 | 3.0 | 100.0% |
| EPIBIOS | A | 1,211,008 | – | 0.0 | 100.0% |
| EPIBIOS | B | 1,228,905 | 0.957 | 2.9 | 99.1% |
| EPIBIOS | C | 1,314,511 | 0.943 | 4.8 | 98.9% |
| EPISURG | A | 1,721,639 | – | 0.0 | 100.0% |
| EPISURG | B | 1,835,050 | 0.942 | 1.0 | 99.6% |
| EPISURG | C | 1,711,862 | 0.975 | 1.2 | 99.9% |
<!-- END:align -->

Brain-mask Dice is 0.94–0.99 for the inpainted arms and at least 98.9 % of pial vertices lie inside the reference brain (with a 3-voxel margin), so the arms are well aligned. The fill centroid sits within 0.8–3.0 mm of the original lesion centroid in most cases; it is off by up to 4.8 mm where the fill mask is multi-component and dilated (EPIBIOS). The ATLAS rows for arms A and C read 0 because their BSE mask is empty (see ATLAS below), not because of misalignment. The Dice values compare different brain extractions (each arm's own BSE mask), so they also include real segmentation differences and are not a pure registration error.

## Results

Figure conventions: the lesion or fill region is yellow in the slice panels and red on the surfaces (original lesion in A, dilated fill mask in B and C), and the white outline is the original lesion in every arm. ROI colors on the surfaces are BrainSuite's own label colors, read from the `brainsuite_labeldescription.xml` that SVReg writes next to each run (identical in all arms, BrainSuiteAtlas1). Each subject has a **slice panel** (every pipeline stage), a **surface panel** (pial surface with fill, SVReg parcellation, thickness), and a **scatter** of ROI mean thickness, arm against arm.

### ARC `sub-M2208` (stroke)

![ARC aligned slices](images/comparison/aligned_slices_arc_sub-M2208.png)
![ARC aligned surfaces](images/comparison/aligned_surfaces_arc_sub-M2208.png)
![ARC ROI thickness](images/comparison/roiscatter_arc_sub-M2208.png)

The lesion is periventricular and touches little cortex. All three arms complete. Without inpainting, the PVC tissue classification is visibly different: PVC label 3 (white matter in BrainSuite's label table) has about 48k voxels in A against about 489k in B and 295k in C. Median thickness is 3.51 mm in A against 2.78 mm (B) and 2.57 mm (C).

### ATLAS `sub-r038s001` (stroke)

![ATLAS aligned slices](images/comparison/aligned_slices_atlas_sub-r038s001.png)
![ATLAS aligned surfaces](images/comparison/aligned_surfaces_atlas_sub-r038s001.png)

A small lesion (1,508 voxels). In arms A and C, BSE returned an **empty brain mask** (0 voxels) on this pre-skull-stripped scan, so every later stage is empty, and `pialmesh` then crashed with a segmentation fault. No pial surface, SVReg or thickness exist for A or C, and the panel shows them as unavailable. Arm B completed, so no cross-arm thickness comparison is possible here. This is a failure of BSE on a scan that has no scalp or skull, and not a lesion-specific one, but it also shows that the default pipeline gives no safety net for such input.

### BraTS `BraTS-GLI-00296-000` (glioma)

![BraTS aligned slices](images/comparison/aligned_slices_brats_BraTS-GLI-00296-000.png)
![BraTS aligned surfaces](images/comparison/aligned_surfaces_brats_BraTS-GLI-00296-000.png)
![BraTS ROI thickness](images/comparison/roiscatter_brats_BraTS-GLI-00296-000.png)

Without inpainting (A) the tumor is segmented as its own tissue pattern and the cortex mask wraps around it. StrokeFill3D (B) replaces it with normal-looking tissue, and its thickness is close to A (median 2.15 vs 2.03 mm; ROI MAE 0.51 mm away from and 0.24 mm near the fill). **The 2.5D diffusion arm (C) shows a brain-wide tissue-classification problem here:** PVC label 3 (white matter) is 1.9 % of classified voxels in C against 23.7 % in A and 31.3 % in B, and C's median thickness is inflated to 3.02 mm. It differs from A and B by about 1.1 mm both away from and near the fill, so this is not a local fill effect. We did not investigate the cause (possibly the contrast or intensity scale of the diffusion output).

### EPIBIOS `3_17_0172` (traumatic brain injury)

![EPIBIOS aligned slices](images/comparison/aligned_slices_epibios_3_17_0172.png)
![EPIBIOS aligned surfaces](images/comparison/aligned_surfaces_epibios_3_17_0172.png)
![EPIBIOS ROI thickness](images/comparison/roiscatter_epibios_3_17_0172.png)

With a temporal-frontal lesion, the skull-strip mask has holes (A) or a leftover fragment (C). B's brain mask is intact. The three arms agree well on thickness away from the fill (A against C mean absolute difference 0.10 mm).

### EPISURG `sub-0135` (resection)

![EPISURG aligned slices](images/comparison/aligned_slices_episurg_sub-0135.png)
![EPISURG aligned surfaces](images/comparison/aligned_surfaces_episurg_sub-0135.png)
![EPISURG ROI thickness](images/comparison/roiscatter_episurg_sub-0135.png)

Inpainting gives the surface coverage over the resection (see the vertex counts in the summary). In the slice shown, B and C cover only part of the brain (temporal lobes and cerebellum). This is the slice through the lesion centroid in each arm's space, and we have not checked whether the rest of the brain is complete in those arms.

## Thickness away from versus near the fill

**Method.** ROI = SVReg cortical label per hemisphere (66 ROIs in common across arms; ROIs with fewer than 50 vertices dropped). ROI thickness = mean of the per-vertex PVC thickness (`*.pvc-thickness_0-6mm.*.mid.cortex.dfs`, values > 0). Labels come from the SVReg-registered pial surface and are transferred to the thickness mesh by nearest vertex (identical meshes in all but the BraTS right hemisphere, where the meshes differ by a few dozen vertices). An ROI is **near the fill** if at least 1 % of its pial vertices lie within 5 voxels of the lesion or fill mask **in any arm**, so the same ROI set is compared for every pair. Everything else is **away**.

**Reading the table.** Each cell is the mean absolute difference in ROI thickness in mm, with the mean signed difference in parentheses (second arm minus first). If the fill itself drove the disagreement, "near" would be clearly worse than "away". It is not, consistently.

<!-- BEGIN:roi -->
| Cohort | ROIs away / near | A→B away | A→B near | A→C away | A→C near | B→C away | B→C near |
|---|---|---|---|---|---|---|---|
| ARC | 53 / 13 | 0.92 (-0.90) | 0.57 (-0.56) | 1.08 (-1.08) | 0.63 (-0.63) | 0.34 (-0.18) | 0.18 (-0.07) |
| ATLAS | – | – | – | – | – | – | – |
| BraTS 2023 | 54 / 12 | 0.51 (-0.16) | 0.24 (+0.04) | 1.13 (+0.99) | 1.16 (+1.14) | 1.15 (+1.14) | 1.11 (+1.09) |
| EPIBIOS | 47 / 19 | 0.36 (+0.21) | 0.67 (+0.33) | 0.10 (+0.01) | 0.49 (+0.38) | 0.34 (-0.19) | 0.39 (+0.05) |
| EPISURG | 55 / 11 | 0.87 (-0.84) | 1.24 (-1.24) | 0.69 (-0.69) | 0.78 (-0.78) | 0.26 (+0.15) | 0.55 (+0.46) |
<!-- END:roi -->

- In ARC and EPISURG the A→B and A→C differences are about 0.7–1.1 mm **away** from the fill. Near the fill they are smaller in ARC (0.6 mm) and similar or somewhat larger in EPISURG (0.8–1.2 mm). The inpainted arms are thinner than A by roughly that amount in the away ROIs too, which points to a global effect of the lesion or of the input, and not only to the fill.
- In EPIBIOS, ROIs near the fill disagree more than ROIs away from it for A→B and A→C. In BraTS, A→C and B→C differ by about 1.1 mm both away and near the fill, because arm C's tissue classification is off across the whole brain; A→B is 0.51 mm away and 0.24 mm near.
- B→C is the closest pair in ARC and EPISURG (0.26–0.34 mm away from the fill), and not in BraTS.

Median cortical thickness over all vertices (mm):

<!-- BEGIN:median -->
| Cohort | A | B | C |
|---|---|---|---|
| ARC | 3.51 | 2.78 | 2.57 |
| ATLAS | n/a | 1.70 | n/a |
| BraTS 2023 | 2.03 | 2.15 | 3.02 |
| EPIBIOS | 2.40 | 2.59 | 2.50 |
| EPISURG | 2.88 | 2.11 | 2.26 |
<!-- END:median -->

Number of SVReg ROIs with more than 10 % of their voxels in the fill, out of 170 (a volumetric QC written by `brainsuite-lesion`):

<!-- BEGIN:overlap -->
| Cohort | B: StrokeFill3D | C: 2.5D diffusion |
|---|---|---|
| ARC | 6 / 170 | 10 / 170 |
| ATLAS | 1 / 170 | – |
| BraTS 2023 | 7 / 170 | 14 / 170 |
| EPIBIOS | 17 / 170 | 18 / 170 |
| EPISURG | 6 / 170 | 5 / 170 |
<!-- END:overlap -->

Per-ROI values are in [`comparison/data/`](comparison/data/).

## Limitations

- **One subject per cohort.** Nothing here is a statistic. The ATLAS subject supplies no thickness comparison at all.
- **No ground truth.** There is no lesion-free scan of the same brain, so we cannot say which thickness is "right". The analysis can show where arms differ, not which one is accurate. The planned validation (intact scans with simulated lesions, thickness error against distance from the lesion) would answer that.
- **Space and resolution are confounded with the method.** B is processed in MNI 1 mm space and only mapped back to native for display; A and C are processed natively. Part of the away-from-fill disagreement may come from resampling and preprocessing and not from the lesion. An intact-scan control run through all three routes would separate these.
- **Qualitative views.** Slices and surfaces are matched across arms, but one slice through the lesion centroid is not the whole brain, and the lateral/medial camera angles on the surfaces were borrowed from another project and not validated for BrainSuite surfaces.
- **Defaults only.** No tuning of BrainSuite, SVReg, StrokeFill3D (beyond defaults) or the 2.5D diffusion model (dilation 2).
- **A wrapper bug was found and fixed while running this.** `brainsuite-lesion`'s ROI-overlap QC required identical affines and failed for the 2.5D diffusion model's output, which is LIA against BrainSuite's RAS labels. It now resamples the mask onto the label grid; the fix has a unit test.
- **Possible data-access limits.** The figures show images derived from public research cohorts. Check each source's terms before publishing images.

## Reproducing

Code for every figure, table and number in this report is in [`scripts/comparison/`](../scripts/comparison/), with a [README](../scripts/comparison/README.md) that gives the commands (figures only from finished runs, or the full run from the source datasets). The scripts take the work directory from `LESION_COMPARE_ROOT`; only `build_cases.py` contains dataset locations, as overridable defaults.

```bash
export LESION_COMPARE_ROOT=/path/to/lesion_compare
cd scripts/comparison
python make_figures.py --out ../../docs/images/comparison --data ../../docs/comparison/data
python roi_compare.py  --out ../../docs/images/comparison --data ../../docs/comparison/data
python build_tables.py --data ../../docs/comparison/data --report ../../docs/comparison_inpainting.md
```
