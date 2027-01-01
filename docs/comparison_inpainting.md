# Does lesion inpainting help BrainSuite? A three-arm comparison on held-out lesion cases

*Generated 2026-12-31. Research software, not clinical. Read the [limitations](#limitations) before drawing conclusions.*

## Summary

We ran five held-out lesion scans (one per lesion cohort of StrokeFill3D's training data) through the BrainSuite anatomical pipeline (cortical extraction, SVReg, PVC thickness) three ways:

| Arm | What is given to BrainSuite |
|---|---|
| **A** | the original T1, default pipeline, no inpainting |
| **B** | the T1 after [StrokeFill3D](https://github.com/ajoshiusc/StrokeFill3D) inpainting (MNI 1 mm space) |
| **C** | the T1 after [NeuroLIT](https://github.com/Deep-MI/neurolit) inpainting (native grid, conformed to 256³) |

What we saw (one subject per cohort, so treat these as observations, not statistics):

1. **Completion.** Arm B completed on all 5 subjects. Arm A and arm C each completed on 4 of 5: on the ATLAS subject both crashed with a segmentation fault in `pialmesh` (pial surface step). B did not crash there. Both crashing arms are native-space, and B is MNI; we have **not** tested whether the grid, and not the lesion, causes the crash.
2. **Brain extraction and cortex near the lesion.** Without inpainting, or with NeuroLIT, the skull-strip mask and cortex mask show holes, fragments or a leftover chunk next to the lesion in the EPIBIOS and EPISURG slices shown. With StrokeFill3D the brain mask is intact in the EPIBIOS slice.
3. **Surfaces.** Inpainting makes the pial surface cover the lesion region: for the EPISURG resection only 377 surface vertices fall in the lesion without inpainting, against 5,559 (B) and 5,247 (C) with it.
4. **Thickness away from the fill.** The arms disagree by roughly 0.1–1.3 mm in ROI mean thickness **even in ROIs that are far from the fill**, and that disagreement is often as large as it is near the fill. So most of the thickness differences between arms are **not** a local fill effect. They are global (lesion-dependent tissue classification, resampling, space). Thickness differences between arms should not be read as "the fill changed the thickness".
5. **Thickness inside the fill** is an estimate of normal tissue, not a measurement, in both B and C. The fraction of SVReg ROIs with more than 10 % of their voxels in the fill is in the table below.

## Design

### Subjects (all held out)

All subjects come from the final holdout of StrokeFill3D's published `hierarchical_rf_v1` model, and we checked that none appears in that model's train or validation banks. Lesion masks were put on each T1's grid by physical-space nearest-neighbour resampling where they differed.

| Cohort | Subject | Lesion | Lesion voxels (native mask) |
|---|---|---|---|
| ARC | `sub-M2208` | stroke | 9,244 |
| ATLAS | `sub-r038s001` | stroke | 1,508 |
| BraTS 2023 | `BraTS-GLI-00043-000` | glioma (whole tumor incl. edema) | 98,719 |
| EPIBIOS | `3_17_0172` | traumatic brain injury | 28,361 |
| EPISURG | `sub-0135` | epilepsy surgery (resection) | 19,920 |

ATLAS and BraTS scans are distributed skull-stripped, so they do not test skull-stripping failure. For BraTS, the mask is `seg > 0`, which includes edema.

### Settings

- **A:** `brainsuite_anatomical_pipeline.sh` (BrainSuite 23a) on the original T1.
- **B:** `brainsuite-lesion` (this repo): `strokefill-inpaint` with default settings (lesion mask dilated by 2 voxels), then the same pipeline.
- **C:** `lit-inpainting --dilate 2` (NeuroLIT source checkout at commit `9b625f7`, torch 2.6 with CUDA 12.4), then the same pipeline on the inpainted result, using the wrapper with `--skip-inpaint`.
- The inpainted T1 is in a different space from the original for B (MNI 1 mm) and C (conformed 256³, LIA). All panels show each arm in **its own space**, with slices through that arm's lesion centroid, so the slices are not at matched anatomical positions.
- The surface and ROI analyses sample each arm's own lesion or fill mask at each vertex. SVReg ROI identities are atlas-based, so the same ROI can be compared across arms.

## Results

Figure conventions: yellow/red is the lesion or fill region (original mask in A, dilated fill mask in B and C). ROI colors on the surfaces are BrainSuite's own label colors, read from the `brainsuite_labeldescription.xml` that SVReg writes next to each run (identical in all arms, BrainSuiteAtlas1). Each subject has a **slice panel** (every pipeline stage), a **surface panel** (pial surface with fill, SVReg parcellation, thickness), and a **scatter** of ROI mean thickness, arm against arm.

### ARC `sub-M2208` (stroke)

![ARC slice panel](images/comparison/panel_arc_sub-M2208.png)
![ARC surfaces](images/comparison/surf_arc_sub-M2208.png)
![ARC ROI thickness](images/comparison/roiscatter_arc_sub-M2208.png)

The lesion is periventricular and touches little cortex. All three arms complete. Without inpainting, the PVC tissue classification is visibly different: PVC label 3 has about 48k voxels in A against about 489k in B and 295k in C. We did not check what that label is or why it changes (a class-order difference versus a real segmentation difference). Median thickness is 3.51 mm in A against 2.78 mm (B) and 2.57 mm (C).

### ATLAS `sub-r038s001` (stroke)

![ATLAS slice panel](images/comparison/panel_atlas_sub-r038s001.png)
![ATLAS surfaces](images/comparison/surf_atlas_sub-r038s001.png)

A small lesion (1,508 voxels). Arms A and C crashed in `pialmesh` and have no pial surface, SVReg or thickness. Arm B completed, so no cross-arm thickness comparison is possible here.

### BraTS `BraTS-GLI-00043-000` (glioma)

![BraTS slice panel](images/comparison/panel_brats_BraTS-GLI-00043-000.png)
![BraTS surfaces](images/comparison/surf_brats_BraTS-GLI-00043-000.png)
![BraTS ROI thickness](images/comparison/roiscatter_brats_BraTS-GLI-00043-000.png)

Without inpainting the tumor is segmented as its own tissue pattern and the cortex mask wraps around it. StrokeFill3D replaces it with normal-looking tissue. NeuroLIT fills the region, but the fill stays darker and mottled in this slice and the cortex mask keeps a hole there. **B's thickness looks implausible here:** median 1.30 mm, and ROI means correlate weakly with A and C (r ≈ 0.1–0.2 away from the fill). Treat this subject's B thickness as unreliable until the cause is understood.

### EPIBIOS `3_17_0172` (traumatic brain injury)

![EPIBIOS slice panel](images/comparison/panel_epibios_3_17_0172.png)
![EPIBIOS surfaces](images/comparison/surf_epibios_3_17_0172.png)
![EPIBIOS ROI thickness](images/comparison/roiscatter_epibios_3_17_0172.png)

With a temporal-frontal lesion, the skull-strip mask has holes (A) or a leftover fragment (C). B's brain mask is intact. The three arms agree well on thickness away from the fill (A against C mean absolute difference 0.10 mm).

### EPISURG `sub-0135` (resection)

![EPISURG slice panel](images/comparison/panel_episurg_sub-0135.png)
![EPISURG surfaces](images/comparison/surf_episurg_sub-0135.png)
![EPISURG ROI thickness](images/comparison/roiscatter_episurg_sub-0135.png)

Inpainting gives the surface coverage over the resection (see the vertex counts in the summary). In the slice shown, B and C cover only part of the brain (temporal lobes and cerebellum). This is the slice through the lesion centroid in each arm's space, and we have not checked whether the rest of the brain is complete in those arms.

## Thickness away from versus near the fill

**Method.** ROI = SVReg cortical label per hemisphere (66 ROIs in common across arms; ROIs with fewer than 50 vertices dropped). ROI thickness = mean of the per-vertex PVC thickness (`*.pvc-thickness_0-6mm.*.mid.cortex.dfs`, values > 0). Labels come from the SVReg-registered pial surface and are transferred to the thickness mesh by nearest vertex (identical meshes in all but the BraTS right hemisphere, where the meshes differ by a few dozen vertices). An ROI is **near the fill** if at least 1 % of its pial vertices lie within 5 voxels of the lesion or fill mask **in any arm**, so the same ROI set is compared for every pair. Everything else is **away**.

**Reading the table.** Each cell is the mean absolute difference in ROI thickness in mm, with the mean signed difference in parentheses (second arm minus first). If the fill itself drove the disagreement, "near" would be clearly worse than "away". It is not, consistently.

| Cohort | ROIs away / near | A→B away | A→B near | A→C away | A→C near | B→C away | B→C near |
|---|---|---|---|---|---|---|---|
| ARC | 53 / 13 | 0.92 (-0.90) | 0.57 (-0.56) | 1.08 (-1.08) | 0.63 (-0.63) | 0.34 (-0.18) | 0.18 (-0.07) |
| ATLAS | – | – | – | – | – | – | – | only one arm has surfaces |
| BraTS 2023 | 51 / 15 | 1.32 (-1.31) | 1.65 (-1.61) | 0.43 (-0.33) | 0.81 (-0.70) | 1.00 (+0.97) | 0.97 (+0.91) |
| EPIBIOS | 47 / 19 | 0.36 (+0.21) | 0.67 (+0.33) | 0.10 (+0.01) | 0.49 (+0.38) | 0.34 (-0.19) | 0.39 (+0.05) |
| EPISURG | 55 / 11 | 0.87 (-0.84) | 1.24 (-1.24) | 0.69 (-0.69) | 0.78 (-0.78) | 0.26 (+0.15) | 0.55 (+0.46) |

- In ARC and EPISURG the A→B and A→C differences are about 0.7–1.1 mm **away** from the fill. Near the fill they are smaller in ARC (0.6 mm) and similar or somewhat larger in EPISURG (0.8–1.2 mm). The inpainted arms are thinner than A by roughly that amount in the away ROIs too, which points to a global effect of the lesion or of the input, and not only to the fill.
- In EPIBIOS and BraTS, ROIs near the fill disagree more than ROIs away from it for A→C.
- B→C is the closest pair in ARC and EPISURG (0.26–0.34 mm away from the fill), and not in BraTS.

Median cortical thickness over all vertices (mm):

| Cohort | A | B | C |
|---|---|---|---|
| ARC | 3.51 | 2.78 | 2.57 |
| ATLAS | n/a | 1.70 | n/a |
| BraTS 2023 | 2.35 | 1.30 | 2.00 |
| EPIBIOS | 2.40 | 2.59 | 2.50 |
| EPISURG | 2.88 | 2.11 | 2.26 |

Number of SVReg ROIs with more than 10 % of their voxels in the fill, out of 170 (a volumetric QC written by `brainsuite-lesion`):

| Cohort | B: StrokeFill3D | C: NeuroLIT |
|---|---|---|
| ARC | 6 / 170 | 10 / 170 |
| ATLAS | 1 / 170 | – |
| BraTS 2023 | 26 / 170 | 31 / 170 |
| EPIBIOS | 17 / 170 | 18 / 170 |
| EPISURG | 6 / 170 | 5 / 170 |

Per-ROI values are in [`comparison/data/`](comparison/data/).

## Limitations

- **One subject per cohort.** Nothing here is a statistic. The ATLAS subject supplies no thickness comparison at all.
- **No ground truth.** There is no lesion-free scan of the same brain, so we cannot say which thickness is "right". The analysis can show where arms differ, not which one is accurate. The planned validation (intact scans with simulated lesions, thickness error against distance from the lesion) would answer that.
- **Space and resolution are confounded with the method.** B is resampled to MNI 1 mm; A and C are native. Part of the away-from-fill disagreement may come from resampling and preprocessing and not from the lesion. An intact-scan control run through all three routes would separate these.
- **Qualitative slices.** Each arm is shown at its own lesion centroid, so anatomy is not matched between columns. Lateral and medial camera angles on the surfaces were borrowed from another project and not validated for BrainSuite surfaces.
- **Defaults only.** No tuning of BrainSuite, SVReg, StrokeFill3D (beyond defaults) or NeuroLIT (dilation 2).
- **A wrapper bug was found and fixed while running this.** `brainsuite-lesion`'s ROI-overlap QC required identical affines and failed for NeuroLIT output, which is LIA against BrainSuite's RAS labels. It now resamples the mask onto the label grid; the fix has a unit test.
- **Possible data-access limits.** The figures show images derived from public research cohorts. Check each source's terms before publishing images.

## Reproducing

Scripts are in [`scripts/comparison/`](../scripts/comparison/). They contain machine-specific paths (`/home/ajoshi/...`, `/deneb_disk/...`) and are provided as a record, not as a turnkey tool.

- `run_job.sh <case> <A|B|C>`: one arm for one subject (arm C expects NeuroLIT outputs on a GPU host).
- `make_panels.py`, `surf_panels.py`, `roi_compare.py`: the figures and the ROI analysis.
- `dfs_lib.py`: a small reader for BrainSuite `.dfs` surfaces (triangles, vertices, per-vertex labels and attributes).
