"""Build the per-case inputs (native T1 + lesion mask on its grid) for the five held-out subjects, after checking that
none of them is in StrokeFill3D's hierarchical_rf_v1 train/validation banks.

Needs access to the source datasets (paths below are the lab's layout; override with options).
usage: LESION_COMPARE_ROOT=<work dir> python build_cases.py [--atlas-raw ... --mixed ... --brats ... --v1-bank ... --brats-bank ...]
"""
import argparse, json, os
import numpy as np, nibabel as nib, SimpleITK as sitk
import lc_common as L

HOLDOUT = {"atlas": ["sub-r038s001"], "arc": ["sub-M2208"], "epibios": ["3_17_0172"], "episurg": ["sub-0135"], "brats": ["BraTS-GLI-00296-000"]}
# further held-out subjects from the same final holdout, if you want more than one per cohort:
MORE = {"atlas": ["sub-r038s046"], "arc": ["sub-M2237"], "epibios": ["3_23_0018"], "episurg": ["sub-0319"], "brats": ["BraTS-GLI-00043-000"]}   # 00043 has poor T1 contrast (blurry, FLAIR-like t1n); 00296 was chosen as the BraTS example


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-raw", default="/deneb_disk/ATLAS3/ATLAS3_Training_Raw")
    ap.add_argument("--mixed", default="/deneb_disk/data/stroke_inpainting/mixed_rf_v2/volumes")
    ap.add_argument("--brats", default="/deneb_disk/data/brats/brats2023/extracted/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
    ap.add_argument("--v1-bank", default="/deneb_disk/data/stroke_inpainting/hierarchical_rf_v1_bank")
    ap.add_argument("--brats-bank", default="/deneb_disk/data/brats/brats2023/training/hierarchical_bank")
    ap.add_argument("--more", action="store_true", help="also build the second held-out subject of each cohort")
    ap.add_argument("--only", nargs="*", help="build only these case ids (e.g. brats_BraTS-GLI-00296-000) and add them to caselist.txt")
    o = ap.parse_args()
    hold = {d: HOLDOUT[d] + (MORE[d] if o.more else []) for d in HOLDOUT}
    # 1) leakage check against the published model's banks
    for d, subs in hold.items():
        base, stem = (o.brats_bank, "{s}") if d == "brats" else (o.v1_bank, d + "_{s}")
        for s in subs:
            for split in ("train", "val"):
                assert not os.path.exists(f"{base}/{split}/{stem.format(s=s)}.npy"), f"{d}:{s} is in the v1 {split} bank"
            assert os.path.exists(f"{base}/final_holdout/{stem.format(s=s)}.npy"), f"{d}:{s} is not in the v1 final holdout"
    print("all subjects are in the v1 final holdout and absent from train/val")
    # 2) source paths
    src = {}
    for d, subs in hold.items():
        for s in subs:
            if d == "atlas":
                site = s[4:8].upper(); p = f"{o.atlas_raw}/{site}/{s}/ses-1/anat/{s}_ses-1_space-orig_"
                src[f"{d}_{s}"] = (p + "desc-brain_T1w.nii.gz", p + "label-lesion_desc-T1lesion_mask.nii.gz")
            elif d == "brats":
                src[f"{d}_{s}"] = (f"{o.brats}/{s}/{s}-t1n.nii.gz", f"{o.brats}/{s}/{s}-seg.nii.gz")   # lesion = seg > 0 (whole tumour incl. edema)
            else:
                vd = f"{o.mixed}/{d}_{s}"; img = json.load(open(f"{vd}/prepared.json"))["source"]["image"]
                src[f"{d}_{s}"] = (img, f"{vd}/lesion_native.nii.gz")       # lesion_native: mask registered to the T1 grid
    if o.only:
        src = {k: v for k, v in src.items() if k in o.only}
    # 3) write T1 + lesion on the T1's grid (physical-space nearest-neighbour resampling where they differ)
    for k, (t1, m) in src.items():
        d = L.ROOT / "cases" / k; d.mkdir(parents=True, exist_ok=True)
        ti = nib.load(t1); arr = np.asarray(ti.dataobj).astype(np.float32); arr = arr.reshape(arr.shape[:3])
        nib.save(nib.Nifti1Image(arr, ti.affine), d / "T1.nii.gz")
        li = nib.load(m); nib.save(nib.Nifti1Image((np.asarray(li.dataobj) > 0).astype(np.uint8).reshape(li.shape[:3]), li.affine), d / "lesion.nii.gz")
        t, mm = sitk.ReadImage(str(d / "T1.nii.gz")), sitk.ReadImage(str(d / "lesion.nii.gz"))
        sitk.WriteImage(sitk.Resample(mm, t, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8), str(d / "lesion.nii.gz"))
        print(k, "lesion voxels", int(sitk.GetArrayViewFromImage(sitk.ReadImage(str(d / "lesion.nii.gz"))).sum()))
    cl = L.ROOT / "caselist.txt"
    old = cl.read_text().split() if (o.only and cl.exists()) else []
    cl.write_text("\n".join(old + [k for k in src if k not in old]) + "\n")


if __name__ == "__main__":
    main()
