"""Shared helpers for the lesion-inpainting comparison (arms A/B/C).

Layout of the work directory ($LESION_COMPARE_ROOT, see README.md):
  cases/<case>/T1.nii.gz, lesion.nii.gz   original (native) T1 and lesion mask on its grid
  out/<case>/A                            default BrainSuite on the native T1
  out/<case>/B/{inpaint,brainsuite,qc}    StrokeFill3D -> BrainSuite
  out/<case>/C/{inpaint,brainsuite,qc}    2.5D diffusion model -> BrainSuite

Common space: every volume and surface is brought into the subject's NATIVE T1 space (arm A's grid).
  * arm A: already native.
  * arm C: the diffusion model keeps the input's scanner space (it only conforms the grid), so a world-space resample suffices.
  * arm B: StrokeFill3D works in MNI space after an affine registration. Its saved `native_to_training.tfm`
    (and inverse `training_to_native.tfm`, ITK convention, LPS) maps B back to native.
"""
from __future__ import annotations
import os, re, struct
from pathlib import Path
import numpy as np, nibabel as nib, SimpleITK as sitk

ROOT = Path(os.environ.get("LESION_COMPARE_ROOT", "./lesion_compare")).resolve()
ARMS = ("A", "B", "C")
ARM_TITLE = {"A": "A: default (no inpainting)", "B": "B: StrokeFill3D → BrainSuite", "C": "C: 2.5D diffusion → BrainSuite"}


def cases() -> list[str]:
    return (ROOT / "caselist.txt").read_text().split()


def arm_dir(c, a) -> Path:            # where BrainSuite wrote its outputs
    return ROOT / "out" / c / a if a == "A" else ROOT / "out" / c / a / "brainsuite"


def native_t1(c) -> Path:
    return ROOT / "cases" / c / "T1.nii.gz"


def native_lesion(c) -> Path:
    return ROOT / "cases" / c / "lesion.nii.gz"


def input_path(c, a) -> Path:         # image given to BrainSuite
    return native_t1(c) if a == "A" else ROOT / "out" / c / a / "inpaint" / f"{c}_inpainted_T1.nii.gz"


def fill_path(c, a) -> Path:          # lesion (A) or fill mask (B, C) in that arm's own space
    return native_lesion(c) if a == "A" else Path(str(input_path(c, a)) + ".mask.nii.gz")


VOLS = dict(bfc="{c}.bfc.nii.gz", mask="{c}.mask.nii.gz", pvc="{c}.pvc.label.nii.gz",
            cortex="{c}.cortex.dewisp.mask.nii.gz", svreg="{c}.svreg.label.nii.gz")


def vol_path(c, a, key) -> Path:
    return arm_dir(c, a) / VOLS[key].format(c=c)


def label_xml(c, a) -> Path:
    """Label colour table written by SVReg next to the run; if SVReg never ran (crashed arm), use the install's copy
    (the same BrainSuiteAtlas1 table: identical in every run that has one)."""
    p = arm_dir(c, a) / "brainsuite_labeldescription.xml"
    if p.exists():
        return p
    bs = Path(os.environ.get("BrainSuiteDir", "~/Software/BrainSuite23a")).expanduser()
    return bs / "svreg" / "BrainSuiteAtlas1" / "brainsuite_labeldescription.xml"


def has_surfaces(c, a) -> bool:
    d = arm_dir(c, a)
    need = [f"{c}.{h}.pial.cortex.dfs" for h in ("left", "right")] + [f"{c}.{h}.pial.cortex.svreg.dfs" for h in ("left", "right")] \
         + [f"{c}.{h}.inner.cortex.dfs" for h in ("left", "right")] + [f"{c}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs" for h in ("left", "right")]
    return all((d / n).exists() for n in need) and fill_path(c, a).exists()


# ---------------------------------------------------------------- BrainSuite files
def read_dfs(p):
    """BrainSuite .dfs surface: triangles, vertices (voxel-index coordinates of the BrainSuite volume), labels, attributes."""
    b = Path(p).read_bytes()
    hs, mdo, pdo, nt, nv, ns, ss, no, uvo, vco, lo, vao = struct.unpack("<12i", b[12:60])
    tri = np.frombuffer(b, "<i4", nt * 3, hs).reshape(-1, 3)
    v = np.frombuffer(b, "<f4", nv * 3, hs + nt * 12).reshape(-1, 3).astype(float)
    attr = np.frombuffer(b, "<f4", nv, vao) if vao > 0 else None
    lab = np.frombuffer(b, "<u2", nv, lo) if lo > 0 else None
    return dict(v=v, tri=tri, attr=attr, lab=lab)


def label_colors(xml_path) -> dict[int, np.ndarray]:
    """id -> rgb (0..1) from BrainSuite's brainsuite_labeldescription.xml."""
    out = {}
    for i, col in re.findall(r'<label id="(\d+)"[^>]*? color="(0x[0-9a-fA-F]+)"', Path(xml_path).read_text()):
        v = int(col, 16)
        out[int(i)] = np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255]) / 255.0
    return out


def colorize(lab, lc, bg=(0.8, 0.8, 0.8)):
    """Vector of label ids -> (N,3) rgb using the BrainSuite colour table."""
    lab = np.rint(np.asarray(lab)).astype(int)
    lut = np.tile(np.array(bg), (int(lab.max()) + 1, 1))
    for k, v in lc.items():
        if 0 <= k <= lab.max():
            lut[k] = v
    lut[0] = bg
    return lut[lab]


# ---------------------------------------------------------------- common (native) space
def _b_affine(c):
    """training(MNI) -> native affine of arm B as (M, centre, translation) in LPS (ITK convention)."""
    p = ROOT / "out" / c / "B" / "inpaint" / f"{c}_inpainted_T1.nii.gz.prepared" / "training_to_native.tfm"
    t = sitk.ReadTransform(str(p))
    par, fix = np.array(t.GetParameters()), np.array(t.GetFixedParameters())
    assert len(par) == 12, "expected an affine transform"
    return par[:9].reshape(3, 3), fix, par[9:], t


def points_to_native_ras(c, a, ras):
    """World (RAS) points of arm `a` -> native RAS. A and C are already native."""
    ras = np.asarray(ras, float)
    if a != "B":
        return ras
    M, cen, tr, t = _b_affine(c)
    lps = ras * np.array([-1, -1, 1])
    out = (lps - cen) @ M.T + cen + tr
    chk = np.array(t.TransformPoint(tuple(lps[0])))            # spot-check against ITK
    assert np.allclose(chk, out[0], atol=1e-4), (chk, out[0])
    return out * np.array([-1, -1, 1])


def vertices_native_ras(c, a, v_index):
    """Vertex index coordinates (voxel indices of the arm's BrainSuite volume) -> native RAS world coordinates."""
    aff = nib.load(str(vol_path(c, a, "pvc"))).affine
    return points_to_native_ras(c, a, nib.affines.apply_affine(aff, v_index))


def native_canonical(c):
    """Native T1 reoriented to closest-canonical (RAS) as a nibabel image: the display/reference grid."""
    return nib.as_closest_canonical(nib.load(str(native_t1(c))))


def to_native(c, a, path, nearest=True):
    """Resample a volume of arm `a` onto the native T1 grid (rigid for C; inverse StrokeFill alignment for B).
    Returns an array indexed like native_canonical(c)."""
    ref = sitk.ReadImage(str(native_t1(c)))
    img = sitk.ReadImage(str(path))
    if img.GetDimension() == 4:
        img = img[:, :, :, 0]
    if a == "B":
        tx = sitk.ReadTransform(str(ROOT / "out" / c / "B" / "inpaint" / f"{c}_inpainted_T1.nii.gz.prepared" / "native_to_training.tfm"))
    else:
        tx = sitk.Transform()
    out = sitk.Resample(img, ref, tx, sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(out).transpose(2, 1, 0)        # -> index order of the reference NIfTI (i, j, k)
    nat = nib.load(str(native_t1(c)))
    canon = nib.as_closest_canonical(nib.Nifti1Image(arr, nat.affine))
    return np.asarray(canon.dataobj)


def plane_segments(v, tri, axis, value):
    """Intersection of a triangle mesh with the plane v[:, axis] == value -> (S, 2, 3) segment endpoints."""
    d = v[:, axis] - value
    pos = (d >= 0)[tri]                                           # (T, 3)
    t = tri[pos.any(1) & ~pos.all(1)]                             # triangles straddling the plane
    if len(t) == 0:
        return np.zeros((0, 2, 3))
    dd, pp = d[t], d[t] >= 0
    pts = np.full((len(t), 3, 3), np.nan)
    for e, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        m = pp[:, i] != pp[:, j]
        w = dd[m, i] / (dd[m, i] - dd[m, j])
        a, b = v[t[m, i]], v[t[m, j]]
        pts[m, e] = a + w[:, None] * (b - a)
    valid = ~np.isnan(pts[:, :, 0])                               # (K, 3): exactly two edges cross per triangle
    order = np.argsort(~valid, axis=1, kind="stable")[:, :2]
    return np.take_along_axis(pts, order[:, :, None], axis=1)
