"""Aligned comparison figures for one case (or all): every arm is shown in the subject's native T1 space.

  aligned_slices_<case>.png    axial + coronal slices through the ORIGINAL lesion centroid, identical for all arms
  aligned_surfaces_<case>.png  pial + fill, SVReg parcellation (BrainSuite colours), thickness; identical camera for all arms
  alignment_qc.json            numbers that back the alignment (brain-mask Dice, fill-centroid offset, surface-in-brain fraction)

usage: LESION_COMPARE_ROOT=<work dir> python make_figures.py [--out IMAGE_DIR] [--data JSON_DIR] [case ...]
"""
import argparse, json, sys
import numpy as np, nibabel as nib, vtk, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.ndimage import binary_dilation
from nibabel.processing import resample_from_to
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
import lc_common as L

STAGES = [("input image\n(+ lesion outline)", "input"), ("surfaces on\narm's input T1", "cut"), ("skull-strip\nmask (on input)", "mask"),
          ("tissue classes\n(PVC)", "pvc"), ("cortex mask", "cortex"), ("SVReg labels", "svreg")]


def lesion_outline(ax, les2d):
    ax.contour(les2d, levels=[0.5], colors="w", linewidths=0.8)


def slice2d(a, plane, idx):
    """2-D view in display orientation (x right, y up) of a canonical-RAS array."""
    return (a[:, :, idx] if plane == "axial" else a[:, idx, :]).T


def load_arm(c, a, nat_img):
    """Everything an arm contributes, resampled to the native grid. None if the arm has no BrainSuite output."""
    if not L.vol_path(c, a, "bfc").exists():
        return None
    d = dict(xml=L.label_colors(L.label_xml(c, a)))
    d["input"] = L.to_native(c, a, L.input_path(c, a), nearest=False)
    d["fill"] = L.to_native(c, a, L.fill_path(c, a)) > 0
    for k in ("mask", "pvc", "cortex", "svreg"):
        p = L.vol_path(c, a, k)
        d[k] = L.to_native(c, a, p) if p.exists() else None
    return d


def overlay_rgba(key, arr, xml):
    if arr is None:
        return None
    if key in ("pvc", "svreg"):
        rgb = L.colorize(arr.ravel(), xml).reshape(arr.shape + (3,))
        alpha = (np.rint(arr) > 0) * 0.55
    else:
        rgb = np.broadcast_to(np.array([0.2, 0.8, 0.5] if key == "mask" else [1.0, 0.9, 0.1]), arr.shape + (3,))
        alpha = (arr > 0) * 0.45
    return np.concatenate([rgb, alpha[..., None]], -1)


def surf_native(c, a, name):
    s = L.read_dfs(L.arm_dir(c, a) / f"{c}.{name}.dfs")
    return L.vertices_native_ras(c, a, s["v"]), s


def figure_slices(c, out, qc):
    nat = L.native_canonical(c); inv = np.linalg.inv(nat.affine); T1 = np.asarray(nat.dataobj).astype(float)
    les = L.to_native(c, "A", L.native_lesion(c)) > 0
    ctr = np.argwhere(les).mean(0).round().astype(int)                       # same slices for every arm
    data = {a: load_arm(c, a, nat) for a in L.ARMS}
    surf = {}
    for a in L.ARMS:
        if data[a] is not None and L.has_surfaces(c, a):
            surf[a] = {}
            for h in ("left", "right"):
                for n in ("pial", "inner"):
                    v, sd = surf_native(c, a, f"{h}.{n}.cortex")
                    surf[a][(h, n)] = (nib.affines.apply_affine(inv, v), sd["tri"])   # native voxel (canonical) coordinates
    union = np.zeros(T1.shape, bool)                                         # shared crop: union of all arms' brain masks
    for a in L.ARMS:
        if data[a] is not None and data[a]["mask"] is not None:
            union |= data[a]["mask"] > 0
    lo, hi = np.argwhere(union).min(0) - 8, np.argwhere(union).max(0) + 8
    views = [("axial", 2), ("coronal", 1)]
    fig, axs = plt.subplots(len(STAGES), 2 * len(L.ARMS), figsize=(2.9 * 2 * len(L.ARMS), 2.9 * len(STAGES) * 0.95))
    vmax = np.percentile(T1[T1 > 0], 99.5)
    for ai, a in enumerate(L.ARMS):
        for vi, (plane, ax_i) in enumerate(views):
            col = 2 * ai + vi
            h0, h1 = [i for i in range(3) if i != ax_i]                      # horizontal, vertical voxel axes
            for r, (title, key) in enumerate(STAGES):
                ax = axs[r, col]; ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(f"{L.ARM_TITLE[a]}\n{plane}" if vi == 0 else plane, fontsize=9)
                if col == 0:
                    ax.set_ylabel(title, fontsize=9, rotation=90)
                d = data[a]
                if d is None or (key in ("mask", "pvc", "cortex", "svreg") and d[key] is None) or (key == "cut" and a not in surf):
                    ax.text(.5, .5, "not available\n(pipeline failed)" if d is None or key == "cut" else "not available", ha="center", va="center", fontsize=8, transform=ax.transAxes); continue
                idx = ctr[ax_i]
                bg = d["input"]                      # each arm is shown on its own input (inpainted for B and C)
                ax.imshow(slice2d(bg, plane, idx), cmap="gray", origin="lower", vmin=0, vmax=np.percentile(bg[bg > 0], 99.5))
                if key == "input":
                    f = slice2d(d["fill"].astype(float), plane, idx)
                    ax.imshow(np.ma.masked_where(f == 0, f), cmap="autumn", alpha=.35, origin="lower", vmin=0, vmax=1)
                elif key == "cut":
                    for nm, colr in (("pial", "#e41a1c"), ("inner", "#377eb8")):
                        segs = [L.plane_segments(*surf[a][(hemi, nm)], ax_i, idx)[:, :, [h0, h1]] for hemi in ("left", "right")]
                        ax.add_collection(LineCollection(np.concatenate(segs), colors=colr, linewidths=0.6))
                else:
                    rgba = overlay_rgba(key, d[key], d["xml"])
                    sl = (rgba[:, :, idx] if plane == "axial" else rgba[:, idx, :]).transpose(1, 0, 2)
                    ax.imshow(sl, origin="lower")
                lesion_outline(ax, slice2d(les.astype(float), plane, idx))
                ax.set_xlim(lo[h0], hi[h0]); ax.set_ylim(lo[h1], hi[h1]); ax.set_aspect("equal")
    fig.suptitle(f"{c}: all arms on the native T1 grid, each shown on its own input image (inpainted for B, C); slices through the original lesion centroid "
                 f"(white outline = original lesion; surfaces: red pial, blue inner)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(out / f"aligned_slices_{c}.png", dpi=62); plt.close(fig)
    # ---- alignment QC numbers
    q = {}
    ref_name = "A_bse_mask"
    ref = data["A"]["mask"] > 0 if data["A"] is not None and data["A"]["mask"] is not None else np.zeros(T1.shape, bool)
    if not ref.any():                        # BSE produced nothing (e.g. pre-skull-stripped input): use the non-zero native T1
        ref, ref_name = T1 > 0, "native_T1_nonzero"
    lc = np.argwhere(les).mean(0)
    for a in L.ARMS:
        if data[a] is None:
            continue
        e = {"reference_brain_mask": ref_name}
        if data[a]["mask"] is not None:
            m = data[a]["mask"] > 0; e["bse_mask_voxels"] = int(m.sum())
            if a != "A" or ref_name != "A_bse_mask":
                e["brain_mask_dice_vs_reference"] = float(2 * (m & ref).sum() / max(m.sum() + ref.sum(), 1))
        if data[a]["fill"].any():
            fc = np.argwhere(data[a]["fill"]).mean(0)
            e["fill_centroid_offset_mm_vs_lesion"] = float(np.linalg.norm(nib.affines.apply_affine(nat.affine, fc) - nib.affines.apply_affine(nat.affine, lc)))
        if a in surf:
            dil = binary_dilation(ref, iterations=3)
            v = np.concatenate([surf[a][(h, "pial")][0] for h in ("left", "right")]).round().astype(int)
            ok = ((v >= 0) & (v < dil.shape)).all(1); e["pial_vertices_inside_reference_brain_dil3"] = float(dil[tuple(v[ok].T)].mean())
        q[a] = e
    qc[c] = q


# ------------------------------------------------------------------ surfaces
def tile(v, tri, rgb, az, el, ro, bounds, size=520):
    pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(v, deep=True))
    cells = np.hstack([np.full((len(tri), 1), 3), tri]).astype(np.int64).ravel()
    ca = vtk.vtkCellArray(); ca.ImportLegacyFormat(numpy_to_vtk(cells, deep=True, array_type=vtk.VTK_ID_TYPE))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(ca)
    col = numpy_to_vtk((rgb * 255).astype(np.uint8), deep=True); col.SetName("c"); pd.GetPointData().SetScalars(col)
    n = vtk.vtkPolyDataNormals(); n.SetInputData(pd); n.ComputePointNormalsOn(); n.ConsistencyOn(); n.AutoOrientNormalsOn(); n.Update()
    m = vtk.vtkPolyDataMapper(); m.SetInputData(n.GetOutput()); m.SetColorModeToDirectScalars()
    act = vtk.vtkActor(); act.SetMapper(m)
    r = vtk.vtkRenderer(); r.SetBackground(1, 1, 1); r.AddActor(act)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(size, size); w.AddRenderer(r)
    cam = r.GetActiveCamera(); cam.SetParallelProjection(True)
    r.ResetCamera(*bounds); cam.Azimuth(az); cam.Elevation(el); cam.Roll(ro); r.ResetCamera(*bounds); w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update(); im = f.GetOutput(); dd = im.GetDimensions()
    return vtk_to_numpy(im.GetPointData().GetScalars()).reshape(dd[1], dd[0], -1)[::-1, :, :3]


VIEWS = {"left": [("lateral", 100, 180, 90), ("medial", -100, 180, -90)], "right": [("lateral", -100, 180, -90), ("medial", 100, 180, 90)]}


def figure_surfaces(c, out):
    arms = [a for a in L.ARMS if L.has_surfaces(c, a)]
    nat = L.native_canonical(c)
    H = {}
    for a in arms:
        ref = nib.load(str(L.vol_path(c, a, "pvc")))
        fm = resample_from_to(nib.load(str(L.fill_path(c, a))), (ref.shape[:3], ref.affine), order=0).get_fdata() > 0
        near = binary_dilation(fm, iterations=2); H[a] = {}
        for h in ("left", "right"):
            pial = L.read_dfs(L.arm_dir(c, a) / f"{c}.{h}.pial.cortex.dfs"); th = L.read_dfs(L.arm_dir(c, a) / f"{c}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs")["attr"]
            sv = L.read_dfs(L.arm_dir(c, a) / f"{c}.{h}.pial.cortex.svreg.dfs")
            idx = np.clip(np.rint(pial["v"]).astype(int), 0, np.array(ref.shape[:3]) - 1)
            if len(sv["v"]) == len(pial["v"]) and np.allclose(sv["v"], pial["v"], atol=1e-3):
                lab = sv["lab"]
            else:                                                            # labels on a slightly different mesh: nearest vertex
                from scipy.spatial import cKDTree
                lab = sv["lab"][cKDTree(sv["v"]).query(pial["v"])[1]]
            H[a][h] = dict(v=L.vertices_native_ras(c, a, pial["v"]), tri=pial["tri"], th=th, infill=fm[tuple(idx.T)], near=near[tuple(idx.T)], lab=lab, xml=L.label_xml(c, a))
    hemi = max(("left", "right"), key=lambda h: sum(int(H[a][h]["near"].sum()) for a in arms))
    allv = np.concatenate([H[a][hemi]["v"] for a in arms]); lo, hi = allv.min(0), allv.max(0)
    bounds = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])                       # one camera framing for every arm
    cm = plt.get_cmap("viridis")
    rows = ["pial + fill region (red)", "SVReg ROIs (BrainSuite colours)", "thickness (mm); magenta = near fill"]
    fig, axs = plt.subplots(3, 2 * len(L.ARMS), figsize=(2.9 * 2 * len(L.ARMS), 9.0))
    for ai, a in enumerate(L.ARMS):
        for r in range(3):
            for k, (vn, az, el, ro) in enumerate(VIEWS[hemi]):
                ax = axs[r, 2 * ai + k]; ax.axis("off")
                if r == 0:
                    ax.set_title(f"{L.ARM_TITLE[a]}\n{hemi} {vn}" if k == 0 else f"{hemi} {vn}", fontsize=9)
                if a not in H:
                    ax.text(.5, .5, "not available\n(pipeline failed)" if r == 0 else "", ha="center", transform=ax.transAxes); continue
                h = H[a][hemi]
                if r == 0:
                    rgb = np.tile([.82, .80, .77], (len(h["v"]), 1)); rgb[h["infill"]] = [.85, .1, .1]
                elif r == 1:
                    rgb = L.colorize(h["lab"], L.label_colors(h["xml"]))
                else:
                    rgb = cm(np.clip(h["th"] / 5.0, 0, 1))[:, :3]; rgb[h["near"]] = [.9, .1, .8]
                ax.imshow(tile(h["v"], h["tri"], rgb, az, el, ro, bounds))
    for r in range(3):
        fig.text(.012, .78 - .3 * r, rows[r], rotation=90, va="center", ha="left", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 5)); fig.colorbar(sm, ax=axs[2, :], shrink=.35, aspect=40, label="cortical thickness (mm)", location="bottom", pad=.03)
    fig.suptitle(f"{c}: {hemi} hemisphere, all arms in native T1 space with one shared camera", fontsize=11)
    fig.subplots_adjust(left=.035, right=.995, top=.91, bottom=.11, wspace=.0, hspace=.0); fig.savefig(out / f"aligned_surfaces_{c}.png", dpi=62); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cases", nargs="*"); ap.add_argument("--out", default=str(L.ROOT / "figures")); ap.add_argument("--data", default=None)
    a = ap.parse_args(); out = L.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = L.Path(a.data) if a.data else out; data.mkdir(parents=True, exist_ok=True)
    qc = {}
    for c in a.cases or L.cases():
        print(c, flush=True); figure_slices(c, out, qc); figure_surfaces(c, out)
    (data / "alignment_qc.json").write_text(json.dumps(qc, indent=1)); print("wrote", data / "alignment_qc.json")
