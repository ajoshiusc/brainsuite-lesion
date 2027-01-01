"""ROI-wise cortical thickness comparison across arms, split into ROIs away from / near the fill.

ROI = SVReg cortical label (per hemisphere). Thickness = per-vertex PVC thickness on the mid surface, averaged over the
ROI's vertices (thickness > 0). 'Near fill' = at least NEAR_FRAC of the ROI's pial vertices lie within MARGIN voxels of the
lesion/fill mask (each arm's own space) in ANY arm; the same ROI set is then used for every pair of arms.
Labels live on the SVReg mesh and thickness on the subject mesh; labels are transferred by nearest vertex
(identical meshes except for a few dozen vertices in one BraTS hemisphere).

usage: LESION_COMPARE_ROOT=<work dir> python roi_compare.py [--out IMAGE_DIR] [--data DATA_DIR]
writes: DATA_DIR/roi_summary.json, DATA_DIR/roi_thickness_<case>.csv, IMAGE_DIR/roiscatter_<case>.png
"""
import argparse, csv, itertools, json, os
import numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
import lc_common as L

MARGIN, NEAR_FRAC, MIN_V = 5, 0.01, 50


def arm_rois(c, a):
    if not L.has_surfaces(c, a):
        return None
    d = L.arm_dir(c, a)
    ref = nib.load(str(L.vol_path(c, a, "pvc")))
    fm = resample_from_to(nib.load(str(L.fill_path(c, a))), (ref.shape[:3], ref.affine), order=0).get_fdata() > 0
    near = binary_dilation(fm, iterations=MARGIN)
    out, maxd = {}, 0.0
    for h in ("left", "right"):
        sv = L.read_dfs(d / f"{c}.{h}.pial.cortex.svreg.dfs"); pial = L.read_dfs(d / f"{c}.{h}.pial.cortex.dfs")
        th = L.read_dfs(d / f"{c}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs")["attr"]
        if len(sv["v"]) == len(pial["v"]) and np.allclose(sv["v"], pial["v"], atol=1e-3):
            lab = sv["lab"]
        else:
            dist, nn = cKDTree(sv["v"]).query(pial["v"]); lab = sv["lab"][nn]; maxd = max(maxd, float(dist.max()))
        idx = np.clip(np.rint(pial["v"]).astype(int), 0, np.array(ref.shape[:3]) - 1); nv = near[tuple(idx.T)]
        for lb in np.unique(lab):
            if lb == 0:
                continue
            sel = lab == lb; t = th[sel]; t = t[t > 0]
            out[(h, int(lb))] = dict(n=int(sel.sum()), mean=float(t.mean()) if len(t) else np.nan, near=float(nv[sel].mean()))
    return out, maxd


def stats(x, y):
    d = y - x
    return dict(n=int(len(x)), mean_diff=float(d.mean()), mae=float(np.abs(d).mean()), r=float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan"))


def median_thickness(c, a):
    fs = [L.arm_dir(c, a) / f"{c}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs" for h in ("left", "right")]
    t = [L.read_dfs(f)["attr"] for f in fs if f.exists()]
    return float(np.median(np.concatenate(t))) if t else None


def fill_overlap(c, a):
    f = ROOT_QC(c, a)
    if not f.exists():
        return None
    r = list(csv.DictReader(open(f)))
    return [int(sum(float(x["fraction_in_fill"]) > 0.1 for x in r)), len(r)]


def ROOT_QC(c, a):
    return L.ROOT / "out" / c / a / "qc" / f"{c}_roi_fill_overlap.csv"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(L.ROOT / "figures")); ap.add_argument("--data", default=None); o = ap.parse_args()
    out = L.Path(o.out); out.mkdir(parents=True, exist_ok=True); data = L.Path(o.data) if o.data else out; data.mkdir(parents=True, exist_ok=True)
    summary = {}
    for c in L.cases():
        res = dict(median_thickness={a: median_thickness(c, a) for a in L.ARMS}, fill_overlap_gt10pct={a: fill_overlap(c, a) for a in ("B", "C")})
        arms = {}
        for a in L.ARMS:
            r = arm_rois(c, a)
            if r:
                arms[a] = r[0]
        res["arms"] = list(arms)
        if len(arms) < 2:
            res["note"] = "fewer than two arms with surfaces"; summary[c] = res; continue
        keys = sorted(set.intersection(*[set(v) for v in arms.values()])); rows = []
        for k in keys:
            if any(arms[a][k]["n"] < MIN_V or np.isnan(arms[a][k]["mean"]) for a in arms):
                continue
            near = max(arms[a][k]["near"] for a in arms)
            rows.append(dict(hemi=k[0], label=k[1], near_max=near, away=near < NEAR_FRAC,
                             **{f"thick_{a}": arms[a][k]["mean"] for a in arms}, **{f"nearfrac_{a}": arms[a][k]["near"] for a in arms}))
        with open(data / f"roi_thickness_{c}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        res.update(n_rois=len(rows), n_away=int(sum(r["away"] for r in rows)), n_near=int(sum(not r["away"] for r in rows)), pairs={})
        pairs = list(itertools.combinations(list(arms), 2))
        fig, axs = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 5.0), squeeze=False)
        for ax, (p, q) in zip(axs[0], pairs):
            xa = np.array([r[f"thick_{p}"] for r in rows]); ya = np.array([r[f"thick_{q}"] for r in rows]); aw = np.array([r["away"] for r in rows])
            res["pairs"][f"{p}-{q}"] = dict(away=stats(xa[aw], ya[aw]) if aw.sum() > 2 else None, near=stats(xa[~aw], ya[~aw]) if (~aw).sum() > 2 else None)
            ax.scatter(xa[aw], ya[aw], s=16, c="tab:blue", label=f"away from fill (n={aw.sum()})", alpha=.8)
            ax.scatter(xa[~aw], ya[~aw], s=22, c="tab:red", label=f"near fill (n={(~aw).sum()})", alpha=.8, marker="s")
            lim = [0, max(xa.max(), ya.max()) * 1.05]; ax.plot(lim, lim, "k--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim)
            ax.set_xlabel(f"arm {p}: ROI mean thickness (mm)"); ax.set_ylabel(f"arm {q}: ROI mean thickness (mm)"); ax.legend(fontsize=8, loc="upper left"); ax.set_aspect("equal")
        fig.suptitle(f"{c}: SVReg ROI mean thickness, arm vs arm", fontsize=12); fig.tight_layout(); fig.savefig(out / f"roiscatter_{c}.png", dpi=70); plt.close(fig)
        summary[c] = res
    (data / "roi_summary.json").write_text(json.dumps(summary, indent=1))
    for c, r in summary.items():
        print(c, "arms", r["arms"], "ROIs", r.get("n_rois"), "away", r.get("n_away"), "near", r.get("n_near"))
