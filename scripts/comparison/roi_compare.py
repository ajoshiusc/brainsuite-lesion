"""ROI-wise cortical thickness comparison across arms, split into ROIs away from / near the fill.
ROI = SVReg cortical label (per hemisphere). Thickness = per-vertex PVC thickness on the mid surface, averaged over
the ROI's vertices (thickness > 0). 'Near fill' = fraction of the ROI's pial vertices within MARGIN voxels of the
lesion/fill mask (own space of each arm) >= NEAR_FRAC in ANY arm. The same ROI set is used for every pair."""
import sys, os, json, itertools, numpy as np, nibabel as nib, csv, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
MAXD={}
from dfs_lib import read_dfs
R="/home/ajoshi/lesion_compare"; MARGIN=5; NEAR_FRAC=0.01; MIN_V=50
def arm_dir(c,a): return f"{R}/out/{c}/{a}" if a=="A" else f"{R}/out/{c}/{a}/brainsuite"
def fillpath(c,a):
    return {"A":f"{R}/cases/{c}/lesion.nii.gz"}.get(a,f"{R}/out/{c}/{a}/inpaint/{c}_inpainted_T1.nii.gz.mask.nii.gz")
def arm_rois(c,a):
    d=arm_dir(c,a)
    need=[f"{d}/{c}.{h}.pial.cortex.svreg.dfs" for h in("left","right")]+[f"{d}/{c}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs" for h in("left","right")]
    if not all(os.path.exists(p) for p in need): return None
    ref=nib.load(f"{d}/{c}.pvc.label.nii.gz")
    fm=resample_from_to(nib.load(fillpath(c,a)),(ref.shape[:3],ref.affine),order=0).get_fdata()>0
    near=binary_dilation(fm,iterations=MARGIN); out={}
    for h in("left","right"):
        sv=read_dfs(f"{d}/{c}.{h}.pial.cortex.svreg.dfs"); pial=read_dfs(f"{d}/{c}.{h}.pial.cortex.dfs")
        th=read_dfs(f"{d}/{c}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs")["attr"]
        # thickness lives on the subject mesh (pial.cortex.dfs); labels on the SVReg mesh. Transfer labels by nearest vertex.
        if len(sv["v"])==len(pial["v"]) and np.allclose(sv["v"],pial["v"],atol=1e-3): lab=sv["lab"]; dmax=0.0
        else:
            dist,nn=cKDTree(sv["v"]).query(pial["v"]); lab=sv["lab"][nn]; dmax=float(dist.max())
        MAXD[(a,h)]=dmax; s=dict(v=pial["v"],lab=lab)
        idx=np.clip(np.rint(s["v"]).astype(int),0,np.array(ref.shape[:3])-1); nv=near[tuple(idx.T)]
        for lab in np.unique(s["lab"]):
            if lab==0: continue
            sel=s["lab"]==lab; t=th[sel]; t=t[t>0]
            out[(h,int(lab))]=dict(n=int(sel.sum()),mean=float(t.mean()) if len(t) else np.nan,near=float(nv[sel].mean()))
    return out
def stats(x,y):
    d=y-x; r=np.corrcoef(x,y)[0,1] if len(x)>2 else np.nan
    return dict(n=int(len(x)),mean_diff=float(d.mean()),mae=float(np.abs(d).mean()),r=float(r))
summary={}
for c in open(f"{R}/caselist5.txt").read().split():
    arms={a:arm_rois(c,a) for a in "ABC"}; print(c,'label-transfer max NN dist (vox):',{f'{k[0]}{k[1][0]}':round(v,2) for k,v in MAXD.items()} if False else '');arms={a:v for a,v in arms.items() if v}
    if len(arms)<2: summary[c]=dict(arms=list(arms),note="fewer than two arms with surfaces"); continue
    keys=sorted(set.intersection(*[set(v) for v in arms.values()]))
    rows=[]
    for k in keys:
        if any(arms[a][k]["n"]<MIN_V or np.isnan(arms[a][k]["mean"]) for a in arms): continue
        near=max(arms[a][k]["near"] for a in arms)
        rows.append(dict(hemi=k[0],label=k[1],near_max=near,away=near<NEAR_FRAC,**{f"thick_{a}":arms[a][k]["mean"] for a in arms},**{f"nearfrac_{a}":arms[a][k]["near"] for a in arms}))
    with open(f"{R}/roi_thickness_{c}.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    res=dict(arms=list(arms),n_rois=len(rows),n_away=int(sum(r["away"] for r in rows)),n_near=int(sum(not r["away"] for r in rows)),pairs={})
    pairs=list(itertools.combinations(list(arms),2))
    fig,axs=plt.subplots(1,len(pairs),figsize=(5.2*len(pairs),5.0),squeeze=False)
    for ax,(p,q) in zip(axs[0],pairs):
        xa=np.array([r[f"thick_{p}"] for r in rows]); ya=np.array([r[f"thick_{q}"] for r in rows]); aw=np.array([r["away"] for r in rows])
        res["pairs"][f"{p}-{q}"]=dict(away=stats(xa[aw],ya[aw]) if aw.sum()>2 else None,near=stats(xa[~aw],ya[~aw]) if (~aw).sum()>2 else None)
        ax.scatter(xa[aw],ya[aw],s=16,c="tab:blue",label=f"away from fill (n={aw.sum()})",alpha=.8)
        ax.scatter(xa[~aw],ya[~aw],s=22,c="tab:red",label=f"near fill (n={(~aw).sum()})",alpha=.8,marker="s")
        lim=[0,max(xa.max(),ya.max())*1.05]; ax.plot(lim,lim,"k--",lw=.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f"arm {p}: ROI mean thickness (mm)"); ax.set_ylabel(f"arm {q}: ROI mean thickness (mm)"); ax.legend(fontsize=8,loc="upper left"); ax.set_aspect("equal")
    fig.suptitle(f"{c}: SVReg ROI mean thickness, arm vs arm",fontsize=12); fig.tight_layout(); fig.savefig(f"{R}/roiscatter_{c}.png",dpi=70); plt.close(fig)
    summary[c]=res
json.dump(summary,open(f"{R}/roi_summary.json","w"),indent=1)
for c,r in summary.items():
    print(c,"arms",r["arms"],"ROIs",r.get("n_rois"),"away",r.get("n_away"),"near",r.get("n_near"))
    for pq,v in r.get("pairs",{}).items():
        f=lambda s: "n/a" if s is None else f"n={s['n']} bias={s['mean_diff']:+.2f} MAE={s['mae']:.2f} r={s['r']:.2f}"
        print("   ",pq,"AWAY:",f(v["away"]),"| NEAR:",f(v["near"]))
