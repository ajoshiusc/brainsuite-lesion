"""Side-by-side comparison panels: rows = pipeline stage, columns = arm.
A = default BrainSuite+SVReg on original T1; B = StrokeFill3D -> BrainSuite+SVReg; C = NeuroLIT -> BrainSuite+SVReg.
Each arm is shown in its own space (A, C: native; B: MNI 1mm), slices centred on that arm's lesion centroid."""
import sys, os, numpy as np, nibabel as nib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/home/ajoshi/lesion_compare"; case=sys.argv[1]
ARMS={"A":"A: default (no inpainting)","B":"B: StrokeFill3D → BrainSuite","C":"C: NeuroLIT → BrainSuite"}
def load(p):
    if not os.path.exists(p): return None
    i=nib.as_closest_canonical(nib.load(p)); return np.asarray(i.get_fdata()).reshape(i.shape[:3])
def paths(arm):
    o=f"{R}/out/{case}/{arm}"; sub=case
    d=f"{o}/brainsuite" if arm!="A" else o
    inp={"A":f"{R}/cases/{case}/T1.nii.gz","B":f"{o}/inpaint/{sub}_inpainted_T1.nii.gz","C":f"{o}/inpaint/{sub}_inpainted_T1.nii.gz"}[arm]
    fill={"A":f"{R}/cases/{case}/lesion.nii.gz","B":inp+".mask.nii.gz","C":inp+".mask.nii.gz"}[arm]
    return dict(input=inp,fill=fill,bse=f"{d}/{sub}.bse.nii.gz",mask=f"{d}/{sub}.mask.nii.gz",bfc=f"{d}/{sub}.bfc.nii.gz",
        pvc=f"{d}/{sub}.pvc.label.nii.gz",cortex=f"{d}/{sub}.cortex.dewisp.mask.nii.gz",
        thick=f"{d}/{sub}.pvc.thickness.nii.gz" if False else f"{d}/{sub}.svreg.label.nii.gz")
STEPS=[("Input T1 + lesion/fill mask","input","fill","autumn"),("Skull-strip mask","bfc","mask","winter"),
       ("Tissue classification (PVC)","bfc","pvc","jet"),("Cortex mask","bfc","cortex","spring"),("SVReg labels","bfc","thick","nipy_spectral")]
def centre(fill,shape):
    if fill is not None and fill.shape==shape and fill.any(): return np.argwhere(fill>0).mean(0).astype(int)
    return np.array(shape)//2
P={a:paths(a) for a in ARMS}
# shared colour limits per row so label colours are comparable across arms
VMAX={}
for title,bk,ok,cm in STEPS:
    m=1
    for a in ARMS:
        v=load(P[a][ok]) if ok!="fill" else None
        if v is not None: m=max(m,float(v.max()))
    VMAX[ok]=m
fig,axs=plt.subplots(len(STEPS),len(ARMS)*1,figsize=(5.2*len(ARMS),4.4*len(STEPS)))
for c,a in enumerate(ARMS):
    fill=load(P[a]["fill"]); inp=load(P[a]["input"])
    for r,(title,bk,ok,cm) in enumerate(STEPS):
        ax=axs[r,c]; ax.axis("off")
        base=load(P[a][bk]); ov=load(P[a][ok]) if ok!="fill" else fill
        if base is None: ax.text(.5,.5,"not available",ha="center",transform=ax.transAxes); 
        else:
            ctr=centre(fill if fill is not None and fill.shape==base.shape else None, base.shape)
            sl=lambda v: np.rot90(v[:,:,ctr[2]])
            ax.imshow(sl(base),cmap="gray",vmin=0,vmax=np.percentile(base[base>0],99.5) if (base>0).any() else 1)
            if ov is not None and ov.shape==base.shape:
                o=sl(ov); ax.imshow(np.ma.masked_where(o==0,o),cmap=cm,alpha=.4,vmin=0,vmax=VMAX[ok],interpolation="nearest")
            if ok in("mask","cortex") and ov is None: ax.text(.5,.05,"step missing",ha="center",transform=ax.transAxes,color="r")
        if r==0: ax.set_title(ARMS[a],fontsize=13)
        if c==0: ax.text(-.02,.5,title,rotation=90,va="center",ha="right",transform=ax.transAxes,fontsize=11)
fig.suptitle(case,fontsize=16,y=0.995); fig.tight_layout(rect=(0.02,0,1,0.975)); fig.savefig(f"{R}/panel_{case}.png",dpi=70); print("wrote",f"{R}/panel_{case}.png")
