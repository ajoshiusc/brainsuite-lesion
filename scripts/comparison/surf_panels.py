"""Surface comparison panel per case. Columns A/B/C; rows: pial surface with fill region (red), cortical thickness
(viridis 0-5 mm, vertices within 2 voxels of the fill shown magenta = estimated, not measured). Lateral+medial views
of the hemisphere containing most of the fill."""
import sys, os, numpy as np, nibabel as nib, vtk, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_dilation
from dfs_lib import read_dfs
import re
def label_colors(xml_path):
    """BrainSuite label colours (brainsuite_labeldescription.xml written next to each SVReg run): id -> rgb in 0..1."""
    txt=open(xml_path).read(); out={}
    for i,c in re.findall(r'<label id="(\d+)"[^>]*? color="(0x[0-9a-fA-F]+)"',txt):
        v=int(c,16); out[int(i)]=np.array([(v>>16)&255,(v>>8)&255,v&255])/255.0
    return out
R="/home/ajoshi/lesion_compare"; case=sys.argv[1]
ARMS={"A":"A: default (no inpainting)","B":"B: StrokeFill3D → BrainSuite","C":"C: NeuroLIT → BrainSuite"}
def arm_paths(a):
    o=f"{R}/out/{case}/{a}"; d=o if a=="A" else o+"/brainsuite"
    fill={"A":f"{R}/cases/{case}/lesion.nii.gz","B":f"{o}/inpaint/{case}_inpainted_T1.nii.gz.mask.nii.gz","C":f"{o}/inpaint/{case}_inpainted_T1.nii.gz.mask.nii.gz"}[a]
    return d,fill
def tile(v,tri,rgb,az,el,ro,size=520):
    pts=vtk.vtkPoints(); pts.SetData(numpy_to_vtk(v,deep=True))
    cells=np.hstack([np.full((len(tri),1),3),tri]).astype(np.int64).ravel()
    ca=vtk.vtkCellArray(); ca.SetCells(len(tri),numpy_to_vtk(cells,deep=True,array_type=vtk.VTK_ID_TYPE))
    pd=vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(ca)
    col=numpy_to_vtk((rgb*255).astype(np.uint8),deep=True); col.SetName("c"); pd.GetPointData().SetScalars(col)
    n=vtk.vtkPolyDataNormals(); n.SetInputData(pd); n.ComputePointNormalsOn(); n.ConsistencyOn(); n.AutoOrientNormalsOn(); n.Update()
    m=vtk.vtkPolyDataMapper(); m.SetInputData(n.GetOutput()); m.SetColorModeToDirectScalars()
    a=vtk.vtkActor(); a.SetMapper(m)
    r=vtk.vtkRenderer(); r.SetBackground(1,1,1); r.AddActor(a)
    w=vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(size,size); w.AddRenderer(r); w.Render()
    c=r.GetActiveCamera(); c.Azimuth(az); c.Elevation(el); c.Roll(ro); r.ResetCamera(); w.Render()
    f=vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update(); im=f.GetOutput(); dd=im.GetDimensions()
    img=vtk_to_numpy(im.GetPointData().GetScalars()).reshape(dd[1],dd[0],-1)[::-1,:,:3]
    nz=np.argwhere((img<250).any(2)); y0,x0=nz.min(0); y1,x1=nz.max(0)
    pad=np.full((max(y1-y0,x1-x0)+21,)*2+(3,),255,np.uint8); h,w=y1-y0+1,x1-x0+1
    oy,ox=(pad.shape[0]-h)//2,(pad.shape[1]-w)//2; pad[oy:oy+h,ox:ox+w]=img[y0:y1+1,x0:x1+1]; return pad
VIEWS={"left":[("lateral",100,180,90),("medial",-100,180,-90)],"right":[("lateral",-100,180,-90),("medial",100,180,90)]}
cm=plt.get_cmap("viridis")
data={}
for a in ARMS:
    d,fp=arm_paths(a); sub=case
    ok=all(os.path.exists(f"{d}/{sub}.{h}.pial.cortex.dfs") and os.path.exists(f"{d}/{sub}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs") for h in("left","right")) and os.path.exists(fp)
    if not ok: data[a]=None; continue
    ref=nib.load(f"{d}/{sub}.pvc.label.nii.gz"); lab=np.asarray(ref.dataobj)
    fm=resample_from_to(nib.load(fp),(ref.shape[:3],ref.affine),order=0).get_fdata()>0
    near=binary_dilation(fm,iterations=2); H={}
    for h in("left","right"):
        pial=read_dfs(f"{d}/{sub}.{h}.pial.cortex.dfs"); th=read_dfs(f"{d}/{sub}.pvc-thickness_0-6mm.{h}.mid.cortex.dfs")
        idx=np.clip(np.rint(pial["v"]).astype(int),0,np.array(ref.shape[:3])-1)
        lab_h=read_dfs(f"{d}/{sub}.{h}.pial.cortex.svreg.dfs")["lab"]
        H[h]=dict(xml=f"{d}/brainsuite_labeldescription.xml",pial=pial,th=th["attr"],infill=fm[tuple(idx.T)],near=near[tuple(idx.T)],lab=lab_h)
    # sanity: mid-surface vertices should sit in GM-ish tissue labels
    mid=read_dfs(f"{d}/{sub}.left.mid.cortex.svreg.dfs")["v"]; mi=np.clip(np.rint(mid).astype(int),0,np.array(ref.shape[:3])-1)
    score=float(np.mean(np.isin(np.rint(lab[tuple(mi.T)]),[2,4,5]))); print(case,a,"GM-sanity",round(score,2),"fill verts L/R",int(H["left"]["near"].sum()),int(H["right"]["near"].sum()))
    data[a]=H
hemi="left"; best=-1
for h in("left","right"):
    tot=sum(int(data[a][h]["near"].sum()) for a in ARMS if data[a])
    if tot>best: best,hemi=tot,h
fig,axs=plt.subplots(3,len(ARMS)*2,figsize=(5.2*len(ARMS),9.2))

rows=["pial + fill region (red)","SVReg ROIs (BrainSuite colours)","thickness (mm); magenta = near fill"]
for c,a in enumerate(ARMS):
    for r in range(3):
        for k,(vn,az,el,ro) in enumerate(VIEWS[hemi]):
            ax=axs[r,c*2+k]; ax.axis("off")
            if data[a] is None: ax.text(.5,.5,"not available\n(pipeline failed)" if r==0 else "",ha="center",transform=ax.transAxes); continue
            H=data[a][hemi]; v,tri=H["pial"]["v"],H["pial"]["tri"]
            if r==0:
                rgb=np.tile(np.array([.82,.80,.77]),(len(v),1)); rgb[H["infill"]]=[.85,.1,.1]
            elif r==1:
                LC=label_colors(H["xml"]); rgb=np.array([LC.get(int(l),[.8,.8,.8]) for l in H["lab"]]); rgb[np.asarray(H["lab"])==0]=[.8,.8,.8]
            else:
                t=np.clip(H["th"]/5.0,0,1); rgb=cm(t)[:,:3]; rgb[H["near"]]=[.9,.1,.8]
            ax.imshow(tile(v,tri,rgb,az,el,ro))
            if r==0: ax.set_title(f"{ARMS[a]}\n{hemi} {vn}" if k==0 else f"{hemi} {vn}",fontsize=10)
for r in range(3): fig.text(.012,.76-.27*r,rows[r],rotation=90,va="center",ha="left",fontsize=9)
sm=plt.cm.ScalarMappable(cmap=cm,norm=plt.Normalize(0,5)); fig.colorbar(sm,ax=axs[2,:],shrink=.4,aspect=40,label="cortical thickness (mm)",location="bottom",pad=.03)
fig.suptitle(f"{case}: surfaces, {hemi} hemisphere (each arm in its own space)",fontsize=14)
fig.subplots_adjust(left=.035,right=.995,top=.88,bottom=.13,wspace=.02,hspace=.06); fig.savefig(f"{R}/surf_{case}.png",dpi=70); print("wrote",f"{R}/surf_{case}.png")
