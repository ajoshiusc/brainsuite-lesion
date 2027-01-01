#!/bin/bash
# usage: run_job.sh <case> <A|B|C>      (run 2 at a time:  cat joblist.txt | xargs -P 2 -L 1 ./run_job.sh)
#  A: default BrainSuite+SVReg on the original T1
#  B: StrokeFill3D inpainting (local GPU, one at a time) -> BrainSuite+SVReg
#  C: 2.5D diffusion-model inpainting (done on a GPU host, see run_diffusion25d.sh) -> BrainSuite+SVReg
# env: LESION_COMPARE_ROOT (work dir), BrainSuiteDir, VENV (env with brainsuite-lesion + strokefill3d),
#      DIFF25D_HOST (ssh host holding $DIFF25D_DIR/out/<case>/inpainting_volumes), DIFF25D_DIR (default lit_compare)
set -u
R=${LESION_COMPARE_ROOT:?set LESION_COMPARE_ROOT}; C=$1; ARM=$2
export BrainSuiteDir=${BrainSuiteDir:-$HOME/Software/BrainSuite23a}
source "${VENV:?set VENV to a venv with brainsuite-lesion}/bin/activate"
HOST=${DIFF25D_HOST:-big_gpu}; LITDIR=${DIFF25D_DIR:-lit_compare}
D=$R/cases/$C; O=$R/out/$C/$ARM; mkdir -p "$O"; L=$R/out/$C/$ARM.log
case $ARM in
 A) cp "$D/T1.nii.gz" "$O/$C.nii.gz"
    "$BrainSuiteDir/bin/brainsuite_anatomical_pipeline.sh" "$O/$C.nii.gz" > "$L" 2>&1 ;;
 B) mkdir -p "$O/inpaint"
    flock "$R/strokefill.lock" strokefill-inpaint --image "$D/T1.nii.gz" --lesion-mask "$D/lesion.nii.gz" --output "$O/inpaint/${C}_inpainted_T1.nii.gz" > "$L" 2>&1
    brainsuite-lesion --skip-inpaint --image "$D/T1.nii.gz" --lesion-mask "$D/lesion.nii.gz" --outdir "$O" --subject "$C" --brainsuite-dir "$BrainSuiteDir" >> "$L" 2>&1 ;;
 C) mkdir -p "$O/inpaint"
    until ssh "$HOST" "test -f $LITDIR/out/$C/inpainting_volumes/inpainting_result.nii.gz"; do sleep 30; done
    rsync -a "$HOST:$LITDIR/out/$C/" "$R/out/$C/diffusion25d_raw/"
    cp "$R/out/$C/diffusion25d_raw/inpainting_volumes/inpainting_result.nii.gz" "$O/inpaint/${C}_inpainted_T1.nii.gz"
    cp "$R/out/$C/diffusion25d_raw/inpainting_volumes/inpainting_mask.nii.gz"   "$O/inpaint/${C}_inpainted_T1.nii.gz.mask.nii.gz"
    brainsuite-lesion --skip-inpaint --image "$D/T1.nii.gz" --lesion-mask "$D/lesion.nii.gz" --outdir "$O" --subject "$C" --brainsuite-dir "$BrainSuiteDir" > "$L" 2>&1 ;;
esac
echo "exit $?" >> "$L"
