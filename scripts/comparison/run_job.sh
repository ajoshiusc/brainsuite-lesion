#!/bin/bash
# usage: run_job.sh <case> <A|B|C>
#  A: default BrainSuite+SVReg on original T1
#  B: StrokeFill3D inpaint -> BrainSuite+SVReg
#  C: NeuroLIT inpaint (run on big_gpu) -> BrainSuite+SVReg
source /home/ajoshi/Projects/brainsuite-lesion/.venv/bin/activate
export BrainSuiteDir=$HOME/Software/BrainSuite23a
R=/home/ajoshi/lesion_compare; C=$1; ARM=$2; D=$R/cases/$C; O=$R/out/$C/$ARM
mkdir -p $O; L=$R/out/$C/$ARM.log
case $ARM in
 A) cp $D/T1.nii.gz $O/$C.nii.gz
    $BrainSuiteDir/bin/brainsuite_anatomical_pipeline.sh $O/$C.nii.gz > $L 2>&1 ;;
 B) mkdir -p $O/inpaint
    # one StrokeFill3D inpainting at a time (global lock)
    flock $R/strokefill.lock strokefill-inpaint --image $D/T1.nii.gz --lesion-mask $D/lesion.nii.gz --output $O/inpaint/${C}_inpainted_T1.nii.gz > $L 2>&1
    brainsuite-lesion --skip-inpaint --image $D/T1.nii.gz --lesion-mask $D/lesion.nii.gz --outdir $O --subject $C --brainsuite-dir $BrainSuiteDir >> $L 2>&1 ;;
 C) mkdir -p $O/inpaint
    until ssh big_gpu "test -f lit_compare/out/$C/inpainting_volumes/inpainting_result.nii.gz"; do sleep 30; done
    rsync -a big_gpu:lit_compare/out/$C/ $R/out/$C/neurolit_raw/
    cp $R/out/$C/neurolit_raw/inpainting_volumes/inpainting_result.nii.gz $O/inpaint/${C}_inpainted_T1.nii.gz
    cp $R/out/$C/neurolit_raw/inpainting_volumes/inpainting_mask.nii.gz $O/inpaint/${C}_inpainted_T1.nii.gz.mask.nii.gz
    brainsuite-lesion --skip-inpaint --image $D/T1.nii.gz --lesion-mask $D/lesion.nii.gz --outdir $O --subject $C --brainsuite-dir $BrainSuiteDir > $L 2>&1 ;;
esac
echo "exit $?" >> $L
