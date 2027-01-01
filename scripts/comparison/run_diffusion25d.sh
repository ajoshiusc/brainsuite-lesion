#!/bin/bash
# Run on the GPU host, from a directory containing cases/<case>/{T1,lesion}.nii.gz and caselist.txt.
# One subject at a time (the GPU can run out of memory otherwise). Needs a venv with neurolit and torch
# (implemented by the neuroLIT package, https://github.com/Deep-MI/neurolit; we used Python 3.12, neurolit source at commit 9b625f7, torch 2.6.0 built for CUDA 12.4):
#   uv venv --python 3.12 venv && uv pip install --python venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
#   uv pip install --python venv/bin/python ./neurolit && venv/bin/lit-download-models
# Note: the mask flag is --lesion_mask (an unknown flag such as --mask_image is silently ignored and nothing is inpainted).
cd "$(dirname "$0")"
for c in $(cat caselist.txt); do
  [ -f out/$c/inpainting_volumes/inpainting_result.nii.gz ] && continue
  echo "== $c"; venv/bin/lit-inpainting --input_image cases/$c/T1.nii.gz --lesion_mask cases/$c/lesion.nii.gz \
      --output_directory out/$c --dilate 2 > logs_$c.txt 2>&1; echo "exit $?"
done
echo ALLDONE
