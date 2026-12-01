# BIC-MAC Challenge – NTUA (dr02): inference code

**Paper:** [Anatomical and Physical Supervision for CT-less PET Attenuation Correction: BIC-MAC 2026 Challenge](https://arxiv.org/abs/2608.15721) (arXiv:2608.15721)

Inference code for our BIC-MAC submission: synthetic CT from NAC-PET, MRI (in/out phase) and CT topogram.
Training code is not included. **Model weights are not released.**

## Method

- 3D nnU-Net (full res, 192³ patches) trained for image translation with
  [nnUNet_translation](https://github.com/Phyrise/nnUNet_translation).
- 4 input channels: NAC-PET, MRI in-phase, MRI out-phase, topogram (broadcast onto the PET grid).
- Single model (fold 0), sliding window (step 0.3), no TTA.
- Output converted to HU, clipped to [−1024, 3071] and resampled onto the NAC-PET grid.

## Layout

```
entrypoint.py         inference for one subject
Dockerfile            submission container
requirements.txt      dependencies
nnUNet_translation/   nnU-Net translation fork (+ trainer class name needed to load the model)
model/.../            plans.json, dataset.json; fold_0/checkpoint_final.pth not included
```

## Input / output

Reads from `/data/features/`: `nacpet.nii.gz`, `mri_combined_in_phase.nii.gz`,
`mri_combined_out_phase.nii.gz`, `topogram.nii.gz` (`Nx × 1 × Nz`).
Writes `/data/output/ct.nii.gz` (HU, same grid as `nacpet.nii.gz`).

## Usage

Docker:

```bash
docker build -t bicmac-ntua-dr02 .
docker run --rm --gpus all \
  -v /path/to/features:/data/features:ro \
  -v /path/to/output:/data/output \
  bicmac-ntua-dr02
```

Local:

```bash
pip install -r requirements.txt
pip install --no-deps -e nnUNet_translation
export nnUNet_results=$PWD/model nnUNet_raw=/tmp/nnraw nnUNet_preprocessed=/tmp/nnpre
MODEL_ROOT=$PWD/model FEATURES_DIR=/path/to/features OUTPUT_CT=/path/to/ct.nii.gz python entrypoint.py
```

## Acknowledgements

`nnUNet_translation/` is adapted from [nnUNet_translation](https://github.com/Phyrise/nnUNet_translation)
and [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Apache-2.0, see `nnUNet_translation/LICENSE`).

- Longuefosse et al., *Adapted nnU-Net: A Robust Baseline for Cross-Modality Synthesis and Medical Image Inpainting*, SASHIMI @ MICCAI 2024.
- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods 2021.

## Citation

```bibtex
@misc{chatzitoulousis2026anatomicalphysicalsupervisionctless,
      title={Anatomical and Physical Supervision for CT-less PET Attenuation Correction: BIC-MAC 2026 Challenge},
      author={Petros Chatzitoulousis and George K. Matsopoulos},
      year={2026},
      eprint={2608.15721},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.15721},
}
```
