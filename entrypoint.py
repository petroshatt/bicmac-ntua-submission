#!/usr/bin/env python
"""BIC-MAC inference for one subject.

Reads  /data/features/  (nacpet, MRI in/out phase, topogram)
Writes /data/output/ct.nii.gz  (HU, same grid as nacpet)
"""
import os
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

# ---- config ----
FEATURES = Path(os.environ.get("FEATURES_DIR", "/data/features"))
OUT_CT = Path(os.environ.get("OUTPUT_CT", "/data/output/ct.nii.gz"))

DATASET = "Dataset005_BICMAC_Input_Topo"
TRAINER = ("nnUNetTrainerMRCT_full_balanced_weighted_mae_afp_gradient_petaware_"
           "acfprojv2_organ_skullstruct_lung_absacf_synthradpt_organbrain_obsample_"
           "focusorgan_bonetissuesampling_wandb")
CONFIG = "3d_fullres_p192"
FOLD = "0"
CHECKPOINT = "checkpoint_final.pth"
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "/app/model"))
MODEL_FOLDER = str(MODEL_ROOT / DATASET / f"{TRAINER}__nnUNetPlans__{CONFIG}")
STEP_SIZE = "0.3"        # sliding-window step
CASE = "sub000"          # internal case id

# CT normalization stats used in training (pred -> HU)
MEAN = -900.2532958984375
STD = 304.92608642578125
CLIP_LOW, CLIP_HIGH = -1024.0, 3071.0

# input channels (order must match training)
CHANNELS = {
    "0000": "nacpet.nii.gz",
    "0001": "mri_combined_in_phase.nii.gz",
    "0002": "mri_combined_out_phase.nii.gz",
    # 0003: topogram, broadcast below
}
TOPO = "topogram.nii.gz"


def log(*a):
    print("[entrypoint]", *a, flush=True)


def build_topogram_channel(ref_path: Path, topo_path: Path, out_path: Path):
    """Broadcast the 2D topogram (Nx,1,Nz) onto the nacpet grid (Nx,Ny,Nz)."""
    ref = nib.load(str(ref_path))
    topo = nib.load(str(topo_path))
    rs, ts = ref.shape, topo.shape
    assert len(ts) == 3 and ts[1] == 1, f"{topo_path}: expected (Nx,1,Nz), got {ts}"
    assert ts[0] == rs[0] and ts[2] == rs[2], \
        f"{topo_path}: x/z {(ts[0], ts[2])} != ref {(rs[0], rs[2])}"
    data = np.asarray(topo.get_fdata(dtype=np.float32))
    data = np.broadcast_to(data, rs).astype(np.float32, copy=True)
    out = nib.Nifti1Image(np.ascontiguousarray(data), ref.affine, ref.header)
    out.set_data_dtype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(out_path))


def denorm_and_resample(pred_path: Path, ref_path: Path, out_path: Path):
    """Convert to HU, clip, and resample onto the nacpet grid."""
    img = nib.load(str(pred_path))
    pred = img.get_fdata(dtype=np.float32)
    hu = np.clip(pred * STD + MEAN, CLIP_LOW, CLIP_HIGH).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix="_hu.nii.gz", delete=False) as tf:
        tmp_hu = tf.name
    out = nib.Nifti1Image(hu, img.affine, img.header)
    out.set_data_dtype(np.float32)
    nib.save(out, tmp_hu)

    moving = sitk.ReadImage(tmp_hu)
    ref = sitk.ReadImage(str(ref_path))
    rs = sitk.ResampleImageFilter()
    rs.SetReferenceImage(ref)
    rs.SetInterpolator(sitk.sitkLinear)
    rs.SetDefaultPixelValue(CLIP_LOW)
    res = sitk.Clamp(rs.Execute(moving), lowerBound=CLIP_LOW, upperBound=CLIP_HIGH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(res, str(out_path))
    os.unlink(tmp_hu)


def main():
    nacpet = FEATURES / CHANNELS["0000"]
    if not nacpet.exists():
        log(f"FATAL: missing {nacpet}")
        sys.exit(1)

    work = Path(tempfile.mkdtemp(prefix="nnin_"))
    indir = work / "in"
    outdir = work / "out"
    indir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. assemble 4-channel input
    log("assembling 4-channel input from", FEATURES)
    for ch, fname in CHANNELS.items():
        src = FEATURES / fname
        if not src.exists():
            log(f"FATAL: missing feature {src}")
            sys.exit(1)
        (indir / f"{CASE}_{ch}.nii.gz").symlink_to(src.resolve())
    build_topogram_channel(nacpet, FEATURES / TOPO, indir / f"{CASE}_0003.nii.gz")

    # 2. predict (single process, avoids shared-memory workers)
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("nnUNet_compile", "f")

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    log(f"loading model from {MODEL_FOLDER} (fold {FOLD}, {CHECKPOINT}) ...")
    predictor = nnUNetPredictor(
        tile_step_size=float(STEP_SIZE),
        use_gaussian=True,
        use_mirroring=False,          # no TTA
        perform_everything_on_device=True,
        device=torch.device(os.environ.get("DEVICE", "cuda")),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        MODEL_FOLDER, (int(FOLD),), checkpoint_name=CHECKPOINT)

    fnames = [str(indir / f"{CASE}_{ch}.nii.gz") for ch in ("0000", "0001", "0002", "0003")]
    log("predicting ...")
    img, props = SimpleITKIO().read_images(fnames)
    predictor.predict_single_npy_array(img, props, None, str(outdir / CASE), False)

    pred = outdir / f"{CASE}.nii.gz"
    if not pred.exists():
        log("FATAL: prediction not produced at", pred)
        sys.exit(1)

    # 3. HU conversion + resampling to nacpet grid
    log("de-normalizing + resampling ->", OUT_CT)
    denorm_and_resample(pred, nacpet, OUT_CT)

    # sanity check: output geometry must match nacpet
    a = nib.load(str(OUT_CT))
    b = nib.load(str(nacpet))
    if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-3):
        log(f"FATAL: output geometry mismatch  out{a.shape} vs nacpet{b.shape}")
        sys.exit(1)
    log(f"DONE. wrote {OUT_CT}  shape={a.shape}")


if __name__ == "__main__":
    main()
