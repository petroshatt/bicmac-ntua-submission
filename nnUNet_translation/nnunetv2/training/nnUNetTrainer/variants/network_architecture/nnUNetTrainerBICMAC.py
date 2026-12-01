"""Trainer class used by the submitted BIC-MAC model (inference only).

nnU-Net looks up the trainer by name to rebuild the network. The network is the
standard nnU-Net architecture; training-only logic (losses, sampling) is not included.
"""
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_mae import (
    nnUNetTrainerMRCT_mae,
)


class nnUNetTrainerMRCT_full_balanced_weighted_mae_afp_gradient_petaware_acfprojv2_organ_skullstruct_lung_absacf_synthradpt_organbrain_obsample_focusorgan_bonetissuesampling_wandb(
    nnUNetTrainerMRCT_mae
):
    pass
